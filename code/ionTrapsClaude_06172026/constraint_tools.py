"""
constraint_tools.py -- 77 um ion-clearance constraint for the inverse design.

Provides:
  * dense_surface_points  -- differentiable dense sampling of the lofted
                             electrode surface from raw phi (torch), using the
                             same closed-loop periodic-cubic + z-blend
                             construction as SplineSurrogate.
  * min_ion_distance      -- min distance (mm) of the dense surface to the ion
                             at (0, 0, Z_ION); torch (differentiable) or float.
  * distance_penalty_grad -- value and d/dphi of the soft clearance penalty
                             sum softplus((R_soft - d)/tau)^2 (autograd through
                             forward_phi_map; parameterization matrices frozen
                             at the current iterate -> quasi-differentiable).
  * mesh_min_distance     -- min distance of exported COMSOL boundary nodes.

Run inside the comsolEnv conda environment.
"""
from __future__ import annotations

import numpy as np
import torch

from invdes_tools import (forward_phi_map, _closed_curve_torch,
                          _periodic_cubic_eval_matrix, Z_ION)

ION = np.array([0.0, 0.0, Z_ION])

# 2026-06-09: the surface clearance requirement was relaxed 77 -> 76 um
# (new Objective.md). The legacy 77-um entry points below are unchanged for
# regression; the radial-campaign entry points take/use R_MIN_SURF.
R_MIN_SURF = 0.076

# 2026-06-22: optical-access exclusion CONE (in addition to the 76um sphere).
# A lens must see the ion along the y=x diagonal, so the electrode must stay out
# of a cone with apex at the ion, axis along (1,1,0)/sqrt2 (the +x,+y corner the
# blade approaches), half-angle CONE_ALPHA. Solid angle 0.589 sr (NA~0.42) =>
# half-angle arccos(1 - 0.589/2pi) ~ 25.0 deg. Enforced Python-side (penalty +
# hard guard), exactly like the sphere; no COMSOL geometry change.
CONE_AXIS = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
CONE_ALPHA = float(np.arccos(1.0 - 0.589 / (2.0 * np.pi)))    # rad (~0.4367)


def _cone_signed_depth(p, apex, u, alpha):
    """Signed penetration depth (mm) of points p (..,3) into the forward half-
    cone (apex `apex`, unit axis `u`, half-angle `alpha`). Positive => INSIDE
    the cone (a violation); >=0 on the lateral surface. Torch, differentiable.
    Points behind the apex (t<=0) are forced far-outside so they never activate.
    """
    apex_t = torch.as_tensor(np.asarray(apex, dtype=float), dtype=p.dtype)
    u_t = torch.as_tensor(np.asarray(u, dtype=float), dtype=p.dtype)
    v = p - apex_t
    t = (v * u_t).sum(-1)                              # axial coord
    perp = v - t[..., None] * u_t
    rho = torch.sqrt((perp ** 2).sum(-1) + 1e-30)      # eps keeps on-axis smooth
    d = t * float(np.sin(alpha)) - rho * float(np.cos(alpha))
    return torch.where(t > 0, d, torch.full_like(d, -1e3))


def _chord_knots(loop_np):
    """Chord-length knot parameters in [0,1) for a closed loop (L,2)."""
    seg = np.linalg.norm(np.roll(loop_np, -1, axis=0) - loop_np, axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    return t[:-1] / t[-1]


def _z_basis(zlv, z_query, kind='cubic'):
    """Cardinal interpolation basis across z levels, (Nq, Nz)."""
    from scipy.interpolate import CubicSpline
    Nz = len(zlv)
    B = np.zeros((len(z_query), Nz))
    for k in range(Nz):
        v = np.zeros(Nz)
        v[k] = 1.0
        f = CubicSpline(zlv, v, bc_type='natural')
        B[:, k] = f(np.clip(z_query, zlv[0], zlv[-1]))
    return B


class SurfaceSampler:
    """Frozen-parameterization dense sampler of the lofted surface.

    Built once per iterate from the *detached* control points; evaluation is
    then linear in the (differentiable) loops, so gradients flow to phi while
    the chord parameterization and basis matrices stay fixed.
    """

    def __init__(self, controlPoints_detached, zs, n_q=256, n_z=96,
                 z_window=None):
        cp = np.asarray(controlPoints_detached, dtype=float)
        self.zlv = np.asarray(zs, dtype=float).ravel()
        Nz = cp.shape[0]
        loops0 = [np.asarray(
            _closed_curve_torch(torch.as_tensor(cp[k, :, :2])).numpy())
            for k in range(Nz)]
        q = np.linspace(0.0, 1.0, n_q, endpoint=False)
        self.W = [torch.as_tensor(
            _periodic_cubic_eval_matrix(_chord_knots(loops0[k]), q),
            dtype=torch.float64) for k in range(Nz)]          # (n_q, L) each
        z0, z1 = (z_window if z_window is not None
                  else (self.zlv[0], self.zlv[-1]))
        self.z_q = np.linspace(z0, z1, n_z)
        self.B = torch.as_tensor(_z_basis(self.zlv, self.z_q),
                                 dtype=torch.float64)          # (n_z, Nz)

    def points(self, controlPoints):
        """(n_z, n_q, 3) torch tensor of surface samples (differentiable)."""
        Nz = len(self.W)
        loops = [_closed_curve_torch(controlPoints[k, :, :2])
                 for k in range(Nz)]
        dense = torch.stack([self.W[k] @ loops[k] for k in range(Nz)],
                            dim=0)                              # (Nz,n_q,2)
        xy = torch.einsum('qk,kna->qna', self.B, dense)         # (n_z,n_q,2)
        z = torch.as_tensor(self.z_q, dtype=torch.float64)
        zz = z[:, None, None].expand(xy.shape[0], xy.shape[1], 1)
        return torch.cat([xy, zz], dim=-1)


def min_ion_distance(phi_raw, zs, n_q=256, n_z=96, z_window=(0.09, 0.27)):
    """Min distance (mm, float) of the dense lofted surface to the ion.

    z_window restricts sampling to the region that can possibly be closest;
    pass None for the full z range."""
    cp, _ = forward_phi_map(np.asarray(phi_raw, dtype=float), zs)
    cp = cp.detach()
    s = SurfaceSampler(cp.numpy(), zs, n_q=n_q, n_z=n_z, z_window=z_window)
    p = s.points(cp)
    d = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2
                   + (p[..., 2] - Z_ION) ** 2)
    return float(d.min())


def distance_penalty_grad(phi_raw, zs, R_soft=0.080, tau=0.001, weight=1.0,
                          n_q=256, n_z=96, z_window=(0.09, 0.27),
                          freeze_bottom=True):
    """Soft clearance penalty P = weight * sum softplus((R_soft-d)/tau)^2 and
    its gradient dP/dphi (numpy). Returns (P_float, grad_np, min_dist_float)."""
    phi_t = torch.as_tensor(np.asarray(phi_raw, dtype=float),
                            dtype=torch.float64).requires_grad_(True)
    cp, _ = forward_phi_map(phi_t, zs)
    s = SurfaceSampler(cp.detach().numpy(), zs, n_q=n_q, n_z=n_z,
                       z_window=z_window)
    p = s.points(cp)
    d = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2
                   + (p[..., 2] - Z_ION) ** 2)
    # mask: only samples within 8*tau of the soft boundary contribute
    # (softplus(-8)^2 ~ 1e-7 -> exact zero & zero grad in the far field)
    act = d < (R_soft + 8.0 * tau)
    if act.any():
        P = weight * (torch.nn.functional.softplus(
            (R_soft - d[act]) / tau) ** 2).sum()
    else:
        P = torch.zeros((), dtype=torch.float64)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, phi_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(phi_raw, dtype=float))
    if freeze_bottom:
        g[0, :, :] = 0.0
    return float(P.detach()), g, float(d.detach().min())


def cone_penalty_grad(phi_raw, zs, weight=1.0, tau=0.0005, margin=0.0,
                      alpha=CONE_ALPHA, axis=CONE_AXIS, apex=ION,
                      n_q=256, n_z=96, z_window=(0.09, 0.27),
                      freeze_bottom=True):
    """Soft optical-cone exclusion penalty P = weight * sum
    softplus((d_cone + margin)/tau)^2 over the dense lofted surface, and its
    gradient dP/dphi (numpy). d_cone>0 inside the cone; `margin` shifts the soft
    wall outward (analogous to distance_penalty's R_soft buffer). Same
    SurfaceSampler / forward_phi_map chain as distance_penalty_grad, so the
    gradient flows identically. Returns (P_float, grad_np, max_penetration)."""
    phi_t = torch.as_tensor(np.asarray(phi_raw, dtype=float),
                            dtype=torch.float64).requires_grad_(True)
    cp, _ = forward_phi_map(phi_t, zs)
    s = SurfaceSampler(cp.detach().numpy(), zs, n_q=n_q, n_z=n_z,
                       z_window=z_window)
    p = s.points(cp)
    d_cone = _cone_signed_depth(p, apex=apex, u=axis, alpha=alpha)
    eff = d_cone + margin
    act = eff > (-8.0 * tau)
    if act.any():
        P = weight * (torch.nn.functional.softplus(eff[act] / tau) ** 2).sum()
    else:
        P = torch.zeros((), dtype=torch.float64)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, phi_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(phi_raw, dtype=float))
    if freeze_bottom:
        g[0, :, :] = 0.0
    return float(P.detach()), g, float(d_cone.detach().max())


def cone_clearance(phi_raw, zs, alpha=CONE_ALPHA, axis=CONE_AXIS, apex=ION,
                   n_q=256, n_z=96, z_window=(0.09, 0.27)):
    """Min over the dense lofted surface of (-d_cone): >0 => entirely outside
    the cone; <=0 => some surface point has entered the cone (the magnitude is
    the max penetration depth, mm). Hard-guard analog of min_ion_distance."""
    cp, _ = forward_phi_map(np.asarray(phi_raw, dtype=float), zs)
    cp = cp.detach()
    s = SurfaceSampler(cp.numpy(), zs, n_q=n_q, n_z=n_z, z_window=z_window)
    p = s.points(cp)
    d_cone = _cone_signed_depth(p, apex=apex, u=axis, alpha=alpha)
    return float((-d_cone).min())


# --------------------------------------------------------------------------
# x=y boundary-plane clearance for the foot/pedestal (optical-path protection)
# --------------------------------------------------------------------------
def plane_penalty_grad(phi_raw, zs, margin_body=0.020, margin_foot=0.040,
                       z_cut=0.18, weight=1.0, tau=0.0005, freeze_bottom=True):
    """Soft x=y boundary-plane clearance penalty on the (smoothed) control
    points below z_cut, and its gradient dP/dphi (numpy).

    Clearance of a control point (x,y) to the plane x=y is s=(x-y)/sqrt(2)
    (>0 on the electrode side x>y). Required margin is `margin_foot` on the
    foot row (z=zs[0], whose +-R-outward-dilated podium/DC contour must itself
    clear the plane) and `margin_body` on the other rows with z<z_cut. The
    stored phi is the +y half-loop, so the max-y (smallest-s) points are the
    binding ones and penalizing the stored half suffices.
    P = weight * sum softplus((m - s)/tau)^2.  Returns (P, grad_np, min_margin)
    where min_margin = min(s - m) over the constrained rows (>0 => satisfied)."""
    phi_t = torch.as_tensor(np.asarray(phi_raw, dtype=float),
                            dtype=torch.float64).requires_grad_(True)
    cp, _ = forward_phi_map(phi_t, zs)
    x, y = cp[:, :, 0], cp[:, :, 1]
    zlv = torch.as_tensor(np.asarray(zs).ravel(), dtype=torch.float64)
    s = (x - y) / np.sqrt(2.0)                          # (Nz, Nc) clearance
    m = torch.full_like(s, float(margin_body))
    m[0, :] = float(margin_foot)                        # foot row
    below = (zlv < z_cut)[:, None].expand_as(s)
    viol = below & ((m - s) > (-8.0 * tau))
    if viol.any():
        P = weight * (torch.nn.functional.softplus(
            (m[viol] - s[viol]) / tau) ** 2).sum()
    else:
        P = torch.zeros((), dtype=torch.float64)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, phi_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(phi_raw, dtype=float))
    if freeze_bottom:
        g[0, :, :] = 0.0
    with torch.no_grad():
        sm = torch.where(below, s - m, torch.full_like(s, 1e3))
        min_margin = float(sm.min())
    return float(P.detach()), g, min_margin


def plane_clearance(phi_raw, zs, margin_body=0.020, margin_foot=0.040,
                    z_cut=0.18):
    """Min over control points with z<z_cut of (s - required_margin), where
    s=(x-y)/sqrt(2). >0 => every constrained point clears its margin; <0 =>
    a violation. Hard-guard analog of min_ion_distance for the x=y plane."""
    cp, _ = forward_phi_map(np.asarray(phi_raw, dtype=float), zs)
    cp = cp.detach().numpy()
    x, y, z = cp[:, :, 0], cp[:, :, 1], cp[:, :, 2]
    s = (x - y) / np.sqrt(2.0)
    m = np.full_like(s, float(margin_body))
    m[0, :] = float(margin_foot)
    sm = np.where(z < z_cut, s - m, 1e3)
    return float(sm.min())


def curvature_penalty_grad(phi_raw, zs, weight=1.0, ang_deg=70.0,
                           bunch_ratio=6.0, freeze_bottom=True):
    """Penalty against cross-section cusp formation (the topology-failure
    mode: control-point bunching + sharp turning folds the periodic cubic
    into a self-intersection that breaks the COMSOL geometry compile).

    Two hinged terms per z-level of the *smoothed* control polygon:
      * turning:  relu(cos(ang_deg) - cos(turn angle))^2  (only sharper than
        ang_deg penalized; the blade tip legitimately carries ~60 deg)
      * bunching: relu(mean_seg/(bunch_ratio*seg) - 1)^2   (only segments
        shorter than mean/bunch_ratio penalized)

    Returns (P_float, grad_np_in_phi_space, diag dict).
    """
    phi_t = torch.as_tensor(np.asarray(phi_raw, dtype=float),
                            dtype=torch.float64).requires_grad_(True)
    cp, _ = forward_phi_map(phi_t, zs)
    xy = cp[:, :, :2]                                   # (Nz, Nc, 2)
    v = xy[:, 1:, :] - xy[:, :-1, :]                    # (Nz, Nc-1, 2)
    seg = torch.sqrt((v ** 2).sum(-1) + 1e-30)
    cosang = ((v[:, :-1, :] * v[:, 1:, :]).sum(-1)
              / (seg[:, :-1] * seg[:, 1:] + 1e-30))     # (Nz, Nc-2)
    c0 = float(np.cos(np.radians(ang_deg)))
    P_turn = (torch.clamp(c0 - cosang, min=0.0) ** 2).sum()
    mean_seg = seg.mean(dim=1, keepdim=True)
    P_bunch = (torch.clamp(mean_seg / (bunch_ratio * seg) - 1.0,
                           min=0.0) ** 2).sum()
    P = weight * (P_turn + P_bunch)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, phi_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(phi_raw, dtype=float))
    if freeze_bottom:
        g[0, :, :] = 0.0
    diag = {'P_turn': float(P_turn), 'P_bunch': float(P_bunch),
            'min_cos': float(cosang.min()), 'min_seg': float(seg.min()),
            'mean_seg': float(seg.mean())}
    return float(P.detach()), g, diag


def surface_noise_sum(p, ion=None, kernel='iso', mode_dir=None):
    """Patch-potential noise exposure of the ion from one sampled surface.

    S = sum over a (n_z, n_q, 3) surface grid (torch, mm; PERIODIC around the
    loop in q, clipped in z) of the unscreened fluctuating-dipole kernel per
    unit area (Turchette et al. PRA 61, 063418 (2000) appendix; the baseline
    model in Low/Herskind/Chuang PRA 84, 053425 (2011); review Brownnutt et
    al. RMP 87, 1419 (2015)):

        kernel='iso'   K = (1 + 3(n.rh)^2) / r^6      (sum over mode dirs)
        kernel=k_hat   K = |3(n.rh)rh_k - n_k|^2 / r^6 (single secular mode)

    integrated with the grid's own area elements dA = |t_z x t_q|. For an
    infinite plane at standoff d this integrates to 3*pi/(2 d^4) -- the
    measured d^-4 law (An et al. PRA 97, 020302 (2018)). Uncorrelated-patch
    prefactors (patch size, spectral density) are design-independent and
    omitted; units mm^-4. Returns a torch scalar (differentiable).
    """
    if ion is None:
        ion = ION
    # grid tangents: q wraps the closed loop exactly (roll); z is a clipped
    # window -> one-sided end tangents + trapezoid half-weight end rows
    t_q = (torch.roll(p, -1, dims=1) - torch.roll(p, 1, dims=1)) / 2.0
    t_z = torch.empty_like(p)
    t_z[1:-1] = (p[2:] - p[:-2]) / 2.0
    t_z[0] = p[1] - p[0]
    t_z[-1] = p[-1] - p[-2]
    w_z = torch.ones(p.shape[0], dtype=p.dtype)
    w_z[0] = w_z[-1] = 0.5
    dA_vec = torch.linalg.cross(t_z, t_q, dim=-1)   # unnormalized normal * dA
    dA = torch.sqrt((dA_vec ** 2).sum(-1) + 1e-30)
    rvec = torch.as_tensor(ion, dtype=p.dtype) - p
    r = torch.sqrt((rvec ** 2).sum(-1) + 1e-30)
    rhat = rvec / r[..., None]
    ndotr_dA = (dA_vec * rhat).sum(-1)              # (n.rh) * dA, sign-free^2
    if kernel == 'iso':
        num = dA + 3.0 * ndotr_dA ** 2 / dA
    else:
        u = torch.as_tensor(mode_dir, dtype=p.dtype)
        u = u / torch.sqrt((u ** 2).sum())
        num = (3.0 * ndotr_dA * (rhat * u).sum(-1)
               - (dA_vec * u).sum(-1)) ** 2 / dA
    return (w_z[:, None] * num / r ** 6).sum()


def surface_noise_penalty_grad(phi_raw, zs, weight=1.0, S_base=None,
                               S_cap=None, kernel='iso', mode_dir=None,
                               n_q=256, n_z=128, z_window=None,
                               sym_factor=4.0, freeze_bottom=True):
    """Surface-noise objective term and its gradient dP/dphi.

      S_cap=None: P = weight * S/S_base (weight*S if S_base also None) --
                  always-on pull (the 07/06 ablation form).
      S_cap set:  P = weight * max(0, S/S_cap - 1) -- one-sided LINEAR hinge:
                  zero force while S <= S_cap, constant restoring pull above
                  (SGD-friendly; for the "surface noise no worse than X"
                  requirement with S_cap = 1.1*S_sf(PFBase)).

    Returns (P_float, grad_np, S_float) with S the SYMMETRY-COMPLETE
    designed-metal sum (sym_factor x the single sampled blade: the ion sits
    on the symmetry axis, so for the isotropic kernel the 4 blade images
    contribute exactly equally; fixed metal -- podium/traces/ground -- is
    design-independent, zero gradient, and excluded). Smooth objective term
    (curvature-penalty pattern): add its gradient to the step but do NOT
    include it in project_feasible_grad. z_window=None samples the full
    column: at 77um standoff the default (0.09,0.27) clearance window would
    cut ~18% of the plane-equivalent integral."""
    phi_t = torch.as_tensor(np.asarray(phi_raw, dtype=float),
                            dtype=torch.float64).requires_grad_(True)
    cp, _ = forward_phi_map(phi_t, zs)
    s = SurfaceSampler(cp.detach().numpy(), zs, n_q=n_q, n_z=n_z,
                       z_window=z_window)
    p = s.points(cp)
    S = sym_factor * surface_noise_sum(p, kernel=kernel, mode_dir=mode_dir)
    if S_cap:
        P = weight * torch.clamp(S / S_cap - 1.0, min=0.0)
    else:
        P = weight * (S / S_base if S_base else S)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, phi_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(phi_raw, dtype=float))
    if freeze_bottom:
        g[0, :, :] = 0.0
    return float(P.detach()), g, float(S.detach())


def min_ion_distance_fn(params, forward_fn, zs, n_q=256, n_z=96,
                        z_window=(0.09, 0.27)):
    """Min distance (mm, float) of the dense lofted surface to the ion, for a
    generic forward map params -> controlPoints(Nz,Nc,3)."""
    cp = forward_fn(torch.as_tensor(np.asarray(params, dtype=float),
                                    dtype=torch.float64)).detach()
    s = SurfaceSampler(cp.numpy(), zs, n_q=n_q, n_z=n_z, z_window=z_window)
    p = s.points(cp)
    d = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2
                   + (p[..., 2] - Z_ION) ** 2)
    return float(d.min())


def distance_penalty_grad_fn(params, forward_fn, zs, R_soft=0.0763,
                             tau=0.0003, weight=1.0, n_q=256, n_z=96,
                             z_window=(0.09, 0.27)):
    """Soft clearance penalty + gradient w.r.t. a generic design vector.
    P = weight * sum softplus((R_soft - d)/tau)^2 over dense loft samples.
    Returns (P_float, grad_np_in_params_space, min_dist_float)."""
    p_t = torch.as_tensor(np.asarray(params, dtype=float),
                          dtype=torch.float64).requires_grad_(True)
    cp = forward_fn(p_t)
    s = SurfaceSampler(cp.detach().numpy(), zs, n_q=n_q, n_z=n_z,
                       z_window=z_window)
    p = s.points(cp)
    d = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2
                   + (p[..., 2] - Z_ION) ** 2)
    act = d < (R_soft + 8.0 * tau)
    if act.any():
        P = weight * (torch.nn.functional.softplus(
            (R_soft - d[act]) / tau) ** 2).sum()
    else:
        P = torch.zeros((), dtype=torch.float64)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, p_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(params, dtype=float))
    return float(P.detach()), g, float(d.detach().min())


def curvature_penalty_grad_fn(params, forward_fn, weight=1.0, ang_deg=70.0,
                              bunch_ratio=6.0):
    """Turning-angle / bunching backstop for a generic forward map (same
    hinges as curvature_penalty_grad, gradient w.r.t. params)."""
    p_t = torch.as_tensor(np.asarray(params, dtype=float),
                          dtype=torch.float64).requires_grad_(True)
    cp = forward_fn(p_t)
    xy = cp[:, :, :2]
    v = xy[:, 1:, :] - xy[:, :-1, :]
    seg = torch.sqrt((v ** 2).sum(-1) + 1e-30)
    cosang = ((v[:, :-1, :] * v[:, 1:, :]).sum(-1)
              / (seg[:, :-1] * seg[:, 1:] + 1e-30))
    c0 = float(np.cos(np.radians(ang_deg)))
    P_turn = (torch.clamp(c0 - cosang, min=0.0) ** 2).sum()
    mean_seg = seg.mean(dim=1, keepdim=True)
    P_bunch = (torch.clamp(mean_seg / (bunch_ratio * seg) - 1.0,
                           min=0.0) ** 2).sum()
    P = weight * (P_turn + P_bunch)
    if P.requires_grad and P > 0:
        (g,) = torch.autograd.grad(P, p_t)
        g = g.detach().numpy()
    else:
        g = np.zeros_like(np.asarray(params, dtype=float))
    diag = {'P_turn': float(P_turn.detach()), 'P_bunch': float(P_bunch.detach()),
            'min_cos': float(cosang.detach().min()),
            'min_seg': float(seg.detach().min())}
    return float(P.detach()), g, diag


def mesh_min_distance(xyz_mm):
    """Min distance (mm) of exported boundary mesh nodes to the ion."""
    p = np.asarray(xyz_mm, dtype=float)
    return float(np.sqrt(((p - ION) ** 2).sum(axis=1)).min())
