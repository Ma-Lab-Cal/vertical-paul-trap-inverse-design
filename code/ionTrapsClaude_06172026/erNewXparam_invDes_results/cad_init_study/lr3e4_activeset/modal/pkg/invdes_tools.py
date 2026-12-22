"""
invdes_tools.py -- Helper tools for the ion-trap inverse-design gradient fix.

Provides:
  * LeanSession      -- a comsolOpt subclass with a fast solve/export path (no
                        plots/images), explicit state reporting, and geometry-only
                        rebuild support.
  * forward_phi_map  -- the differentiable phi -> (clipped, smoothed) control-point
                        map, numerically identical to ComsolSession.phi2grad's
                        forward transformation.
  * SplineSurrogate  -- differentiable surrogate of the COMSOL curve+loft surface
                        used to assemble the parameterization Jacobian
                        d u_n(x_m) / d phi  (normal surface displacement at each
                        exported mesh node per unit control-point motion).
  * extract_gradient -- correct chain-rule gradient:
                        dJ/dphi = d/dphi [ sum_m fsens_m * u_n^surrogate(x_m; phi) ]
                        evaluated by torch autograd through the same forward map.

Run inside the comsolEnv conda environment.
"""
from __future__ import annotations

import os
import numpy as np
import torch

import trap_lib
from trap_lib import (
    comsolOpt,
    readInComsolFile,
    reflectCloud,
    get_gaussian_kernel2d,
    filterGrad,
)
import torch.nn.functional as F

REPO = os.path.dirname(os.path.abspath(__file__))

# Ion-clearance hard bound used by the forward map's lower clip on the
# in-plane x coordinate: no control point may enter a ball of this radius
# (mm) around the ion equilibrium position (0, 0, Z_ION).
# 2026-06-05: raised from 0.06 to 0.077 per the design requirement that no
# electrode surface point be closer than 77 um to the ion.
# 2026-06-06: relaxed to 0.0769: the requirement is on the lofted SURFACE
# (enforced exactly by run_campaign's dense-loft guard at 77.000 um and the
# soft penalty wall), while the smoothing+loft places the surface ~0.2 um
# OUTSIDE the control polygon at the inner cap -- the control-point clip at
# 77.0 was over-constraining the surface to ~77.2 um.
# 2026-06-06 (2): further relaxed to 0.0767 -- the surface sits ~0.2 um
# outside the control polygon, so control points at 76.7 um put the surface
# at ~76.9-77.1; the >=77.000 um surface requirement is enforced by the
# dense-loft hard guard + stiff soft wall in run_campaign.py.
# 2026-06-25: env-overridable (IONTRAP_R_ION_CLEAR) so the forward-map clip can
# enforce a larger central sphere (e.g. 0.150 mm) for the expanded-exclusion
# experiment, mirroring SMOOTH_SIGMA's env override. Default unchanged.
R_ION_CLEAR = float(os.environ.get('IONTRAP_R_ION_CLEAR', 0.0767))
Z_ION = 0.18

# Gaussian smoothing width (in control-point index units) applied to phi in the
# forward map. 2026-06-23: reduced 2.0 -> 1.0 per the optical-access design, so
# the lofted cross-section tracks sharp design features (hyperbolic front face +
# straight cone-line cuts) instead of rounding them. Lower sigma = sharper shapes
# but less anti-cusp margin during optimization (loftability re-validated by a
# smoke run + the curvature penalty / redistribute / revert-on-failure guards).
# Overridable via the IONTRAP_SMOOTH_SIGMA env var. 2026-06-23: set to 1.5 --
# the sharp-front compromise (1.0 broke loftability entirely; 1.5 lofts with
# aggressive guards: redistribute-every-iter + strong curvature penalty + small
# lr; 2.0 was the robust-but-rounded original).
SMOOTH_SIGMA = float(os.environ.get('IONTRAP_SMOOTH_SIGMA', 1.5))

# Forward-map clip defaults, env-overridable so an entire campaign (geometry +
# all guard/gradient calls that don't pass these explicitly) uses one consistent
# setting -- e.g. to optimize an init that was built with the relaxed clips.
# IONTRAP_FREEZE_BOTTOM=0 -> smooth the foot row like the rest (every z-slice
# treated alike); IONTRAP_PLANE_MARGIN=0.0 -> let the surface fill to the x=y
# diagonal uncut. Defaults reproduce the legacy behavior exactly.
FREEZE_BOTTOM_DEFAULT = os.environ.get('IONTRAP_FREEZE_BOTTOM', '1') != '0'
PLANE_MARGIN_DEFAULT = float(os.environ.get('IONTRAP_PLANE_MARGIN', 0.05))


def _lower_clip_x(Zs, dtype=torch.float64):
    """Lower clip for the x channel: max(0.02, ion-clearance ball profile)."""
    ball = torch.sqrt(torch.clamp(
        R_ION_CLEAR ** 2 - (Zs - Z_ION) ** 2, min=0.0))
    base = torch.as_tensor(0.02, dtype=dtype)
    return torch.where(
        (Zs >= Z_ION + R_ION_CLEAR) | (Zs <= Z_ION - R_ION_CLEAR),
        base, torch.maximum(ball, base))


# --------------------------------------------------------------------------
# Forward map: raw phi -> control points actually sent to COMSOL
# (must mirror ComsolSession.phi2grad exactly)
# --------------------------------------------------------------------------
def forward_phi_map(phi, zs, dtype=torch.float64, freeze_bottom=None,
                    plane_margin=None):
    """Differentiable: raw phi (Nz,Nc,2) -> controlPoints (Nz,Nc,3).

    Reproduces the clip + Gaussian-smooth + re-clip + bottom-row-freeze sequence
    in ComsolSession.phi2grad. Returns (controlPoints, phi_smoothed).

    freeze_bottom : if True (default, the legacy behavior) the realized bottom
        z-row is pinned to the RAW phi[0] (foot frozen). Set False to let the
        bottom row be smoothed like the rest -- required for a z-invariant column
        whose every slice (incl. the foot at z=0.03) must be identical.
    plane_margin : half-width (mm) of the x=y clearance clip y <= x - sqrt(2)*m
        (legacy 0.05 = 50 um from the x=y plane). Set to 0.0 to let the surface
        fill the quadrant all the way to the x=y diagonal (so a hyperbola, whose
        asymptote IS x=y, is never clipped into a corner).
    """
    if freeze_bottom is None:
        freeze_bottom = FREEZE_BOTTOM_DEFAULT
    if plane_margin is None:
        plane_margin = PLANE_MARGIN_DEFAULT
    phi = torch.as_tensor(phi, dtype=dtype)
    zs_t = torch.as_tensor(np.asarray(zs).ravel(), dtype=dtype)
    Nz, Nc, _ = phi.shape
    Zs = zs_t.view(Nz, 1, 1).expand(Nz, Nc, 1)

    phi_in = phi.clone()

    # clip bounds are constants w.r.t. autograd (the notebook builds them from
    # the detached phi), so construct them from a detached copy
    phi_d = phi.detach()
    clips = torch.zeros_like(phi_d)
    clipLevel = torch.cat([
        torch.linspace(0, 0.008, Nc // 2, dtype=dtype),
        torch.linspace(0.008, 0, (Nc + Nc % 2) // 2, dtype=dtype),
    ])
    clips[:, :, :] = clipLevel[None, :, None]

    upperClip = phi_d - np.sqrt(2 * plane_margin ** 2)
    upperClip = upperClip.clone()
    upperClip[:, :, 1] = upperClip[:, :, 0]
    upperClip[:, :, 0] = 10
    lowerClip = torch.zeros_like(phi_d)
    lowerClip[:, :, 1] = clips[:, :, 0]
    lowerClip[:, :, 0:1] = _lower_clip_x(Zs, dtype=dtype)
    lowerClip[:, 0, 1] = 0
    upperClip[:, 0, 1] = 0
    upperClip[:, :, 1] = torch.maximum(upperClip[:, :, 1], lowerClip[:, :, 1])

    original_bottom = phi[0, :, :].clone()
    phi_in = torch.clip(phi_in, min=lowerClip, max=upperClip)

    kernel_size = 5
    kernel = get_gaussian_kernel2d(kernel_size, sigma=SMOOTH_SIGMA, dtype=dtype)
    kernel = kernel.expand(2, 1, kernel_size, kernel_size)
    phi_img = phi_in.permute(2, 0, 1).unsqueeze(0)
    pad = kernel_size // 2
    phi_padded = F.pad(phi_img, (pad, pad, pad, pad), mode='replicate')
    phi_smoothed_img = F.conv2d(phi_padded, kernel, groups=2)
    phi_smoothed = phi_smoothed_img.squeeze(0).permute(1, 2, 0)

    phi_smoothed = torch.clip(phi_smoothed, min=lowerClip, max=upperClip)
    # bottom row frozen exactly as in phi2grad (skipped when freeze_bottom=False
    # so the foot slice is smoothed identically to the rest of a z-invariant column)
    if freeze_bottom:
        phi_smoothed = torch.cat([original_bottom[None], phi_smoothed[1:]], dim=0)

    controlPoints = torch.cat([phi_smoothed, Zs], dim=-1)
    return controlPoints, phi_smoothed


# --------------------------------------------------------------------------
# Lean COMSOL session
# --------------------------------------------------------------------------
class LeanSession(comsolOpt):
    """comsolOpt with a faster solve/export path and instrumentation."""

    LEAN_EXPORTS = ["data1", "data3", "tbl1"]   # shapeGrad, norms, objectives

    def repoint_paths(self):
        """Redirect the model's baked absolute file paths to THIS session's
        inputsFolder (geometry curve/contour imports) and outputsFolder (result
        exports), preserving each node's basename.

        The shipped v7 .mph hard-codes paths from where it was built
        (/home/openam/.../ionTrapsClaude/... and /home/hal90000/...). When the
        repo lives anywhere else, COMSOL would otherwise import the STALE
        baseline curves and write exports to a stale folder -- so every
        geometry silently solves as PFBase and read_outputs reads stale tables.
        Call once after open()."""
        j = self._java(self.model)
        geom = j.component("comp1").geom("geom1")

        def _set(feat, folder):
            try:
                fn = feat.getString("filename")
            except Exception:
                return 0
            if fn is None or str(fn) == "":
                return 0
            base = str(fn).replace("\\", "/").rsplit("/", 1)[-1]
            feat.set("filename", folder + "/" + base)
            return 1

        ni = 0
        for k in range(1, 14):                        # ic1..ic13 loft cross-sections
            ni += _set(geom.feature(f"ic{k}"), self.inputsFolder)
        try:
            wp = geom.feature("wp13").geom()          # podium contour imports
            for t in ("ic1", "ic2", "pol1", "pol2"):
                ni += _set(wp.feature(t), self.inputsFolder)
        except Exception:
            pass
        ne = 0
        for t in ("data1", "data2", "data3", "tbl1", "tbl2"):
            try:
                ne += _set(j.result().export(t), self.outputsFolder)
            except Exception:
                pass
        if self.verbose:
            print(f"repoint_paths: {ni} geom imports -> {self.inputsFolder}; "
                  f"{ne} exports -> {self.outputsFolder}", flush=True)
        return ni, ne

    def report_state(self):
        """Print COMSOL model state relevant to the gradient extraction."""
        j = self._java(self.model)
        geom = j.component("comp1").geom("geom1")
        rows = []
        for k in range(1, 14):
            f = geom.feature(f"ic{k}")
            rows.append((f"ic{k}", bool(f.isActive()), str(f.getString("filename"))))
        print("=== Horizontal interpolation curves (geom1) ===")
        for name, act, fn in rows:
            print(f"  {name:5s} active={act!s:5s}  {fn}")
        sens = j.study("std1").feature("sens")
        print("=== Sensitivity study ===")
        print("  gradientStep:", sens.getString("gradientStep"))
        print("  objectiveActive:", list(sens.getStringArray("objectiveActive")))
        for g in ["gobj1", "gobj2", "gobj3", "gobj4"]:
            print(f"  {g}:", j.component("comp1").physics("opt").feature(g)
                  .getString("objectiveExpression"))
        cvf = j.component("comp1").common("cvf1")
        print("=== Control variable field ===")
        print("  order:", cvf.getString("order"))
        print("  selection:", list(cvf.selection().entities(2)))
        pnmd = j.component("comp1").common("pnmd1")
        print("  pnmd1 expr:", pnmd.getString("prescribedNormalDisplacement"),
              " sel:", list(pnmd.selection().entities(2)))
        d1 = j.result().export("data1")
        print("=== data1 export ===")
        print("  dataset:", d1.getString("data"), " file:", d1.getString("filename"))
        print("  expr:", list(d1.getStringArray("expr")))
        s1 = j.result().dataset("surf1")
        print("  surf1 selection:", list(s1.selection().entities(2)))

    def rebuild_geometry(self):
        """Re-import curve files and rebuild geometry only (no mesh, no solve)."""
        j = self._java(self.model)
        geom = j.component("comp1").geom("geom1")
        for k in range(1, 44):
            geom.feature(f"ic{k}").importData()
        wpGeom = geom.feature("wp13").geom()
        for k in range(1, 3):
            wpGeom.feature(f"ic{k}").importData()
            wpGeom.feature(f"pol{k}").importData()
        geom.run()

    def runComsolLean(self):
        """Geometry rebuild + mesh + solve + minimal exports (no plots/images)."""
        j = self._java(self.model)
        # v7d deformed-mesh models: the finite-displacement field dnfun rides
        # pnmd1 in EVERY solve -- a stale nonzero dn_field.txt would silently
        # deform this freshly-rebuilt reference. Zero it before anchoring.
        try:
            np.savetxt(f'{self.inputsFolder}/dn_field.txt',
                       np.zeros((4, 4)) + [[0, 0, 0.2, 0], [0.3, 0, 0.2, 0],
                                           [0, 0.3, 0.2, 0], [0.3, 0.3, 0.2, 0]])
            j.func("dnfun").refresh()
        except Exception:
            pass    # model without dnfun (v5/v7/v7z/v7z2): nothing to zero
        self.rebuild_geometry()
        mesh = j.component("comp1").mesh("mesh1")
        try:
            mesh.clear()
        except Exception:
            pass
        mesh.run()
        j.sol("sol3").runAll()
        gev = j.result().numerical("gev1")
        gev.setResult()
        # signed multipole coefficients (gev4 -> tbl15 -> tbl2 export);
        # present on the v5 model, harmless no-op on models without tbl2
        try:
            j.result().numerical("gev4").setResult()
            self._run_export(j, "tbl2")
            self._has_coeffs = True
        except Exception:
            self._has_coeffs = False
        for tag in self.LEAN_EXPORTS:
            self._run_export(j, tag)

    # ---- high-level operations -------------------------------------------
    def solve_at(self, phi_raw, zs):
        """Full forward evaluation at raw phi. Returns dict with objective values,
        fsens data, and node info."""
        controlPoints, _ = forward_phi_map(phi_raw, zs)
        self.exportPhi(controlPoints.detach().numpy())
        self.runComsolLean()
        return self.read_outputs()

    def solve_cp(self, controlPoints):
        """Full forward evaluation at explicit control points (Nz,Nc,3) --
        used by parameterizations with their own forward map (radial)."""
        self.exportPhi(np.asarray(controlPoints, dtype=float))
        self.runComsolLean()
        return self.read_outputs()

    def solve_stl(self, stl_path):
        """Level-set topology variant: re-import the electrode STL (geometry
        feature 'imp1' in the v9_levelset model), rebuild geometry-only, mesh,
        solve sol3, and run the same lean exports as runComsolLean. The STL
        replaces the lofted main blade; the podium/DC electrodes, integration
        sphere, symmetry planes, deformed-geometry sensitivity (cvf1/pnmd1) and
        multipole couplings are untouched, so read_outputs() returns the same
        dict (fsens on the electrode boundary, coeffs, J)."""
        j = self._java(self.model)
        geom = j.component("comp1").geom("geom1")
        imp = geom.feature("imp1")
        imp.set("filename", str(stl_path))
        imp.importData()
        geom.run()
        mesh = j.component("comp1").mesh("mesh1")
        try:
            mesh.clear()
        except Exception:
            pass
        mesh.run()
        j.sol("sol3").runAll()
        gev = j.result().numerical("gev1")
        gev.setResult()
        try:
            j.result().numerical("gev4").setResult()
            self._run_export(j, "tbl2")
            self._has_coeffs = True
        except Exception:
            self._has_coeffs = False
        for tag in self.LEAN_EXPORTS:
            self._run_export(j, tag)
        return self.read_outputs()

    # ---- deformed-mesh iteration path (v7d model: dnfun + pnmd1 rewire) ----
    def set_dn_field(self, xyz_ref, dn):
        """Write the finite normal-displacement field dn (mm) at the FIXED
        reference node positions xyz_ref (mm, geometry frame) to
        <inputs>/dn_field.txt and re-import it into the model's dnfun
        interpolation (nearest-neighbor -> exact at these nodes)."""
        xyz_ref = np.asarray(xyz_ref, dtype=float)
        dn = np.asarray(dn, dtype=float).ravel()
        np.savetxt(f'{self.inputsFolder}/dn_field.txt',
                   np.column_stack([xyz_ref, dn]))
        j = self._java(self.model)
        # refresh() re-reads the file for file-backed Interpolation functions
        # (importData() is the local-table variant and throws here)
        j.func("dnfun").refresh()

    def solve_deformed(self, xyz_ref=None, dn=None):
        """Forward + sensitivity solve on the DEFORMED mesh: prescribe the
        finite normal displacement dn at the reference electrode nodes (via
        set_dn_field, skipped if dn is None), then re-run sol3 with NO
        geometry rebuild and NO remesh. The Deformed Geometry apparatus
        (free1/pnmd1 with 'dnfun(Xg,Yg,Zg) + p1') morphs the fixed-topology
        mesh, eliminating remesh chatter; p1 keeps the adjoint sensitivity
        exposed at the deformed configuration. Returns read_outputs() plus
        'minqual' (minimum element quality on the deformed mesh -- gate a
        re-anchor when it drops below ~0.1)."""
        if dn is not None:
            self.set_dn_field(xyz_ref, dn)
        j = self._java(self.model)
        j.sol("sol3").runAll()
        gev = j.result().numerical("gev1")
        gev.setResult()
        try:
            j.result().numerical("gev4").setResult()
            self._run_export(j, "tbl2")
            self._has_coeffs = True
        except Exception:
            self._has_coeffs = False
        for tag in self.LEAN_EXPORTS:
            self._run_export(j, tag)
        out = self.read_outputs()
        try:
            out['minqual'] = float(np.array(
                self.model.evaluate('minQual')).ravel()[0])
        except Exception:
            out['minqual'] = float('nan')
        return out

    def resolve_objective(self, expr):
        """Re-run the sensitivity solve + exports for a different gobj1
        expression at the CURRENT geometry/mesh (no rebuild, no remesh).
        Used to extract per-coefficient shape gradients (e.g. expr='C42/1[V]')
        for level-set projection. Returns read_outputs()."""
        j = self._java(self.model)
        j.component("comp1").physics("opt").feature("gobj1").set(
            "objectiveExpression", expr)
        j.sol("sol3").runAll()
        gev = j.result().numerical("gev1")
        gev.setResult()
        try:
            j.result().numerical("gev4").setResult()
            self._run_export(j, "tbl2")
            self._has_coeffs = True
        except Exception:
            self._has_coeffs = False
        for tag in self.LEAN_EXPORTS:
            self._run_export(j, tag)
        return self.read_outputs()

    def read_outputs(self):
        grad = readInComsolFile(self.outputsFolder + '/shapeGrad_DYN.txt')   # (N,6) raw fsens*n
        norms = readInComsolFile(self.outputsFolder + '/norms_DYN.txt')      # (N,6)
        obj = readInComsolFile(self.outputsFolder + '/obj_DYN.txt')          # (1,5)
        xyz = grad[:, :3]
        nvec = norms[:, 3:6]
        fsens = (grad[:, 3:6] * nvec).sum(axis=1)   # scalar dJ/dp1_m at each node
        out = {
            'xyz': xyz,                  # node positions (mm)
            'normals': nvec,             # outward unit normals at nodes
            'fsens': fsens,              # raw discrete sensitivity dJ/dp1_m
            'gobj': obj[0, 1:5],         # (gobj1..gobj4); gobj1 = -C22^2
            'J': float(obj[0, 1]),       # objective used for sensitivity
        }
        # signed multipole coefficients (v5 model gev4 export)
        if getattr(self, '_has_coeffs', False):
            from objective_tools import parse_coeffs
            out['coeffs'] = parse_coeffs(self.outputsFolder + '/coeffs_DYN.txt')
        return out


# --------------------------------------------------------------------------
# Differentiable spline surrogate of the COMSOL curve+loft surface
# --------------------------------------------------------------------------
def _closed_curve_from_row(row_xy):
    """(Nc,2) design row -> (2*Nc-2, 2) closed cross-section point loop,
    exactly as exportPhi does (reflect across y=0, drop duplicated endpoints,
    reverse, append)."""
    psh = np.asarray(row_xy, dtype=float)
    arrModRef = reflectCloud(psh[:, :2], 0, np.array([0, 0]))
    arrModRef = np.flip(arrModRef[1:-1], axis=0)
    return np.concatenate([psh, arrModRef], axis=0)


def _closed_curve_torch(row_xy):
    """Differentiable version of _closed_curve_from_row for torch tensors.
    reflectCloud with slope 0 through origin == (x, y) -> (x, -y)."""
    mir = torch.stack([row_xy[1:-1, 0], -row_xy[1:-1, 1]], dim=1)
    mir = torch.flip(mir, dims=[0])
    return torch.cat([row_xy, mir], dim=0)


def _periodic_cubic_eval_matrix(t_knots, t_query):
    """Return matrix W (len(t_query) x len(t_knots)) such that the periodic cubic
    interpolating spline through values v at parameters t_knots evaluates at
    t_query as W @ v. Built column-by-column from cardinal data (exact, dense).
    Periodic domain is [0, 1)."""
    from scipy.interpolate import CubicSpline
    n = len(t_knots)
    W = np.zeros((len(t_query), n))
    tk = np.concatenate([t_knots, [t_knots[0] + 1.0]])
    tq = np.mod(t_query, 1.0)
    for j in range(n):
        v = np.zeros(n + 1)
        v[j] = 1.0
        if j == 0:
            v[-1] = 1.0
        cs = CubicSpline(tk, v, bc_type='periodic')
        W[:, j] = cs(tq)
    return W


class SplineSurrogate:
    """Differentiable model of the lofted electrode surface displacement.

    Built at a reference design (controlPoints0, mesh node positions, normals).
    For new control points P (Nz, Nc, 3) it predicts the displacement of each
    reference surface node, projected on the reference normal:

        u_n(x_m; P) = n_m . ( S(s_m, z_m; P) - S(s_m, z_m; P0) )

    where S is a tensor-product interpolant: periodic cubic spline through the
    closed cross-section loop (in-curve direction) x interpolation across the
    z-levels (loft direction).

    The in-curve chart is the *knot index* q in [0, L): a surface node is
    located on its level-blended loop, its q is found by dense search, and the
    spline basis at each level is evaluated in that level's own chord-length
    parameterization at the parameter corresponding to q. This makes loft
    correspondence index-based (control point j at one level pairs with
    control point j at the next), matching how the geometry is constructed.
    """

    def __init__(self, controlPoints0, zLevels_mm, node_xyz, node_normals,
                 n_dense=4096, z_interp='cubic'):
        self.P0 = np.asarray(controlPoints0, dtype=float)        # (Nz,Nc,3)
        self.zlv = np.asarray(zLevels_mm, dtype=float).ravel()   # (Nz,)
        self.xyz = np.asarray(node_xyz, dtype=float)             # (M,3)
        self.nrm = np.asarray(node_normals, dtype=float)         # (M,3)
        self.Nz, self.Nc, _ = self.P0.shape
        self.M = self.xyz.shape[0]
        self.z_interp = z_interp

        # ---- closed reference loops per z level (Nz, L, 2), L = 2*Nc-2
        loops = np.stack([_closed_curve_from_row(self.P0[k, :, :2])
                          for k in range(self.Nz)], axis=0)
        self.L = loops.shape[1]
        L = self.L

        # ---- per-level chord-length knot parameters t_k[j] in [0,1)
        t_knots = np.zeros((self.Nz, L))
        for k in range(self.Nz):
            seg = np.linalg.norm(np.roll(loops[k], -1, axis=0) - loops[k], axis=1)
            t = np.concatenate([[0.0], np.cumsum(seg)])
            t_knots[k] = t[:-1] / t[-1]
        self.t_knots = t_knots

        # ---- z-interpolation weights B (M, Nz)
        self.B = self._z_weights(self.xyz[:, 2])

        # ---- locate each node on its blended loop in the knot-index chart q
        # dense index grid (n_dense samples of q in [0, L))
        q_dense = np.linspace(0.0, L, n_dense, endpoint=False)
        dense_loops = np.empty((self.Nz, n_dense, 2))
        Wd_per_level = []
        for k in range(self.Nz):
            tq = self._q_to_t(q_dense, k)
            Wd = _periodic_cubic_eval_matrix(t_knots[k], tq)      # (n_dense, L)
            Wd_per_level.append(Wd)
            dense_loops[k] = Wd @ loops[k]
        blended = np.einsum('mk,kdx->mdx', self.B, dense_loops)   # (M,n_dense,2)
        d2 = ((blended - self.xyz[:, None, :2]) ** 2).sum(axis=2)
        imin = np.argmin(d2, axis=1)
        self.q_nodes = q_dense[imin]                              # (M,)
        self.proj_dist = np.sqrt(d2[np.arange(self.M), imin])     # diagnostics

        # ---- per-level in-curve evaluation matrices at node parameters:
        # A_k (M, L): basis of level k evaluated at t_k(q_m)
        self.A = np.empty((self.Nz, self.M, L))
        for k in range(self.Nz):
            tq = self._q_to_t(self.q_nodes, k)
            self.A[k] = _periodic_cubic_eval_matrix(t_knots[k], tq)

        # torch copies for autograd use
        self._A_t = torch.as_tensor(self.A, dtype=torch.float64)   # (Nz,M,L)
        self._B_t = torch.as_tensor(self.B, dtype=torch.float64)   # (M,Nz)
        self._nrm_t = torch.as_tensor(self.nrm[:, :2], dtype=torch.float64)
        self._P0_loops_t = torch.as_tensor(loops, dtype=torch.float64)

    def _q_to_t(self, q, level):
        """Map knot-index coordinate q in [0,L) to the chord parameter of the
        given level by piecewise-linear interpolation of its knot vector."""
        tk = self.t_knots[level]
        L = self.L
        qm = np.mod(q, L)
        j = np.floor(qm).astype(int)
        frac = qm - j
        t_next = np.where(j + 1 < L, tk[(j + 1) % L], 1.0)
        return tk[j] + frac * (t_next - tk[j])

    def _z_weights(self, z_nodes):
        """(M, Nz) interpolation weights across z levels."""
        from scipy.interpolate import CubicSpline, interp1d
        Nz = self.Nz
        B = np.zeros((len(z_nodes), Nz))
        for k in range(Nz):
            v = np.zeros(Nz)
            v[k] = 1.0
            if self.z_interp == 'cubic':
                f = CubicSpline(self.zlv, v, bc_type='natural')
            elif self.z_interp == 'pchip':
                from scipy.interpolate import PchipInterpolator
                f = PchipInterpolator(self.zlv, v)
            else:
                f = interp1d(self.zlv, v, kind='linear',
                             fill_value=(v[0], v[-1]), bounds_error=False)
            B[:, k] = f(np.clip(z_nodes, self.zlv[0], self.zlv[-1]))
        return B

    def predict_un(self, controlPoints):
        """u_n at every reference node for new control points (torch, differentiable).

        controlPoints: (Nz, Nc, 3) torch tensor (only [:,:,:2] used).
        Returns (M,) torch tensor of normal displacements w.r.t. the reference.
        """
        cp = controlPoints if torch.is_tensor(controlPoints) else torch.as_tensor(
            controlPoints, dtype=torch.float64)
        cp = cp.to(torch.float64)
        loops = torch.stack([_closed_curve_torch(cp[k, :, :2])
                             for k in range(self.Nz)], dim=0)      # (Nz,L,2)
        dloops = loops - self._P0_loops_t                          # (Nz,L,2)
        # per-level curve interpolation at each node's q parameter
        pts = torch.einsum('kml,klx->mkx', self._A_t, dloops)      # (M,Nz,2)
        u = torch.einsum('mk,mkx->mx', self._B_t, pts)             # (M,2)
        un = (u * self._nrm_t).sum(dim=1)                          # (M,)
        return un


# --------------------------------------------------------------------------
# Correct gradient extraction
# --------------------------------------------------------------------------
MM_TO_M = 1e-3   # geometry length unit (mm) -> SI unit of the p1 DOFs (m)


def extract_gradient_generic(params, forward_fn, surrogate, fsens):
    """Chain-rule gradient of J w.r.t. an arbitrary design vector through an
    arbitrary smooth forward map (2026-06-09 radial parameterization).

    forward_fn: params (torch tensor, any shape) -> controlPoints (Nz,Nc,3)
    in mm, differentiable. Same fsens/units convention as extract_gradient:
    dJ/dparams = autograd[ sum_m fsens_m * u_n^surrogate(x_m; fwd(params)) * 1e-3 ].
    """
    p_t = torch.as_tensor(np.asarray(params, dtype=float),
                          dtype=torch.float64).requires_grad_(True)
    controlPoints = forward_fn(p_t)
    un = surrogate.predict_un(controlPoints)
    fs = torch.as_tensor(np.asarray(fsens, dtype=float), dtype=torch.float64)
    L = (fs * un).sum() * MM_TO_M
    (g,) = torch.autograd.grad(L, p_t)
    return g.detach().numpy()


def extract_gradient(phi_raw, zs, surrogate, fsens, freeze_bottom=True):
    """Chain-rule gradient of J w.r.t. raw phi (phi in mm).

    dJ/dphi = d/dphi  sum_m fsens_m * u_n^surrogate(x_m; forward(phi)) * 1e-3

    fsens are the raw discrete sensitivities dJ/dp1_m exported by COMSOL;
    they already include the FE assembly/area weights, and are taken w.r.t.
    p1 in SI meters while the surrogate displacement u_n is in mm (geometry
    length unit), hence the MM_TO_M factor.  Verified by the 3-way check in
    scripts/diag_surrogate.py: sum(fsens*u_n)*1e-3 matches the actual dJ
    between two solves to ~1%.
    """
    phi_t = torch.as_tensor(np.asarray(phi_raw, dtype=float),
                            dtype=torch.float64).requires_grad_(True)
    controlPoints, _ = forward_phi_map(phi_t, zs)
    un = surrogate.predict_un(controlPoints)
    fs = torch.as_tensor(np.asarray(fsens, dtype=float), dtype=torch.float64)
    L = (fs * un).sum() * MM_TO_M
    (g,) = torch.autograd.grad(L, phi_t)
    g = g.detach().numpy()
    if freeze_bottom:
        g[0, :, :] = 0.0
    return g


# --------------------------------------------------------------------------
# Spatially correlated random directions (valid geometry perturbations)
# --------------------------------------------------------------------------
def smooth_random_direction(Nz, Nc, rng, sigma_z=1.5, sigma_c=2.5,
                            freeze_bottom=True, zero_endpoint_y=True):
    """Unit-norm, spatially correlated random direction in phi space."""
    from scipy.ndimage import gaussian_filter1d
    d = rng.standard_normal((Nz, Nc, 2))
    d = gaussian_filter1d(d, sigma=sigma_z, axis=0, mode='nearest')
    d = gaussian_filter1d(d, sigma=sigma_c, axis=1, mode='wrap')
    if freeze_bottom:
        d[0] = 0.0
    if zero_endpoint_y:
        d[:, 0, 1] = 0.0
        d[:, -1, 1] = 0.0
        d[:, 0, 0] = d[:, 1, 0]
        d[:, -1, 0] = d[:, -2, 0]
    n = np.linalg.norm(d.ravel())
    return d / n if n > 0 else d


# --------------------------------------------------------------------------
# Kink-free test directions
# --------------------------------------------------------------------------
def _clip_bounds(phi_np, zs, dtype=torch.float64):
    """Rebuild the forward map's clip bounds at phi (same code path)."""
    phi_t = torch.as_tensor(np.asarray(phi_np, dtype=float), dtype=dtype)
    Nz, Nc, _ = phi_t.shape
    zs_t = torch.as_tensor(np.asarray(zs).ravel(), dtype=dtype)
    Zs = zs_t.view(Nz, 1, 1).expand(Nz, Nc, 1)
    clips = torch.zeros_like(phi_t)
    clipLevel = torch.cat([
        torch.linspace(0, 0.008, Nc // 2, dtype=dtype),
        torch.linspace(0.008, 0, (Nc + Nc % 2) // 2, dtype=dtype)])
    clips[:, :, :] = clipLevel[None, :, None]
    upperClip = phi_t - np.sqrt(2 * 0.05 ** 2)
    upperClip = upperClip.clone()
    upperClip[:, :, 1] = upperClip[:, :, 0]
    upperClip[:, :, 0] = 10
    lowerClip = torch.zeros_like(phi_t)
    lowerClip[:, :, 1] = clips[:, :, 0]
    lowerClip[:, :, 0:1] = _lower_clip_x(Zs, dtype=dtype)
    lowerClip[:, 0, 1] = 0
    upperClip[:, 0, 1] = 0
    upperClip[:, :, 1] = torch.maximum(upperClip[:, :, 1], lowerClip[:, :, 1])
    return lowerClip.numpy(), upperClip.numpy()


def forward_linearity_check(phi_np, zs, d, eps, rng, n_probe=2):
    """Max relative discrepancy between autograd and central FD of random
    linear functionals of forward_phi_map along d (pure Python, no COMSOL).
    Small (<~1e-2) means the map is kink-free along d at this point/step."""
    worst = 0.0
    for _ in range(n_probe):
        w = torch.as_tensor(rng.standard_normal(
            forward_phi_map(phi_np, zs)[0].shape), dtype=torch.float64)

        def L(p):
            cp, _ = forward_phi_map(p, zs)
            return float((w * cp).sum())

        phi_t = torch.as_tensor(np.asarray(phi_np, dtype=float),
                                dtype=torch.float64).requires_grad_(True)
        cp, _ = forward_phi_map(phi_t, zs)
        (g,) = torch.autograd.grad((w * cp).sum(), phi_t)
        adj = float(np.dot(g.detach().numpy().ravel(), d.ravel()))
        fd = (L(phi_np + eps * d) - L(phi_np - eps * d)) / (2 * eps)
        worst = max(worst, abs(fd - adj) / max(abs(fd), abs(adj), 1e-12))
    return worst


def _smooth_only(phi_clipped_t):
    """The Gaussian-smoothing stage of forward_phi_map (no clipping)."""
    kernel_size = 5
    kernel = get_gaussian_kernel2d(kernel_size, sigma=SMOOTH_SIGMA, dtype=torch.float64)
    kernel = kernel.expand(2, 1, kernel_size, kernel_size)
    img = phi_clipped_t.permute(2, 0, 1).unsqueeze(0)
    pad = kernel_size // 2
    img = F.pad(img, (pad, pad, pad, pad), mode='replicate')
    out = F.conv2d(img, kernel, groups=2)
    return out.squeeze(0).permute(1, 2, 0)


def _clip_state_change_mask(phi_np, zs, d, eps):
    """Raw-phi components whose clip activity differs anywhere along the FD
    stencil [phi-eps*d, phi+eps*d] in either clipping stage of the forward
    map (these are the kink sources for a central FD of step eps)."""
    lo, hi = _clip_bounds(phi_np, zs)
    lo_t = torch.as_tensor(lo); hi_t = torch.as_tensor(hi)
    p = np.asarray(phi_np, dtype=float)
    a1s, a2s = [], []
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        q = torch.as_tensor(p + t * eps * d, dtype=torch.float64)
        a1 = (q <= lo_t) | (q >= hi_t)                  # first clip active
        s1 = torch.clip(q, min=lo_t, max=hi_t)
        sm = _smooth_only(s1)
        a2 = (sm <= lo_t) | (sm >= hi_t)                # second clip active
        a1s.append(a1.numpy()); a2s.append(a2.numpy())
    ch1 = np.zeros(p.shape, dtype=bool)
    ch2 = np.zeros(p.shape, dtype=bool)
    for k in range(len(a1s)):
        ch1 |= (a1s[k] != a1s[2])
        ch2 |= (a2s[k] != a2s[2])
    mask = ch1.copy()
    # a kink in smoothed component (z,c) implicates raw components within the
    # 5x5 kernel radius (2 in z, 2 in c), same channel
    from scipy.ndimage import binary_dilation
    struct = np.ones((5, 5, 1), dtype=bool)
    mask |= binary_dilation(ch2, structure=struct)
    return mask


def interiorize(phi_np, zs, margin, max_frac=0.3):
    """Project a test point strictly inside the forward map's clip bounds so
    that FD stencils do not straddle clamp kinks. The margin is capped at
    max_frac of the local bound gap (the y-channel is thin near the blade
    ends)."""
    lo, hi = _clip_bounds(phi_np, zs)
    gap = np.maximum(hi - lo, 0.0)
    m = np.minimum(margin, max_frac * gap)
    p = np.asarray(phi_np, dtype=float).copy()
    p = np.clip(p, lo + m, hi - m)
    # keep the structural constraints of the parameterization
    p[:, 0, 1] = 0.0
    p[:, -1, 1] = 0.0
    p[:, 0, 0] = p[:, 1, 0]
    p[:, -1, 0] = p[:, -2, 0]
    return p


def safe_direction(phi_np, zs, rng, eps_max, max_tries=60, max_repair=12,
                   tol=1e-2):
    """Spatially correlated random direction along which the forward map is
    locally smooth (no clip kinks within +-eps_max), verified numerically.

    Iteratively zeroes the direction components whose clip activity changes
    across the FD stencil (direct kink detection in both clip stages), then
    verifies with forward_linearity_check; redraws on failure.
    """
    Nz, Nc, _ = np.asarray(phi_np).shape
    err = np.inf
    for attempt in range(max_tries):
        d = smooth_random_direction(Nz, Nc, rng).copy()
        ok = True
        for _ in range(max_repair):
            n = np.linalg.norm(d.ravel())
            if n < 1e-12:
                ok = False
                break
            d /= n
            m = _clip_state_change_mask(phi_np, zs, d, eps_max)
            if not m.any():
                break
            d[m] = 0.0
            d[0] = 0.0
        else:
            ok = False
        if not ok:
            continue
        n = np.linalg.norm(d.ravel())
        if n < 0.05:          # too much of the direction was zeroed; redraw
            continue
        d /= n
        err = forward_linearity_check(phi_np, zs, d, eps_max, rng)
        if err < tol:
            return d, err, attempt
    raise RuntimeError(f'could not find kink-free direction after '
                       f'{max_tries} tries (last err {err:.3e})')
