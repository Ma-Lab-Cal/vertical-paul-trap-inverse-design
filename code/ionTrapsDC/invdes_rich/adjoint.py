"""adjoint.py -- adjoint gradient of the INVDES_RICH objective with respect
to the design vector, for a mesh whose vertex positions are an affine
function of the design vector (rich_mesher.RichWedge: tris = tris0 +
Phi @ a on the movable vertices).

Objective  F(C) = J_clean(C) - shim_pen(C)  (foms.py) with
  C = g0 s0 + g2 s2 + 2 Re(g1 s1),  g_k = sum_r i^{kr} F_r (moment vectors
  of the rotated panels), s_k the sector solutions of K_k s_k = v_k
  (k = 0 with the charge-neutral border [K0 1; A^T 0]).

dF/dx (vertex coordinates x) = sum_k w_k Re tr[G^T (dg_k s_k)]          (T)
                            - sum_k w_k Re tr[psi_k^T dK_k s_k]         (S)
                            - sum_e eta_e dA^T s0[:, e]                  (R)
with G = dF/dC (envelope theorem for the box QP: bias vector held fixed,
autograd for the shim ranges), adjoints psi_k = K_k^{-T} g_k^T G
(bordered for k = 0: K0^T psi0 + A eta = g0^T G, 1^T psi0 = 0), w_0 =
w_2 = 1, w_1 = 2.  The terms (S), (T), (R) are scalars whose x-gradient
comes from ONE autograd pass through the chunked centroid-rule assembly
(with the analytic near corrections), the torch moment vectors and the
panel areas.  Finally dF/da = sum_v dF/dx_v . Phi_v.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_DC = os.environ.get('IONTRAPS_DC_DIR', os.path.dirname(HERE))
for _p in (HERE, _DC, '/root'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dc_harmonics as H                                       # noqa: E402
import dc_bias_opt as B                                        # noqa: E402
from dc_bem_engine import tri_potential, rot_z, subdivide, _TINY, _CDIST_MODE  # noqa: E402
from c4gpu import C4GPU, _IPOW                                 # noqa: E402

DT = torch.float64
CDT = torch.complex128
_W0 = [1.0, 1.0, 1.0, 1.0]
_W2 = [1.0, -1.0, 1.0, -1.0]


# ======================================================================
# objective and its C-gradient (mirror of foms.py; self-contained so the
# Modal container needs only dc_harmonics / dc_bias_opt)
# ======================================================================
X0 = np.array([0.0, 0.0, 0.180])
R0 = 1e-3
LMAX = 8
LMAX_PUNISH = 6
TARGET = (2, 2)
VMAX = 10.0
RIDGE = 1e-9          # dc_bias_opt.solve_bias_qp default; part of the objective
_lm = H.lm_index(LMAX)
T_IDX = _lm.index(TARGET)
PUNISH = [i for i, (l, m) in enumerate(_lm)
          if 1 <= l <= LMAX_PUNISH and (l, m) != TARGET]
WRMS = H.cylinder_rms_weights(LMAX)
_P_K1 = torch.tensor([[1., 0, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0],
                      [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                      [0, 0, -1, 0], [0, 0, 0, -1]], dtype=DT)


def shim_ranges(M, vmax=VMAX, eps=1e-30):
    """dc_inverse_design.shim_ranges, verbatim (torch, differentiable)."""
    f = torch.stack([M[2, :4].sum(), M[2, 4:].sum()])
    g = torch.stack([M[6, :4].sum(), M[6, 4:].sum()])
    Ez = (f[0] * g[1] - f[1] * g[0]).abs() * vmax \
        / (g.abs().max() + eps) * 1e6
    A = M[[1, 7, 5]] @ _P_K1
    r = M[3] @ _P_K1
    n = torch.stack([(-1.0) ** i
                     * torch.det(A[:, [j for j in range(4) if j != i]])
                     for i in range(4)])
    Ex = (r * n).sum().abs() * vmax / (n.abs().max() + eps) * 1e6
    return Ex, Ez


def objective_and_grad(C: np.ndarray, d_ref: Optional[float], kappa: float,
                       shim_min: float, w_shim: float) -> Dict:
    """F(C) and G = dF/dC (ncoef, E) at fixed bias (envelope theorem)."""
    C = np.asarray(C, float)
    D = WRMS[:, None] * C
    if d_ref is None:
        d_ref = float(VMAX * np.abs(D[T_IDX]).sum())
    lam = kappa / d_ref
    a, info = B.solve_bias_qp(D, T_IDX, PUNISH, lam, vmax=VMAX, ridge=RIDGE)
    d = D @ a
    d_t = float(d[T_IDX])
    leak = float((d[PUNISH] ** 2).sum())
    J = (d_t - lam * leak) / d_ref
    # the QP's VALUE FUNCTION (ridge included) is the smooth objective whose
    # envelope gradient is exactly G; J(a*) alone carries a spurious
    # ridge-slide term because the free bias coordinates sit in a nearly
    # flat valley (see INVDES_RICH_PLAN.md, adjoint validation)
    V = J - RIDGE * float((a ** 2).sum()) / d_ref
    anh = float(np.sqrt(leak) / (abs(d_t) + 1e-300))
    # dJ/dD = (e_t - 2 lam d_S) a^T / d_ref ;  dJ/dC = wrms * dJ/dD
    r = np.zeros(len(d))
    r[T_IDX] = 1.0
    r[PUNISH] = -2.0 * lam * d[PUNISH]
    dJ_dC = (WRMS[:, None] * r[:, None]) * a[None, :] / d_ref
    # shim penalty and its gradient (autograd)
    Ct = torch.as_tensor(C[:, :8], dtype=DT).requires_grad_(True)
    Ex, Ez = shim_ranges(Ct)
    pen = w_shim * (torch.relu(1.0 - Ex / shim_min) ** 2
                    + torch.relu(1.0 - Ez / shim_min) ** 2)
    dpen_dC = np.zeros_like(C)
    if float(pen) > 0:
        pen.backward()
        dpen_dC[:, :8] = Ct.grad.numpy()
    G = dJ_dC - dpen_dC
    F = V - float(pen)
    # gradients of the shim ranges themselves (for linearised shim constraints)
    G_Ex = np.zeros_like(C)
    G_Ez = np.zeros_like(C)
    Ct2 = torch.as_tensor(C[:, :8], dtype=DT).requires_grad_(True)
    Ex2, Ez2 = shim_ranges(Ct2)
    G_Ex[:, :8] = torch.autograd.grad(Ex2, Ct2, retain_graph=True)[0].numpy()
    G_Ez[:, :8] = torch.autograd.grad(Ez2, Ct2)[0].numpy()
    return dict(F=F, J=J, V=V, d22=d_t, anh=anh, Ex=float(Ex), Ez=float(Ez),
                pen=float(pen), a=a, d_ref=d_ref, lam=lam, G=G, G_Ex=G_Ex, G_Ez=G_Ez,
                kkt=float(info.get('kkt_residual', np.nan)))


# ======================================================================
# torch moment vectors (device-aware port of dc_3d_model.moment_vectors_t)
# ======================================================================
def solid_harmonics_t(X: torch.Tensor, lmax: int) -> torch.Tensor:
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    r2 = x * x + y * y + z * z
    nc = H.ncoef(lmax)
    cols: List[Optional[torch.Tensor]] = [None] * nc
    ux = torch.ones_like(x)
    uy = torch.zeros_like(x)
    dm = 1.0
    for m in range(lmax + 1):
        if m > 0:
            ux, uy = x * ux - y * uy, x * uy + y * ux
            dm = 1.0 if m == 1 else dm * float(np.sqrt((2.0 * m - 1.0)
                                                       / (2.0 * m)))
        Bc = dm * ux
        cols[H.index_of(m, m)] = Bc
        Bc_pp = torch.zeros_like(x)
        if m:
            Bs = dm * uy
            cols[H.index_of(m, -m)] = Bs
            Bs_pp = torch.zeros_like(x)
        for l in range(m + 1, lmax + 1):
            a = (2.0 * l - 1.0) / float(np.sqrt((l - m) * (l + m)))
            b = float(np.sqrt((l - m - 1.0) * (l + m - 1.0)
                              / float((l - m) * (l + m))))
            Bc_n = a * (z * Bc) - b * (r2 * Bc_pp)
            cols[H.index_of(l, m)] = Bc_n
            Bc_pp, Bc = Bc, Bc_n
            if m:
                Bs_n = a * (z * Bs) - b * (r2 * Bs_pp)
                cols[H.index_of(l, -m)] = Bs_n
                Bs_pp, Bs = Bs, Bs_n
    return torch.stack(cols, dim=1)


def moment_vectors_t(tris: torch.Tensor, x0, lmax: int, r0: float,
                     subdiv_lvl: int = 2) -> torch.Tensor:
    """F (ncoef, T), differentiable in the vertices; same arithmetic as
    dc_harmonics.moment_vectors (midpoint subdivision, chunk per child)."""
    dev = tris.device
    T = int(tris.shape[0])
    x0t = torch.as_tensor(np.asarray(x0, float).reshape(3), dtype=DT, device=dev)
    Ssub = subdivide(tris, subdiv_lvl)
    nsub = Ssub.shape[0] // T
    ell = torch.as_tensor(H.degrees(lmax), dtype=DT, device=dev)
    F = None
    for k in range(nsub):
        Sk = Ssub[k * T:(k + 1) * T]
        cen = Sk.mean(dim=1) - x0t
        cr = torch.linalg.cross(Sk[:, 1] - Sk[:, 0], Sk[:, 2] - Sk[:, 0], dim=-1)
        area = 0.5 * torch.linalg.norm(cr, dim=1)
        Bh = solid_harmonics_t(cen, lmax)
        rr = torch.linalg.norm(cen, dim=1).clamp_min(_TINY)
        I = Bh * rr[:, None] ** (-(2.0 * ell + 1.0))[None, :]
        term = (I * area[:, None]).T
        F = term if F is None else F + term
    return F * torch.as_tensor(H._r0_pow(lmax, r0), dtype=DT, device=dev)[:, None]


# ======================================================================
# autograd-safe analytic panel integral (same formula as
# dc_bem_engine.tri_potential; every norm is sqrt(.+eps^2) and the log
# arguments are offset by eps so the backward is finite at coincident /
# collinear configurations, which CUDA otherwise turns into 0/0 = NaN)
# ======================================================================
def _snorm(v, eps2):
    return torch.sqrt((v * v).sum(-1) + eps2)


def tri_potential_safe(x, v0, v1, v2, eps=1e-13):
    eps2 = eps * eps
    e1 = v1 - v0
    e2 = v2 - v0
    nr = torch.linalg.cross(e1, e2, dim=-1)
    nn = _snorm(nr, eps2)[..., None]
    n = nr / nn
    h = ((x - v0) * n).sum(-1)
    ah = torch.sqrt(h * h + eps2)
    total = torch.zeros_like(h)
    ang = torch.zeros_like(h)
    for a, b in ((v0, v1), (v1, v2), (v2, v0)):
        t = b - a
        tl = _snorm(t, eps2)[..., None]
        t = t / tl
        m = torch.linalg.cross(t, n, dim=-1)
        sm = ((a - x) * t).sum(-1)
        sp = ((b - x) * t).sum(-1)
        Rm = _snorm(a - x, eps2)
        Rp = _snorm(b - x, eps2)
        t0 = ((a - x) * m).sum(-1)
        R02 = t0 * t0 + h * h
        L = torch.log((Rp + sp).clamp_min(eps) + eps) - torch.log((Rm + sm).clamp_min(eps) + eps)
        total = total + t0 * L
        ang = ang + (torch.atan2(t0 * sp, R02 + ah * Rp)
                     - torch.atan2(t0 * sm, R02 + ah * Rm))
    return total - ah * ang


# ======================================================================
# the adjoint gradient
# ======================================================================
def sector_solutions(eng: C4GPU, drive: np.ndarray, infinity: str):
    """Sector solutions s0, s2 (real N x E), s1 (complex), c (E,) using the
    engine's LU factors (full mode)."""
    N, dev = eng.N, eng.device
    d = np.asarray(drive, float)
    if d.ndim == 2:
        d = d[:, :, None]
    E = d.shape[2]
    v = eng.drive_dft(d)
    with torch.no_grad():
        b0 = torch.as_tensor(np.ascontiguousarray(v[:, 0, :].real), dtype=DT, device=dev)
        if infinity == 'neutral':
            Bm = torch.empty(N, E + 1, dtype=DT, device=dev)
            Bm[:, :E] = b0
            Bm[:, E] = 1.0
            Y = torch.linalg.lu_solve(eng.K[0], eng.piv[0], Bm)
            den = eng.area_d @ Y[:, E]
            c = (eng.area_d @ Y[:, :E]) / den
            s0 = Y[:, :E] - Y[:, E:E + 1] * c[None, :]
        else:
            s0 = torch.linalg.lu_solve(eng.K[0], eng.piv[0], b0)
            c = torch.zeros(E, dtype=DT, device=dev)
        b2 = torch.as_tensor(np.ascontiguousarray(v[:, 2, :].real), dtype=DT, device=dev)
        s2 = torch.linalg.lu_solve(eng.K[2], eng.piv[2], b2)
        b1 = torch.as_tensor(np.ascontiguousarray(v[:, 1, :]), dtype=CDT, device=dev)
        s1 = torch.linalg.lu_solve(eng.K[1], eng.piv[1], b1)
    return s0, s2, s1, c


def adjoint_gradient(tris: np.ndarray, drive: np.ndarray, Phi: np.ndarray,
                     mov_idx: np.ndarray, x0=X0, lmax: int = LMAX,
                     r0: float = R0, infinity: str = 'neutral',
                     d_ref: Optional[float] = None, kappa: float = 1e4,
                     shim_min: float = 620.0, w_shim: float = 300.0,
                     near_kfac: float = 4.0, device: str = 'cuda',
                     max_bytes: float = 2.0e9, verbose: int = 1,
                     want_dFdx: bool = False, extra_grads: bool = False) -> Dict:
    """Full pipeline: solve, FoMs, adjoint, geometry derivative.

    tris     (N,3,3) mm;  drive (N,4,E);  Phi (n_mov,3,3,n_par) or
    (n_mov*3,3,n_par): displacement basis of the movable panels' vertices
    (tris[mov_idx] flattened in the same order);  mov_idx (n_mov,).
    Returns dict(C, F, J, d22, anh, Ex, Ez, grad (n_par,), timings...).
    """
    t_all = time.time()
    dev = torch.device(device)
    tris = np.ascontiguousarray(np.asarray(tris, float))
    N = len(tris)
    d = np.asarray(drive, float)
    if d.ndim == 2:
        d = d[:, :, None]
    E = d.shape[2]

    # ---- 1. forward: assemble + factor + sector solutions ---------------
    eng = C4GPU(tris, None, near_kfac=near_kfac, near_sym=True, device=device,
                max_bytes=max_bytes, verbose=verbose, factor=True)
    s0, s2, s1, c = sector_solutions(eng, d, infinity)
    t_fwd = time.time() - t_all

    # ---- 2. moment vectors (numpy, CPU) and C ---------------------------
    F_r = [torch.as_tensor(H.moment_vectors_rotated(tris, x0, lmax, r0, q),
                           dtype=DT, device=dev) for q in range(4)]
    g0 = F_r[0] + F_r[1] + F_r[2] + F_r[3]
    g2 = F_r[0] - F_r[1] + F_r[2] - F_r[3]
    g1 = torch.complex(F_r[0] - F_r[2], F_r[1] - F_r[3])
    with torch.no_grad():
        C = g0 @ s0 + g2 @ s2 + 2.0 * (g1 @ s1).real
    C_np = C.cpu().numpy()
    fo = objective_and_grad(C_np, d_ref, kappa, shim_min, w_shim)
    objs = [('grad', fo['G'])]
    if extra_grads:
        objs += [('grad_Ex', fo['G_Ex']), ('grad_Ez', fo['G_Ez'])]
    # ---- 3. adjoint solves (transposed systems on the same LU), per objective
    psis = []
    for name_k, Gk in objs:
        G = torch.as_tensor(Gk, dtype=DT, device=dev)                # (ncoef,E)
        with torch.no_grad():
            b2 = g2.T @ G
            psi2 = torch.linalg.lu_solve(eng.K[2], eng.piv[2], b2, adjoint=True)
            b1 = g1.T @ G.to(CDT)
            psi1 = torch.linalg.lu_solve(eng.K[1], eng.piv[1], b1.conj(),
                                         adjoint=True).conj()
            b0 = g0.T @ G
            yb = torch.linalg.lu_solve(eng.K[0], eng.piv[0], b0, adjoint=True)
            if infinity == 'neutral':
                yA = torch.linalg.lu_solve(eng.K[0], eng.piv[0],
                                           eng.area_d[:, None], adjoint=True)[:, 0]
                eta = yb.sum(dim=0) / yA.sum()                              # (E,)
                psi0 = yb - yA[:, None] * eta[None, :]
            else:
                eta = torch.zeros(E, dtype=DT, device=dev)
                psi0 = yb
        psis.append((G, psi0, psi1, psi2, eta))
    near = eng.near
    eng.free()
    del eng
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    t_adj = time.time() - t_all - t_fwd

    grads = {}
    diag_all = {}
    dFdx_all = {}
    for (name_k, Gk), (G, psi0, psi1, psi2, eta) in zip(objs, psis):
        # ---- 4. geometry derivative: ONE autograd pass ----------------------
        x = torch.as_tensor(tris, dtype=DT, device=dev).requires_grad_(True)
        Rt = [torch.as_tensor(rot_z(q), dtype=DT, device=dev) for q in range(4)]
        ipow = [torch.as_tensor(complex(_IPOW[q]), dtype=CDT, device=dev) for q in range(4)]
        with torch.no_grad():
            s1c = s1.conj()
            # per-copy right factors:  W_r = Re[psi0 s0^T + (-1)^r psi2 s2^T + 2 (i^r psi1) s1^T]
            # (computed per row chunk below);  Q_r = G s0^T + (-1)^r G s2^T + 2 Re(i^r G s1^T)
            Qr = []
            for q in range(4):
                Qq = G @ s0.T + ((-1.0) ** q) * (G @ s2.T) \
                    + 2.0 * ((ipow[q] * (G.to(CDT) @ s1.T))).real
                Qr.append(Qq)                                   # (ncoef, N)

        # (S) matrix term, chunked, autograd per chunk
        cen = x.mean(dim=1)
        area = 0.5 * torch.linalg.norm(torch.linalg.cross(x[:, 1] - x[:, 0],
                                                          x[:, 2] - x[:, 0], dim=-1), dim=1)
        rot_cen = [cen @ R.T for R in Rt]
        # explicit distances (not cdist/norm): their CUDA backward gives 0/0 =
        # NaN at the zero-distance self pairs even though those are masked out
        chunk = max(1, min(N, int(max_bytes / (14 * 8.0 * max(N, 1)))))
        S_total = 0.0
        eps2 = 1e-30
        for i0 in range(0, N, chunk):
            rows = slice(i0, min(i0 + chunk, N))
            nr = rows.stop - rows.start
            with torch.no_grad():
                P0 = psi0[rows] @ s0.T
                P2 = psi2[rows] @ s2.T
                P1 = psi1[rows] @ s1.T                                   # complex
                lr = torch.arange(nr, device=dev)
                mask0 = torch.ones(nr, N, dtype=DT, device=dev)
                mask0[lr, i0 + lr] = 0.0
            S_chunk = 0.0
            for q in range(4):
                with torch.no_grad():
                    Wq = P0 + ((-1.0) ** q) * P2 + 2.0 * (ipow[q] * P1).real
                    if q == 0:
                        Wq = Wq * mask0
                diff = cen[rows][:, None, :] - rot_cen[q][None, :, :]
                r = torch.sqrt((diff * diff).sum(-1) + eps2)
                Gq = area[None, :] / r
                S_chunk = S_chunk + (Gq * Wq).sum()
                del diff, r, Gq, Wq
            S_chunk.backward(retain_graph=True)
            S_total += float(S_chunk)
            del S_chunk, P0, P2, P1
        gS_chunk = x.grad.clone()
        # near corrections (exact - base) with the same weights
        pair_budget = max(1024, int(max_bytes / (64 * 8)))
        for q in range(4):
            ti_np, si_np = near[q]
            if len(ti_np) == 0:
                continue
            for p0 in range(0, len(ti_np), pair_budget):
                ti = torch.as_tensor(ti_np[p0:p0 + pair_budget], device=dev)
                si = torch.as_tensor(si_np[p0:p0 + pair_budget], device=dev)
                with torch.no_grad():
                    w = (psi0[ti] * s0[si]).sum(1) + ((-1.0) ** q) * (psi2[ti] * s2[si]).sum(1) \
                        + 2.0 * (ipow[q] * (psi1[ti] * s1[si]).sum(1)).real
                v = x[si] @ Rt[q].T
                xt = cen[ti]
                exact = tri_potential_safe(xt, v[:, 0], v[:, 1], v[:, 2])
                wv = x[ti]
                ex2 = tri_potential_safe(cen[si] @ Rt[q].T, wv[:, 0], wv[:, 1], wv[:, 2])
                exact = 0.5 * (exact + (area[si] / area[ti]) * ex2)
                dd = xt - rot_cen[q][si]
                rr = torch.sqrt((dd * dd).sum(-1) + eps2)
                base = area[si] / rr
                if q == 0:
                    base = base * (ti != si).to(DT)
                S_near = ((exact - base) * w).sum()
                S_near.backward(retain_graph=True)
                S_total += float(S_near)
                del v, xt, exact, wv, ex2, rr, base, S_near
        gS = x.grad.clone()
        x.grad = None

        # (T) moment term
        T_total = 0.0
        for q in range(4):
            Fq = moment_vectors_t(x @ Rt[q].T, x0, lmax, r0)
            Tq = (Fq * Qr[q]).sum()
            Tq.backward()
            T_total += float(Tq)
            del Fq, Tq
        gT = x.grad.clone()
        x.grad = None

        # (R) area term of the neutral border
        gR = torch.zeros_like(x)
        if infinity == 'neutral':
            area2 = 0.5 * torch.linalg.norm(torch.linalg.cross(x[:, 1] - x[:, 0],
                                                               x[:, 2] - x[:, 0], dim=-1), dim=1)
            Rt_ = (eta[None, :] * (area2[:, None] * s0)).sum()
            Rt_.backward()
            gR = x.grad.clone()
            x.grad = None

        dFdx = (-gS + gT - gR)                                       # (N,3,3)
        diag = {}
        for nm, gg in (('S', gS), ('Schunk', gS_chunk), ('T', gT), ('R', gR)):
            bad = ~torch.isfinite(gg).all(dim=(1, 2))
            diag[f'nonfinite_{nm}'] = int(bad.sum())
            if bad.any():
                idx = torch.nonzero(bad)[:8, 0].cpu().numpy()
                diag[f'bad_idx_{nm}'] = idx
        diag['nonfinite_psi0'] = int((~torch.isfinite(psi0)).sum())
        diag['nonfinite_psi1'] = int((~torch.isfinite(psi1)).sum())
        diag['nonfinite_psi2'] = int((~torch.isfinite(psi2)).sum())
        diag['nonfinite_G'] = int((~torch.isfinite(G)).sum())
        diag['nonfinite_Qr'] = int(sum((~torch.isfinite(q)).sum().item() for q in Qr))
        # ---- 5. chain to the design vector --------------------------------
        Phi_t = torch.as_tensor(np.asarray(Phi, float), dtype=DT, device=dev)
        n_par = Phi_t.shape[-1]
        Phi_t = Phi_t.reshape(-1, 3, n_par)
        mov = torch.as_tensor(np.asarray(mov_idx, np.int64), device=dev)
        gx_mov = dFdx[mov].reshape(-1, 3)                            # (n_mov*3, 3)
        grad = torch.einsum('vc,vcp->p', gx_mov, Phi_t).cpu().numpy()
        grads[name_k] = grad
        dFdx_all[name_k] = dFdx
        if name_k == 'grad':
            diag_all = diag
    grad = grads['grad']
    diag = diag_all
    dFdx = dFdx_all['grad']
    t_geo = time.time() - t_all - t_fwd - t_adj
    out = dict(C=C_np, F=fo['F'], J=fo['J'], V=fo['V'], d22=fo['d22'], anh=fo['anh'],
               Ex=fo['Ex'], Ez=fo['Ez'], pen=fo['pen'], a_bias=fo['a'],
               d_ref=fo['d_ref'], grad=grad, N=N, t_forward=t_fwd,
               t_adjoint=t_adj, t_geometry=t_geo, t_total=time.time() - t_all,
               S=S_total, T=T_total, **diag)
    for name_k in grads:
        if name_k != 'grad':
            out[name_k] = grads[name_k]
    if want_dFdx:
        out['dFdx'] = dFdx.detach().cpu().numpy()
    if verbose:
        print(f'[adjoint] N={N} E={E}: forward {t_fwd:.1f}s adjoint {t_adj:.1f}s '
              f'geometry {t_geo:.1f}s; F={fo["F"]:+.6f} |grad|max={np.abs(grad).max():.3e}',
              flush=True)
    return out
