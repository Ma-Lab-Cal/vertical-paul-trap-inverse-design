"""co_adjoint.py -- generalised adjoint gradient of ANY list of scalar objectives (given as
G_k = dF_k/dC) on the shared C4 BEM mesh, with the geometry derivative dF/dx returned on a
selected panel set (the RF tower, chained to phi on the client) and chained through Phi to
the DC design vector on the server.  Sector modes: 'all' (K0 bordered, K1, K2 -- the DC
drive) and 'k2' (only the (+,-,+,-) sector -- the pure RF drive PILA - PILB).

Mathematics and code structure follow invdes_rich/adjoint.py (adjoint_gradient) verbatim:
  dF/dx = sum_k w_k Re tr[G^T dg_k s_k]  -  sum_k w_k Re tr[psi_k^T dK_k s_k]  -  sum_e eta_e dA^T s0[:,e]
with w_0 = w_2 = 1, w_1 = 2, psi_k = K_k^{-T} g_k^T G (k=0 bordered when 'neutral').

2026-09-30 (E2E3, surface-noise heating): obj_spec keys
  want_Q   -> out['Q'] (4 x 4, code units): the surface-noise multipole covariance of the electrode surface,
              Q_ll' = sum over the 4N physical panels lambda_lj lambda_l'j / A_j, lambda_lj = dC_(l,0)/dphi_j for a unit
              potential on ONE physical panel j (reciprocity: lambda = the K0-sector adjoint vector psi_l / 4; the m = 0
              rows are rotation invariant, so the four C4 copies contribute equally) -> Q = (1/4) sum_j psi_lj psi_l'j / A_j.
              Units: C_(l,0) in V/um^l per V, A in mm^2.  out['Q_area_mm2'] = total panel area of the fundamental domain.
  want_Q_maps -> out['psiQ'] (N x 4) and out['areaQ'] (N): per-panel maps (hotspot images on the client).
  dF_dQ    -> (4 x 4) W = dF/dQ (code units): an extra pseudo-objective 'FQ' whose geometry derivative is returned like
              any other objective (dx_FQ / ga_FQ).  dF = sum_l h_l . dpsi_l + sum_j (dF/dA_j) dA_j with
              h_l = (sum_l' W_ll' psi_l') / (2 A), dF/dA_j = -(1/4) sum_ll' W_ll' psi_lj psi_l'j / A_j^2;
              h_l . dpsi_l is the geometry derivative of C_(l,0) for a FIXED k = 0 drive b0 = h_l: the same contraction
              as for the real drive with (s0, psi0, eta) -> (mu_l = P h_l, psi_l, eta_l), four pseudo-columns, no k = 1, 2
              sectors (the m = 0 rows have no k = 1, 2 content).
Without these keys the behaviour is identical to the pre-E2E3 version (co_adjoint.py.bak_E2E2).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch

for _p in ('/root', os.path.dirname(os.path.abspath(__file__)),
           '/home/openam/Desktop/Nate/ionTrapsDC', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dc_harmonics as H                                             # noqa: E402
from dc_bem_engine import rot_z                                      # noqa: E402
from c4gpu import C4GPU, _IPOW                                       # noqa: E402
from adjoint import moment_vectors_t, tri_potential_safe, X0, R0, LMAX   # noqa: E402
import co_objective as CO                                            # noqa: E402

DT = torch.float64
CDT = torch.complex128
_LM = H.lm_index(LMAX)
Q_ROWS = [_LM.index((l, 0)) for l in (1, 2, 3, 4)]                    # (1,0)..(4,0): rows 2, 6, 12, 20
_CACHE = {}                                                           # E2E5: forward state kept between the forward and the chain call


def _cache_key(tris, d, sectors, infinity, near_kfac, x0, lmax, r0):
    import hashlib
    h = hashlib.sha1()
    for a in (tris, d, np.asarray(x0, float)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((sectors, infinity, float(near_kfac), int(lmax), float(r0))).encode())
    return h.hexdigest()


def cache_clear():
    st = _CACHE.pop('state', None)
    _CACHE.clear()
    if st is not None and st.get('eng') is not None:
        st['eng'].free()


def _q_vectors(eng, g0, N, dev, neutral):
    """psi (N x 4): K0-sector adjoint vectors of the rows (l,0), l = 1..4 (= 4 lambda_single), and their border multipliers."""
    with torch.no_grad():
        yb = torch.linalg.lu_solve(eng.K[0], eng.piv[0], g0[Q_ROWS].T.contiguous(), adjoint=True)
        if neutral:
            yA = torch.linalg.lu_solve(eng.K[0], eng.piv[0], eng.area_d[:, None], adjoint=True)[:, 0]
            eta = yb.sum(dim=0) / yA.sum()
            psi = yb - yA[:, None] * eta[None, :]
        else:
            eta = torch.zeros(4, dtype=DT, device=dev)
            psi = yb
    return psi, eta


def _forward_k0(eng, b0, neutral):
    """s0 = P b0 for a k = 0 drive b0 (N x E): the same bordered solve as adjoint.sector_solutions."""
    N, E = b0.shape
    with torch.no_grad():
        if neutral:
            Bm = torch.empty(N, E + 1, dtype=DT, device=b0.device)
            Bm[:, :E] = b0
            Bm[:, E] = 1.0
            Y = torch.linalg.lu_solve(eng.K[0], eng.piv[0], Bm)
            c = (eng.area_d @ Y[:, :E]) / (eng.area_d @ Y[:, E])
            return Y[:, :E] - Y[:, E:E + 1] * c[None, :]
        return torch.linalg.lu_solve(eng.K[0], eng.piv[0], b0)



def _geometry_batched(jobs, tris, N, dev, x0, lmax, r0, max_bytes, near, timing):
    """E2E5 item 4 (10/02): the geometry derivative of ALL objectives in one pass.  Shared kernels are built once: far field with
    analytic gradients of area/r contracted for every objective at once; near field (exact triangle integrals) and the moment vectors
    with one forward graph and batched vector-Jacobian products (is_grads_batched, per-objective fallback).  Returns {name: dF/dx}."""
    J = len(jobs)
    Rt = [torch.as_tensor(rot_z(q), dtype=DT, device=dev) for q in range(4)]
    ipow = [torch.as_tensor(complex(_IPOW[q]), dtype=CDT, device=dev) for q in range(4)]
    x = torch.as_tensor(tris, dtype=DT, device=dev).requires_grad_(True)
    cen_g = x.mean(dim=1)
    area_g = 0.5 * torch.linalg.norm(torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1), dim=1)
    cen, area = cen_g.detach(), area_g.detach()
    rot_cen = [cen @ R.T for R in Rt]
    G_cen = torch.zeros(J, N, 3, dtype=DT, device=dev)                       # dS_far/dcen
    G_area = torch.zeros(J, N, dtype=DT, device=dev)                         # dS_far/darea
    eps2 = 1e-30
    t0 = time.time()
    # ---- far field: S_far = sum_q sum_ij W^q_ij area_j / |cen_i - R_q cen_j|
    chunk = max(1, min(N, int(max_bytes / (8.0 * N * (3 * J + 8)))))
    for i0 in range(0, N, chunk):
        rows = slice(i0, min(i0 + chunk, N)); nr = rows.stop - rows.start
        with torch.no_grad():
            P = []
            for (name_k, G, s0_k, s1_k, s2_k, psi0, psi1, psi2, eta, cA) in jobs:
                P.append((psi2[rows] @ s2_k.T if s2_k is not None else None, psi0[rows] @ s0_k.T if s0_k is not None else None,
                          psi1[rows] @ s1_k.T if s1_k is not None else None))
            lr = torch.arange(nr, device=dev)
            cr = cen[rows]
            for q in range(4):
                Wq = torch.zeros(J, nr, N, dtype=DT, device=dev)
                for k, (P2, P0, P1) in enumerate(P):
                    if P2 is not None:
                        Wq[k] += ((-1.0) ** q) * P2
                    if P0 is not None:
                        Wq[k] += P0
                    if P1 is not None:
                        Wq[k] += 2.0 * (ipow[q] * P1).real
                if q == 0:
                    Wq[:, lr, i0 + lr] = 0.0
                rc = rot_cen[q]
                diff = cr[:, None, :] - rc[None, :, :]
                invr = 1.0 / torch.sqrt((diff * diff).sum(-1) + eps2)
                del diff
                K3 = area[None, :] * invr ** 3
                G_area += torch.einsum('jin,in->jn', Wq, invr)
                A = Wq * K3[None]
                del Wq, K3, invr
                As1 = A.sum(2)                                                    # (J, nr)
                G_cen[:, rows] += -(As1[..., None] * cr[None] - A @ rc)
                g_rc = torch.einsum('jin,ic->jnc', A, cr) - A.sum(1)[..., None] * rc[None]
                G_cen += g_rc @ Rt[q]                                             # rc = cen R_q^T  ->  dS/dcen = dS/drc R_q
                del A, As1, g_rc
    timing['far'] = time.time() - t0
    # ---- near field: exact - base on the near pairs, one forward per batch, batched VJPs
    t0 = time.time()
    g_near = torch.zeros(J, N, 3, 3, dtype=DT, device=dev)
    pair_budget = max(1024, int(max_bytes / (64 * 8 * max(J, 1))))
    batched_ok = True
    for q in range(4):
        ti_np, si_np = near[q]
        if len(ti_np) == 0:
            continue
        for p0 in range(0, len(ti_np), pair_budget):
            ti = torch.as_tensor(ti_np[p0:p0 + pair_budget], device=dev)
            si = torch.as_tensor(si_np[p0:p0 + pair_budget], device=dev)
            with torch.no_grad():
                w = torch.zeros(J, len(ti), dtype=DT, device=dev)
                for k, (name_k, G, s0_k, s1_k, s2_k, psi0, psi1, psi2, eta, cA) in enumerate(jobs):
                    if s2_k is not None:
                        w[k] += ((-1.0) ** q) * (psi2[ti] * s2_k[si]).sum(1)
                    if s0_k is not None:
                        w[k] += (psi0[ti] * s0_k[si]).sum(1)
                    if s1_k is not None:
                        w[k] += 2.0 * (ipow[q] * (psi1[ti] * s1_k[si]).sum(1)).real
            v = x[si] @ Rt[q].T
            xt = cen_g[ti]
            exact = tri_potential_safe(xt, v[:, 0], v[:, 1], v[:, 2])
            wv = x[ti]
            ex2 = tri_potential_safe(cen_g[si] @ Rt[q].T, wv[:, 0], wv[:, 1], wv[:, 2])
            exact = 0.5 * (exact + (area_g[si] / area_g[ti]) * ex2)
            dd = xt - (cen_g @ Rt[q].T)[si]
            rr = torch.sqrt((dd * dd).sum(-1) + eps2)
            base = area_g[si] / rr
            if q == 0:
                base = base * (ti != si).to(DT)
            kval = exact - base
            del v, exact, ex2, dd, rr, base
            if batched_ok:
                try:
                    g_near += torch.autograd.grad(kval, x, grad_outputs=w, is_grads_batched=True, retain_graph=True)[0]   # shared cen/area nodes
                    continue
                except Exception as ex:                                       # no batching rule for an op: per-objective VJPs
                    batched_ok = False
                    print(f'[co_adjoint] near-field batched VJP unavailable ({str(ex)[:80]}); per-objective VJPs', flush=True)
            for k in range(J):
                g_near[k] += torch.autograd.grad(kval, x, grad_outputs=w[k], retain_graph=True)[0]
    timing['near'] = time.time() - t0
    timing['near_batched'] = batched_ok
    # ---- moment-vector term T = sum_q sum F_q(x R_q^T) * Qr_q
    t0 = time.time()
    g_mom = torch.zeros(J, N, 3, 3, dtype=DT, device=dev)
    for q in range(4):
        with torch.no_grad():
            Qr = torch.zeros(J, 0, N, dtype=DT, device=dev)
            rowsQ = []
            for (name_k, G, s0_k, s1_k, s2_k, psi0, psi1, psi2, eta, cA) in jobs:
                Qq = torch.zeros(G.shape[0], N, dtype=DT, device=dev)
                if s2_k is not None:
                    Qq = Qq + ((-1.0) ** q) * (G @ s2_k.T)
                if s0_k is not None:
                    Qq = Qq + G @ s0_k.T
                if s1_k is not None:
                    Qq = Qq + 2.0 * ((ipow[q] * (G.to(CDT) @ s1_k.T))).real
                rowsQ.append(Qq)
            Qr = torch.stack(rowsQ)
        Fq = moment_vectors_t(x @ Rt[q].T, x0, lmax, r0)
        try:
            g_mom += torch.autograd.grad(Fq, x, grad_outputs=Qr, is_grads_batched=True, retain_graph=True)[0]
        except Exception:
            for k in range(J):
                g_mom[k] += torch.autograd.grad(Fq, x, grad_outputs=Qr[k], retain_graph=True)[0]
        del Fq
    timing['moments'] = time.time() - t0
    # ---- area / centroid chain (far field, border term eta, explicit area term), one batched VJP through area(x)
    t0 = time.time()
    wA = -G_area
    for k, (name_k, G, s0_k, s1_k, s2_k, psi0, psi1, psi2, eta, cA) in enumerate(jobs):
        if s0_k is not None and eta is not None:
            wA[k] = wA[k] - (eta[None, :] * s0_k).sum(1)
        if cA is not None:
            wA[k] = wA[k] + cA
    try:
        g_area_x = torch.autograd.grad(area_g, x, grad_outputs=wA, is_grads_batched=True, retain_graph=True)[0]
    except Exception:
        g_area_x = torch.stack([torch.autograd.grad(area_g, x, grad_outputs=wA[k], retain_graph=True)[0] for k in range(J)])
    g_cen_x = (-G_cen)[:, :, None, :].expand(J, N, 3, 3) / 3.0
    out = {}
    for k, job in enumerate(jobs):
        out[job[0]] = -g_near[k] + g_mom[k] + g_area_x[k] + g_cen_x[k]
    timing['chain'] = time.time() - t0
    return out

def joint_adjoint(tris: np.ndarray, drive: np.ndarray, obj_spec: Dict, Phi: Optional[np.ndarray] = None,
                  mov_idx: Optional[np.ndarray] = None, sel_idx: Optional[np.ndarray] = None,
                  sectors: str = 'all', infinity: str = 'neutral', x0=X0, lmax: int = LMAX, r0: float = R0,
                  near_kfac: float = 4.0, device: str = 'cuda', max_bytes: float = 2.0e9, verbose: int = 1,
                  want_grad: bool = True) -> Dict:
    t_all = time.time()
    dev = torch.device(device)
    tris = np.ascontiguousarray(np.asarray(tris, float))
    N = len(tris)
    d = np.asarray(drive, float)
    if d.ndim == 2:
        d = d[:, :, None]
    E = d.shape[2]
    k2_only = (sectors == 'k2')
    want_Q = bool(obj_spec.get('want_Q', False))
    W_Q = obj_spec.get('dF_dQ', None)
    if (want_Q or W_Q is not None) and k2_only:
        raise ValueError("the surface-noise tensor Q needs the K0 sector (sectors='all')")

    # ---- 1. forward --------------------------------------------------------
    key = _cache_key(tris, d, sectors, infinity, near_kfac, x0, lmax, r0)
    reuse = bool(obj_spec.get('use_cache', False)) and _CACHE.get('key') == key
    if obj_spec.get('use_cache', False) and not reuse:
        raise RuntimeError('chain call without a matching cached forward state (E2E5 one-forward protocol): refusing to re-solve')
    if reuse:
        st = _CACHE['state']
        eng, s0, s2, s1, eta_needed = st['eng'], st['s0'], st['s2'], st['s1'], st['eta_needed']
    elif k2_only:
        eng = C4GPU(tris, None, near_kfac=near_kfac, near_sym=True, device=device, max_bytes=max_bytes,
                    verbose=verbose, factor=False, assemble=False)
        t0 = time.time()
        K2 = eng._assemble_sector(2)
        if not bool(torch.isfinite(K2).all()):
            eng.free()
            raise ValueError(f'non-finite entries in sector matrix K2 (N={N}) -- refusing to factorise')
        piv2 = torch.empty(N, dtype=torch.int32, device=dev)
        try:
            torch.linalg.lu_factor(K2, out=(K2, piv2))
        except Exception:
            K2, piv2 = torch.linalg.lu_factor(K2)
        eng.K = {2: K2}
        eng.piv = {2: piv2}
        eng.t_assemble = time.time() - t0
        v = eng.drive_dft(d)
        with torch.no_grad():
            b2 = torch.as_tensor(np.ascontiguousarray(v[:, 2, :].real), dtype=DT, device=dev)
            s2 = torch.linalg.lu_solve(K2, piv2, b2)
        s0 = s1 = None
        eta_needed = False
    else:
        eng = C4GPU(tris, None, near_kfac=near_kfac, near_sym=True, device=device, max_bytes=max_bytes,
                    verbose=verbose, factor=False)
        for kk, K in eng.K.items():
            if not bool(torch.isfinite(K).all()):
                eng.free()
                raise ValueError(f'non-finite entries in sector matrix K{kk} (N={N}) -- refusing to factorise')
        eng.factor()
        from adjoint import sector_solutions
        s0, s2, s1, c = sector_solutions(eng, d, infinity)
        eta_needed = (infinity == 'neutral')
    t_fwd = time.time() - t_all
    if obj_spec.get('cache', False) and not reuse:
        cache_clear()
        _CACHE.update(key=key, state=dict(eng=eng, s0=s0, s2=s2, s1=s1, eta_needed=eta_needed))

    # ---- 2. moment vectors and C -----------------------------------------
    if reuse:
        g0, g2, g1, C_np = st['g0'], st['g2'], st['g1'], st['C']
    else:
        F_r = [torch.as_tensor(H.moment_vectors_rotated(tris, x0, lmax, r0, q), dtype=DT, device=dev) for q in range(4)]
        g0 = F_r[0] + F_r[1] + F_r[2] + F_r[3]
        g2 = F_r[0] - F_r[1] + F_r[2] - F_r[3]
        g1 = torch.complex(F_r[0] - F_r[2], F_r[1] - F_r[3])
        with torch.no_grad():
            C = g2 @ s2
            if not k2_only:
                C = C + g0 @ s0 + 2.0 * (g1 @ s1).real
        C_np = C.cpu().numpy()
        if obj_spec.get('cache', False):
            _CACHE['state'].update(g0=g0, g2=g2, g1=g1, C=C_np)
    vals, objs = CO.build(C_np, obj_spec)
    out = dict(C=C_np, N=N, t_forward=t_fwd, values=vals, forward_reused=int(reuse), forward_solved=int(not reuse))

    # ---- 2b. surface-noise multipole covariance Q (E2E3) -------------------
    q_extra = None
    if want_Q or W_Q is not None:
        tq = time.time()
        neutral = (infinity == 'neutral')
        if reuse and 'psiQ' in st:
            psiQ, etaQ, areaQ = st['psiQ'], st['etaQ'], st['areaQ']
        else:
            psiQ, etaQ = _q_vectors(eng, g0, N, dev, neutral)
            areaQ = eng.area_d.clone()
            if obj_spec.get('cache', False):
                _CACHE['state'].update(psiQ=psiQ, etaQ=etaQ, areaQ=areaQ)
        with torch.no_grad():
            Q = 0.25 * (psiQ / areaQ[:, None]).T @ psiQ
        out['Q'] = Q.cpu().numpy()
        out['Q_area_mm2'] = float(areaQ.sum())
        if obj_spec.get('want_dQdz', False):
            # E2E7 (designable ion height): psi_l are the adjoint vectors of the (l,0) rows of g0 (K independent of x0) and
            # d g0_(l,0) / dz0 = (l+1) g0_(l+1,0) / r0 (real Racah solid harmonics: dB_lm/dz = sqrt((l-|m|)(l+|m|)) B_(l-1)m),
            # so dpsi_l/dz0 = (l+1) psi_(l+1) / r0: ONE more adjoint row (5,0) in the same factorisation -> dQ/dz0 per um
            with torch.no_grad():
                yb5 = torch.linalg.lu_solve(eng.K[0], eng.piv[0], g0[[_LM.index((5, 0))]].T.contiguous(), adjoint=True)[:, 0]
                if neutral:
                    yA = torch.linalg.lu_solve(eng.K[0], eng.piv[0], eng.area_d[:, None], adjoint=True)[:, 0]
                    psi5 = yb5 - yA * (yb5.sum() / yA.sum())
                else:
                    psi5 = yb5
                lfac = torch.arange(2, 6, dtype=DT, device=dev)[None, :] / (float(r0) * 1e3)
                dpsi = torch.cat([psiQ[:, 1:], psi5[:, None]], 1) * lfac
                dQ = 0.25 * ((dpsi / areaQ[:, None]).T @ psiQ + (psiQ / areaQ[:, None]).T @ dpsi)
            out['dQ_dz_per_um'] = dQ.cpu().numpy()
        if obj_spec.get('want_Q_maps', False):
            out['psiQ'] = psiQ.cpu().numpy()
            out['areaQ'] = areaQ.cpu().numpy()
        if W_Q is not None and want_grad:
            Wt = torch.as_tensor(np.asarray(W_Q, float).reshape(4, 4), dtype=DT, device=dev)
            Wt = 0.5 * (Wt + Wt.T)
            with torch.no_grad():
                PW = psiQ @ Wt                                                  # (N, 4): sum_l' W_ll' psi_l'
                hQ = 0.5 * PW / areaQ[:, None]
                muQ = _forward_k0(eng, hQ, neutral)
                cA = -0.25 * (PW * psiQ).sum(1) / (areaQ * areaQ)               # explicit dF/dA_j
            G_Q = torch.zeros(g0.shape[0], 4, dtype=DT, device=dev)
            for j, row in enumerate(Q_ROWS):
                G_Q[row, j] = 1.0
            q_extra = dict(G=G_Q, s0=muQ, psi0=psiQ, eta=etaQ if neutral else None, cA=cA)
        out['t_Q'] = time.time() - tq
        if verbose:
            print(f'[co_adjoint] Q tensor: diag {np.diag(out["Q"])} ({out["t_Q"]:.1f} s{", dF/dQ adjoint prepared" if q_extra else ""})', flush=True)

    if not want_grad or (not objs and q_extra is None):
        if not obj_spec.get('cache', False):
            eng.free()
        out['t_total'] = time.time() - t_all
        return out

    # ---- 3. adjoint solves: ONE batched back-solve per sector for all objectives (E2E5) --------------------
    jobs = []                                         # (name, G, s0, s1, s2, psi0, psi1, psi2, eta, cA)
    Gs = [torch.as_tensor(Gk, dtype=DT, device=dev) for _, Gk in objs]
    if Gs:
        widths = [G_.shape[1] for G_ in Gs]
        Gcat = torch.cat(Gs, dim=1)
        with torch.no_grad():
            P2 = torch.linalg.lu_solve(eng.K[2], eng.piv[2], g2.T @ Gcat, adjoint=True)
            if not k2_only:
                P1 = torch.linalg.lu_solve(eng.K[1], eng.piv[1], (g1.T @ Gcat.to(CDT)).conj(), adjoint=True).conj()
                YB = torch.linalg.lu_solve(eng.K[0], eng.piv[0], g0.T @ Gcat, adjoint=True)
                if eta_needed:
                    yA = torch.linalg.lu_solve(eng.K[0], eng.piv[0], eng.area_d[:, None], adjoint=True)[:, 0]
        c0 = 0
        for (name_k, _), G, w_ in zip(objs, Gs, widths):
            sl = slice(c0, c0 + w_); c0 += w_
            psi2 = P2[:, sl]
            if k2_only:
                psi0 = psi1 = eta = None
            else:
                psi1 = P1[:, sl]
                yb = YB[:, sl]
                if eta_needed:
                    eta = yb.sum(dim=0) / yA.sum()
                    psi0 = yb - yA[:, None] * eta[None, :]
                else:
                    eta = torch.zeros(E, dtype=DT, device=dev)
                    psi0 = yb
            jobs.append((name_k, G, s0, s1, s2, psi0, psi1, psi2, eta if (eta_needed and not k2_only) else None, None))
    if q_extra is not None:
        jobs.append(('FQ', q_extra['G'], q_extra['s0'], None, None, q_extra['psi0'], None, None, q_extra['eta'], q_extra['cA']))
    near = eng.near
    if reuse or obj_spec.get('cache', False):
        _CACHE.clear()
    eng.free()
    del eng
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    t_adj = time.time() - t_all - t_fwd

    # ---- 4. geometry derivative per objective ----------------------------
    geo_t = {}
    if obj_spec.get('geo_batch', False):
        dF_all = _geometry_batched(jobs, tris, N, dev, x0, lmax, r0, max_bytes, near, geo_t)
        jobs_post = [(j[0], dF_all[j[0]]) for j in jobs]
    else:
        jobs_post = None
    Rt = [torch.as_tensor(rot_z(q), dtype=DT, device=dev) for q in range(4)]
    ipow = [torch.as_tensor(complex(_IPOW[q]), dtype=CDT, device=dev) for q in range(4)]
    grads_a, dFdx_sel = {}, {}
    Phi_t = None
    if Phi is not None and mov_idx is not None:
        Phi_t = torch.as_tensor(np.asarray(Phi, float), dtype=DT, device=dev)
        n_par = Phi_t.shape[-1]
        Phi_t = Phi_t.reshape(-1, 3, n_par)
        mov = torch.as_tensor(np.asarray(mov_idx, np.int64), device=dev)
    sel = torch.as_tensor(np.asarray(sel_idx, np.int64), device=dev) if sel_idx is not None else None
    for (name_k, G, s0_k, s1_k, s2_k, psi0, psi1, psi2, eta, cA) in (jobs if jobs_post is None else []):
        has0, has1, has2 = s0_k is not None, s1_k is not None, s2_k is not None
        _tf = time.time()
        x = torch.as_tensor(tris, dtype=DT, device=dev).requires_grad_(True)
        with torch.no_grad():
            Qr = []
            for q in range(4):
                Qq = torch.zeros(G.shape[0], N, dtype=DT, device=dev)
                if has2:
                    Qq = Qq + ((-1.0) ** q) * (G @ s2_k.T)
                if has0:
                    Qq = Qq + G @ s0_k.T
                if has1:
                    Qq = Qq + 2.0 * ((ipow[q] * (G.to(CDT) @ s1_k.T))).real
                Qr.append(Qq)
        cen = x.mean(dim=1)
        area = 0.5 * torch.linalg.norm(torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1), dim=1)
        rot_cen = [cen @ R.T for R in Rt]
        chunk = max(1, min(N, int(max_bytes / (14 * 8.0 * max(N, 1)))))
        eps2 = 1e-30
        for i0 in range(0, N, chunk):
            rows = slice(i0, min(i0 + chunk, N))
            nr = rows.stop - rows.start
            with torch.no_grad():
                P2 = psi2[rows] @ s2_k.T if has2 else None
                P0 = psi0[rows] @ s0_k.T if has0 else None
                P1 = psi1[rows] @ s1_k.T if has1 else None
                lr = torch.arange(nr, device=dev)
                mask0 = torch.ones(nr, N, dtype=DT, device=dev)
                mask0[lr, i0 + lr] = 0.0
            S_chunk = 0.0
            for q in range(4):
                with torch.no_grad():
                    Wq = torch.zeros(nr, N, dtype=DT, device=dev)
                    if has2:
                        Wq = Wq + ((-1.0) ** q) * P2
                    if has0:
                        Wq = Wq + P0
                    if has1:
                        Wq = Wq + 2.0 * (ipow[q] * P1).real
                    if q == 0:
                        Wq = Wq * mask0
                diff = cen[rows][:, None, :] - rot_cen[q][None, :, :]
                r = torch.sqrt((diff * diff).sum(-1) + eps2)
                Gq = area[None, :] / r
                S_chunk = S_chunk + (Gq * Wq).sum()
                del diff, r, Gq, Wq
            S_chunk.backward(retain_graph=True)
            del S_chunk, P2, P0, P1
        geo_t['far'] = geo_t.get('far', 0.0) + time.time() - _tf; _tf = time.time()
        pair_budget = max(1024, int(max_bytes / (64 * 8)))
        for q in range(4):
            ti_np, si_np = near[q]
            if len(ti_np) == 0:
                continue
            for p0 in range(0, len(ti_np), pair_budget):
                ti = torch.as_tensor(ti_np[p0:p0 + pair_budget], device=dev)
                si = torch.as_tensor(si_np[p0:p0 + pair_budget], device=dev)
                with torch.no_grad():
                    w = torch.zeros(len(ti), dtype=DT, device=dev)
                    if has2:
                        w = w + ((-1.0) ** q) * (psi2[ti] * s2_k[si]).sum(1)
                    if has0:
                        w = w + (psi0[ti] * s0_k[si]).sum(1)
                    if has1:
                        w = w + 2.0 * (ipow[q] * (psi1[ti] * s1_k[si]).sum(1)).real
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
                del v, xt, exact, wv, ex2, rr, base, S_near
        gS = x.grad.clone()
        x.grad = None
        geo_t['near'] = geo_t.get('near', 0.0) + time.time() - _tf; _tf = time.time()
        for q in range(4):
            Fq = moment_vectors_t(x @ Rt[q].T, x0, lmax, r0)
            Tq = (Fq * Qr[q]).sum()
            Tq.backward()
            del Fq, Tq
        gT = x.grad.clone()
        x.grad = None
        geo_t['moments'] = geo_t.get('moments', 0.0) + time.time() - _tf
        gR = torch.zeros_like(x)
        if has0 and eta is not None:
            area2 = 0.5 * torch.linalg.norm(torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1), dim=1)
            Rt_ = (eta[None, :] * (area2[:, None] * s0_k)).sum()
            Rt_.backward()
            gR = x.grad.clone()
            x.grad = None
        dFdx = (-gS + gT - gR)
        if cA is not None:                                                      # explicit panel-area term of F(Q)
            area3 = 0.5 * torch.linalg.norm(torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1), dim=1)
            (cA * area3).sum().backward()
            dFdx = dFdx + x.grad.clone()
            x.grad = None
        nonfin = int((~torch.isfinite(dFdx)).sum())
        if nonfin:
            out[f'nonfinite_{name_k}'] = nonfin
            dFdx = torch.nan_to_num(dFdx)
        if Phi_t is not None:
            gx_mov = dFdx[mov].reshape(-1, 3)
            grads_a[name_k] = torch.einsum('vc,vcp->p', gx_mov, Phi_t).cpu().numpy()
        if sel is not None:
            dFdx_sel[name_k] = dFdx[sel].cpu().numpy()
        if obj_spec.get('want_dFdx_all', False):
            out[f'dxall_{name_k}'] = dFdx.detach().cpu().numpy()
        del x, cen, area, rot_cen, gS, gT, gR, dFdx, Qr
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    if jobs_post is not None:
        if Phi is not None and mov_idx is not None:
            Phi_t = torch.as_tensor(np.asarray(Phi, float), dtype=DT, device=dev).reshape(-1, 3, np.asarray(Phi).shape[-1])
            mov = torch.as_tensor(np.asarray(mov_idx, np.int64), device=dev)
        for name_k, dFdx in jobs_post:
            nonfin = int((~torch.isfinite(dFdx)).sum())
            if nonfin:
                out[f'nonfinite_{name_k}'] = nonfin
                dFdx = torch.nan_to_num(dFdx)
            if Phi_t is not None:
                grads_a[name_k] = torch.einsum('vc,vcp->p', dFdx[mov].reshape(-1, 3), Phi_t).cpu().numpy()
            if sel is not None:
                dFdx_sel[name_k] = dFdx[sel].detach().cpu().numpy()
            if obj_spec.get('want_dFdx_all', False):
                out[f'dxall_{name_k}'] = dFdx.detach().cpu().numpy()
    t_geo = time.time() - t_all - t_fwd - t_adj
    out['geo_timing'] = json.dumps({k: (float(v) if not isinstance(v, bool) else v) for k, v in geo_t.items()})
    out.update(t_adjoint=t_adj, t_geometry=t_geo, t_total=time.time() - t_all,
               obj_names=[j[0] for j in jobs])
    for k, v in grads_a.items():
        out[f'ga_{k}'] = v
    for k, v in dFdx_sel.items():
        out[f'dx_{k}'] = v
    if verbose:
        print(f'[co_adjoint] N={N} E={E} sectors={sectors} objs={[j[0] for j in jobs]}: forward {t_fwd:.1f}s '
              f'adjoint {t_adj:.1f}s geometry {t_geo:.1f}s {geo_t} batched={bool(obj_spec.get("geo_batch", False))}', flush=True)
    return out
