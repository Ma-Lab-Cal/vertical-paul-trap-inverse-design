"""torchphys/policy.py -- differentiable optimisation layers of the e2e objective (E2E5, 2026-10-02):
  * lp_value: LP optimum (HiGHS on detached data) as a torch scalar whose gradient is the envelope theorem with the HiGHS dual
    marginals (dV = x* . dc + sum_i y_i (db_i - dA_i x*) + bound marginals) -- exact wherever the optimal basis is unique.
  * groups / C2max / Ez11 / Ex / heads (Hx, Hz): the KR2 floor quantities and the e2e shim headroom as torch functions of C.
  * policy: the fidelity-aware bias QP of e2e_objective.policy (numpy solve) re-expressed on its active set
    (KKT system in torch) -> v*(Ck, a2) with the implicit-function derivative; the cubic tolerance t30 from its LP by duals.
No finite differences anywhere.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'pkg'))
import e2e_objective as E1                                                # noqa: E402  (numpy policy, constants)
import fp_objective as FP                                                 # noqa: E402

RT = torch.float64
I10, I20, I30, I40 = FP.I10, FP.I20, FP.I30, FP.I40
NPAD = torch.as_tensor(E1.NPAD, dtype=RT)
H = FP.H


def groups(C):
    """torch twin of anh_objective.groups: (81, 4) OUT, IN, TOW, GND (ground from the constant-potential identity)."""
    O, I, T = C[:, 0:4].sum(1), C[:, 4:8].sum(1), C[:, 8] + C[:, 9]
    Gd = -(O + I + T)
    Gd = torch.cat([(1.0 - (O[0] + I[0] + T[0]))[None], Gd[1:]])
    return torch.stack([O, I, T, Gd], 1)


def c11(C):
    gnd = -C.sum(1)
    gnd = torch.cat([(1.0 - C[0].sum())[None], gnd[1:]])
    return torch.cat([C, gnd[:, None]], 1)


def v11_of(v):
    return torch.cat([v[0].repeat(4), v[1].repeat(4), v[2].repeat(2), v[3][None]])


def lp_value(c, A_eq=None, b_eq=None, A_ub=None, b_ub=None, lb=None, ub=None):
    """min c.x s.t. A_eq x = b_eq, A_ub x <= b_ub, lb <= x <= ub.  Returns (V torch, x* numpy, success)."""
    det = lambda t: None if t is None else t.detach().numpy()
    bounds = list(zip(det(lb), det(ub)))
    r = linprog(det(c), A_ub=det(A_ub), b_ub=det(b_ub), A_eq=det(A_eq), b_eq=det(b_eq), bounds=bounds, method='highs')
    if not r.success:
        return None, None, False
    x = torch.as_tensor(r.x, dtype=RT)
    V = (c * x).sum()
    L = torch.zeros((), dtype=RT)
    if A_eq is not None:
        L = L + (torch.as_tensor(r.eqlin.marginals, dtype=RT) * (b_eq - A_eq @ x)).sum()
    if A_ub is not None:
        L = L + (torch.as_tensor(r.ineqlin.marginals, dtype=RT) * (b_ub - A_ub @ x)).sum()
    for bnd, marg in ((lb, r.lower.marginals), (ub, r.upper.marginals)):
        fin = torch.isfinite(bnd)                                              # infinite bounds carry no dual (inf * 0 -> nan)
        L = L + (torch.as_tensor(marg, dtype=RT) * torch.where(fin, bnd - x, torch.zeros_like(x))).sum()
    return V + (L - L.detach()), r.x, True


def _lp_abs_min(obj, A_eq, A_ub, b_ub, lb, ub, normalise=True):
    """min over the two signs of max sgn obj.x (the e2e_objective2._lp_head / FP.ez1_lp construction); torch value."""
    if normalise:
        ne = torch.linalg.norm(A_eq, dim=1)
        ne = torch.where(ne == 0, torch.ones_like(ne), ne)
        Ae = A_eq / ne[:, None]
        Au, bu = None, None
        if A_ub is not None:
            nu = torch.linalg.norm(A_ub, dim=1)
            nu = torch.where(nu == 0, torch.ones_like(nu), nu)
            Au, bu = A_ub / nu[:, None], b_ub / nu
        on = torch.linalg.norm(obj)
        on = on if float(on) > 0 else torch.ones((), dtype=RT)
    else:
        Ae, Au, bu, on = A_eq, A_ub, b_ub, torch.ones((), dtype=RT)
    vals = []
    for sgn in (1.0, -1.0):
        V, x, ok = lp_value(-sgn * obj / on, A_eq=Ae, b_eq=torch.zeros(Ae.shape[0], dtype=RT), A_ub=Au, b_ub=bu, lb=lb, ub=ub)
        if ok:
            vals.append(torch.abs(on * V))
    if not vals:
        return torch.zeros((), dtype=RT)
    return vals[0] if len(vals) == 1 else torch.minimum(vals[0], vals[1])


def tol30(d30):
    return torch.clamp(torch.abs(d30), min=FP.D30_FLOOR)


def ez_head(Ck, v, Vmax, keep_null, d30_now):
    A_ub = b_ub = None
    if keep_null:
        t = tol30(d30_now)
        A_ub, b_ub = torch.stack([Ck[I30], -Ck[I30]]), torch.stack([t, t])
    return _lp_abs_min(Ck[I10], Ck[I20][None, :], A_ub, b_ub, -Vmax - v, Vmax - v) * 1e6


def ex_head(C11, v11, Vmax, keep_null, d30_now):
    null = [H.index_of(1, 0), H.index_of(1, -1)] + [H.index_of(2, m) for m in range(-2, 3)]
    i11, i30 = H.index_of(1, 1), H.index_of(3, 0)
    A_ub = b_ub = None
    if keep_null:
        t = tol30(d30_now)
        A_ub, b_ub = torch.stack([C11[i30], -C11[i30]]), torch.stack([t, t])
    return _lp_abs_min(C11[i11], C11[null], A_ub, b_ub, -Vmax - v11, Vmax - v11) * 1e6


def c2max(Ck, Vmax):
    """max Ck20.v s.t. Ck10.v = 0, |v| <= Vmax (policy feasibility / KR2 'C2max' floor value)."""
    lb, ub = torch.full((4,), -Vmax, dtype=RT), torch.full((4,), Vmax, dtype=RT)
    V, x, ok = lp_value(-Ck[I20], A_eq=Ck[I10][None, :], b_eq=torch.zeros(1, dtype=RT), lb=lb, ub=ub)
    return (-V, x) if ok else (torch.zeros((), dtype=RT), np.zeros(4))


def ez11(Ck, Vmax):
    """FP.ez1_lp(Ck, Vmax): max |d10| with d20 nulled in the symmetric box (no row normalisation)."""
    lb, ub = torch.full((4,), -Vmax, dtype=RT), torch.full((4,), Vmax, dtype=RT)
    return _lp_abs_min(Ck[I10], Ck[I20][None, :], None, None, lb, ub, normalise=False) * 1e6


def ex_sym(C, Vmax):
    """FP.ex1_closed * Vmax (closed form, torch)."""
    Ex, _ = FP.shim_ranges(C[:, :8], vmax=1.0)
    return Ex * Vmax


def rf_coeffs(C):
    import anh_objective as AO
    col = C[:, AO.PILA] - C[:, AO.PILB]
    return {f'C{l}2': AO.KAPPA[l] * col[AO.IL2[l]] for l in (2, 3, 4)}


# ----------------------------------------------------------------------------------------------- bias policy
def policy(Ck, a2, Vmax, zeta, keep_null=True, tol_act=1e-7):
    """v*(Ck, a2) with exact (implicit) derivatives; returns dict(v, C2max, t30, d30_min, feasible, active)."""
    Ckn = Ck.detach().numpy()
    v_np, info = E1.policy(Ckn, float(a2), Vmax, zeta, keep_null)
    C2m, _ = c2max(Ck, Vmax)
    w = Ck[I10] ** 2 / NPAD * 1e12 * zeta ** 2
    rows, rhs, names = [], [], []
    if not info['feasible']:
        # the max-curvature LP vertex: Ck10.v = 0 + the active box bounds
        rows.append(Ck[I10]); rhs.append(torch.zeros((), dtype=RT)); names.append('d10')
        for i in range(4):
            if abs(abs(v_np[i]) - Vmax) <= tol_act * Vmax:
                e = torch.zeros(4, dtype=RT); e[i] = 1.0
                rows.append(e); rhs.append(torch.as_tensor(np.sign(v_np[i]) * Vmax, dtype=RT)); names.append(f'box{i}')
        t30 = d30m = None
    else:
        rows += [Ck[I10], Ck[I20]]; rhs += [torch.zeros((), dtype=RT), torch.as_tensor(a2, dtype=RT)]; names += ['d10', 'd20']
        t30 = d30m = None
        if keep_null and info.get('t30') is not None:
            # d30_min = min s, |Ck30 v| <= s on the curvature-feasible box (LP, dual gradient); t30 = max(d30 (1+1e-6) + 1e-16, floor)
            c = torch.cat([torch.zeros(4, dtype=RT), torch.ones(1, dtype=RT)])
            A_ub = torch.stack([torch.cat([Ck[I30], -torch.ones(1, dtype=RT)]), torch.cat([-Ck[I30], -torch.ones(1, dtype=RT)])])
            A_eq = torch.cat([torch.stack([Ck[I10], Ck[I20]]), torch.zeros(2, 1, dtype=RT)], 1)
            lb = torch.cat([torch.full((4,), -Vmax, dtype=RT), torch.zeros(1, dtype=RT)])
            ub = torch.cat([torch.full((4,), Vmax, dtype=RT), torch.full((1,), np.inf, dtype=RT)])
            d30m, _, ok = lp_value(c, A_eq=A_eq, b_eq=torch.stack([torch.zeros((), dtype=RT), torch.as_tensor(a2, dtype=RT)]), A_ub=A_ub,
                                   b_ub=torch.zeros(2, dtype=RT), lb=lb, ub=ub)
            t30 = torch.clamp(d30m * (1 + 1e-6) + 1e-16, min=FP.D30_FLOOR)
            d30v = float(Ckn[I30] @ v_np)
            if abs(abs(d30v) - float(t30)) <= tol_act * max(float(t30), 1e-30):
                rows.append(Ck[I30] * np.sign(d30v)); rhs.append(t30); names.append('d30')
        for i in range(4):
            if abs(abs(v_np[i]) - Vmax) <= tol_act * Vmax:
                e = torch.zeros(4, dtype=RT); e[i] = 1.0
                rows.append(e); rhs.append(torch.as_tensor(np.sign(v_np[i]) * Vmax, dtype=RT)); names.append(f'box{i}')
    A = torch.stack(rows); b = torch.stack([torch.as_tensor(x, dtype=RT) for x in rhs])
    if A.shape[0] >= 4:
        idx = list(range(A.shape[0]))[:4]
        v = torch.linalg.solve(A[idx], b[idx])
    else:
        Wi = 1.0 / w                                                            # KKT of min sum w v^2 on the active set
        AWA = (A * Wi[None, :]) @ A.T
        lam = torch.linalg.solve(AWA, b)
        v = Wi * (A.T @ lam)
    err = float(torch.abs(v.detach() - torch.as_tensor(v_np)).max())
    if err > 1e-6 * max(Vmax, 1.0):
        raise RuntimeError(f'policy active-set reconstruction failed: |v_torch - v_slsqp| = {err:.3e} (active {names})')
    return dict(v=v, C2max=C2m, t30=t30, d30_min=d30m, feasible=bool(info['feasible']), active=names, info=info)
