"""anh_objective.py -- the anharmonicity co-design objective (user spec 2026-09-21), as a function of the
shared BEM coefficient matrix C (81 Racah real solid harmonics about the ion, r0 = 1 um, per volt on the
10 electrode families OUT0-3, IN0-3, PILA, PILB).  Used on the Modal server (values + G = dF/dC for the
generalised adjoint) and on the client (bookkeeping).

Conventions of the Nature-2025 SI (s41586-025-09474-1, Sec. II): along one axis V = C2 r^2 + C3 r^3 + C4 r^4,
a2 = -15/16 (C3/C2)^2 + 3/4 (C4/C2), a3 = (C3/C2) a2, reported as a2 A^2 and a3 A^3 with A = 110 nm.
  * RF: pseudopotential along the between-pillar (layout) axes: |E|^2 = 3 c22^2 x^2 - sqrt15 c22 c42 x^4 exactly,
    so a2_rf A^2 = -(sqrt15/4) A^2 (c42/c22) and a3_rf = 0 identically.
  * DC: potential along z under the AXIAL bias solution v* over the k = 0 electrode groups OUT, IN, TOWER(+podium),
    CENTER/GROUND (every family |V| <= 10 V; the ground column follows from the constant-potential identity
    c_gnd = -sum of the other columns).  v* = argmin s(a2 A^2 / T2) + s(a3 A^3 / T3), s(x) = ln(1 + x^2), subject to
    C2(v) >= C2_ref (axial curvature at least the init's), the (1,0) dipole nulled, |v| <= 10 V.  If no feasible v
    exists, v* = the max-curvature solution and a hinge kappa (1 - C2/C2_ref)^2 is added.

Objective to MAXIMISE (driver convention):  Fj = -[ w_rf J_rf + w_dc J_dc ],
    J_rf = s(a2_rf A^2 / T_rf) + kappa relu(1 - |C22|/C22_0)^2,
    J_dc = s(a2_dc A^2 / T2) + s(|a3_dc A^3| / T3) + kappa relu(1 - C2(v*)/C2_ref)^2.
dJ_dc/dC is obtained by central finite differences of the inner value function over the 16 entries it depends
on (rows (1,0)..(4,0) x 4 group columns) and mapped to the 10 physical columns with the ground identity.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from scipy.optimize import linprog, minimize
from math import comb

for _p in ('/root', os.path.dirname(os.path.abspath(__file__)),
           '/home/openam/Desktop/Nate/ionTrapsDC', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dc_harmonics as H                                    # noqa: E402
from adjoint import shim_ranges, DT                         # noqa: E402

KAPPA = {2: 3963.3272976060134, 3: 167481.14642266918, 4: 7385224.378772951}
LMAX = 8
PILA, PILB = 8, 9
VMAX = 10.0
A_UM = 0.110
I10, I20, I30, I40 = (H.index_of(l, 0) for l in (1, 2, 3, 4))
IL2 = {l: H.index_of(l, -2) for l in (2, 3, 4)}            # RF (l,2) design frame = (l,-2) layout frame
ROWS = [I10, I20, I30, I40]
RF_A2_FAC = -(np.sqrt(15.0) / 4.0) * A_UM ** 2              # a2_rf A^2 = RF_A2_FAC * c42/c22 (Racah ratio)
Q_E, AMU = 1.602176634e-19, 1.66053906660e-27
TARGETS = dict(a2rf=7e-10, a3rf=1e-17, a2dc=2e-8, a3dc=1e-12)   # 10x below SI Table S1 (3D-75-Al-V)
DEFAULT = dict(w_rf=1.0, w_dc=1.0, kappa_h=100.0, tol_keep=0.005)   # kappa_h: MILD outer hinge on the floors (rows enforce them)


def s_fn(x):
    return float(np.log1p(x * x))


def ds_fn(x):
    return 2.0 * x / (1.0 + x * x)


def si_a2a3(C2, C3, C4):
    r3, r4 = C3 / C2, C4 / C2
    a2 = -15.0 / 16.0 * r3 ** 2 + 0.75 * r4
    return a2, r3 * a2


def f_axial_mhz(C2):
    k = 2.0 * Q_E * C2 * 1e12 / (40.0 * AMU)
    return float(np.sign(k) * np.sqrt(abs(k)) / (2 * np.pi) / 1e6)


def groups(C):
    """(81, 4) k = 0 group columns OUT, IN, TOW, GND (ground from the constant-potential identity)."""
    C = np.asarray(C, float)
    O, I, T = C[:, 0:4].sum(1), C[:, 4:8].sum(1), C[:, 8] + C[:, 9]
    Gd = -(O + I + T)
    Gd[0] = 1.0 - (O[0] + I[0] + T[0])
    return np.stack([O, I, T, Gd], 1)


# ----------------------------------------------------------------------------- inner axial problem
def _fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


_FIB = _fib_sphere(24000)


def axial_solution(Ck, C2_ref, T2, T3, kappa=1e8, starts=()):
    """Inner problem over the 4 group voltages.  The SI ratios depend only on the DIRECTION of v, so the search
    runs on the 2-sphere of directions inside the null space of the (1,0) dipole row, each direction scaled to the
    box limit (max curvature along it): J(dir) = s(a2 A^2/T2) + s(a3 A^3/T3) + kappa relu(1 - C2max(dir)/C2_ref)^2.
    Global Fibonacci grid + Powell refinement (deterministic).  Returns dict(v, C2, C3, C4, a2A2, a3A3, ...)."""
    r1, r2, r3, r4 = (np.asarray(Ck[i], float) for i in ROWS)
    # null space of r1 (orthonormal 4 x 3)
    _, _, Vt = np.linalg.svd(r1[None, :])
    Nb = Vt[1:].T
    R = np.stack([r2, r3, r4], 0) @ Nb                      # (3, 3): rows C2, C3, C4 as functions of y (dir in null space)

    def evaluate(Y):
        Y = np.atleast_2d(Y)
        V = Y @ Nb.T                                        # (n, 4)
        sc = VMAX / np.maximum(np.abs(V).max(1), 1e-300)
        Cc = (Y @ R.T) * sc[:, None]                        # (n, 3): C2, C3, C4 at the box limit
        C2, C3, C4 = Cc[:, 0], Cc[:, 1], Cc[:, 2]
        ok = C2 > 0
        C2s = np.where(ok, C2, 1.0)
        r3_, r4_ = C3 / C2s, C4 / C2s
        a2 = (-15.0 / 16.0 * r3_ ** 2 + 0.75 * r4_) * A_UM ** 2
        a3 = r3_ * a2 * A_UM
        J = np.log1p((a2 / T2) ** 2) + np.log1p((a3 / T3) ** 2) + kappa * np.maximum(0.0, 1.0 - C2 / C2_ref) ** 2 if C2_ref > 0 \
            else np.log1p((a2 / T2) ** 2) + np.log1p((a3 / T3) ** 2)
        J = np.where(ok, J, 1e9)
        return J, V * sc[:, None], C2, C3, C4, a2, a3

    # always-feasible seeds: the max-curvature LP direction (feasible whenever C2max >= C2_ref) and the C3-nulled LP direction
    seeds = []
    r = linprog(-r2, A_eq=r1[None, :], b_eq=[0.0], bounds=[(-VMAX, VMAX)] * 4, method='highs')
    if r.success:
        seeds.append(Nb.T @ r.x)
    # exact-null LP seeds: cubic nulled, quartic nulled, and BOTH nulled (a2 = a3 = 0 exactly when its curvature clears the
    # floor; that region is a sliver of the direction sphere the grid cannot resolve)
    for extra in ((r3,), (r4,), (r3, r4)):
        A_eq = np.stack([r_ / max(np.linalg.norm(r_), 1e-300) for r_ in (r1,) + extra])      # unit rows: honest LP tolerances
        rx = linprog(-r2 / max(np.linalg.norm(r2), 1e-300), A_eq=A_eq, b_eq=np.zeros(len(A_eq)), bounds=[(-VMAX, VMAX)] * 4,
                     method='highs', options=dict(primal_feasibility_tolerance=1e-10))
        if rx.success and float(r2 @ rx.x) > 0:
            seeds.append(Nb.T @ rx.x)
    Jg = evaluate(_FIB)[0]
    order = np.argsort(Jg)[:4]
    cands = seeds + [np.asarray(s, float) @ Nb for s in starts] + [_FIB[i] for i in order]
    best = None
    for y0 in seeds:                                       # exact LP directions as they are (refinement cannot beat J = 0)
        y0 = y0 / max(np.linalg.norm(y0), 1e-300)
        val = float(evaluate(y0[None, :])[0][0])
        if best is None or val < best[0]:
            best = (val, y0)
    for y0 in cands:
        y0 = y0 / max(np.linalg.norm(y0), 1e-300)
        th0, ph0 = np.arccos(np.clip(y0[2], -1, 1)), np.arctan2(y0[1], y0[0])
        f = lambda a: float(evaluate(np.array([[np.sin(a[0]) * np.cos(a[1]), np.sin(a[0]) * np.sin(a[1]), np.cos(a[0])]]))[0][0])
        res = minimize(f, np.array([th0, ph0]), method='Powell', options=dict(xtol=1e-10, ftol=1e-14, maxiter=2000))
        a = res.x
        y = np.array([np.sin(a[0]) * np.cos(a[1]), np.sin(a[0]) * np.sin(a[1]), np.cos(a[0])])
        val = f(a)
        if best is None or val < best[0]:
            best = (val, y)
    J, Vs, C2, C3, C4, a2, a3 = evaluate(best[1])
    # max curvature over all directions (LP) for reporting / normalisation
    r = linprog(-r2, A_eq=r1[None, :], b_eq=[0.0], bounds=[(-VMAX, VMAX)] * 4, method='highs')
    C2max = float(r2 @ r.x) if r.success else np.nan
    C2v = float(C2[0])
    hinge = max(0.0, 1.0 - C2v / C2_ref) if C2_ref > 0 else 0.0
    return dict(v=Vs[0], C2=C2v, C3=float(C3[0]), C4=float(C4[0]), a2A2=float(a2[0]), a3A3=float(a3[0]),
                feasible=bool(C2v >= C2_ref * (1 - 1e-6)) if C2_ref > 0 else True, C2max=C2max, y=best[1],
                J_anh=float(np.log1p((a2[0] / T2) ** 2) + np.log1p((a3[0] / T3) ** 2)), J=float(J[0]), hinge=hinge)



def _cancel_eval(Y, Nb, R):
    Y = np.atleast_2d(Y)
    V = Y @ Nb.T
    sc = VMAX / np.maximum(np.abs(V).max(1), 1e-300)
    Cc = (Y @ R.T) * sc[:, None]
    return Cc[:, 0], Cc[:, 1], Cc[:, 2], V * sc[:, None]


def cancel_solution(Ck, starts=(), full=True):
    """Curvature of the exact-cancellation branch: the largest C2 (box-limited, dipole-free bias) among the directions
    with a2 = a3 = 0 EXACTLY, i.e. 15/16 (C3/C2)^2 = 3/4 C4/C2  <=>  5 C3^2 = 4 C4 C2 (a homogeneous condition on the
    direction).  Deterministic: Fibonacci grid -> best near-zero-set candidates -> SLSQP on the sphere angles with the
    normalised constraint; `starts` (voltage vectors) are refined as well (warm starts for the FD gradient).
    Returns dict(v, C2c, C3, C4, y, ok)."""
    r1, r2, r3, r4 = (np.asarray(Ck[i], float) for i in ROWS)
    _, _, Vt = np.linalg.svd(r1[None, :])
    Nb = Vt[1:].T
    R = np.stack([r2, r3, r4], 0) @ Nb
    C2g, C3g, C4g, _ = _cancel_eval(_FIB, Nb, R)
    C2s = max(float(np.abs(C2g).max()), 1e-300)

    def gfun(C2, C3, C4):
        return (5.0 * C3 ** 2 - 4.0 * C4 * C2) / (5.0 * C3 ** 2 + 4.0 * np.abs(C4 * C2) + 1e-6 * (C2s / 100.0) ** 2)
    g = gfun(C2g, C3g, C4g)
    near = np.where((np.abs(g) < 0.2) & (C2g > 0))[0]
    near = near[np.argsort(-C2g[near])][:10]
    cands = ([_FIB[i] for i in near] if (full or not len(starts)) else []) + [np.asarray(v, float) @ Nb for v in starts]
    # the exact both-null LP direction (C3 = C4 = 0 satisfies the condition trivially) as a fallback seed
    A_eq = np.stack([r_ / max(np.linalg.norm(r_), 1e-300) for r_ in (r1, r3, r4)])
    rx = linprog(-r2 / max(np.linalg.norm(r2), 1e-300), A_eq=A_eq, b_eq=np.zeros(3), bounds=[(-VMAX, VMAX)] * 4,
                 method='highs', options=dict(primal_feasibility_tolerance=1e-10))
    if rx.success and float(r2 @ rx.x) > 0 and (full or not len(starts)):
        cands.append(Nb.T @ rx.x)

    def ang2y(a):
        return np.array([np.sin(a[0]) * np.cos(a[1]), np.sin(a[0]) * np.sin(a[1]), np.cos(a[0])])

    def fobj(a):
        C2, _, _, _ = _cancel_eval(ang2y(a)[None, :], Nb, R)
        return -float(C2[0]) / C2s

    def hcon(a):
        C2, C3, C4, _ = _cancel_eval(ang2y(a)[None, :], Nb, R)
        return float(gfun(C2, C3, C4)[0])
    best = None
    for y0 in cands:
        y0 = y0 / max(np.linalg.norm(y0), 1e-300)
        a0 = np.array([np.arccos(np.clip(y0[2], -1, 1)), np.arctan2(y0[1], y0[0])])
        try:
            res = minimize(fobj, a0, method='SLSQP', constraints=[dict(type='eq', fun=hcon)],
                           options=dict(ftol=1e-15, maxiter=500))
        except Exception:
            continue
        if abs(hcon(res.x)) > 1e-7:
            continue
        val = fobj(res.x)
        if best is None or val < best[0]:
            best = (val, res.x)
    if best is None:
        return dict(v=np.zeros(4), C2c=0.0, C3=0.0, C4=0.0, y=np.zeros(3), ok=False)
    y = ang2y(best[1])
    C2, C3, C4, V = _cancel_eval(y[None, :], Nb, R)
    return dict(v=V[0], C2c=float(C2[0]), C3=float(C3[0]), C4=float(C4[0]), y=y, ok=True)


def cancel_terms(C, fd_rel=1e-4):
    """C2c and dC2c/dC (81 x 10, physical) by central FD over the 16-entry block, warm-started on the base branch."""
    Ck = groups(C)
    sol = cancel_solution(Ck)
    st = (sol['v'],)
    gC = np.zeros((4, 4))
    if sol['ok']:
        for a, n in enumerate(ROWS):
            h = fd_rel * max(np.abs(Ck[n]).max(), 1e-30)
            for e in range(4):
                Cp, Cm = Ck.copy(), Ck.copy()
                Cp[n, e] += h
                Cm[n, e] -= h
                gC[a, e] = (cancel_solution(Cp, st, full=False)['C2c'] - cancel_solution(Cm, st, full=False)['C2c']) / (2 * h)
    return sol, to_phys(gC)


KAPPA_INNER = 1e8      # the direction search keeps the depth floor HARD


def dc_value(Ck, C2_ref, T2, T3, kappa, starts=()):
    """Inner problem with the hard floor; the OUTER value adds only a mild hinge (kappa) on the residual deficit, so the
    gradient near the floor is not dominated by a stiff penalty (the floors are enforced by the linearised constraint rows
    of the RF and DC steps; a violated floor shows up in the 'met' flags)."""
    sol = axial_solution(Ck, C2_ref, T2, T3, KAPPA_INNER, starts)
    sol['J'] = sol['J_anh'] + kappa * sol['hinge'] ** 2
    return sol


def dc_terms(C, C2_ref, T2, T3, kappa, fd_rel=1e-4, starts=()):
    """J_dc, the solution and dJ/dC, dC2/dC (81 x 10, physical columns) by central FD over the 16-entry block."""
    Ck = groups(C)
    sol = dc_value(Ck, C2_ref, T2, T3, kappa, starts)
    st = (sol['v'],)
    gJ = np.zeros((4, 4))
    gC2 = np.zeros((4, 4))
    for a, n in enumerate(ROWS):
        h = fd_rel * max(np.abs(Ck[n]).max(), 1e-30)
        for e in range(4):
            Cp, Cm = Ck.copy(), Ck.copy()
            Cp[n, e] += h
            Cm[n, e] -= h
            sp, sm = dc_value(Cp, C2_ref, T2, T3, kappa, st), dc_value(Cm, C2_ref, T2, T3, kappa, st)
            gJ[a, e] = (sp['J_anh'] - sm['J_anh']) / (2 * h)          # smooth part by FD
            gC2[a, e] = (sp['C2'] - sm['C2']) / (2 * h)
    # hinge part analytically (one-sided: zero above the floor; central FD would leak half the slope across the kink)
    if sol['hinge'] > 0:
        gJ = gJ + kappa * 2.0 * sol['hinge'] * (-1.0 / C2_ref) * gC2

    # max achievable curvature (LP) and its gradient (FD over the dipole and curvature rows)
    def c2max(Ckk):
        r = linprog(-Ckk[I20], A_eq=Ckk[I10][None, :], b_eq=[0.0], bounds=[(-VMAX, VMAX)] * 4, method='highs')
        return float(Ckk[I20] @ r.x)
    gM = np.zeros((4, 4))
    for a, n in enumerate(ROWS[:2]):
        h = fd_rel * max(np.abs(Ck[n]).max(), 1e-30)
        for e in range(4):
            Cp, Cm = Ck.copy(), Ck.copy()
            Cp[n, e] += h
            Cm[n, e] -= h
            gM[a, e] = (c2max(Cp) - c2max(Cm)) / (2 * h)
    return sol, to_phys(gJ), to_phys(gC2), to_phys(gM)


def to_phys(g4):
    """(4 rows x 4 group columns) -> (81 x 10) physical columns (copies equal; ground = -sum of all)."""
    G = np.zeros((81, 10))
    for a, n in enumerate(ROWS):
        gO, gI, gT, gG = g4[a]
        G[n, 0:4] = gO - gG
        G[n, 4:8] = gI - gG
        G[n, 8] = G[n, 9] = gT - gG
    return G


# ----------------------------------------------------------------------------- RF part
def rf_terms(C, C22_0, T_rf, kappa, T_rf3=None):
    """RF anharmonicity on the multipole proxy converted to SI units (user spec 2026-09-22): Eq. 3 applied to the Racah
    ratios r3 = c32/c22 (1/um) and r4 = c42/c22 (1/um^2) of the RF potential (= the sphere functionals divided by R^(l-2)
    and the overlap ratios): a2 = -15/16 r3^2 + 3/4 r4, a3 = r3 a2, reported as a2 A^2, a3 A^3.  Both enter J_rf.
    The SI-convention pseudopotential value a2 A^2 = -(sqrt15/4) A^2 r4 is reported alongside (its a3 is 0 on the SI axes)."""
    C = np.asarray(C, float)
    col = C[:, PILA] - C[:, PILB]
    c22, c32, c42 = (float(col[IL2[l]]) for l in (2, 3, 4))
    vals = {f'C{l}2': KAPPA[l] * float(col[IL2[l]]) for l in (2, 3, 4)}
    T3 = TARGETS['a3rf'] if T_rf3 is None else T_rf3
    r3, r4 = c32 / c22, c42 / c22
    a2 = -15.0 / 16.0 * r3 ** 2 + 0.75 * r4                 # 1/um^2
    a3 = r3 * a2                                             # 1/um^3
    a2A2, a3A3 = a2 * A_UM ** 2, a3 * A_UM ** 3
    x2, x3 = a2A2 / T_rf, a3A3 / T3
    hinge = max(0.0, 1.0 - abs(vals['C22']) / C22_0)
    J = s_fn(x2) + s_fn(x3) + kappa * hinge ** 2
    # derivatives wrt (c22, c32, c42) through r3, r4
    da2_dr3, da2_dr4 = -15.0 / 8.0 * r3, 0.75
    da3_dr3, da3_dr4 = a2 + r3 * da2_dr3, r3 * da2_dr4
    dJ_da2 = ds_fn(x2) / T_rf * A_UM ** 2
    dJ_da3 = ds_fn(x3) / T3 * A_UM ** 3
    dJ_dr3 = dJ_da2 * da2_dr3 + dJ_da3 * da3_dr3
    dJ_dr4 = dJ_da2 * da2_dr4 + dJ_da3 * da3_dr4
    d_dc32 = dJ_dr3 / c22
    d_dc42 = dJ_dr4 / c22
    d_dc22 = -(dJ_dr3 * r3 + dJ_dr4 * r4) / c22 + (-2.0 * kappa * hinge / C22_0) * KAPPA[2] * np.sign(vals['C22'])
    G = np.zeros((81, 10))
    for idx, g in ((IL2[2], d_dc22), (IL2[3], d_dc32), (IL2[4], d_dc42)):
        G[idx, PILA] += g
        G[idx, PILB] -= g
    vals.update(a2rfP_A2=float(a2A2), a3rfP_A3=float(a3A3), a2rf_A2=float(RF_A2_FAC * r4), a3rf_A3=0.0,
                c22_racah=c22, c32_racah=c32, c42_racah=c42, c32_c22=r3, c42_c22=r4, J_rf=float(J), hinge_rf=hinge)
    return vals, G


def rf_G(C, l):
    G = np.zeros((81, 10))
    G[IL2[l], PILA] = KAPPA[l]
    G[IL2[l], PILB] = -KAPPA[l]
    return G


# ----------------------------------------------------------------------------- build
def build(C, spec):
    """spec: C22_0, C2_ref (<= 0 -> (1 - tol_keep) x the current value: init normalisation), targets{a2rf,a2dc,a3dc},
    w_rf, w_dc, kappa_h, want=[names].  Returns (values, [(name, G)]) like co_objective.build."""
    global VMAX
    VMAX = float(spec.get('vmax', 10.0))                 # DC bias box (V) of the inner problems, shims and cancellation branch
    C = np.asarray(C, float)
    T = dict(TARGETS, **spec.get('targets', {}))
    w_rf, w_dc = float(spec.get('w_rf', DEFAULT['w_rf'])), float(spec.get('w_dc', DEFAULT['w_dc']))
    kappa = float(spec.get('kappa_h', DEFAULT['kappa_h']))
    tol = float(spec.get('tol_keep', DEFAULT['tol_keep']))
    vals = {}
    # RF
    col = C[:, PILA] - C[:, PILB]
    C22_now = abs(KAPPA[2] * float(col[IL2[2]]))
    C22_0 = float(spec.get('C22_0', -1) or -1)
    if C22_0 <= 0:
        C22_0 = (1.0 - tol) * C22_now
    rf, G_rf = rf_terms(C, C22_0, T['a2rf'], kappa, T['a3rf'])
    vals.update(rf)
    # DC axial
    Ck = groups(C)
    C2_ref = float(spec.get('C2_ref', -1) or -1)
    if C2_ref <= 0:
        C2_ref = (1.0 - tol) * axial_solution(Ck, 0.0, T['a2dc'], T['a3dc'], KAPPA_INNER)['C2max']
    dc_obj = str(spec.get('dc_obj', 'floor'))
    st = ()
    if dc_obj in ('cancel', 'both'):          # DC objective = curvature of the exact a2 = a3 = 0 branch (goal: C2c >= C2_ref); 'both' adds the floor residual
        canc, G_c2c = cancel_terms(C)
        st = (canc['v'],) if canc['ok'] else ()
    sol, G_dc, G_C2, G_C2max = dc_terms(C, C2_ref, T['a2dc'], T['a3dc'], kappa, starts=st)
    G_floor = G_dc
    if dc_obj in ('cancel', 'both'):
        C2c = max(canc['C2c'], 1e-12 * C2_ref)
        J_c = -float(np.log(C2c / C2_ref))
        G_dc = -(1.0 / C2c) * G_c2c + (G_floor if dc_obj == 'both' else 0.0)
        vals.update(C2c=float(canc['C2c']), C2c_frac=float(canc['C2c'] / C2_ref), J_c=J_c, v_cancel=canc['v'].tolist(),
                    C3c=canc['C3'], C4c=canc['C4'])
    vals.update(C2dc=sol['C2'], C3dc=sol['C3'], C4dc=sol['C4'], C2dc_max=sol['C2max'], a2dc_A2=sol['a2A2'], a3dc_A3=sol['a3A3'],
                f_axial_MHz=f_axial_mhz(sol['C2']), f_axial_max_MHz=f_axial_mhz(sol['C2max']), v_axial=sol['v'].tolist(),
                axial_feasible=sol['feasible'], J_dc=sol['J'], hinge_dc=sol['hinge'], C22_0=C22_0, C2dc_ref=C2_ref)
    # shims (OUT/IN closed form: a conservative lower bound of the 11-electrode ranges; monitored)
    Ct = torch.as_tensor(C[:, :8], dtype=DT).requires_grad_(True)
    Ex, Ez = shim_ranges(Ct, vmax=VMAX)
    G_Ex, G_Ez = np.zeros((81, 10)), np.zeros((81, 10))
    G_Ex[:, :8] = torch.autograd.grad(Ex, Ct, retain_graph=True)[0].numpy()
    G_Ez[:, :8] = torch.autograd.grad(Ez, Ct)[0].numpy()
    vals.update(Ex=float(Ex), Ez=float(Ez))
    # true shim ranges of the 11-electrode set: Ez over OUT/IN/TOW/GND (LP: max |c10| with c20 nulled, |V| <= 10);
    # Ex over the 8 pads is the closed form itself (tower PAIR columns cannot form k = 1 patterns); Ey = Ex by C4 symmetry
    shim_min = float(spec.get('shim_min', 600.0))
    rz = linprog(-Ck[I10], A_eq=Ck[I20][None, :], b_eq=[0.0], bounds=[(-VMAX, VMAX)] * 4, method='highs')
    Ez11 = abs(float(Ck[I10] @ rz.x)) * 1e6 if rz.success else float(Ez)
    vals.update(Ez11=Ez11, Ex11=float(Ex), shim_min=shim_min)

    def ez11(Ckk):
        r_ = linprog(-Ckk[I10], A_eq=Ckk[I20][None, :], b_eq=[0.0], bounds=[(-VMAX, VMAX)] * 4, method='highs')
        return abs(float(Ckk[I10] @ r_.x)) * 1e6 if r_.success else 0.0
    gE = np.zeros((4, 4))
    for a_, n_ in enumerate(ROWS[:2]):
        h_ = 1e-4 * max(np.abs(Ck[n_]).max(), 1e-30)
        for e_ in range(4):
            Cp_, Cm_ = Ck.copy(), Ck.copy()
            Cp_[n_, e_] += h_
            Cm_[n_, e_] -= h_
            gE[a_, e_] = (ez11(Cp_) - ez11(Cm_)) / (2 * h_)
    G_Ez11 = to_phys(gE)
    J_dctot = {'cancel': vals.get('J_c', 0.0), 'both': vals.get('J_c', 0.0) + sol['J']}.get(dc_obj, sol['J'])
    vals['J_dctot'] = float(J_dctot)
    Fj = -(w_rf * rf['J_rf'] + w_dc * J_dctot)
    vals['Fj'] = float(Fj)
    vals['targets'] = T
    met = dict(C22=C22_now >= C22_0, C2dc=sol['C2'] >= C2_ref * (1 - 1e-6), a2rf=abs(rf['a2rfP_A2']) <= T['a2rf'],
               a3rf=abs(rf['a3rfP_A3']) <= T['a3rf'], a2dc=abs(sol['a2A2']) <= T['a2dc'], a3dc=abs(sol['a3A3']) <= T['a3dc'],
               shim=(float(Ex) >= shim_min and Ez11 >= shim_min))
    vals['met'] = met
    vals['all_met'] = bool(all(met.values()))
    Gj = -(w_rf * G_rf + w_dc * G_dc)
    objs = [('Fj', Gj)]
    table = {'C22': lambda: rf_G(C, 2), 'C32': lambda: rf_G(C, 3), 'C42': lambda: rf_G(C, 4), 'C2dc': lambda: G_C2, 'C2max': lambda: G_C2max,
             'Ex': lambda: G_Ex, 'Ez': lambda: G_Ez, 'Ez11': lambda: G_Ez11}
    if dc_obj in ('cancel', 'both'):
        table['C2c'] = lambda: G_c2c
        table['Jdc'] = lambda: G_dc                     # descent gradient of the total DC objective (J_c [+ floor residual])
    for nm in (spec.get('want') or ['C22', 'C32', 'C42', 'C2max', 'Ex', 'Ez11']):
        if nm in table:
            objs.append((nm, table[nm]()))
    return vals, objs


def translate_C_z(C, delta_um):
    """Coefficient matrix about the origin shifted by +delta (um) along z (exact translation theorem of the Racah-normalised
    regular solid harmonics; the axial shift keeps m): B_lm(u' + d z) = sum_lam sqrt(binom(l+|m|, lam+|m|) binom(l-|m|, lam-|m|))
    d^(l-lam) B_lam,m(u').  Truncation error is O(c_9 d)."""
    C = np.asarray(C, float)
    out = np.zeros_like(C)
    for l in range(LMAX + 1):
        for m in range(-l, l + 1):
            am, n = abs(m), H.index_of(l, m)
            for lam in range(am, l + 1):
                out[H.index_of(lam, m)] += C[n] * np.sqrt(comb(l + am, lam + am) * comb(l - am, lam - am)) * delta_um ** (l - lam)
    return out
