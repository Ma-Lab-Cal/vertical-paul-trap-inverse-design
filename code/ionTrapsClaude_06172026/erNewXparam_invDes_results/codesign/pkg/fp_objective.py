"""fp_objective.py -- FULL-POTENTIAL anharmonicity objective (design note 2026-09-25 + reviewer's lean form, 09/25 pm).

Total secular potential U = kappa |grad Phi_rf|^2 + V_dc expanded in Cartesian monomials to 4th order about the ion
(the RF null line is the z axis; the DC dipole (1,0) is nulled by the bias).  Operating point: fixed frequencies --
RF-only radial curvature 3 kappa c22^2 = m w_r^2/2q at f_r = 5 MHz (40Ca+), axial curvature d20 = C2_ref (equality on
the bias).  kappa follows from each design's c22, so every ratio is geometric.

Objective to MAXIMISE (driver convention):  Fj = -[ J_rf + J_dc ]
    J_rf = s(chi_r/chi_r*) + w1 relu(chi_rf/a2rf* - 1)^2
    J_dc = s(chi_rz/chi_rz*) + s(sigE/sigE*) + w1 [relu(|a2z A^2|/a2dc* - 1)^2 + relu(|a3z A^3|/a3dc* - 1)^2]
           + w_s [relu(1 - Ex_head/shim_min)^2 + relu(1 - Ez_head/shim_min)^2]  (+ kappa_c relu(1 - C2/C2_ref)^2 if infeasible)
    s(x) = ln(1 + x^2);  chi_r = worst-direction radial self-shift at A = 110 nm (quartics + cubic-coupling 2nd order),
    chi_rz = radial shift per axial amplitude (cross-Kerr, closed form), sigE = axial shift per nm of minimum displacement
    (= 3/2 |T_zzz|/T_zz), chi_rf = worst-angle PSEUDOPOTENTIAL-ONLY radial shift (the SI-convention radial a2, item 1),
    a2z/a3z = SI axial coefficients on the DC z line (item 1).  Shim headroom = field ranges still available at the
    operating bias inside the same +/-Vmax box (LP; proxies inside the inner search).
The four group voltages (OUT, IN, TOWER, CENTER/GROUND) are optimised jointly: inner minimisation of J over the 2-D
feasible set {d10 = 0, d20 = C2_ref, |v| <= Vmax} (grid + SLSQP, warm-started), gradient of the value function by
central FD over the 24 DC group entries (rows (1,0),(2,0),(3,0),(4,0),(4,4),(4,-4)); RF-column gradient analytic (torch).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from scipy.optimize import linprog, minimize

for _p in ('/root', os.path.dirname(os.path.abspath(__file__)),
           '/home/openam/Desktop/Nate/ionTrapsDC', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dc_harmonics as H                                    # noqa: E402
import anh_objective as AO                                  # noqa: E402
from adjoint import shim_ranges, DT                         # noqa: E402

_T = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fp_tensors.npz'))
M_HM = _T['M']                       # (25, 35): harmonic (l <= 4) -> monomial coefficients
W_HM = _T['W']                       # (25, 25, 35): grad B_i . grad B_j -> monomial coefficients (degree <= 4)
MONS = [tuple(int(k) for k in m) for m in _T['mons']]
MIDX = {m: i for i, m in enumerate(MONS)}
NH = M_HM.shape[0]
I_XX, I_YY, I_ZZ = MIDX[(2, 0, 0)], MIDX[(0, 2, 0)], MIDX[(0, 0, 2)]
I_XXZ, I_ZZZ = MIDX[(2, 0, 1)], MIDX[(0, 0, 3)]
I_X4, I_Y4, I_X2Y2, I_X3Y, I_XY3, I_X2Z2, I_Z4 = (MIDX[m] for m in ((4, 0, 0), (0, 4, 0), (2, 2, 0), (3, 1, 0), (1, 3, 0), (2, 0, 2), (0, 0, 4)))
PILA, PILB = AO.PILA, AO.PILB
A_UM = AO.A_UM
Q_E, AMU = AO.Q_E, AO.AMU
I10, I20, I30, I40 = AO.I10, AO.I20, AO.I30, AO.I40
I44, I4M4 = H.index_of(4, 4), H.index_of(4, -4)
FD_ROWS = [I10, I20, I30, I40, I44, I4M4]
TARGETS = dict(chi_r=2.5e-8, chi_rz=2.7e-8, sigE=9.0e-7, a2rf=7e-10, a2dc=2e-8, a3dc=1e-12)   # chi/sigE: seed/10 (reviewer's table)
SEED_REF = dict(chi_r=2.49e-7, chi_rz=2.70e-7, sigE=9.03e-6)          # CAD seed at its item-1 bias (+0.6 % margin; FP2 no-regression references)
DEFAULT = dict(w1=30.0, w_s=30.0, f_r_rf=5.0e6, mass_amu=40.0, kappa_c=100.0, shim_min=600.0)
VMAX = 12.0
KERR_MODE = False        # set by build() from spec['targets']['kerr']: Kerr-matrix objective (2026-09-26)


def c2ps(f_r, mass_amu):
    return mass_amu * AMU * (2 * np.pi * f_r) ** 2 / (2 * Q_E) * 1e-12                 # V/um^2


def s_fn(x):
    return torch.log1p(x * x) if torch.is_tensor(x) else float(np.log1p(x * x))


def relu(x):
    return torch.relu(x) if torch.is_tensor(x) else max(x, 0.0)


def hinge_log(x, xstar):
    """one-sided hinge on the number of e-folds above the target: relu(ln(x/x*))^2 (well scaled at ratios of 100)."""
    if torch.is_tensor(x):
        return torch.relu(torch.log(x / xstar + 1e-300)) ** 2
    return max(np.log(max(x, 1e-300) / max(xstar, 1e-300)), 0.0) ** 2      # 10/01: guard xstar = 0 (zero shim headroom crashed the server)


# ----------------------------------------------------------------------------- Taylor coefficients
def rf_taylor(c25, C2PS, xp=np):
    """kappa |grad Phi|^2 monomial coefficients (35,) from the RF column (l <= 4 entries); kappa = C2PS / (3 c22^2)."""
    c22 = c25[H.index_of(2, -2)]
    if xp is torch:
        psi = torch.einsum('i,j,ijm->m', c25, c25, torch.as_tensor(W_HM, dtype=c25.dtype))
    else:
        psi = np.einsum('i,j,ijm->m', c25, c25, W_HM)
    return psi * (C2PS / (3.0 * c22 * c22))


def dc_taylor(d25, xp=np):
    return (d25 @ torch.as_tensor(M_HM, dtype=d25.dtype)) if xp is torch else (d25 @ M_HM)


def foms(T, Tpsi, xp=np):
    """The reviewer's closed forms from the total (T) and pseudopotential-only (Tpsi) monomial coefficients."""
    ab = torch.abs if xp is torch else abs
    sq = torch.sqrt if xp is torch else np.sqrt
    Trr, Tzz, Tzzz, Tzrr, Tzzrr = T[I_XX], T[I_ZZ], T[I_ZZZ], T[I_XXZ], T[I_X2Z2]
    wr2, wz2 = 2.0 * Trr, 2.0 * Tzz
    Q0 = 0.75 * T[I_X4] + 0.125 * T[I_X2Y2]
    Qc = 0.25 * T[I_X4] - 0.125 * T[I_X2Y2]
    Qs = 0.25 * T[I_X3Y]
    A2 = A_UM ** 2
    dcub = -Tzrr ** 2 * A2 / (2.0 * wr2) * (1.0 / wz2 + 1.0 / (2.0 * (wz2 - 4.0 * wr2)))
    chi_r = ab(0.75 * Q0 * A2 / Trr + dcub) + 0.75 * sq(Qc ** 2 + Qs ** 2 + 1e-60) * A2 / Trr
    chi_rz = ab(Tzzrr * A2 / (4.0 * Trr) - 3.0 * Tzrr * Tzzz * A2 / (8.0 * Tzz * Trr) - Tzrr ** 2 * A2 / (wr2 * (4.0 * wr2 - wz2)))
    sigE = 1.5 * ab(Tzzz) / Tzz * 1e-3                                              # per nm of axial minimum shift
    r3, r4 = Tzzz / Tzz, T[I_Z4] / Tzz
    a2z = -15.0 / 16.0 * r3 ** 2 + 0.75 * r4
    a2zA2, a3zA3 = a2z * A2, r3 * a2z * A_UM ** 3
    TrrP = Tpsi[I_XX]
    Q0P = 0.75 * Tpsi[I_X4] + 0.125 * Tpsi[I_X2Y2]
    QcP = 0.25 * Tpsi[I_X4] - 0.125 * Tpsi[I_X2Y2]
    QsP = 0.25 * Tpsi[I_X3Y]
    chi_rf = 0.75 * (ab(Q0P) + sq(QcP ** 2 + QsP ** 2 + 1e-60)) * A2 / TrrP
    a2rf_x = 0.75 * (Q0P + QcP) * A2 / TrrP
    a2rf_d = 0.75 * (Q0P - QcP) * A2 / TrrP
    q_z = ab(3.0 * r4 - 9.0 / 8.0 * r3 ** 2) * 1e-6                                  # quadratic field coefficient, per nm^2
    out = dict(chi_r=chi_r, chi_rz=chi_rz, sigE=sigE, S_r=ab(Tzrr) / (2.0 * Trr) * 1e-3, q_z=q_z, a2zA2=a2zA2, a3zA3=a3zA3, chi_rf=chi_rf, a2rf_x=a2rf_x, a2rf_diag=a2rf_d,
               dcub=dcub, Trr=Trr, Tzz=Tzz, Tzzz=Tzzz, Tzrr=Tzrr, Tzzrr=Tzzrr, Tz4=T[I_Z4], Tx4=T[I_X4], Tx2y2=T[I_X2Y2], Tx3y=T[I_X3Y])
    if KERR_MODE:
        out.update(kerr_foms(T, xp))
    return out


def penalties(f, T, w1, w_s, shim_min, Exh, Ezh, C2, C2_ref, kappa_c, xp=np):
    """J_rf / J_dc: item-2 terms s(x/x*), item-1 and shim terms as weighted log-hinges (0 once the target is met).
    Exh / Ezh = None -> no shim term (inner search; the exact headroom hinge is added outside at v*)."""
    ab = torch.abs if xp is torch else abs
    if T.get('kerr2'):                       # KR2: corrected Kerr, axial-bus terms + caps at the seed (no regression)
        K2 = T.get('kerr2_targets', KERR2_TARGETS); Cp = T.get('kerr2_caps', KERR2_CAPS)
        J_rf = w1 * (hinge_log(f['chi_xx'], Cp['chi_xx']) + hinge_log(f['chi_xy'], Cp['chi_xy']))
        J_dc = s_fn(f['sigE'] / K2['S_z']) + s_fn(f['chi_xz'] / K2['chi_xz']) + s_fn(f['chi_zz'] / K2['chi_zz']) \
            + w1 * (hinge_log(f['S_r'], Cp['S_r']) + hinge_log(f['q_z'], Cp['q_z'])) + kappa_c * relu(1.0 - C2 / C2_ref) ** 2
        if Exh is not None:
            J_dc = J_dc + w_s * (hinge_log(shim_min, Exh) + hinge_log(shim_min, Ezh))
        return J_rf, J_dc
    if T.get('kerr'):                        # Kerr-matrix objective: six per-phonon/sensitivity terms, targets seed/10, no SI hinges
        K = T.get('kerr_targets', KERR_TARGETS)
        J_rf = s_fn(f['chi_xx'] / K['chi_xx']) + s_fn(f['chi_xy'] / K['chi_xy'])
        J_dc = s_fn(f['chi_xz'] / K['chi_xz']) + s_fn(f['chi_zz'] / K['chi_zz']) + s_fn(f['sigE'] / K['S_z']) + s_fn(f['S_r'] / K['S_r']) \
            + kappa_c * relu(1.0 - C2 / C2_ref) ** 2
        if Exh is not None:
            J_dc = J_dc + w_s * (hinge_log(shim_min, Exh) + hinge_log(shim_min, Ezh))
        return J_rf, J_dc
    J_rf = s_fn(f['chi_r'] / T['chi_r']) + w1 * hinge_log(f['chi_rf'], T['a2rf'])
    if T.get('sigE_item1'):                  # FP3: sigE <= sigE* as an item-1-weight hinge instead of the soft s() term
        J_dc = s_fn(f['chi_rz'] / T['chi_rz']) + w1 * hinge_log(f['sigE'], T['sigE'])
    else:
        J_dc = s_fn(f['chi_rz'] / T['chi_rz']) + s_fn(f['sigE'] / T['sigE'])
    J_dc = J_dc + w1 * (hinge_log(ab(f['a2zA2']), T['a2dc']) + hinge_log(ab(f['a3zA3']), T['a3dc'])) \
        + kappa_c * relu(1.0 - C2 / C2_ref) ** 2
    if Exh is not None:
        J_dc = J_dc + w_s * (hinge_log(shim_min, Exh) + hinge_log(shim_min, Ezh))
    if T.get('no_regress'):                    # FP2: no term may be worse than the seed's (same weight as item 1)
        J_rf = J_rf + w1 * hinge_log(f['chi_r'], SEED_REF['chi_r'])
        J_dc = J_dc + w1 * (hinge_log(f['chi_rz'], SEED_REF['chi_rz']) + hinge_log(f['sigE'], SEED_REF['sigE']))
    return J_rf, J_dc


# ----------------------------------------------------------------------------- shims (headroom)
def ex1_closed(C):
    """Ex per volt of the k = 1 pad pattern (closed form, symmetric box of 1 V) and its (81,10) gradient."""
    Ct = torch.as_tensor(C[:, :8], dtype=DT).requires_grad_(True)
    Ex, Ez = shim_ranges(Ct, vmax=1.0)
    G = np.zeros((81, 10))
    G[:, :8] = torch.autograd.grad(Ex, Ct)[0].numpy()
    return float(Ex.detach()), G


def ez1_lp(Ck, vmax=1.0, lo=None, hi=None):
    """max |d10| over the 4 group voltages with d20 nulled, within [lo, hi] (defaults +/-vmax); V/m."""
    lo = np.full(4, -vmax) if lo is None else lo
    hi = np.full(4, vmax) if hi is None else hi
    best = 0.0
    for sgn in (1.0, -1.0):
        r = linprog(-sgn * Ck[I10], A_eq=Ck[I20][None, :], b_eq=[0.0], bounds=list(zip(lo, hi)), method='highs')
        if r.success:
            val = abs(float(Ck[I10] @ r.x)) * 1e6
            best = val if best == 0.0 else min(best, val)
    return best


D30_FLOOR = (2.0 / 3.0) * 5e-9 * 1e3 * 9.7095e-05                     # |d30| equivalent to the S_z target 5e-9/nm (per um^3 at C2ref)


def _tol30(d30_now):
    return max(abs(float(d30_now)), D30_FLOOR)


def ez_head_lp(Ck, lo, hi, keep_null=False, d30_now=0.0):
    """z-shim headroom: max |delta d10| (V/m) over the 4 groups with the curvature change nulled and, if keep_null, the cubic change
    bounded by max(|d30 now|, target): strict once the null exists, inactive for a design that has none; delta in [lo, hi]."""
    Aeq = np.array([Ck[I20]]); beq = np.zeros(1)
    A_ub = b_ub = None
    if keep_null:
        t = _tol30(d30_now)
        A_ub = np.array([Ck[I30], -Ck[I30]]); b_ub = np.array([t, t])
    best = None
    for sgn in (1.0, -1.0):
        r = linprog(-sgn * Ck[I10], A_ub=A_ub, b_ub=b_ub, A_eq=Aeq, b_eq=beq, bounds=list(zip(lo, hi)), method='highs')
        val = abs(float(Ck[I10] @ r.x)) * 1e6 if r.success else 0.0
        best = val if best is None else min(best, val)
    return best


def ex_head_lp(C11, v11, vmax, keep_null=False, d30_now=0.0):
    """x-shim headroom at the operating bias: max +/- d11 over the 11 electrodes with (1,-1),(1,0) and all l = 2 nulled (and the
    (3,0) change bounded by max(|d30 now|, target) if keep_null), bounds v + delta in [-vmax, vmax]; the smaller of the two signs; V/m."""
    null = [H.index_of(1, 0), H.index_of(1, -1)] + [H.index_of(2, m) for m in range(-2, 3)]
    i11 = H.index_of(1, 1)
    bounds = [(-vmax - v, vmax - v) for v in v11]
    A_ub = b_ub = None
    if keep_null:
        t = _tol30(d30_now); i30 = H.index_of(3, 0)
        A_ub = np.array([C11[i30], -C11[i30]]); b_ub = np.array([t, t])
    vals = []
    for sgn in (1.0, -1.0):
        r = linprog(-sgn * C11[i11], A_ub=A_ub, b_ub=b_ub, A_eq=C11[null], b_eq=np.zeros(len(null)), bounds=bounds, method='highs')
        vals.append(abs(float(C11[i11] @ r.x)) * 1e6 if r.success else 0.0)
    return min(vals)


def null_basis(Ck, C2_ref):
    r1, r2 = Ck[I10], Ck[I20]
    Aeq = np.stack([r1, r2])
    vp = np.linalg.lstsq(Aeq, np.array([0.0, C2_ref]), rcond=None)[0]
    _, _, Vt = np.linalg.svd(Aeq)
    N = Vt[2:].T                                                    # (4, 2)
    return vp, N


class Inner:
    """J(v) at fixed C (numpy, fast): DC monomials linear in v; shim proxies from the box headroom."""

    def __init__(self, C, spec):
        self.C = np.asarray(C, float)
        self.Ck = AO.groups(self.C)                                 # (81, 4)
        self.Vmax = float(spec.get('vmax', VMAX))
        self.C2_ref = float(spec['C2_ref'])
        self.T = dict(TARGETS, **spec.get('targets', {}))
        self.w1, self.w_s = float(spec.get('w1', DEFAULT['w1'])), float(spec.get('w_s', DEFAULT['w_s']))
        self.kappa_c = float(spec.get('kappa_c', DEFAULT['kappa_c']))
        self.shim_min = float(spec.get('shim_min', DEFAULT['shim_min']))
        self.C2PS = c2ps(float(spec.get('f_r_rf', DEFAULT['f_r_rf'])), float(spec.get('mass_amu', DEFAULT['mass_amu'])))
        col = self.C[:, PILA] - self.C[:, PILB]
        self.Tpsi = rf_taylor(col[:NH], self.C2PS)
        self.MD = M_HM.T @ self.Ck[:NH]                             # (35, 4): DC monomials per unit group voltage
        self.Ex1, _ = ex1_closed(self.C)
        self.Ez1 = ez1_lp(self.Ck, 1.0)
        self.vp, self.N = null_basis(self.Ck, self.C2_ref)

    def v_of(self, y):
        return self.vp + self.N @ np.asarray(y, float)

    def J_of_v(self, v, split=False):
        v = np.asarray(v, float)
        T = self.Tpsi + self.MD @ v
        f = foms(T, self.Tpsi)
        C2 = float(self.Ck[I20] @ v)
        J_rf, J_dc = penalties(f, self.T, self.w1, self.w_s, self.shim_min, None, None, C2, self.C2_ref, self.kappa_c)
        return (J_rf, J_dc, f, T) if split else J_rf + J_dc

    def J_grid(self, Y):
        """vectorised J over grid points Y (n, 2)."""
        V = self.vp[None, :] + Y @ self.N.T                         # (n, 4)
        out = np.full(len(Y), np.inf)
        ok = np.abs(V).max(1) <= self.Vmax + 1e-9
        for i in np.where(ok)[0]:
            out[i] = self.J_of_v(V[i])
        return out

    def solve(self, v_start=None, grid=True, n_grid=41):
        """feasible? -> min over the polygon; returns dict(v, J, feasible)."""
        Ck = self.Ck
        r = linprog(-Ck[I20], A_eq=Ck[I10][None, :], b_eq=[0.0], bounds=[(-self.Vmax, self.Vmax)] * 4, method='highs')
        C2max = float(Ck[I20] @ r.x) if r.success else 0.0
        if C2max < self.C2_ref * (1 - 1e-9):                       # infeasible: max-curvature bias, hinge active
            v = r.x
            J_rf, J_dc, f, T = self.J_of_v(v, split=True)
            return dict(v=v, J=J_rf + J_dc, J_rf=J_rf, J_dc=J_dc, f=f, T=T, feasible=False, C2max=C2max)
        cands = []
        if v_start is not None:                                     # project the warm start onto the feasible affine set
            y0 = np.linalg.lstsq(self.N, np.asarray(v_start, float) - self.vp, rcond=None)[0]
            cands.append(y0)
        if grid:
            # bounding box of the polygon in y: extremes of each y coordinate under the box (4 LPs)
            lo, hi = np.zeros(2), np.zeros(2)
            for k in range(2):
                for sgn, arr in ((1.0, hi), (-1.0, lo)):
                    # maximise sgn * y_k s.t. |vp + N y| <= Vmax
                    Aub = np.vstack([self.N, -self.N]); bub = np.concatenate([self.Vmax - self.vp, self.Vmax + self.vp])
                    rr = linprog(-sgn * np.eye(2)[k], A_ub=Aub, b_ub=bub, bounds=[(None, None)] * 2, method='highs')
                    arr[k] = rr.x[k] if rr.success else 0.0
            g1, g2 = np.meshgrid(np.linspace(lo[0], hi[0], n_grid), np.linspace(lo[1], hi[1], n_grid))
            Y = np.stack([g1.ravel(), g2.ravel()], 1)
            Jg = self.J_grid(Y)
            order = np.argsort(Jg)[:3]
            cands += [Y[i] for i in order if np.isfinite(Jg[i])]
        best = None
        Aub = np.vstack([self.N, -self.N]); bub = np.concatenate([self.Vmax - self.vp, self.Vmax + self.vp])
        cons = [dict(type='ineq', fun=lambda y: bub - Aub @ y)]
        for y0 in cands:
            y0 = np.asarray(y0, float)
            if (Aub @ y0 - bub).max() > 1e-6:                       # infeasible start (warm start outside the box): pull inside
                yy = np.linalg.lstsq(Aub, bub - 1e-3, rcond=None)[0]
                y0 = 0.5 * (y0 + yy)
            res = minimize(lambda y: self.J_of_v(self.v_of(y)), y0, method='SLSQP', constraints=cons, options=dict(ftol=1e-12, maxiter=300))
            y = res.x if res.success or np.isfinite(res.fun) else y0
            if (Aub @ y - bub).max() > 1e-6:
                y = y0
            val = self.J_of_v(self.v_of(y))
            if best is None or val < best[0]:
                best = (val, y)
        v = self.v_of(best[1])
        J_rf, J_dc, f, T = self.J_of_v(v, split=True)
        return dict(v=v, J=J_rf + J_dc, J_rf=J_rf, J_dc=J_dc, f=f, T=T, feasible=True, C2max=C2max)


def to_phys_rows(rows, g4):
    G = np.zeros((81, 10))
    for a, n in enumerate(rows):
        gO, gI, gT, gG = g4[a]
        G[n, 0:4] = gO - gG
        G[n, 4:8] = gI - gG
        G[n, 8] = G[n, 9] = gT - gG
    return G


# ----------------------------------------------------------------------------- build (server + client)
def build(C, spec):
    global KERR_MODE
    C = np.asarray(C, float)
    T = dict(TARGETS, **spec.get('targets', {}))
    KERR_MODE = bool(T.get('kerr', False))
    spec = dict(spec)
    spec.setdefault('C2_ref', -1.0)
    Vmax = float(spec.get('vmax', VMAX))
    tol = float(spec.get('tol_keep', 0.005))
    col = C[:, PILA] - C[:, PILB]
    C22_now = abs(AO.KAPPA[2] * float(col[AO.IL2[2]]))
    C22_0 = float(spec.get('C22_0', -1) or -1)
    if C22_0 <= 0:
        C22_0 = (1.0 - tol) * C22_now
    Ck = AO.groups(C)
    C2_ref = float(spec.get('C2_ref', -1) or -1)
    if C2_ref <= 0:
        r = linprog(-Ck[I20], A_eq=Ck[I10][None, :], b_eq=[0.0], bounds=[(-Vmax, Vmax)] * 4, method='highs')
        C2_ref = (1.0 - tol) * float(Ck[I20] @ r.x)
    spec['C2_ref'] = C2_ref
    inner = Inner(C, spec)
    v_start = spec.get('v_start')
    sol = inner.solve(v_start=np.asarray(v_start, float) if v_start is not None else None)
    v, f = sol['v'], sol['f']
    # exact shim headroom at v* (11 electrodes: 8 pads + 2 tower pairs + ground)
    gnd = -C.sum(1); gnd[0] = 1.0 - C[0].sum()
    C11 = np.column_stack([C, gnd])
    v11 = np.array([v[0]] * 4 + [v[1]] * 4 + [v[2]] * 2 + [v[3]])
    keep_null = bool(T.get('kerr2'))
    d30_now = float(Ck[I30] @ v)
    Ex_head = ex_head_lp(C11, v11, Vmax, keep_null, d30_now)
    Ez_head = ez_head_lp(Ck, -Vmax - v, Vmax - v, keep_null, d30_now)
    # symmetric-box ranges (driver rows / legacy keys)
    Ex1, G_Ex1 = ex1_closed(C)
    Ex_sym = Ex1 * Vmax
    Ez11_sym = ez1_lp(Ck, Vmax)
    shim_min = inner.shim_min
    J_shim = inner.w_s * (hinge_log(shim_min, Ex_head) + hinge_log(shim_min, Ez_head))
    vals = dict(C22=AO.KAPPA[2] * float(col[AO.IL2[2]]), C32=AO.KAPPA[3] * float(col[AO.IL2[3]]), C42=AO.KAPPA[4] * float(col[AO.IL2[4]]),
                c22_racah=float(col[AO.IL2[2]]), c32_c22=float(col[AO.IL2[3]] / col[AO.IL2[2]]), c42_c22=float(col[AO.IL2[4]] / col[AO.IL2[2]]),
                a2rf_A2=float(f['a2rf_x']), a2rf_diag_A2=float(f['a2rf_diag']), a2rfP_A2=float(f['chi_rf']), a3rfP_A3=0.0, chi_rf=float(f['chi_rf']),
                chi_r=float(f['chi_r']), chi_rz=float(f['chi_rz']), sigE=float(f['sigE']), dcub=float(f['dcub']),
                C2dc=float(Ck[I20] @ v), C3dc=float(Ck[I30] @ v), C4dc=float(Ck[I40] @ v), C2dc_max=float(sol['C2max']),
                d44=float(Ck[I44] @ v), d4m4=float(Ck[I4M4] @ v),
                a2dc_A2=float(f['a2zA2']), a3dc_A3=float(f['a3zA3']), f_axial_MHz=AO.f_axial_mhz(float(Ck[I20] @ v)), f_axial_max_MHz=AO.f_axial_mhz(float(sol['C2max'])),
                v_axial=v.tolist(), axial_feasible=bool(sol['feasible']),
                Ex=float(Ex_sym), Ez=float(Ez11_sym), Ez11=float(Ez11_sym), Ex_head=float(Ex_head), Ez_head=float(Ez_head),
                J_rf=float(sol['J_rf']), J_dc=float(sol['J_dc'] + J_shim), J_dctot=float(sol['J_dc'] + J_shim), J_shim=float(J_shim), Fj=-float(sol['J'] + J_shim),
                C22_0=C22_0, C2dc_ref=C2_ref, targets=T, T_coeffs={k: float(f[k]) for k in ('Trr', 'Tzz', 'Tzzz', 'Tzrr', 'Tzzrr', 'Tz4', 'Tx4', 'Tx2y2', 'Tx3y')},
                kappa=float(inner.C2PS / (3.0 * float(col[AO.IL2[2]]) ** 2)), shim_min=inner.shim_min, S_r=float(f['S_r']))
    if KERR_MODE:
        vals.update({k: float(f[k]) for k in ('chi_xx', 'chi_xy', 'chi_xy_between', 'chi_xy_diag', 'chi_xz', 'chi_zz', 'f_x_Hz', 'f_z_Hz')})
    vals['q_z'] = float(f['q_z'])
    vals['regress'] = dict(chi_r=float(f['chi_r']) > SEED_REF['chi_r'], chi_rz=float(f['chi_rz']) > SEED_REF['chi_rz'], sigE=float(f['sigE']) > SEED_REF['sigE'])
    met = dict(C22=C22_now >= C22_0, C2dc=bool(sol['feasible']), a2rf=float(f['chi_rf']) <= T['a2rf'], a3rf=True,
               a2dc=abs(float(f['a2zA2'])) <= T['a2dc'], a3dc=abs(float(f['a3zA3'])) <= T['a3dc'],
               shim=(Ex_head >= shim_min and Ez_head >= shim_min),
               chi_r=float(f['chi_r']) <= T['chi_r'], chi_rz=float(f['chi_rz']) <= T['chi_rz'], sigE=float(f['sigE']) <= T['sigE'])
    if T.get('kerr2'):
        K2 = T.get('kerr2_targets', KERR2_TARGETS); Cp = T.get('kerr2_caps', KERR2_CAPS)
        met.update(S_z=float(f['sigE']) <= K2['S_z'], chi_xz=float(f['chi_xz']) <= K2['chi_xz'], chi_zz=float(f['chi_zz']) <= K2['chi_zz'],
                   chi_xx=float(f['chi_xx']) <= Cp['chi_xx'], chi_xy=float(f['chi_xy']) <= Cp['chi_xy'], S_r=float(f['S_r']) <= Cp['S_r'], q_z=float(f['q_z']) <= Cp['q_z'])
    elif KERR_MODE:
        K = T.get('kerr_targets', KERR_TARGETS)
        met.update(chi_xx=float(f['chi_xx']) <= K['chi_xx'], chi_xy=float(f['chi_xy']) <= K['chi_xy'], chi_xz=float(f['chi_xz']) <= K['chi_xz'],
                   chi_zz=float(f['chi_zz']) <= K['chi_zz'], S_z=float(f['sigE']) <= K['S_z'], S_r=float(f['S_r']) <= K['S_r'])
    vals['met'] = met
    vals['item1_met'] = bool(all(met[k] for k in ('C22', 'C2dc', 'a2rf', 'a2dc', 'a3dc', 'shim')) and not (T.get('no_regress') and any(vals['regress'].values())))
    vals['all_met'] = bool(all(met.values()))
    if not spec.get('want_grad', True) and spec.get('want') == []:
        return vals, []
    # ---- gradients: RF column analytic (torch, v fixed), DC group rows by central FD of the value function
    Tdc = inner.MD @ v
    ct = torch.as_tensor(col[:NH], dtype=torch.float64).requires_grad_(True)
    Tpsi_t = rf_taylor(ct, inner.C2PS, torch)
    # DC rows at fixed v* (envelope theorem; exact for the rows that do not enter the inner constraints: (3,0), (4,0), (4,+-4)) -- KR2
    Ck_t = torch.as_tensor(Ck[:NH], dtype=torch.float64).requires_grad_(True)
    Tdc_t = (torch.as_tensor(M_HM, dtype=torch.float64).T @ Ck_t) @ torch.as_tensor(v, dtype=torch.float64)
    Tt = Tpsi_t + Tdc_t
    ft = foms(Tt, Tpsi_t, torch)
    Jrf_t, Jdc_t = penalties(ft, T, inner.w1, inner.w_s, shim_min, None, None, torch.as_tensor(float(Ck[I20] @ v)), C2_ref, inner.kappa_c, torch)
    g_rf, g_ck = torch.autograd.grad(Jrf_t + Jdc_t, (ct, Ck_t))
    g_rf, g_ck = g_rf.numpy(), g_ck.numpy()
    G = np.zeros((81, 10))
    G[:NH, PILA] += g_rf
    G[:NH, PILB] -= g_rf
    # exact shim-headroom hinges: d/dC via the closed-form k = 1 response (Ex_head ~ (Ex_head/Ex1) Ex1) and the Ez LP (FD)
    if Ex_head < shim_min:
        G += inner.w_s * 2.0 * np.log(shim_min / max(Ex_head, 1e-30)) * (-1.0 / max(Ex_head, 1e-30)) * (Ex_head / max(Ex1, 1e-30)) * G_Ex1
    if Ez_head < shim_min:
        nrow = 3 if keep_null else 2
        gz = np.zeros((nrow, 4))
        for a_, n_ in enumerate(FD_ROWS[:nrow]):
            h_ = 1e-4 * max(np.abs(Ck[n_]).max(), 1e-30)
            for e_ in range(4):
                Cp_, Cm_ = Ck.copy(), Ck.copy()
                Cp_[n_, e_] += h_
                Cm_[n_, e_] -= h_
                gz[a_, e_] = (ez_head_lp(Cp_, -Vmax - v, Vmax - v, keep_null, d30_now) - ez_head_lp(Cm_, -Vmax - v, Vmax - v, keep_null, d30_now)) / (2 * h_)
        G += inner.w_s * 2.0 * np.log(shim_min / max(Ez_head, 1e-30)) * (-1.0 / max(Ez_head, 1e-30)) * to_phys_rows(FD_ROWS[:nrow], gz)
    gJ = np.zeros((len(FD_ROWS), 4))
    gC2 = np.zeros((2, 4))
    gM = np.zeros((2, 4))
    fd_rel = float(spec.get('fd_rel', 1e-3 if T.get('kerr2') else 1e-4))
    inner_fd = Inner(C, spec)

    def value_at(Ck_):
        inner_fd.Ck = Ck_
        inner_fd.MD = M_HM.T @ Ck_[:NH]
        inner_fd.Ez1 = ez1_lp(Ck_, 1.0)
        inner_fd.vp, inner_fd.N = null_basis(Ck_, C2_ref)
        s_ = inner_fd.solve(v_start=v, grid=False)
        return s_['J'], float(Ck_[I20] @ s_['v']), s_['C2max']
    for a, n in enumerate(FD_ROWS):
        if a >= 2 and T.get('kerr2'):                                   # analytic partial at fixed v* (no inner-solver FD noise)
            gJ[a] = g_ck[n]
            continue
        h = fd_rel * max(np.abs(Ck[n]).max(), 1e-30)
        for e in range(4):
            Cp, Cm = Ck.copy(), Ck.copy()
            Cp[n, e] += h
            Cm[n, e] -= h
            Jp, C2p, Mp = value_at(Cp)
            Jm, C2m, Mm = value_at(Cm)
            gJ[a, e] = (Jp - Jm) / (2 * h)
            if a < 2:
                gC2[a, e] = (C2p - C2m) / (2 * h)
                gM[a, e] = (Mp - Mm) / (2 * h)
    G += to_phys_rows(FD_ROWS, gJ)
    Gj = -G                                                         # ascent direction on Fj = -J
    G_C2max = to_phys_rows(FD_ROWS[:2], gM)
    G_C2 = to_phys_rows(FD_ROWS[:2], gC2)
    # driver rows: Ex (symmetric-box closed form), Ez11 (LP, FD over the two rows)
    G_Ex = G_Ex1 * Vmax
    gE = np.zeros((2, 4))
    for a, n in enumerate(FD_ROWS[:2]):
        h = 1e-4 * max(np.abs(Ck[n]).max(), 1e-30)
        for e in range(4):
            Cp, Cm = Ck.copy(), Ck.copy()
            Cp[n, e] += h
            Cm[n, e] -= h
            gE[a, e] = (ez1_lp(Cp, Vmax) - ez1_lp(Cm, Vmax)) / (2 * h)
    G_Ez11 = to_phys_rows(FD_ROWS[:2], gE)
    objs = [('Fj', Gj)]
    table = {'C22': lambda: AO.rf_G(C, 2), 'C32': lambda: AO.rf_G(C, 3), 'C42': lambda: AO.rf_G(C, 4), 'C2dc': lambda: G_C2, 'C2max': lambda: G_C2max,
             'Ex': lambda: G_Ex, 'Ez': lambda: G_Ez11, 'Ez11': lambda: G_Ez11, 'Jdc': lambda: G}
    for nm in (spec.get('want') or ['C22', 'C32', 'C42', 'C2max', 'Ex', 'Ez11']):
        if nm in table:
            objs.append((nm, table[nm]()))
    return vals, objs


# =============================================================================== Kerr-matrix objective (2026-09-26)
# Per-phonon frequency shifts chi_{Z alpha} = d(Delta f_Z)/d n_alpha [Hz/quantum] of the total potential, Eq. (29) of Home,
# Hanneke, Jost, Leibfried, Wineland, New J. Phys. 13, 073026 (2011) (quartic first order, cubic second order), evaluated on
# the C4-symmetric Taylor tensor (35 monomials, degree <= 4) in both radial-axis orientations (between pillars / diagonal =
# the two possible splitting-quadrupole orientations); chi_xx, chi_xz, chi_zz are orientation-invariant, chi_xy is taken at
# its worse orientation.  Stray-field sensitivities S_z = 3/2 |T_zzz|/T_zz, S_r = |T_zrr|/(2 T_rr) (per nm of axial minimum
# shift).  Targets = seed/10 (kerr_matrix.py, seed at its item-1 bias).  40Ca+, U in V (per charge) with coordinates in um.
HBAR = 1.054571817e-34
KERR_SEED = dict(chi_xx=0.00450, chi_xy=0.01448, chi_xz=0.01421, chi_zz=0.01316, S_z=8.98e-6, S_r=2.78e-6)   # |chi| Hz/quantum; S per nm
KERR_TARGETS = {k: v / 10.0 for k, v in KERR_SEED.items()}
# ---- KR2 (2026-09-27): corrected Kerr formula (review_response/kerr_closed.py, verified against exact PT), axial-bus objective:
#   targets (soft log s(x/x*)): S_z (per nm), chi_xz, chi_zz (Hz/quantum);  caps (log-hinges, weight w1) at the seed's values at its
#   Kerr-optimal bias: chi_xx, chi_xy (worst orientation), S_r (per nm), q_z = |3 r4 - 9/8 r3^2| 1e-6 (quadratic field coefficient per nm^2).
KERR2_TARGETS = dict(S_z=5e-9, chi_xz=5e-3, chi_zz=5e-3)
KERR2_CAPS = dict(chi_xx=0.0270, chi_xy=0.0480, S_r=1.95e-6, q_z=1.75e-10)
_EXP = np.array(MONS)                                                                    # (35, 3) exponents
_FACT = np.array([1, 1, 2, 6, 24], float)


def _rot45():
    """35 x 35 map of monomial coefficients under x -> (x - y)/sqrt2, y -> (x + y)/sqrt2 (coefficients of the rotated polynomial)."""
    from math import comb
    R = np.zeros((len(MONS), len(MONS)))
    for m, (a, b, c) in enumerate(MONS):
        for i in range(a + 1):
            for j in range(b + 1):
                coef = comb(a, i) * comb(b, j) * (-1) ** (a - i) / 2.0 ** ((a + b) / 2.0)
                R[MIDX[(i + j, a + b - i - j, c)], m] += coef
    return R


R45 = _rot45()
# derivative index maps: D3[i,j,k] = sum_m T_m * a!b!c! [exponents of m == multiset(i,j,k)]
def _deriv_map(order):
    idx = list(itertools.product(range(3), repeat=order))
    mi = np.zeros(len(idx), int); fac = np.zeros(len(idx))
    for n, t in enumerate(idx):
        e = tuple(t.count(ax) for ax in range(3))
        mi[n] = MIDX[e]; fac[n] = _FACT[e[0]] * _FACT[e[1]] * _FACT[e[2]]
    return idx, mi, fac


import itertools                                                                          # noqa: E402
_I3, _M3, _F3 = _deriv_map(3)
_I4, _M4, _F4 = _deriv_map(4)
_SI_SCALE = np.array([Q_E * 1e6 ** sum(m) for m in MONS])                               # V/um^k -> J/m^k


def kerr_chi(T35, xp=np, mass_amu=40.0):
    """chi (3x3, Hz/quantum) from the monomial coefficients T35 (V/um^k, degree <= 4) via Home et al. Eq. (29)."""
    M = mass_amu * AMU
    sc = xp.as_tensor(_SI_SCALE, dtype=T35.dtype) if xp is torch else _SI_SCALE
    Tsi = T35 * sc
    Txx, Tyy, Tzz = Tsi[I_XX], Tsi[I_YY], Tsi[I_ZZ]
    om = xp.stack([xp.sqrt(2 * Txx / M), xp.sqrt(2 * Tyy / M), xp.sqrt(2 * Tzz / M)]) if xp is torch else np.sqrt(2 * np.array([Txx, Tyy, Tzz]) / M)
    sig = xp.sqrt(HBAR / (2 * om))
    D3 = Tsi[_M3] * (xp.as_tensor(_F3, dtype=T35.dtype) if xp is torch else _F3)
    D4 = Tsi[_M4] * (xp.as_tensor(_F4, dtype=T35.dtype) if xp is torch else _F4)
    G3 = {}
    for n, t in enumerate(_I3):
        G3[t] = D3[n] / 6.0 / M ** 1.5 * sig[t[0]] * sig[t[1]] * sig[t[2]]
    G4 = {}
    for n, t in enumerate(_I4):
        G4[t] = D4[n] / 24.0 / M ** 2 * sig[t[0]] * sig[t[1]] * sig[t[2]] * sig[t[3]]
    w = om

    # ---- corrected (2026-09-27): E(n) = E0 + <n|H4|n> + sum_m |<m|H3|n>|^2/(E_n - E_m) in closed form for the C4 cubic
    # (z^3, x^2 z, y^2 z) and the general quartic diagonal; chi = exact second differences in n.  Verified against the numerical
    # Fock-basis PT and a converged diagonalisation (review_response/kerr_verify.py, kerr_closed.py): agreement 1e-17 Hz/quantum.
    hw = [HBAR * w[0], HBAR * w[1], HBAR * w[2]]
    a_, b_, c_ = G3[(2, 2, 2)], 3 * G3[(0, 0, 2)], 3 * G3[(1, 1, 2)]

    def E_pt(n):
        nx, ny, nz = n
        ns = [nx, ny, nz]
        E = sum(hw[q] * ns[q] for q in range(3))
        E = E + sum(G4[(q, q, q, q)] * (6 * ns[q] ** 2 + 6 * ns[q] + 3) for q in range(3))
        for q in range(3):
            for r_ in range(q + 1, 3):
                E = E + 6 * G4[(q, q, r_, r_)] * (2 * ns[q] + 1) * (2 * ns[r_] + 1)
        B = b_ * (2 * nx + 1) + c_ * (2 * ny + 1)
        E = E - a_ ** 2 * (3 * nz ** 2 + 3 * nz + 2) / hw[2]
        E = E - (9 * a_ ** 2 * (3 * nz ** 2 + 3 * nz + 1) + 6 * a_ * B * (2 * nz + 1) + B ** 2) / hw[2]
        for coef, nn, hwq in ((b_, nx, hw[0]), (c_, ny, hw[1])):
            Ap2, Am2 = (nn + 1) * (nn + 2), nn * (nn - 1)
            E = E - coef ** 2 * (Ap2 * (nz + 1) / (2 * hwq + hw[2]) + Ap2 * nz / (2 * hwq - hw[2]) - Am2 * (nz + 1) / (2 * hwq - hw[2]) - Am2 * nz / (2 * hwq + hw[2]))
        return E / (2 * np.pi * HBAR)

    def hDf_lin(Z, a_occ):
        eZ = [0, 0, 0]; eZ[Z] = 1
        if a_occ == Z:
            e2 = [0, 0, 0]; e2[Z] = 2
            return E_pt(e2) - 2 * E_pt(eZ) + E_pt([0, 0, 0])
        ea = [0, 0, 0]; ea[a_occ] = 1
        return E_pt([eZ[i] + ea[i] for i in range(3)]) - E_pt(eZ) - E_pt(ea) + E_pt([0, 0, 0])
    chi = [[hDf_lin(Z, a) for a in range(3)] for Z in range(3)]
    return chi, om / (2 * np.pi)


def kerr_foms(T35, xp=np):
    """orientation-invariant chi_xx, chi_xz, chi_zz; worst-orientation |chi_xy|; both orientations reported."""
    chi_b, f = kerr_chi(T35, xp)
    Trot = (xp.as_tensor(R45, dtype=T35.dtype) @ T35) if xp is torch else (R45 @ T35)
    chi_d, _ = kerr_chi(Trot, xp)
    sq = torch.sqrt if xp is torch else np.sqrt
    eps = {k: 0.1 * v for k, v in KERR_TARGETS.items()}                     # smooth |.| : sqrt(x^2 + eps^2), eps = target/10 (differentiable at 0)
    sab = lambda x, k: sq(x * x + eps[k] ** 2)
    xy_b, xy_d = sab(chi_b[0][1], 'chi_xy'), sab(chi_d[0][1], 'chi_xy')
    xy_w = (xy_b ** 8 + xy_d ** 8) ** 0.125                                  # smooth worst orientation
    return dict(chi_xx=sab(chi_b[0][0], 'chi_xx'), chi_xy=xy_w, chi_xy_between=chi_b[0][1], chi_xy_diag=chi_d[0][1], chi_xz=sab(chi_b[0][2], 'chi_xz'),
                chi_zz=sab(chi_b[2][2], 'chi_zz'), chi_zx=chi_b[2][0], f_x_Hz=f[0], f_z_Hz=f[2])
