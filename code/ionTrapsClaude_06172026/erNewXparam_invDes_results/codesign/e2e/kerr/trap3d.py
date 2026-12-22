"""trap3d.py -- full 3-D anharmonic model of the Ba-Yb-Yb-Ba crystal from the BEM multipole matrix (E2E10, 2026-10-08).

User (10/08): include anharmonicity in the pseudopotential (with the Kerr term) and the stray-field infidelity from the anharmonic
potential well.  Everything here is torch and differentiable in the multipole matrix C, the bias and the RF voltage.

Potential energy of ion i (mass m_i) at r (um, relative to the BEM expansion point = the trap centre on the RF null):
    U_i(r) = e phi_DC(r) + e^2 V*^2 / (4 m_i Omega^2) |grad phi_RF(r)|^2        (+ Coulomb between the ions)
    phi_DC(r) = sum_lm (C11 V11)_lm B_lm(r)          all DC multipoles l <= 8 (11 electrodes incl. the ground), V11 = the bias
    phi_RF(r) = sum_lm (C[:, PILA] - C[:, PILB])_lm B_lm(r)   per volt of RF amplitude; V* = min(160 V, q_Ba = 0.4) as in E2E7/E2E8
B_lm = real regular solid harmonics (Racah, no Condon-Shortley; dc_harmonics conventions; B_22 = sqrt(3)/2 (x^2 - y^2)).
The pseudopotential is exact for the l <= 8 expansion, so its cubic and quartic terms (the anharmonicity of the RF well) enter the
Kerr matrix and the stray-field response.

Implementation (closed form, no nested autograd): each B_lm is expanded EXACTLY into monomials x^p y^q z^s (the dc_harmonics
recursion carried out on polynomials); the Taylor coefficients of phi at any point follow from the binomial expansion; the
pseudopotential's Taylor series is the truncated product of the field's series.  (A first version by nested autograd gave the same
derivatives -- third derivatives checked to 1e-9 -- but was ~100x slower.)

Model(C, V11, V_rf, Omega, z0_guess)
  .equilibrium(E=None)  12-vector (m), uniform stray field E (V/m); Newton, last two steps on the tape (exact 1st / 2nd derivatives)
  .modes(R)             omega (12,) and L (12 cart x 12 modes, m per unit Q = a + a^+), order [axial 4, x 4, y 4]; .offblock_rel
  .tensors(R, parts)    omega, G3 (12^3), G4 (12^4) J in the normal coordinates (parts: 'trap', 'coul')
  .kerr(nbar_ax, nbar_r) chi (4 x 12) Hz/q and the thermal jitter covariance of the axial modes (kerr_torch closed-form PT)
  .stray_response()     G (4 x 3) Hz per V/m, H (4 x 3 x 3) Hz per (V/m)^2 of the axial frequencies w.r.t. a uniform stray field
  .stray_cov(sigma)     Cov (4 x 4) Hz^2 and mean (4,) Hz for an isotropic quasi-static Gaussian stray field (sigma per component)
"""
from __future__ import annotations

import itertools
import math
import os
import sys
from functools import lru_cache

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import kerr_torch as KT                                   # noqa: E402
from torchphys import trap as TR                          # noqa: E402

RT = torch.float64
QE, KC, AMU, HBAR = TR.QE, TR.KC, TR.AMU, TR.HBAR
UM = 1e-6
LMAX = 8
PILA, PILB = 8, 9


def _index(l, m):
    return l * l + l + m


# ---------------------------------------------------------------------------------------------------------- exact monomial tables
@lru_cache(maxsize=None)
def monomials(deg):
    return [(p, q, s) for n in range(deg + 1) for p in range(n, -1, -1) for q in range(n - p, -1, -1) for s in [n - p - q]]


@lru_cache(maxsize=None)
def harmonic_monomial_matrix(lmax=LMAX):
    """A ((lmax+1)^2, nmono): B_lm(x, y, z) = sum_k A[lm, k] x^p_k y^q_k z^s_k, exact (polynomial recursion of dc_harmonics)."""
    mons = monomials(lmax)
    pos = {m: k for k, m in enumerate(mons)}
    def mul(P, e):
        return {(a + e[0], b + e[1], c + e[2]): v for (a, b, c), v in P.items()}
    def add(*terms):
        out = {}
        for w, P in terms:
            for k, v in P.items():
                out[k] = out.get(k, 0.0) + w * v
        return out
    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    def r2(P):
        return add((1.0, mul(P, (2, 0, 0))), (1.0, mul(P, (0, 2, 0))), (1.0, mul(P, (0, 0, 2))))
    A = np.zeros(((lmax + 1) ** 2, len(mons)))
    ux, uy = {(0, 0, 0): 1.0}, {}
    dm = 1.0
    for m in range(lmax + 1):
        if m > 0:
            ux, uy = add((1.0, mul(ux, X)), (-1.0, mul(uy, Y))), add((1.0, mul(uy, X)), (1.0, mul(ux, Y)))
            dm = 1.0 if m == 1 else dm * math.sqrt((2.0 * m - 1.0) / (2.0 * m))
        Bc = {k: dm * v for k, v in ux.items()}
        Bs = {k: dm * v for k, v in uy.items()}
        Bc_pp, Bs_pp = {}, {}
        for l in range(m, lmax + 1):
            if l > m:
                a = (2.0 * l - 1.0) / math.sqrt(float((l - m) * (l + m)))
                b = math.sqrt((l - m - 1.0) * (l + m - 1.0) / float((l - m) * (l + m)))
                Bc_n = add((a, mul(Bc, Z)), (-b, r2(Bc_pp)))
                Bs_n = add((a, mul(Bs, Z)), (-b, r2(Bs_pp))) if m else {}
                Bc_pp, Bc = Bc, Bc_n
                if m:
                    Bs_pp, Bs = Bs, Bs_n
            for k, v in Bc.items():
                A[_index(l, m), pos[k]] += v
            if m:
                for k, v in Bs.items():
                    A[_index(l, -m), pos[k]] += v
    return A


@lru_cache(maxsize=None)
def taylor_tables(deg, K):
    """for each multi-index alpha (|alpha| <= K): monomial indices k with p >= a, q >= b, s >= c, binomial weights, exponent triples."""
    mons = monomials(deg)
    alphas = monomials(K)
    tab = []
    for (a, b, c) in alphas:
        ks, w, ex = [], [], []
        for k, (p, q, s) in enumerate(mons):
            if p >= a and q >= b and s >= c:
                ks.append(k)
                w.append(math.comb(p, a) * math.comb(q, b) * math.comb(s, c))
                ex.append((p - a, q - b, s - c))
        tab.append((np.array(ks), np.array(w, float), np.array(ex)))
    return alphas, tab


@lru_cache(maxsize=None)
def taylor_tables_t(deg, K):
    alphas, tab = taylor_tables(deg, K)
    return [(torch.as_tensor(ks, dtype=torch.long), torch.as_tensor(w, dtype=RT), torch.as_tensor(ex, dtype=torch.long)) for ks, w, ex in tab]


@lru_cache(maxsize=None)
def product_table(K):
    """pairs (i, j) -> g with alpha_i + alpha_j = alpha_g, |alpha_g| <= K."""
    alphas = monomials(K)
    pos = {a: k for k, a in enumerate(alphas)}
    I, J, G = [], [], []
    for i, ai in enumerate(alphas):
        for j, aj in enumerate(alphas):
            s = (ai[0] + aj[0], ai[1] + aj[1], ai[2] + aj[2])
            if sum(s) <= K:
                I.append(i); J.append(j); G.append(pos[s])
    return np.array(I), np.array(J), np.array(G)


def taylor(cmono, X0, deg, K):
    """Taylor coefficients T_alpha (|alpha| <= K, order of monomials(K)) of the polynomial sum_k cmono_k x^p y^q z^s at X0 (um)."""
    tab = taylor_tables_t(deg, K)
    pw = [torch.stack([X0[d] ** e for e in range(deg + 1)]) for d in range(3)]
    out = []
    for ks, w, ex in tab:
        out.append((cmono[ks] * w * pw[0][ex[:, 0]] * pw[1][ex[:, 1]] * pw[2][ex[:, 2]]).sum())
    return torch.stack(out)


def series_mul(S1, S2, K):
    I, J, G = product_table(K)
    out = torch.zeros(len(monomials(K)), dtype=RT)
    return out.index_add(0, torch.as_tensor(G), S1[I] * S2[J])


def series_d(S, d, K):
    """d/dx_d of a series of order K+1 -> order K."""
    hi = {a: k for k, a in enumerate(monomials(K + 1))}
    idx, fac = [], []
    for a in monomials(K):
        b = list(a); b[d] += 1
        idx.append(hi[tuple(b)]); fac.append(b[d])
    return S[torch.as_tensor(idx)] * torch.as_tensor(fac, dtype=RT)


def deriv_tensor(S, n, K):
    """the n-th Cartesian derivative tensor (3^n) from Taylor coefficients S (order K >= n): d^alpha U = alpha! S_alpha."""
    pos = {a: k for k, a in enumerate(monomials(K))}
    idx, fac = [], []
    for t in itertools.product(range(3), repeat=n):
        a = (t.count(0), t.count(1), t.count(2))
        idx.append(pos[a]); fac.append(math.factorial(a[0]) * math.factorial(a[1]) * math.factorial(a[2]))
    return (S[torch.as_tensor(idx)] * torch.as_tensor(fac, dtype=RT)).reshape((3,) * n)


# ---------------------------------------------------------------------------------------------------------- the crystal
class Model:
    def __init__(self, C, V11, V_rf, Omega, masses_u=TR.MASS_U, z0_guess=None):
        from torchphys import policy as P
        C = torch.as_tensor(C, dtype=RT)
        A = torch.as_tensor(harmonic_monomial_matrix(LMAX), dtype=RT)
        self.cdc = (P.c11(C) @ torch.as_tensor(V11, dtype=RT)) @ A               # monomial coefficients, V / um^n
        self.crf = (C[:, PILA] - C[:, PILB]) @ A                                 # per volt of RF
        self.V_rf = torch.as_tensor(V_rf, dtype=RT)
        self.Omega = float(Omega)
        self.m = torch.as_tensor(masses_u, dtype=RT) * AMU
        self.N = len(masses_u)
        self.kap = QE ** 2 * self.V_rf ** 2 / (4 * self.m * self.Omega ** 2) * 1e12   # J per (V/um)^2
        self.z0_guess = z0_guess

    def ion_series(self, i, X0_um, K):
        """Taylor coefficients (order K, um) of the trap energy (J) of ion i at X0."""
        dc = taylor(self.cdc, X0_um, LMAX, K) * QE
        rf = taylor(self.crf, X0_um, LMAX, K + 1)
        g = [series_d(rf, d, K) for d in range(3)]
        ps = sum(series_mul(g[d], g[d], K) for d in range(3)) * self.kap[i]
        return dc + ps

    def trap_grad_hess(self, R):
        """gradient (12,) J/m and Hessian (12, 12) J/m^2 of the trap energy (block diagonal per ion)."""
        gs, Hs = [], []
        for i in range(self.N):
            S = self.ion_series(i, R[3 * i:3 * i + 3] / UM, 2)
            gs.append(deriv_tensor(S, 1, 2) / UM)
            Hs.append(deriv_tensor(S, 2, 2) / UM ** 2)
        return torch.cat(gs), torch.block_diag(*Hs)

    def coul_grad_hess(self, R):
        P = R.reshape(self.N, 3)
        k = KC * QE ** 2
        I3 = torch.eye(3, dtype=RT)
        gs = [torch.zeros(3, dtype=RT) for _ in range(self.N)]
        Hb = [[torch.zeros(3, 3, dtype=RT) for _ in range(self.N)] for _ in range(self.N)]
        for i in range(self.N):
            for j in range(i + 1, self.N):
                d = P[i] - P[j]
                r = torch.linalg.norm(d)
                gij = -k * d / r ** 3
                Hij = k * (3 * torch.outer(d, d) / r ** 5 - I3 / r ** 3)
                gs[i] = gs[i] + gij
                gs[j] = gs[j] - gij
                Hb[i][i] = Hb[i][i] + Hij
                Hb[j][j] = Hb[j][j] + Hij
                Hb[i][j] = Hb[i][j] - Hij
                Hb[j][i] = Hb[j][i] - Hij
        return torch.cat(gs), torch.cat([torch.cat(row, 1) for row in Hb], 0)

    def grad_hess(self, R, E=None):
        g1, H1 = self.trap_grad_hess(R)
        g2, H2 = self.coul_grad_hess(R)
        g = g1 + g2
        if E is not None:
            g = g - QE * E.repeat(self.N)
        return g, H1 + H2

    def equilibrium(self, E=None, tol=1e-17):
        if self.z0_guess is None:
            raise ValueError('give z0_guess (axial positions, m)')
        R = torch.zeros(3 * self.N, dtype=RT)
        R[2::3] = torch.as_tensor(self.z0_guess, dtype=RT).detach()
        with torch.no_grad():
            Ed = None if E is None else E.detach()
            for _ in range(60):
                g, H = self.grad_hess(R, Ed)
                step = torch.linalg.solve(H, g)
                R = R - step
                if float(step.abs().max()) < tol:
                    break
        for _ in range(2):                                                     # on the tape: IFT-exact derivatives
            g, H = self.grad_hess(R, E)
            R = R - torch.linalg.solve(H, g)
        return R

    def modes(self, R=None):
        R = self.equilibrium() if R is None else R
        _, H = self.grad_hess(R)
        mm = self.m.repeat_interleave(3)
        D = H / torch.sqrt(mm[:, None] * mm[None, :])
        om, cols = [], []
        for c in (2, 0, 1):                                                    # z, x, y blocks (decoupled on the C4 axis)
            idx = torch.arange(c, 3 * self.N, 3)
            lam, B = torch.linalg.eigh(D[idx][:, idx])
            if float(lam.min()) <= 0:
                raise RuntimeError('unstable crystal (3-D model)')
            w = torch.sqrt(lam)
            Lb = torch.zeros(3 * self.N, self.N, dtype=RT)
            Lb = Lb.index_put((idx,), B / torch.sqrt(mm[idx])[:, None] * torch.sqrt(HBAR / (2 * w))[None, :])
            om.append(w)
            cols.append(Lb)
        blk = torch.zeros_like(D)
        for c in (0, 1, 2):
            idx = torch.arange(c, 3 * self.N, 3)
            blk[idx[:, None], idx[None, :]] = 1.0
        self.offblock_rel = float((D.detach() * (1 - blk)).abs().max() / D.detach().abs().max())
        return torch.cat(om), torch.cat(cols, 1)

    def trap_tensors(self, R):
        T3s, T4s = [], []
        for i in range(self.N):
            S = self.ion_series(i, R[3 * i:3 * i + 3] / UM, 4)
            T3s.append(deriv_tensor(S, 3, 4) / UM ** 3)
            T4s.append(deriv_tensor(S, 4, 4) / UM ** 4)
        return torch.stack(T3s), torch.stack(T4s)

    def tensors(self, R=None, parts=('trap', 'coul')):
        R = self.equilibrium() if R is None else R
        om, L = self.modes(R)
        M = om.shape[0]
        G3 = torch.zeros(M, M, M, dtype=RT)
        G4 = torch.zeros(M, M, M, M, dtype=RT)
        if 'trap' in parts:
            T3, T4 = self.trap_tensors(R)
            for i in range(self.N):
                Li = L[3 * i:3 * i + 3]
                G3 = G3 + torch.einsum('abc,ap,bq,cr->pqr', T3[i], Li, Li, Li) / 6.0
                G4 = G4 + torch.einsum('abcd,ap,bq,cr,ds->pqrs', T4[i], Li, Li, Li, Li) / 24.0
        if 'coul' in parts:
            z = R[2::3]
            k = KC * QE ** 2
            for i in range(self.N):
                for j in range(i + 1, self.N):
                    d = z[i] - z[j]
                    pz, px, py = L[3 * i + 2] - L[3 * j + 2], L[3 * i] - L[3 * j], L[3 * i + 1] - L[3 * j + 1]
                    c = k / d.abs()
                    G3 = G3 + c * (-KT._sym3(pz, pz, pz) / d ** 3 + 1.5 * (KT._sym3(pz, px, px) + KT._sym3(pz, py, py)) / d ** 3)
                    G4 = G4 + c / d ** 4 * (KT._sym4(pz, pz, pz, pz) - 3.0 * (KT._sym4(pz, pz, px, px) + KT._sym4(pz, pz, py, py))
                                            + 0.375 * (KT._sym4(px, px, px, px) + 2.0 * KT._sym4(px, px, py, py) + KT._sym4(py, py, py, py)))
        return om, G3, G4

    def kerr(self, nbar_axial, nbar_radial=0.05, R=None):
        om, G3, G4 = self.tensors(R)
        chi = KT.kerr_rows(om, G3, G4, rows=[0, 1, 2, 3])
        nr = KT.radial_nbar(om[4:8], nbar_radial)
        nb = torch.cat([torch.as_tensor(nbar_axial, dtype=RT), nr, nr])
        cov = chi @ torch.diag(nb * (nb + 1)) @ chi.T
        return dict(cov=cov, chi=chi, mean=chi @ nb, omega=om, nbar=nb)

    def axial_freqs(self, E):
        """axial frequencies (Hz, 4) at the equilibrium in the uniform field E (V/m), exact to 2nd order in E: Rayleigh quotient +
        second-order eigenvalue perturbation in the E = 0 eigenbasis (the axial levels are non-degenerate)."""
        if not hasattr(self, '_ev0'):
            # E = 0 eigenbasis per decoupled block (differentiable: no degenerate pair inside a block)
            R0 = self.equilibrium()
            _, H0 = self.grad_hess(R0)
            mm = self.m.repeat_interleave(3)
            D0 = H0 / torch.sqrt(mm[:, None] * mm[None, :])
            lams, cols = [], []
            for c in (2, 0, 1):
                idx = torch.arange(c, 3 * self.N, 3)
                lb, Bb = torch.linalg.eigh(D0[idx][:, idx])
                full = torch.zeros(3 * self.N, self.N, dtype=RT).index_put((idx,), Bb)
                lams.append(lb)
                cols.append(full)
            lam, B = torch.cat(lams), torch.cat(cols, 1)
            ax = [0, 1, 2, 3]
            self._ev0 = (D0, lam, B, mm, ax)
        D0, lam, B, mm, ax = self._ev0
        R = self.equilibrium(E)
        _, H = self.grad_hess(R, E)
        D = H / torch.sqrt(mm[:, None] * mm[None, :])
        V = B.T @ D @ B                                                        # D in the E = 0 eigenbasis (exact: D0 -> diag)
        out = []
        for k in ax:
            others = [n for n in range(3 * self.N) if n != k]
            dV = V[k, others]
            lk = V[k, k] + (dV ** 2 / (lam[k] - lam[others])).sum()
            out.append(torch.sqrt(lk) / (2 * math.pi))
        return torch.stack(out)

    def stray_response(self):
        E = torch.zeros(3, dtype=RT, requires_grad=True)
        f = self.axial_freqs(E)
        G = torch.stack([torch.autograd.grad(f[m], E, create_graph=True, retain_graph=True)[0] for m in range(4)])
        Hm = torch.stack([torch.stack([torch.autograd.grad(G[m, a], E, create_graph=True, retain_graph=True)[0] for a in range(3)])
                          for m in range(4)])
        return G, Hm

    def stray_cov(self, sigma):
        G, Hm = self.stray_response()
        s2 = float(sigma) ** 2
        cov = s2 * G @ G.T + 0.5 * s2 ** 2 * torch.einsum('mab,nba->mn', Hm, Hm)
        mean = 0.5 * s2 * torch.einsum('maa->m', Hm)
        return dict(cov=cov, mean=mean, G=G, H=Hm)
