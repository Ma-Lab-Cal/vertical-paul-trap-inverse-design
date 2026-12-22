"""kerr_torch.py -- differentiable Kerr (thermal-motion frequency shift) model of the Ba-Yb-Yb-Ba chain for the E2E objective
(E2E9, 2026-10-08; user: "the lack of anharmonicity in our E2E objective is most critical now").

The E2E8 gate model treats all modes as harmonic.  Physically, the thermal occupation n_j of every mode j shifts every mode
frequency by chi_mj n_j (cross-Kerr) through the anharmonic part of the potential.  For the 4-ion chain this is dominated by the
Coulomb nonlinearity (cubic Delta_z Delta_rho^2 coupling of the axial modes to the radial ones, near-resonant when 2 omega_radial ~
omega_gate), not by the electrode anharmonicity the KR2 objective targeted (1e-4 Hz per quantum here): see
e2e_fidelity/kerr_chain/ (brute-force check: E2E8 it 88 chi(gate, zigzag) = -124 Hz per quantum).

Model (all torch, differentiable in a = (a1..a4) [V/um^k], c22, V_rf, and the axial occupations):
  * axial chain: torchphys.trap.chain_modes(a) (equilibrium z_i, axial modes);
  * radial (x = y by C4): k_ps,i (RF pseudopotential at V_rf, ~ 1/m_i, harmonic) + DC defocusing -e (a2 + 3 a3 z + 6 a4 z^2)
    (Laplace) + Coulomb -- exactly torchphys.trap.zigzag_lambda's transverse Hessian; 4 x-modes and 4 identical y-modes;
  * cubic / quartic Taylor tensors in the 12 normal coordinates Q = a + a^+ (x_i = sum_a L_ia Q_a, L = B / sqrt(m) sqrt(hbar/2 omega)),
    analytic: Coulomb pair (i < j), d = z_i - z_j, u = Dz/d, rho^2 = (Dx^2 + Dy^2)/d^2:
        k_e e^2 / |r_ij| = (k_e e^2/|d|) [1 - u + u^2 - ... - rho^2/2 + 3/2 u rho^2 - 3 u^2 rho^2 + 3/8 rho^4 - u^3 + u^4 + O(5)]
    DC per ion, phi = a2 (z^2 - rho^2/2) + a3 (z^3 - 3/2 z rho^2) + a4 (z^4 - 3 z^2 rho^2 + 3/8 rho^4) about its equilibrium z_i;
    the RF pseudopotential is kept harmonic (its anharmonic terms are the single-ion KR2 Kerr, 1e-2 Hz per quantum, negligible);
  * energies to second order (exact for the cubic + quartic Hamiltonian at this order):
        E(n) = E0 + <n|H4|n> + sum_m |<m|H3|n>|^2 / (E_n - E_m)    (closed form below, vectorised; = the brute-force Fock-space sum)
    chi_mj = E(e_m + e_j) - E(e_m) - E(e_j) + E(0) (j != m), chi_mm = E(2 e_m) - 2 E(e_m) + E(0)  [Hz per quantum];
  * thermal jitter (quasi-static per shot: the occupations are frozen during the gate, thermal from shot to shot):
        delta f_m = sum_j chi_mj (n_j - nbar_j),   Cov(delta f_m, delta f_m') = sum_j chi_mj chi_m'j nbar_j (nbar_j + 1)
    (the mean shift sum_j chi_mj nbar_j is absorbed by the in-situ calibration of the beat note, like the static Stark shifts).
Mode order: [axial 0..3 (ascending), x 0..3, y 0..3 (ascending)].
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from torchphys import trap as TR                     # noqa: E402

RT = torch.float64
HBAR, QE, KC, AMU = TR.HBAR, TR.QE, TR.KC, TR.AMU
H_PL = 2 * math.pi * HBAR
GAMMA_BA_493 = 2 * math.pi * 15.1e6                  # Ba+ 6S1/2 - 6P1/2 natural linewidth (rad/s): Doppler limit of the coolant
_PERM3 = list(itertools.permutations(range(3)))
_PERM4 = list(itertools.permutations(range(4)))


def _sym3(a, b, c):
    T = torch.einsum('i,j,k->ijk', a, b, c)
    return sum(T.permute(*p) for p in _PERM3) / 6.0


def _sym4(a, b, c, d):
    T = torch.einsum('i,j,k,l->ijkl', a, b, c, d)
    return sum(T.permute(*p) for p in _PERM4) / 24.0


def radial_modes(z, a, c22, V_rf, Omega, masses_u=TR.MASS_U):
    """transverse (x; y identical) modes of the linear chain: omega (4,), B (4, 4) -- the Hessian of trap.zigzag_lambda."""
    m = torch.as_tensor(masses_u, dtype=RT) * AMU
    zu = z / TR.L_UM
    kap = QE * V_rf ** 2 * 1e12 / (4 * m * Omega ** 2)
    k_ps = 2 * QE * 3 * kap * c22 ** 2 * 1e12
    k_dc = -QE * (a[1] + 3 * a[2] * zu + 6 * a[3] * zu ** 2) * 1e12
    N = z.shape[0]
    dz = (z[:, None] - z[None, :]).abs() + torch.eye(N, dtype=RT)
    C3 = KC * QE ** 2 / dz ** 3 * (1 - torch.eye(N, dtype=RT))
    K = torch.diag(k_ps + k_dc - C3.sum(1)) + C3
    s = 1 / torch.sqrt(m)
    lam, B = torch.linalg.eigh(K * s[:, None] * s[None, :])
    if float(lam[0]) <= 0:
        raise RuntimeError('zigzag: the linear chain is unstable at this RF voltage')
    return torch.sqrt(lam), B, k_ps


def tensors(a, c22, V_rf, Omega, md=None, masses_u=TR.MASS_U, parts=('coul', 'dc')):
    """(omega (12,), L_axial (4 ions, 4), L_radial (4, 4), G3 (12^3), G4 (12^4), md) in J; H3 = sum G3 Q Q Q (ordered sums)."""
    a = torch.as_tensor(a, dtype=RT)
    if md is None:
        md = TR.chain_modes(a, masses_u)
    z, om_z, Lz = md['z'], md['omega'], md['zpf']                                    # zpf: ions x modes, m
    om_r, Br, _ = radial_modes(z, a, c22, V_rf, Omega, masses_u)
    m = torch.as_tensor(masses_u, dtype=RT) * AMU
    Lr = Br / torch.sqrt(m)[:, None] * torch.sqrt(HBAR / (2 * om_r))[None, :]
    om = torch.cat([om_z, om_r, om_r])
    N, M = z.shape[0], 12
    zero4 = torch.zeros(4, dtype=RT)
    vz = lambda row: torch.cat([row, zero4, zero4])
    vx = lambda row: torch.cat([zero4, row, zero4])
    vy = lambda row: torch.cat([zero4, zero4, row])
    G3 = torch.zeros(M, M, M, dtype=RT)
    G4 = torch.zeros(M, M, M, M, dtype=RT)
    if 'coul' in parts:
        k = KC * QE ** 2
        for i in range(N):
            for j in range(i + 1, N):
                d = z[i] - z[j]
                pz, px, py = vz(Lz[i] - Lz[j]), vx(Lr[i] - Lr[j]), vy(Lr[i] - Lr[j])
                c = k / d.abs()
                G3 = G3 + c * (-_sym3(pz, pz, pz) / d ** 3 + 1.5 * (_sym3(pz, px, px) + _sym3(pz, py, py)) / d ** 3)
                G4 = G4 + c / d ** 4 * (_sym4(pz, pz, pz, pz) - 3.0 * (_sym4(pz, pz, px, px) + _sym4(pz, pz, py, py))
                                        + 0.375 * (_sym4(px, px, px, px) + 2.0 * _sym4(px, px, py, py) + _sym4(py, py, py, py)))
    if 'dc' in parts:
        for i in range(N):
            zi = z[i] / TR.L_UM
            u3, u4 = 1e18, 1e24                                                          # V/um^n -> V/m^n
            f_zzz = (6 * a[2] + 24 * a[3] * zi) * u3
            f_zxx = (-3 * a[2] - 12 * a[3] * zi) * u3
            f_zzzz, f_zzxx, f_xxxx, f_xxyy = 24 * a[3] * u4, -12 * a[3] * u4, 9 * a[3] * u4, 3 * a[3] * u4
            lz, lx, ly = vz(Lz[i]), vx(Lr[i]), vy(Lr[i])
            G3 = G3 + QE / 6.0 * (f_zzz * _sym3(lz, lz, lz) + 3.0 * f_zxx * (_sym3(lz, lx, lx) + _sym3(lz, ly, ly)))
            G4 = G4 + QE / 24.0 * (f_zzzz * _sym4(lz, lz, lz, lz) + 6.0 * f_zzxx * (_sym4(lz, lz, lx, lx) + _sym4(lz, lz, ly, ly))
                                   + f_xxxx * (_sym4(lx, lx, lx, lx) + _sym4(ly, ly, ly, ly)) + 6.0 * f_xxyy * _sym4(lx, lx, ly, ly))
    return om, Lz, Lr, G3, G4, md


def energies(n, om, G3, G4):
    """second-order energy (J, without the zero-point constant of the harmonic part) of the occupation vectors n (B, M)."""
    n = torch.as_tensor(n, dtype=RT)
    M = om.shape[0]
    w = HBAR * om                                                                       # (M,)
    E0 = n @ w
    # first order, quartic
    g4d = torch.einsum('aaaa->a', G4)
    g4p = torch.einsum('aabb->ab', G4)
    E1 = (g4d * (6 * n ** 2 + 6 * n + 3)).sum(1)
    t = 2 * n + 1
    off = 1.0 - torch.eye(M, dtype=RT)
    E1 = E1 + 3.0 * torch.einsum('Ba,ab,Bb->B', t, g4p * off, t)                       # sum_{a != b} 3 G4_aabb (2na+1)(2nb+1)
    # second order, cubic
    gbbc = torch.einsum('bbc->bc', G3)                                                  # G3_bbc
    gccc = torch.einsum('ccc->c', G3)
    Bc = 3.0 * torch.einsum('Bb,bc->Bc', t, gbbc * off)                                 # 3 sum_{b != c} G3_bbc (2 nb + 1)
    Ap = (n + 1) * (Bc + 3 * gccc * (n + 1)) ** 2                                       # |A_c^+|^2
    Am = n * (Bc + 3 * gccc * n) ** 2                                                   # |A_c^-|^2
    E2 = ((Am - Ap) / w).sum(1)
    E2 = E2 + (gccc ** 2 * ((n * (n - 1) * (n - 2)) - (n + 1) * (n + 2) * (n + 3)) / (3 * w)).sum(1)
    # (+-2 on a, +-1 on c), a != c: coefficient 3 G3_aac
    fa = {2: (n + 1) * (n + 2), -2: n * (n - 1)}
    gc = {1: n + 1, -1: n}
    acc = 0.0
    for sa in (2, -2):
        for s_c in (1, -1):
            den = -(sa * w[:, None] + s_c * w[None, :])                                 # (a, c)
            acc = acc + torch.einsum('Ba,Bc,ac->B', fa[sa], gc[s_c], 9.0 * gbbc ** 2 * off / den)
    E2 = E2 + acc
    # distinct a, b, c: coefficient 6 G3_abc; ordered sum over all distinct triples / 6
    idx = torch.arange(M)
    dist = ((idx[:, None, None] != idx[None, :, None]) & (idx[:, None, None] != idx[None, None, :]) & (idx[None, :, None] != idx[None, None, :])).to(RT)
    occ = {1: n + 1, -1: n}
    acc = 0.0
    for sa, sb, s_c in itertools.product((1, -1), repeat=3):
        den = -(sa * w[:, None, None] + sb * w[None, :, None] + s_c * w[None, None, :])
        acc = acc + torch.einsum('Ba,Bb,Bc,abc->B', occ[sa], occ[sb], occ[s_c], 36.0 * G3 ** 2 * dist / den) / 6.0
    E2 = E2 + acc
    return E0 + E1 + E2


def kerr_rows(om, G3, G4, rows):
    """chi[rows, :] (len(rows), M) in Hz per quantum."""
    M = om.shape[0]
    eye = torch.eye(M, dtype=RT)
    occ = [torch.zeros(M, dtype=RT)] + [eye[j] for j in range(M)]
    pairs = []
    for m_ in rows:
        for j in range(M):
            pairs.append(eye[m_] + eye[j])                                              # j == m: 2 e_m
    E = energies(torch.stack(occ + pairs), om, G3, G4) / H_PL
    E00, E1_ = E[0], E[1:M + 1]
    Ep = E[M + 1:].reshape(len(rows), M)
    chi = torch.stack([Ep[r] - E1_[m_] - E1_ + E00 for r, m_ in enumerate(rows)])
    for r, m_ in enumerate(rows):                                                       # diagonal: E(2e) - 2E(e) + E(0)
        chi[r, m_] = Ep[r, m_] - 2 * E1_[m_] + E00
    return chi


def radial_nbar(om_r, model='doppler', gamma=GAMMA_BA_493):
    if model == 'doppler':
        return gamma / (2 * om_r)
    return torch.full_like(om_r, float(model))


def kerr_jitter(a, c22, V_rf, Omega, nbar_axial, nbar_radial='doppler', md=None, parts=('coul', 'dc')):
    """dict(cov (4, 4) Hz^2 of the axial-mode frequency jitter, chi (4, 12) Hz/quantum, mean (4,) Hz, omega (12,), nbar (12,))."""
    om, Lz, Lr, G3, G4, md = tensors(a, c22, V_rf, Omega, md=md, parts=parts)
    chi = kerr_rows(om, G3, G4, rows=[0, 1, 2, 3])
    nr = radial_nbar(om[4:8], nbar_radial)
    nb = torch.cat([torch.as_tensor(nbar_axial, dtype=RT), nr, nr])
    var = nb * (nb + 1)
    cov = chi @ torch.diag(var) @ chi.T
    return dict(cov=cov, chi=chi, mean=chi @ nb, omega=om, nbar=nb, md=md)
