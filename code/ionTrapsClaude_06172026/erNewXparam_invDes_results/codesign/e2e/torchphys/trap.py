"""torchphys/trap.py -- differentiable axial-chain frontend (port of GGI trap_frontend.analyze_modes + ez_to_position_noise as used
by ggi_bridge.frontend_case) and the e2e noise models (noise_models.py, calib/rwa_model.py).  E2E5, 2026-10-02.

Equilibrium: Newton on the dimensionless force (no gradient tape), then ONE Newton step with the tape at the converged point, so
d z*/d a = -K^-1 d(grad E)/d a exactly (implicit function theorem; the step's value change is at round-off).  Modes: eigh of the
mass-weighted Hessian (torch.linalg.eigh is differentiable for non-degenerate spectra), GGI sign convention (largest |component|
positive), ZPF z_im = B_im / sqrt(m_i) sqrt(hbar / 2 omega_m).  Position noise: J = K^-1 diag(q), cov = J Ce J^T, Ce = sigma_E^2 11^T
(uniform Ez, one-point quasi-static), phases = dk_z z_qubit.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

RT = torch.float64
AMU = 1.66053906892e-27
QE = 1.602176634e-19
KC = 8987551786.170797
HBAR = 1.0545718176461565e-34
MASS_U = (138.0, 171.0, 171.0, 138.0)
BA, YB = (0, 3), (1, 2)
L_UM = 1e-6


def _grad_hess(z, a, q, kc):
    """energy gradient (N,) and Hessian (N,N) of q phi(z_i) + Coulomb, phi = sum_k a_k (z/L)^k (a in V/um^k, z in m)."""
    zl = z / L_UM
    dphi = (a[0] + 2 * a[1] * zl + 3 * a[2] * zl ** 2 + 4 * a[3] * zl ** 3) / L_UM
    d2phi = (2 * a[1] + 6 * a[2] * zl + 12 * a[3] * zl ** 2) / L_UM ** 2
    dz = z[:, None] - z[None, :]
    N = z.shape[0]
    off = ~torch.eye(N, dtype=torch.bool)
    adz = torch.where(off, dz.abs(), torch.ones_like(dz))
    sgn = torch.sign(dz)
    g = q * dphi - (kc * q * q * torch.where(off, sgn / adz ** 2, torch.zeros_like(dz))).sum(1)
    c3 = torch.where(off, 2 * kc * q * q / adz ** 3, torch.zeros_like(dz))
    K = -c3 + torch.diag(q * d2phi + c3.sum(1))
    return g, K


def chain_modes(a, masses_u=MASS_U):
    """a = [a1..a4] (V/um^k, tensor) -> dict(z (m), K (J/m^2), omega (rad/s), zpf (ions x modes, m), B)."""
    a = torch.as_tensor(a, dtype=RT)
    m = torch.as_tensor(masses_u, dtype=RT) * AMU
    q = QE
    a2 = float(a[1].detach())
    stiff = 2 * QE * a2 / L_UM ** 2
    center = -float(a[0].detach()) / (2 * a2) * L_UM
    ell = (KC * QE ** 2 / stiff) ** (1.0 / 3.0)
    z = torch.as_tensor(center + ell * np.array([-1.5, -0.5, 0.5, 1.5]), dtype=RT)
    ad = a.detach()
    with torch.no_grad():
        for _ in range(100):
            g, K = _grad_hess(z, ad, q, KC)
            step = torch.linalg.solve(K, g)
            z = z - step
            if float(step.abs().max()) < 1e-16 * ell:
                break
        g, _ = _grad_hess(z, ad, q, KC)
        if float((g.abs() * ell / (KC * QE ** 2 / ell)).max()) > 1e-10:
            raise RuntimeError('axial equilibrium not converged')
    z0 = z.detach()
    # two differentiable Newton steps from the converged point (value unchanged to round-off): the Newton map has zero z-Jacobian at
    # its fixed point, so the FIRST and SECOND derivatives of the equilibrium are exact (E2E7: the trap-frequency-noise term needs the
    # derivative of d(f, z)/da; the former single step with a frozen K was exact to first order only)
    g, K = _grad_hess(z0, a, q, KC)
    z1 = z0 - torch.linalg.solve(K, g)
    g1, K1 = _grad_hess(z1, a, q, KC)
    z = z1 - torch.linalg.solve(K1, g1)
    g2, K = _grad_hess(z, a, q, KC)
    sq = torch.sqrt(m)
    Dm = K / sq[:, None] / sq[None, :]
    lam, B = torch.linalg.eigh(Dm)
    if float(lam[0]) <= 0:
        raise RuntimeError('unstable axial chain')
    with torch.no_grad():
        idx = B.abs().argmax(0)
        sgn = torch.sign(B[idx, torch.arange(B.shape[1])])
    B = B * sgn[None, :]
    omega = torch.sqrt(lam)
    zpf = B / sq[:, None] * torch.sqrt(HBAR / (2 * omega))[None, :]
    return dict(z=z, K=K, omega=omega, zpf=zpf, B=B, masses=m)


def qubit_phase_stats(K, sigE2, dk_z, laser_mean, laser_cov, qubits=YB):
    """position covariance of the qubits from uniform-Ez noise and the projected phase mean/cov (GGI _phase_statistics)."""
    N = K.shape[0]
    J = torch.linalg.solve(K, QE * torch.eye(N, dtype=RT))
    u = J @ torch.ones(N, dtype=RT)
    cov = sigE2 * torch.outer(u, u)
    iq = list(qubits)
    dk = torch.as_tensor(dk_z, dtype=RT)
    pc = dk[:, None] * dk[None, :] * cov[np.ix_(iq, iq)]
    return torch.as_tensor(laser_mean, dtype=RT), pc + torch.as_tensor(laser_cov, dtype=RT), cov


# ----------------------------------------------------------------------------------------------- noise models (noise_models.py)
def mode_vectors(zpf, z):
    """v (modes x 4): v_ml = l sum_i zpf_im z_i^(l-1)."""
    P = torch.stack([(l + 1) * z ** l for l in range(4)], dim=1)
    return zpf.T @ P


def heating_rates(Q_si, v, omega, heat):
    quad = torch.einsum('ml,lk,mk->m', v, Q_si, v)
    spec = (omega / heat['omega0']) ** (-heat['alpha_f']) * (heat['Ts'] / heat['T0']) ** heat['beta']
    return heat['A_H'] * spec * QE ** 2 * quad / (2.0 * HBAR ** 2)


def thermal_occupation(omega, gamma, zpf, cool):
    p = (zpf[list(BA), :] ** 2).sum(0)
    W = cool['W0'] * p / cool['pBa_ref']
    return cool['c_min'] * (cool['omega_ref'] / omega) ** 2 + gamma / W, W


def compose(r0, p_se, r_rwa):
    p_rwa = 4.0 * r_rwa / 3.0
    p = 1.0 - (1.0 - p_se) * (1.0 - p_rwa)
    return (1.0 - p) * r0 + 0.75 * p, p


# ----------------------------------------------------------------------------------------------- RWA model (calib/rwa_model.py)
class RWA:
    X_LO, X_HI, F_LO, F_HI, T_LO, T_HI = 0.045, 0.70, 1.6, 4.8, 6.0, 40.0
    X_CLAMP, X_CLAMP_W = 0.30, 0.004

    def __init__(self, table=None):
        if table is None:
            table = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                                 'e2e_fidelity', 'calib', 'rwa_table.json')
        self.tb = json.load(open(table))

    @staticmethod
    def _feat(lx, lf, lT):
        return torch.stack([torch.ones_like(lx), lx, lx ** 2, lf, lf ** 2, lT, lT ** 2, lx * lf, lx * lT, lf * lT])

    def _x_eff(self, x):
        return x - self.X_CLAMP_W * torch.logaddexp(torch.zeros_like(x), (x - self.X_CLAMP) / self.X_CLAMP_W)

    def _poly(self, name, x, f_MHz, T_us):
        fit = self.tb['fits'][name]
        c = torch.as_tensor(fit['coef'], dtype=RT)
        x = self._x_eff(x)
        f_c = torch.clamp(f_MHz, self.F_LO, self.F_HI)
        T_c = torch.clamp(T_us, self.T_LO, self.T_HI)
        extra = 0.0
        if c.shape[0] == 11:
            extra = c[10] * torch.log1p(-(x / fit['x_s']) ** 2)
            c = c[:10]
        lf, lT = torch.log(f_c / 3.175), torch.log(T_c / 16.0)
        if float(x) >= self.X_LO:
            return self._feat(torch.log(x), lf, lT) @ c + extra
        lx0 = torch.log(torch.as_tensor(self.X_LO, dtype=RT))
        v0 = self._feat(lx0, lf, lT) @ c
        slope = c[1] + 2 * c[2] * lx0 + c[7] * lf + c[8] * lT
        return v0 + slope * (torch.log(x) - lx0) + extra

    def _wall(self, calib, x, f_MHz):
        xw0, xw1, lsig, lell, q, lsat = self.tb['fits'][f'wall_{calib}']['p']
        sig = math.exp(lsig)
        xw = xw0 + xw1 * torch.log(torch.clamp(f_MHz, self.F_LO, self.F_HI) / 3.175)
        sp = sig * torch.logaddexp(torch.zeros_like(x), (x - xw) / sig)
        return math.exp(lsat) * (-torch.expm1(-(sp / math.exp(lell)) ** q))

    def eta_policy(self, D, T, tr, magnus_area_fn):
        area = magnus_area_fn(2 * math.pi / (T - tr), T, tr)[0]
        return torch.sqrt((math.pi / 4) / (2 * area.abs())) / D

    def error(self, D, omega_g, T, tau_r, eta, nbar, magnus_area_fn, calib='amp_det'):
        x = D / omega_g
        f_MHz = omega_g / (2 * math.pi) / 1e6
        T_us = T * 1e6
        core = torch.exp(self._poly(f'lnr_{calib}', x, f_MHz, T_us))
        rho = torch.exp(self._poly(f'lnrho_{calib}', x, f_MHz, T_us))
        core = core * torch.clamp(1.0 + (rho - 1.0) * (nbar - 0.093) / (0.5 - 0.093), min=0.0)
        ep = self.tb['eta_power'][calib]
        p = ep['p_lo'] + (ep['p_hi'] - ep['p_lo']) * 0.5 * (1.0 + torch.tanh((self._x_eff(x) - ep['x0']) / ep['w']))
        core = core * (eta.abs() / self.eta_policy(D, T, tau_r, magnus_area_fn)) ** p
        return core + self._wall(calib, x, f_MHz)

    def drive_scale(self, D, omega_g, T, calib='amp_det'):
        return torch.exp(self._poly(f'lns_{calib}', D / omega_g, omega_g / (2 * math.pi) / 1e6, T * 1e6))


# ----------------------------------------------------------------------------------------------- E2E7: shared DC-noise responses, zigzag
def chain_response(md, a, qubits=YB):
    """d(mode frequencies / 2 pi [Hz], qubit z [m]) / d(a1, a2): (M, 2), (2, 2).  Differentiable (create_graph) through the implicit
    equilibrium and eigh when a carries a graph, so the trap-frequency-fluctuation average keeps an exact design gradient; otherwise
    (scans, certification inputs) evaluated on a detached copy."""
    graph = bool(a.requires_grad) and torch.is_grad_enabled()
    with torch.enable_grad():
        if not graph:
            a = a.detach().clone().requires_grad_(True)
            md = chain_modes(a)
        f = md['omega'] / (2 * math.pi)
        zq = md['z'][list(qubits)]
        rows = []
        for y in list(f) + list(zq):
            g = torch.autograd.grad(y, a, retain_graph=True, create_graph=graph, allow_unused=True)[0]
            rows.append(torch.zeros(4, dtype=RT) if g is None else g)
        J = torch.stack(rows)[:, :2]
        if not graph:
            J = J.detach()
    return J[:f.shape[0]], J[f.shape[0]:]


def zigzag_lambda(z, a, c22, V_rf, Omega, masses_u=MASS_U):
    """lowest transverse eigenvalue (rad^2/s^2) of the linear chain (x = y by C4): pseudopotential (~1/m) + DC radial defocusing
    -e (a2 + 3 a3 z + 6 a4 z^2) (Laplace, z in um) + Coulomb.  c22 = C22 / 3963.33 (RF quadrupole per volt, um^-2)."""
    m = torch.as_tensor(masses_u, dtype=RT) * AMU
    zu = z / L_UM
    kap = QE * V_rf ** 2 * 1e12 / (4 * m * Omega ** 2)
    k_ps = 2 * QE * 3 * kap * c22 ** 2 * 1e12
    k_dc = -QE * (a[1] + 3 * a[2] * zu + 6 * a[3] * zu ** 2) * 1e12
    N = z.shape[0]
    dz = (z[:, None] - z[None, :]).abs() + torch.eye(N, dtype=RT)
    C3 = KC * QE ** 2 / dz ** 3 * (1 - torch.eye(N, dtype=RT))
    K = torch.diag(k_ps + k_dc - C3.sum(1)) + C3
    s = 1 / torch.sqrt(m)
    return torch.linalg.eigvalsh(K * s[:, None] * s[None, :])[0]


def mathieu_q(V_rf, c22, Omega, mass_u):
    return 2 * QE * V_rf * math.sqrt(3) * c22 * 1e12 / (mass_u * AMU * Omega ** 2)
