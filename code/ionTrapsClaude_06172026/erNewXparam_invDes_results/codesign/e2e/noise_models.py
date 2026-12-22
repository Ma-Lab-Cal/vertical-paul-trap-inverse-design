"""noise_models.py -- E2E3 physics models that turn the BEM surface-noise tensor Q, the axial chain and the gate controls into
the GGI inputs that were constants before (2026-09-30; proposal OBJECTIVE_REVISION_PROPOSAL_09292026.pdf, section 3).

Pure numpy, importable from the driver python and from the GGI venv (ggi_bridge2.py).  SI units throughout unless stated.

Surface heating (Chu et al., NJP 28 064505 (2026); Low, Herskind, Chuang PRA 84 053425): independent patch potentials with
spectral density S_phi(omega) xi^2 per unit area; with the BEM reciprocity vectors lambda_lj (response of the on-axis Taylor
coefficient of order l to a unit potential on panel j) the force PSD on the mass-weighted mode coordinate is
    S_F,m = S_phi xi^2 u_m^T Q u_m,   Q_ll' = sum_j lambda_lj lambda_l'j / A_j,   u_ml = -e l sum_i b_im z_i^(l-1) / sqrt(m_i)
and Gamma_m = S_F,m / (4 hbar omega_m).  With b_im / sqrt(m_i) = zpf_im sqrt(2 omega_m / hbar):
    Gamma_m = A_H (omega_m/omega_0)^-alpha_f (T_s/T_0)^beta  e^2 v_m^T Q v_m / (2 hbar^2),   v_ml = l sum_i zpf_im z_i^(l-1)
A_H = S_phi(omega_0) xi^2 (V^2 m^2 s) is the one undesignable amplitude (anchor A: Gamma_gate(seed) = 100 /s).

Thermal occupation (sympathetic resolved-sideband cooling on the Ba ions):
    nbar_m = c_min (omega_ref/omega_m)^2 + Gamma_m / W_m,   W_m = W0 p_Ba,m / p_Ba,ref,   p_Ba,m = sum_{i in Ba} zpf_im^2
(p_Ba,m is proportional to the coolant Lamb-Dicke factor eta_Ba,m^2 for any fixed cooling k-vector.)

Spontaneous emission (Raman scattering during the MS pulse, rate proportional to the two-photon drive):
    p_SE = kappa_SE * s D * (T - tau_r)      (drive area of the sin^2-ramped pulse with the PHYSICAL drive s D, s = rwa_drive_scale
                                              from the RWA calibration; kappa_SE anchored so that p_SE(seed) = 0.002)

RWA breakdown: rwa_error(...) from the one-off full bichromatic calibration (e2e_fidelity/calib/rwa_model.py, rwa_table.json).

Composition (independent global depolarisers after the GGI channel, exact for depolarisers; GGI run with p_SE = 0):
    r = 1 - [ (1 - p) (1 - r0) + p/4 ] ... = (1 - p) r0 + 3 p / 4,   p = 1 - (1 - p_SE)(1 - p_RWA),   p_RWA = 4 r_RWA / 3.
"""
from __future__ import annotations

import json
import os

import numpy as np

QE = 1.602176634e-19
HBAR = 1.0545718176461565e-34
TWO_PI = 2.0 * np.pi
HERE = os.path.dirname(os.path.abspath(__file__))
E2E_ROOT = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'e2e_fidelity')
CALIB = os.path.join(E2E_ROOT, 'calib')
BA = (0, 3)                                            # Ba-Yb-Yb-Ba: coolant ions
YB = (1, 2)                                            # qubits

DEFAULT_NOISE = dict(
    heat=dict(model='surface', A_H=None, alpha_f=1.0, omega0=TWO_PI * 1e6, beta=0.0, Ts=300.0, T0=300.0),
    cool=dict(model='sideband', c_min=None, W0=None, omega_ref=None, pBa_ref=None),
    se=dict(kappa=None, tau_r=1.5e-6),
    rwa=dict(enabled=True),
)


def q_code_to_si(Q_code):
    """BEM Q (code units: C_(l,0) in V/um^l per V, panel area in mm^2) -> SI (1/m^(l+l') per m^2)."""
    Q = np.asarray(Q_code, float).reshape(4, 4)
    l = np.arange(1, 5)
    return Q * 10.0 ** (6 * (l[:, None] + l[None, :]) + 6)


def dqsi_dqcode():
    l = np.arange(1, 5)
    return 10.0 ** (6 * (l[:, None] + l[None, :]) + 6)


def mode_vectors(zpf_z_m, positions_m):
    """v (modes x 4): v_ml = l sum_i zpf_im z_i^(l-1)  [m^l]; zpf_z_m is (ions x modes) as returned by the GGI frontend."""
    Z = np.asarray(zpf_z_m, float)
    z = np.asarray(positions_m, float).ravel()
    P = np.stack([(l + 1) * z ** l for l in range(4)], axis=1)          # (ions, 4): l z^(l-1)
    return Z.T @ P


def heating_rates(Q_si, v, omega, heat):
    """Gamma_m (1/s) for every mode; heat = dict(A_H, alpha_f, omega0, beta, Ts, T0)."""
    v = np.asarray(v, float)
    omega = np.asarray(omega, float)
    quad = np.einsum('ml,lk,mk->m', v, np.asarray(Q_si, float), v)
    spec = (omega / heat['omega0']) ** (-heat['alpha_f']) * (heat['Ts'] / heat['T0']) ** heat['beta']
    return heat['A_H'] * spec * QE ** 2 * quad / (2.0 * HBAR ** 2)


def heating_unit_coeffs(v, omega, heat):
    """Gamma_m = sum_ll' Q_si[l,l'] * K_m[l,l'] -> K_m (modes x 4 x 4), so dGamma_m/dQ_si = K_m."""
    v = np.asarray(v, float)
    spec = (np.asarray(omega, float) / heat['omega0']) ** (-heat['alpha_f']) * (heat['Ts'] / heat['T0']) ** heat['beta']
    return heat['A_H'] * (spec * QE ** 2 / (2.0 * HBAR ** 2))[:, None, None] * np.einsum('ml,mk->mlk', v, v)


def ba_participation(zpf_z_m):
    Z = np.asarray(zpf_z_m, float)
    return (Z[list(BA), :] ** 2).sum(0)                                   # (modes,)


def thermal_occupation(omega, gamma, zpf_z_m, cool):
    """nbar_m: sideband limit + heating / cooling rate (sympathetic resolved-sideband cooling on the Ba ions)."""
    omega = np.asarray(omega, float)
    p = ba_participation(zpf_z_m)
    W = cool['W0'] * p / cool['pBa_ref']
    return cool['c_min'] * (cool['omega_ref'] / omega) ** 2 + np.asarray(gamma, float) / W, W


def se_probability(D, T, se):
    return float(se['kappa']) * float(D) * (float(T) - float(se['tau_r']))


_RWA = None


def _rwa_model():
    global _RWA
    if _RWA is None:
        import importlib.util
        p = os.path.join(CALIB, 'rwa_model.py')
        if not os.path.exists(p):
            raise FileNotFoundError('RWA calibration missing: ' + p)
        spec = importlib.util.spec_from_file_location('rwa_model_e2e3', p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RWA = mod
    return _RWA


def rwa_error(D, omega_g, T, tau_r, eta_g, nbar_g, calib='amp_det'):
    return float(_rwa_model().rwa_error(D, omega_g, T, tau_r=tau_r, eta=eta_g, nbar=nbar_g, calib=calib))


def rwa_drive_scale(D, omega_g, T, tau_r, calib='amp_det'):
    """physical (in-situ calibrated) drive / GGI RWA-policy drive: the off-resonant carrier dresses the force (J1(4 s x) = 2 x)."""
    return float(_rwa_model().rwa_drive_scale(D, omega_g, T, tau_r=tau_r, calib=calib))


def compose(r0, p_se, r_rwa):
    """r of the GGI channel (r0, no SE) followed by the SE and RWA depolarisers; returns r, p_total."""
    p_rwa = 4.0 * r_rwa / 3.0
    p = 1.0 - (1.0 - p_se) * (1.0 - p_rwa)
    return (1.0 - p) * r0 + 0.75 * p, p


def fit_cooling(omega, gamma, zpf_z_m, nbar_target, gate=1, omega_ref=None):
    """(c_min, W0) such that the gate mode reproduces nbar_target[gate] exactly and the other modes as closely as possible
    (least squares in log nbar).  W0 is the cooling rate of the reference mode = the gate mode."""
    omega = np.asarray(omega, float)
    gamma = np.asarray(gamma, float)
    nt = np.asarray(nbar_target, float)
    p = ba_participation(zpf_z_m)
    omega_ref = float(omega[gate]) if omega_ref is None else float(omega_ref)
    pref = float(p[gate])
    others = [m for m in range(len(omega)) if m != gate]

    def model(c):
        W0 = gamma[gate] / max(nt[gate] - c * (omega_ref / omega[gate]) ** 2, 1e-300)
        W = W0 * p / pref
        return c * (omega_ref / omega) ** 2 + gamma / W, W0

    cs = np.linspace(0.0, nt[gate] * (1 - 1e-9) / (omega_ref / omega[gate]) ** 2, 4001)[:-1]
    cost = [float(np.sum((np.log(model(c)[0][others]) - np.log(nt[others])) ** 2)) for c in cs]
    k = int(np.argmin(cost))
    c = float(cs[k])
    nb, W0 = model(c)
    return dict(c_min=c, W0=float(W0), omega_ref=omega_ref, pBa_ref=pref, nbar_fit=nb.tolist(), nbar_target=nt.tolist(),
                cost=float(cost[k]), at_boundary=bool(k in (0, len(cs) - 1)))


def load_calib(name):
    p = os.path.join(CALIB, name)
    return json.load(open(p)) if os.path.exists(p) else None
