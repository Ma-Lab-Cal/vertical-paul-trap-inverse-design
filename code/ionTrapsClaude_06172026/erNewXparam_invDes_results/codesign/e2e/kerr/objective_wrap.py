"""objective_wrap.py -- objective v5 (2026-10-22, user: "rerun just the 12K with the revised Pino-style wrapped gate"): the E2E objective
for the Pino / Quantinuum WRAPPED Molmer-Sorensen gate (quarter-turn wrapper - MS - inverse wrapper, all from the same beams; Pino et al.
Nature 592, 209 (2021); Lee, J. Opt. B 7, S371 (2005)).  With the wrappers a spin phase that is constant over the gate window cancels
exactly, so the bare-gate quasi-static position (r_pos) and laser-phase (r_laser) channels of objective v4 are replaced by in-gate
filter-function integrals, and the wrapper pulses add their own errors (WRAPPER_REPORT_2026-10-21, section 3).

  r_pos     = 0.8 int_f0^f_hi [S_E,el(f) + S_E,surf(f)] g(f)^2 W(f; T) df  (+ electrode field lines)  + r_vib (trap vibration vs the beams,
                S_phi = dk^2 S_x, report E section 6.2)
                S_E,el   = sum_e c_e^2 S_V(f): c_e = axial field at the ion per volt on DC channel e (all 11 channels, as the v4 electrode
                           heating); S_V(f) = (S_w + S_1k (1 kHz / f)) |H(f)|^2, H = order-n Butterworth low pass at f_c (drive electronics)
                S_E,surf = s_surf A_H Q_00 (2 pi f / omega_0)^-alpha (Ts / T0)^beta: the heating model's uniform-field surface PSD (the same
                           A_H, Q tensor and exponent as r_heat) extrapolated down from MHz; alpha_low (optional) replaces alpha below f_alpha
                g(f)     = mean over the qubits of dk_j z_j(omega) per V/m, z(omega) = (K - omega^2 M)^-1 q 1 (axial chain response)
  r_laser   = 0.8 int S_phi,L(f) W(f; T) df + 0.8 sum_k phi_k^2 W(f_k; T)  (in-gate common Raman phase: path random walk with acoustic
                roll-off, offset-reference pedestal, laser FM x path mismatch, white floor, lines; report E section 6.1)
              + 0.4 S_phi,L(f_mu) Omega^2 (T - 1.25 tau)  (off-resonant carrier excitation by phase noise at the tone offset mu = beat note;
                Omega = 2 s D, the carrier Rabi frequency per tone); the spectrum is rescaled so that the total equals anchor.r at the
                reference gate (the collaborator's integrated laser-phase number)
  r_wrap    = r_wrap_se + r_wrap_dw + r_wrap_leak + r_wrap_cal
                r_wrap_se   0.75 (pi / 4) kappa_eff: two quarter turns on both ions at the MS Raman detuning (kappa_eff = kappa / rho)
                r_wrap_dw   0.4 (pi / 2)^2 sum_jm eta_jm^4 nbar_m (nbar_m + 1): thermal spread of the wrapper rotation angle
                r_wrap_leak 0.8 x 2 sum_jm (eta_jm Om_c / 2)^2 |int g e^{i omega_m t} dt|^2 (2 nbar_m + 1): carrier -> sideband leakage of
                            the shaped (sin^2, mean Rabi frequency Om_c, Om_c t_w = pi / 2) or square wrapper of duration t_w
                r_wrap_cal  constant (wrapper calibration / intensity error; design independent, 0 by default)
W(f; T): exact two-qubit + gate-mode simulation of the wrapped gate with finite wrappers (e2e_fidelity/WRAPPED12K_2026-10-22/scripts/
ff_table.py), tabulated on x = f T for T = 10-40 us: log-x interpolation at each tabulated T, linear in T at fixed x (the MS structure
scales with f T), W ~ x^2 below the grid.  One-sided PSDs; W = 1 is a static offset in the bare gate (v4 convention).
Unchanged from v4: r_spec (incl. two-phonon sidebands), r_freq, r_heat, r_dw, r_kerr, r_stray, r_se, r_rwa (frequency-type noise has the
same filter in the bare and the wrapped gate: report 10/21).  The v4 quasi-static r_pos / r_laser are still evaluated (no gradient) and
reported as r_pos_bare / r_laser_bare; the joint diagnostic r_joint and its GGI cross-check stay the bare-gate (v4) ones.

Install: import objective_wrap as OW; OW.install(spectra=<json path | dict>) -> objective_lin.build3L := the v5 build3 (call before
e2e16_driver installs its bias wrapper).  objective_lin.py is not modified (asserted source replacements at runtime).
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import sys
import textwrap

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import objective_lin as OL                                                       # noqa: E402

TR = OL.TR
RT = torch.float64
WDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'e2e_fidelity', 'WRAPPED12K_2026-10-22')
TABLE = os.environ.get('E2E_WRAP_TABLE', os.path.join(WDIR, 'out', 'ff_table.json'))
SPECTRA = os.environ.get('E2E_WRAP_SPECTRA', os.path.join(WDIR, 'noise_spectra_v5.json'))
VERSION = 'E2E17 v5 (v4 + Pino-style wrapped MS: in-gate filter-function r_pos / r_laser, wrapper SE / DW / leakage)'
METRIC_KEYS = ('r_pos_el', 'r_pos_surf', 'r_pos_vib', 'r_laser_slow', 'r_laser_fast', 'f_mu_Hz', 'Omega_rad_s', 'r_wrap', 'r_wrap_se', 'r_wrap_dw', 'r_wrap_leak', 'r_pos_bare', 'r_laser_bare', 'sigE_gate_el_Vpm',
               'sigE_gate_surf_Vpm', 'g0_rad_per_Vpm', 'sum_c10sq')
CFG = {}
TAB = {}
F_GRID = None


def _f_grid(f_lo, f_hi, n):
    return torch.logspace(math.log10(f_lo), math.log10(f_hi), n, dtype=RT)


def load(spectra=None, table=None):
    """read the spectra configuration (dict or json path) and the filter-function table."""
    global F_GRID
    sp = spectra if spectra is not None else SPECTRA
    if isinstance(sp, str):
        cfg = json.load(open(sp))
        cfg['_path'] = sp
    else:
        cfg = copy.deepcopy(sp)
    CFG.clear()
    CFG.update(cfg)
    path = table or CFG.get('table') or TABLE
    d = json.load(open(path))
    key = CFG.get('wrapper_table', 'W_tw2')
    TAB.clear()
    TAB.update(T=torch.tensor(d['T_us'], dtype=RT) * 1e-6, lx=torch.log(torch.tensor(d['x'], dtype=RT)),
               W=torch.tensor(d[key], dtype=RT), key=key, path=path, tw_us=d.get('tw_us'), tau_us=d.get('tau_us'),
               md5=hashlib.md5(open(path, 'rb').read()).hexdigest())
    g = CFG.get('grid', {})
    F_GRID = _f_grid(float(g.get('f_lo', 10.0)), float(g.get('f_hi', 8e5)), int(g.get('n', 600)))
    las = CFG.get('laser', {})
    CFG['_laser_scale'] = 1.0
    an = las.get('anchor')
    if an is not None:                                      # total laser error (slow + fast) at the reference gate = an['r']
        with torch.no_grad():
            Tr, tr = float(an['T_us']) * 1e-6, float(an['tau_us']) * 1e-6
            slow = float(laser_r(torch.tensor(Tr, dtype=RT), scale=1.0))
            fast = float(laser_fast_r(float(an['f_mu_Hz']), float(an['Omega_rad_s']), Tr, tr, scale=1.0))
        CFG['_laser_scale'] = float(an['r']) / max(slow + fast, 1e-300)
        CFG['_anchor_raw'] = dict(slow=slow, fast=fast)
    elif las.get('anchor_r') is not None:                   # legacy: slow part only at anchor_T_us
        with torch.no_grad():
            raw = laser_r(torch.tensor(float(las.get('anchor_T_us', 25.0)) * 1e-6, dtype=RT), scale=1.0)
        CFG['_laser_scale'] = float(las['anchor_r']) / max(float(raw), 1e-300)
    return CFG


def W_of(f, T):
    """W(f; T) on the frequency grid f (tensor, Hz) at gate duration T (tensor scalar, s); differentiable in T."""
    Tk, lx, Wk = TAB['T'], TAB['lx'], TAB['W']
    T = torch.as_tensor(T, dtype=RT)
    Tq = torch.clamp(T, float(Tk[0]), float(Tk[-1]))
    k = int(torch.clamp(torch.searchsorted(Tk, Tq.detach().reshape(1)), 1, len(Tk) - 1))
    wT = (Tq - Tk[k - 1]) / (Tk[k] - Tk[k - 1])
    lxq = torch.log(f * T)
    n = lx.shape[0]
    i = torch.clamp(torch.searchsorted(lx, lxq.detach()), 1, n - 1)
    wx = torch.clamp((lxq - lx[i - 1]) / (lx[i] - lx[i - 1]), max=1.0)
    lo = lxq < lx[0]

    def row(r):
        w = Wk[r]
        val = w[i - 1] * (1 - wx) + w[i] * wx
        return torch.where(lo, w[0] * torch.exp(2 * (lxq - lx[0])), val)          # W ~ x^2 below the grid
    return (1 - wT) * row(k - 1) + wT * row(k)


def _trapz_log(y, f):
    lf = torch.log(f)
    yf = y * f
    return torch.sum(0.5 * (yf[1:] + yf[:-1]) * (lf[1:] - lf[:-1]))


def laser_S(f):
    """common Raman relative-phase PSD (single-sided, rad^2/Hz), report E section 6.1: random-walk path noise with an acoustic roll-off,
    offset-reference pedestal (1/f below f_flicker, flat to f_bw, f^-2 above), laser FM x path mismatch, white floors (DDS); before the
    anchor scale.  Legacy keys h0 / h_m1 / h_m2 / bumps are also accepted."""
    las = CFG.get('laser', {})
    S = float(las.get('h0', 0.0)) + float(las.get('h_m1', 0.0)) / f + float(las.get('h_m2', 0.0)) / f ** 2
    for fb, sb, Sb in las.get('bumps', []):
        S = S + float(Sb) * torch.exp(-0.5 * ((f - float(fb)) / float(sb)) ** 2)
    pa = las.get('path')
    if pa:
        S = S + float(pa['h_m2']) / f ** 2 / (1 + (f / float(pa['f_ac_Hz'])) ** 2)
    pe = las.get('pedestal')
    if pe:
        S0, ffl, fbw = float(pe['S_flat']), float(pe.get('f_flicker_Hz', 0.0)), float(pe['f_bw_Hz'])
        S = S + S0 * torch.where(f < ffl, ffl / f, torch.where(f > fbw, (fbw / f) ** 2, torch.ones_like(f)))
    fm = las.get('fm_delay')
    if fm:
        td = float(fm['dL_m']) / 299792458.0
        S = S + 4 * torch.sin(math.pi * f * td) ** 2 * float(fm['S_nu_Hz2_per_Hz']) / f ** 2
    S = S + float(las.get('white', 0.0))
    return S


def laser_lines_r(T):
    """discrete common-phase lines (f, rms rad): 0.8 sum phi_k^2 W(f_k; T)."""
    ln = CFG.get('laser', {}).get('lines', [])
    if not ln:
        return torch.zeros((), dtype=RT)
    fk = torch.tensor([float(a) for a, _ in ln], dtype=RT)
    pk = torch.tensor([float(b) for _, b in ln], dtype=RT)
    return 0.8 * (pk ** 2 * W_of(fk, T)).sum()


def laser_r(T, scale=None):
    """in-gate (slow) laser term: 0.8 int S W df + lines."""
    f = F_GRID
    sc = CFG.get('_laser_scale', 1.0) if scale is None else scale
    return sc * (0.8 * _trapz_log(laser_S(f) * W_of(f, T), f) + laser_lines_r(T))


def laser_fast_r(f_mu, drive, T, tau, scale=None):
    """off-resonant carrier excitation by phase noise at the carrier-sideband offset f_mu (Semenin 2026; Nakav 2023; report E):
    r = 0.4 S_phi(f_mu) int Omega(t)^2 dt, Omega = carrier Rabi frequency per tone (rad/s; golden rule: each tone's noise sideband at
    mu drives the carrier at Omega^2 S_phi / 8, two tones, two ions, r = 0.8 p); sin^2 ramps: int = Omega^2 (T - 1.25 tau)."""
    if not CFG.get('laser', {}).get('fast', True):
        return torch.zeros((), dtype=RT)
    sc = CFG.get('_laser_scale', 1.0) if scale is None else scale
    S = laser_S(torch.as_tensor(f_mu, dtype=RT).reshape(1))[0]
    return sc * 0.4 * S * drive ** 2 * (T - 1.25 * tau)


def vibration_r(T, dk):
    """trap vibration relative to the beams along dk (report E section 6.2): S_phi = dk^2 S_x; lines (amplitude x_k) + broadband."""
    vb = CFG.get('vibration')
    if not vb:
        return torch.zeros((), dtype=RT)
    f = F_GRID
    nm2 = 1e-18
    A100, a, Ahf, fhf = float(vb.get('A100_nm', 0.0)), float(vb.get('a', 2.0)), float(vb.get('A_hf_nm', 0.0)), float(vb.get('f_hf_Hz', 2e4))
    Sx = A100 ** 2 * torch.where(f < 100.0, torch.ones_like(f), (100.0 / f) ** (2 * a)) + Ahf ** 2 * (f < fhf).to(RT)
    r = 0.8 * dk ** 2 * nm2 * _trapz_log(Sx * W_of(f, T), f)
    ln = vb.get('lines', [])
    if ln:
        fk = torch.tensor([float(x) for x, _ in ln], dtype=RT)
        xk = torch.tensor([float(y) for _, y in ln], dtype=RT)
        r = r + 0.8 * dk ** 2 * nm2 * (xk ** 2 / 2 * W_of(fk, T)).sum()
    return r


def electrode_SV(f):
    el = CFG.get('electrode', {})
    S = float(el.get('white_V_rtHz', 0.0)) ** 2 + float(el.get('flicker_V_rtHz_at_1kHz', 0.0)) ** 2 * (1e3 / f)
    fc = el.get('fc_Hz')
    if fc:
        S = S / (1 + (f / float(fc)) ** (2 * int(el.get('order', 2))))
    return S


def surface_SE(f, Q_si, heat):
    su = CFG.get('surface', {})
    if not su.get('enabled', True) or 'A_H' not in heat:
        return torch.zeros_like(f)
    al = float(heat['alpha_f'])
    spec = (2 * math.pi * f / heat['omega0']) ** (-al) * (heat['Ts'] / heat['T0']) ** heat['beta']
    if su.get('alpha_low') is not None:                    # a different exponent below f_alpha (continuous at f_alpha)
        fa = float(su.get('f_alpha_Hz', 1e5))
        a2 = float(su['alpha_low'])
        spec_a = (2 * math.pi * fa / heat['omega0']) ** (-al) * (heat['Ts'] / heat['T0']) ** heat['beta']
        spec = torch.where(f < fa, spec_a * (f / fa) ** (-a2), spec)
    return float(su.get('scale', 1.0)) * heat['A_H'] * Q_si[0, 0] * spec


def chain_g2(md, dkz, f, qubits=(1, 2)):
    """|g(f)|^2: common-mode spin phase per V/m of uniform axial field at frequency f (rad^2 per (V/m)^2); and g(0)."""
    K = md['K']
    M = torch.diag(md['masses'])
    b = TR.QE * torch.ones(K.shape[0], 1, dtype=RT)
    w2 = (2 * math.pi * f) ** 2
    A = K[None, :, :] - w2[:, None, None] * M[None, :, :]
    z = torch.linalg.solve(A, b.expand(f.shape[0], -1, -1))[..., 0]                 # (F, ions) m per V/m
    g = (dkz[None, :] * z[:, list(qubits)]).mean(1)
    z0 = torch.linalg.solve(K, b)[:, 0]
    g0 = (dkz * z0[list(qubits)]).mean()
    return g ** 2, g0


def wrapped_terms(md, c_el, Q_si, noise, Tt, taut, dkz, o_spec):
    """the v5 channels (torch, differentiable): r_pos (in-gate field noise), r_laser (in-gate Raman phase), wrapper extras."""
    if c_el is None:
        raise RuntimeError('objective v5 (wrapped) needs objective_version 4 (electrode couplings c_el)')
    f = F_GRID
    fc = md['omega'][0] / (2 * math.pi)                                             # field noise at the mode frequencies = heating
    mask = (f < 0.5 * fc.detach()).to(RT)
    g2, g0 = chain_g2(md, dkz, f)
    W = W_of(f, Tt)
    c10 = c_el[0]                                                                   # axial field per volt (V/m per V), 11 channels
    sumc2 = (c10 ** 2).sum()
    S_el = sumc2 * electrode_SV(f) * mask
    S_su = surface_SE(f, Q_si, noise['heat']) * mask
    r_el = 0.8 * _trapz_log(S_el * g2 * W, f)
    el_lines = CFG.get('electrode', {}).get('lines_Vpm', [])            # discrete field lines (f, rms V/m) at the ion
    if el_lines:
        fk = torch.tensor([float(a) for a, _ in el_lines], dtype=RT)
        Ek = torch.tensor([float(b) for _, b in el_lines], dtype=RT)
        g2k, _ = chain_g2(md, dkz, fk)
        r_el = r_el + 0.8 * (Ek ** 2 * g2k * W_of(fk, Tt)).sum()
    r_su = 0.8 * _trapz_log(S_su * g2 * W, f)
    r_vib = vibration_r(Tt, dkz.abs().mean())
    r_las_slow = laser_r(Tt)
    f_mu = o_spec['controls']['beatnote']                               # carrier - tone offset mu (detuning = mode - beat note)
    drive = 2 * o_spec['s_drive'] * o_spec['D']                          # carrier Rabi frequency per tone: the force is D eta, D = Omega / 2
    r_las_fast = laser_fast_r(f_mu, drive, Tt, taut)
    r_las = r_las_slow + r_las_fast
    # ---- wrapper extras
    wc = CFG.get('wrapper', {})
    eta, nbar, om = o_spec['eta'], o_spec['nbar'], o_spec['omega']
    r_se_w = 0.75 * (math.pi / 4) * o_spec['kappa_eff'] if wc.get('se', True) else torch.zeros((), dtype=RT)
    r_dw_w = 0.4 * (math.pi / 2) ** 2 * (eta ** 4 * (nbar * (nbar + 1))[None, :]).sum()
    tw = float(wc.get('t_w_us', 2.0)) * 1e-6
    Omc = (math.pi / 2) / tw

    def J(w):
        return tw * torch.exp(1j * w * tw / 2) * torch.sinc(w * tw / (2 * math.pi))
    if wc.get('shape', 'sin2') == 'sin2':
        Ig = J(om) - 0.5 * J(om + 2 * math.pi / tw) - 0.5 * J(om - 2 * math.pi / tw)
    else:
        Ig = J(om)
    p_leak = 2 * ((eta * Omc / 2) ** 2 * (Ig.abs() ** 2 * (2 * nbar + 1))[None, :]).sum()
    r_leak = 0.8 * p_leak
    r_cal = torch.as_tensor(float(wc.get('r_cal', 0.0)), dtype=RT)
    r_wrap = r_se_w + r_dw_w + r_leak + r_cal
    with torch.no_grad():
        band = (f >= 1e3).to(RT)
        sig_el = torch.sqrt(_trapz_log(S_el * band, f))
        sig_su = torch.sqrt(_trapz_log(S_su * band, f))
    lin = dict(r_pos_el=r_el, r_pos_surf=r_su, r_pos_vib=r_vib, r_laser_slow=r_las_slow, r_laser_fast=r_las_fast,
               f_mu_Hz=torch.as_tensor(f_mu, dtype=RT).detach(), Omega_rad_s=torch.as_tensor(drive).detach(), r_wrap=r_wrap, r_wrap_se=r_se_w, r_wrap_dw=r_dw_w, r_wrap_leak=r_leak, r_wrap_cal=r_cal,
               sigE_gate_el_Vpm=sig_el, sigE_gate_surf_Vpm=sig_su, g0_rad_per_Vpm=g0.detach().abs(), sum_c10sq=sumc2.detach())
    return dict(r_pos=r_el + r_su + r_vib, r_laser=r_las, r_wrap=r_wrap, lin=lin)


# ------------------------------------------------------------------- objective_lin.linear_channels with the v5 channels
_LC_REP = [
    ("    res['pos'] = run((), cov=torch.outer(dkz, dkz) * Cz)['r0'] - r_spec\n"
     "    res['laser'] = run(('laser',))['r0'] - r_spec\n",
     "    _W5 = WRAPPED_TERMS(md, c_el if v4 else None, Q_si, noise, Tt, taut, dkz, o_spec)             # v5: wrapped MS gate\n"
     "    res['pos'] = _W5['r_pos']\n"
     "    res['laser'] = _W5['r_laser']\n"),
    ("    r_lin = r_spec_tot + sum(res.values()) + r_se + r_rwa\n",
     "    r_lin = r_spec_tot + sum(res.values()) + r_se + r_rwa + _W5['r_wrap']\n"),
    ("        diag['r_heat_alone'] = float(run(('heat',))['r0'] - r_spec)\n",
     "        diag['r_heat_alone'] = float(run(('heat',))['r0'] - r_spec)\n"
     "        diag['r_pos_bare'] = float(run((), cov=torch.outer(dkz, dkz) * Cz)['r0'] - r_spec)      # v4 (bare, quasi-static) values\n"
     "        diag['r_laser_bare'] = float(run(('laser',))['r0'] - r_spec)\n"),
    ("    lin = dict(r_spec=r_spec_tot, r_se=r_se, r_rwa=r_rwa, r_lin=r_lin, **{f'r_{k}': v for k, v in res.items()})\n",
     "    lin = dict(r_spec=r_spec_tot, r_se=r_se, r_rwa=r_rwa, r_lin=r_lin, **{f'r_{k}': v for k, v in res.items()})\n"
     "    lin.update(_W5['lin'])\n"
     "    lin.update(r_pos_bare=diag['r_pos_bare'], r_laser_bare=diag['r_laser_bare'])\n"),
]
_lc_src = OL._patch(textwrap.dedent(inspect.getsource(OL.linear_channels)), _LC_REP, 'objective_lin.linear_channels')
_lc_ns = dict(OL.__dict__, WRAPPED_TERMS=wrapped_terms)
exec(compile(_lc_src, OL.__file__ + ' [v5 wrapped patch]', 'exec'), _lc_ns)
linear_channels_w = _lc_ns['linear_channels']
_b3_ns = dict(OL.O3.__dict__, linear_channels=linear_channels_w, DEFAULTS=OL.DEFAULTS)
exec(compile(OL._o3_src, OL.O3.__file__ + ' [E2E10 patch, v5]', 'exec'), _b3_ns)
_build3W = _b3_ns['build3']


def build3W(C, Q, spec, *a, **k):
    vals, objs, dFdQ = _build3W(C, Q, spec, *a, **k)
    vals['objective_version'] = VERSION
    vals['spectra'] = CFG.get('name', CFG.get('_path', 'dict'))
    return vals, objs, dFdQ


build3W._v5 = True


def install(spectra=None, table=None, log=print):
    load(spectra, table)
    if getattr(OL.build3L, '_v5', False):
        return
    if getattr(OL.build3L, '_e2e16', False):
        raise RuntimeError('objective_wrap.install must run before e2e16_driver installs its bias wrapper')
    OL.build3L = build3W
    OL.VERSIONS[4] = VERSION
    if log:
        log(f"[v5] wrapped MS gate objective installed: spectra {CFG.get('name', CFG.get('_path'))}, table {TAB['path']} ({TAB['key']}, "
            f"md5 {TAB['md5'][:8]}), laser scale {CFG['_laser_scale']:.4g}")


def settings():
    return dict(version=VERSION, spectra={k: v for k, v in CFG.items()}, table=TAB.get('path'), table_key=TAB.get('key'),
                table_md5=TAB.get('md5'), f_grid=[float(F_GRID[0]), float(F_GRID[-1]), int(F_GRID.shape[0])])
