"""objective_v6.py -- objective v6 (2026-10-23, E2E18 campaigns): the overhauled bare / wrapped MS-gate error models of the 10/23
specifications, and the minimal 'C' patch of objective v4, as runtime patches of objective_lin (objective_lin / objective_wrap untouched).

Variants (config JSON key 'variant'):
  bare    BARE_MS_SPEC_2026-10-23 model (artifact K1dw4Cq4ovsMdZTzxDGtoF), phase frame from cfg 'frame' (E2E18-A/D: shared)
            r_pos   = 0.8 [ int (Sum c^2 S_V + Sum (cV)^2 S_zeta + E_dc^2 S_y + S_surf) g(f)^2 mask W_bare R_P df + field lines
                            + dk^2 (int S_x W_bare R_P df + vibration lines) ] + 0.8 g0^2 [Sum c^2 (Vdot t)^2 + Sum (cV)^2 (zdot t)^2
                            + E_dc^2 (ydot t)^2 + (Edot t)^2] / 3                              (t = t_hold of the phase reference)
            r_laser = 0.8 [ sigma_cal^2 + (phidot t)^2 / 3 + int S_L W_bare R_P df + lines ]
            r_freq  = K_f [ sigma_cal,nu^2 + Sum_i (nudot_i t_cal)^2 / 3 + int S_nu W_nu R_F df ]   K_f = r_freq(v4 run) / CfV[gi, gi]
            r_stray = v4 run at sigma_s = Edot t_cal / sqrt 3 (drift since the last mode calibration); r_kerr = v4 run (nbar_r from cfg)
            r_heat  = v4 run with the DAC spectrum S_V(f_m) at each axial mode (first-order filter) instead of a white 1 nV/rtHz
            + r_car = 0.4 S_L(f_mu) Omega^2 (T - 1.25 tau),  r_int = (pi^2/5) eps^2;  r_spec, r_dw, r_se, r_rwa = v4
  wrap    WRAPPED_MS_SPEC_2026-10-23 model (artifact 7HPiqbNHoPTVNjFvG63eY7) with DESIGNABLE wrapper length t_w and MS-wrapper gap t_g:
            phase channel 0.8 [ int S_phi W_wrap(f; T, t_w, t_g) df + c2 T^2 Sum phidot^2 ] (no frame), W_wrap from the exact 4-D table
            (E2E18_CAMPAIGNS_2026-10-23/scripts/ff_table_gap.py); frequency / stray / kerr / heat / carrier as bare;
            wrapper terms: SE r_SE pi / (2 Omega (T - tau)), DW 0.4 (pi/2)^2 Sum eta^4 n(n+1), sin^2 sideband leakage (tensor t_w),
            intensity (pi^2/5) eps^2 (wrappers, on top of the MS pulse's), optional constant r_cal
  cpatch  objective v4 unchanged (zeta, static stray, 1 nV heating, laser offset from the gate config: 100 mrad for E2E18-C) PLUS the
            in-gate fluctuations of the 10/22 spectra (noise_spectra_v5 CENTRAL: electrode, surface, vibration, laser anchored 5e-5)
            through the exact BARE filter minus its frozen part: W_dyn(x; T) = max(W_bare(x; T) - sinc^2(pi x), 0), x = f T
            (the gate-averaged offset is what v4's quasi-static terms count), plus the off-resonant carrier term (v5 form)
Install: OV.install(config_json_or_dict) BEFORE e2e16_driver's bias wrapper (as objective_wrap).  build3 gains leaf tensors t_w, t_g
(spec['e2e']['t_w'], ['t_gap'] in s; defaults 2 us / 0) and returns vals['dJ_dlntw'], vals['dJ_dtgap'] (zero for bare / cpatch).
Options added 10/25 for E2E18-H (absent keys = the F / G behaviour, unchanged):
  params.heating.pin_Q00_code  user rule 10/10 "NO credit for our larger ion height (the same S_E at our ion as at Pino's)", applied in the
                               loop (audit 10/25 P1): the BEM surface-noise tensor is rescaled by pin / Q[0,0] (in graph), so the uniform-field
                               S_E at the ion stays at the seed's anchored value while the multipole shape Q_ij / Q_00 follows the design;
                               it acts on every surface-noise use (heating rates, in-gate S_surf); stray-gradient terms use Q / Q_00 (unaffected).
  params.wrapper.se_geom_factor  wrapper SE per unit area relative to the MS pulse's (audit M5 / P9): 1 for Ozeri's 4-beam geometry, ~1.5
                               for Moore's 3-beam P, P + 2P geometry (one path carries both MS tones).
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
import objective_wrap as OW                                                      # noqa: E402  (spectrum helpers, chain_g2, v5 spectra)

TR = OL.TR
O3 = OL.O3
RT = torch.float64
E2E = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'e2e_fidelity')
VERSION = 'E2E18 v6'
CFG = {}
TAB = {}
TWO_PI = 2 * math.pi
METRIC_KEYS = ('r_pos_dac', 'r_pos_gain', 'r_pos_ref', 'r_pos_stray6', 'r_pos_surf6', 'r_pos_vib6', 'r_laser6', 'r_car', 'r_int', 'r_freq6',
               'K_f', 'sig2_nu_eff', 'r_wrap', 'r_wrap_se', 'r_wrap_dw', 'r_wrap_leak', 'r_wrap_int', 'r_wrap_cal', 't_w_us', 't_gap_us',
               'r_fluct', 'r_fluct_el', 'r_fluct_surf', 'r_fluct_vib', 'r_fluct_laser', 'r_freq_v4', 'f_mu_Hz', 'Omega_rad_s', 'c2_wrap')


# ------------------------------------------------------------------------------------------------------------------------------ config
def load(config):
    cfg = json.load(open(config)) if isinstance(config, str) else copy.deepcopy(config)
    if isinstance(config, str):
        cfg['_path'] = config
    CFG.clear()
    CFG.update(cfg)
    tb = json.load(open(cfg.get('table_bare', os.path.join(E2E, 'WRAPPED12K_2026-10-22', 'out', 'ff_table.json'))))
    TAB['bare'] = dict(T=torch.tensor(tb['T_us'], dtype=RT) * 1e-6, lx=torch.log(torch.tensor(tb['x'], dtype=RT)),
                       W=torch.tensor(tb['W_bare'], dtype=RT))
    fn = json.load(open(cfg.get('table_freq', os.path.join(E2E, 'WRAPPED_MS_SPEC_2026-10-23', 'out', 'ff_freq_E2E16.json'))))
    Tn = fn['params']['T_us'] * 1e-6
    TAB['nu'] = dict(lx=torch.log(torch.tensor([r['f'] * Tn for r in fn['rows']], dtype=RT)),
                     W=torch.tensor([r['W_bare'] for r in fn['rows']], dtype=RT))
    if cfg['variant'] == 'wrap':
        tg = json.load(open(cfg.get('table_wrap', os.path.join(E2E, 'E2E18_CAMPAIGNS_2026-10-23', 'out', 'ff_table_gap.json'))))
        TAB['wrap'] = dict(T=torch.tensor(tg['T_us'], dtype=RT) * 1e-6, lx=torch.log(torch.tensor(tg['x'], dtype=RT)),
                           tw=torch.tensor(tg['tw_us'], dtype=RT) * 1e-6, tg=torch.tensor(tg['tg_us'], dtype=RT) * 1e-6,
                           W=torch.tensor(tg['W'], dtype=RT), x0=float(tg['x'][0]),
                           md5=hashlib.md5(open(cfg.get('table_wrap', os.path.join(E2E, 'E2E18_CAMPAIGNS_2026-10-23', 'out',
                                                                                    'ff_table_gap.json')), 'rb').read()).hexdigest())
    if cfg['variant'] == 'cpatch':
        OW.load(cfg.get('spectra_v5', os.path.join(E2E, 'WRAPPED12K_2026-10-22', 'noise_spectra_v5.json')))
    g = cfg.get('grid', {})
    TAB['f'] = torch.logspace(float(g.get('lo', -6.0)), float(g.get('hi', 6.3)), int(g.get('n', 900)), dtype=RT)
    return CFG


def _trapz_log(y, f):
    lf = torch.log(f)
    yf = y * f
    return torch.sum(0.5 * (yf[1:] + yf[:-1]) * (lf[1:] - lf[:-1]))


def _bracket(grid, v):
    """index k (grid[k-1] <= v <= grid[k]) and the linear weight (differentiable in v); v clamped to the grid."""
    vq = torch.clamp(v, float(grid[0]), float(grid[-1]))
    k = int(torch.clamp(torch.searchsorted(grid, vq.detach().reshape(1)), 1, len(grid) - 1))
    return k, (vq - grid[k - 1]) / (grid[k] - grid[k - 1])


def _row_interp(lxq, lx, w, below):
    """log-x interpolation of one table row at lxq; below the grid: 'const' (static) or 'x2' (W ~ x^2); above the grid: last value."""
    n = lx.shape[0]
    i = torch.clamp(torch.searchsorted(lx, lxq.detach()), 1, n - 1)
    wx = torch.clamp((lxq - lx[i - 1]) / (lx[i] - lx[i - 1]), min=0.0, max=1.0)
    val = w[i - 1] * (1 - wx) + w[i] * wx
    lo = lxq < lx[0]
    low = w[0] * torch.exp(2 * (lxq - lx[0])) if below == 'x2' else w[0] * torch.ones_like(lxq)
    return torch.where(lo, low, val)


def W_bare(f, T):
    tb = TAB['bare']
    k, wT = _bracket(tb['T'], T)
    lxq = torch.log(f * T)
    return (1 - wT) * _row_interp(lxq, tb['lx'], tb['W'][k - 1], 'const') + wT * _row_interp(lxq, tb['lx'], tb['W'][k], 'const')


def W_nu(f, T):
    tn = TAB['nu']
    lxq = torch.log(f * T)
    v = _row_interp(lxq, tn['lx'], tn['W'], 'const')
    return torch.where(lxq > tn['lx'][-1], torch.zeros_like(v), v)


def W_wrap(f, T, tw, tg):
    """W_wrap(f; T, t_w, t_g): multilinear in (T, t_w, t_g) at fixed log x = log(f T); W ~ x^2 below the x grid."""
    tb = TAB['wrap']
    kT, wT = _bracket(tb['T'], T)
    kw, ww = _bracket(tb['tw'], tw)
    kg, wg = _bracket(tb['tg'], tg)
    lxq = torch.log(f * T)
    out = torch.zeros_like(f)
    for a, ca in ((kw - 1, 1 - ww), (kw, ww)):
        for b, cb in ((kg - 1, 1 - wg), (kg, wg)):
            for c, cc in ((kT - 1, 1 - wT), (kT, wT)):
                out = out + ca * cb * cc * _row_interp(lxq, tb['lx'], tb['W'][a, b, c], 'x2')
    return out


def c2_wrap(T, tw, tg):
    """low-frequency slope W_wrap ~ c2 (2 pi f T)^2 at (T, t_w, t_g), from the table's first x column."""
    tb = TAB['wrap']
    x0 = tb['x0']
    f0 = torch.as_tensor(x0, dtype=RT) / T
    return W_wrap(f0.reshape(1), T, tw, tg)[0] / (TWO_PI * x0) ** 2


# --------------------------------------------------------------------------------------------------------------- spectra (model.js)
def S_V(f, e):
    S = e['white'] ** 2 + e['flicker1k'] ** 2 * (1e3 / f)
    return S / (1 + (f / e['fLP']) ** (2 * int(e.get('order', 1))))


def S_frac(f, s):
    return s['h0'] + s['h1'] / f + s['h2'] / f ** 2


def S_x(f, v):
    nm2 = 1e-18
    return nm2 * (v['A100'] ** 2 * torch.where(f < 100.0, torch.ones_like(f), (100.0 / f) ** (2 * v['a'])) + v['Ahf'] ** 2 * (f < v['fhf']).to(RT))


def S_laser(f, L, h2):
    S = h2 / f ** 2 / (1 + (f / L['fac']) ** 2)
    p = L['pedestal']
    S = S + p['S0'] * torch.where(f < p['ffl'], p['ffl'] / f, torch.where(f > p['fbw'], (p['fbw'] / f) ** 2, torch.ones_like(f)))
    td = L['dL'] / 299792458.0
    S = S + 4 * torch.sin(math.pi * f * td) ** 2 * L['Snu'] / f ** 2
    S = S + L['white']
    return L.get('scale', 1.0) * S


def cfg_v6_wrapper():
    """params.wrapper of the installed v6 config (se_geom_factor: 10/25 option, default 1)."""
    return (CFG.get('params') or {}).get('wrapper') or {}


def S_surf(f, Q_si, heat, rate_scale=1.0):
    """the heating model's uniform-field surface PSD (A_H, Q_00, exponent, temperature scaling): the same function as r_heat uses."""
    al = float(heat['alpha_f'])
    return rate_scale * heat['A_H'] * Q_si[0, 0] * (TWO_PI * f / heat['omega0']) ** (-al) * (heat['Ts'] / heat['T0']) ** heat['beta']


def SV_modes(omega):
    """DAC voltage noise at each axial mode frequency (V^2/Hz), for the electrode-heating term (bare / wrap)."""
    return S_V(omega / TWO_PI, CFG['params']['electrode'])


# ---------------------------------------------------------------------------------------------------------------- v6 terms
def v6_terms(md, c_a4, V11, Ct, Q_si, noise, Tt, taut, dkz, o_spec, Jf, gi, CfV, r_freq_v4, r_se, cfg):
    """the replaced / added channels (torch, differentiable).  Returns dict(pos, laser, freq, extra, lin)."""
    var = CFG['variant']
    P = CFG['params']
    f = TAB['f']
    zero = torch.zeros((), dtype=RT)
    g2, g0 = OW.chain_g2(md, dkz, f)
    g0sq = g0 ** 2
    f1 = md['omega'][0] / TWO_PI
    mask = (f < 0.5 * f1.detach()).to(RT)
    dk = dkz.abs().mean()
    c10 = c_a4[0] * 1e6                                                              # V/m per volt (axial field)
    lin = {}
    beat = o_spec['controls']['beatnote']
    drive = 2 * o_spec['s_drive'] * o_spec['D']                                      # carrier Rabi frequency per tone (rad/s)
    lin['f_mu_Hz'] = torch.as_tensor(beat, dtype=RT).detach()
    lin['Omega_rad_s'] = torch.as_tensor(drive, dtype=RT).detach()
    if var == 'cpatch':
        return _cpatch_terms(md, c10, Q_si, noise, Tt, taut, dkz, dk, g2, mask, beat, drive, lin)
    E, Zi, Yc, St, Vb = P['electrode'], P['prop_independent'], P['prop_shared'], P['stray'], P['vibration']
    L = P['laser']
    V11t = torch.as_tensor(V11, dtype=RT)
    Ecan = float(P['static_field']['E_cancel_Vpm'])
    Vbx, Vbz = OL.bias_shims(Ct, Ecan)
    Vsq = V11t ** 2 + Vbx ** 2 + Vbz ** 2                                            # sign-averaged (V + s_x Vx + s_z Vz)^2
    sum_c2 = (c10 ** 2).sum()
    sum_cV2 = (c10 ** 2 * Vsq).sum()
    E_dc = float(P['static_field']['E_axial_Vpm'])
    dnu = Jf[gi] @ c_a4                                                              # Hz per volt on each electrode (gate mode)
    sum_dnu2 = (dnu ** 2).sum()
    sum_dnuV2 = (dnu ** 2 * Vsq).sum()
    nu_g = md['omega'][gi] / TWO_PI
    perh = 1.0 / 3600.0
    dV, dZ, dY, dE = E.get('drift_V_per_h', 0.0) * perh, Zi['drift_per_h'] * perh, Yc['drift_per_h'] * perh, St['drift_Vpm_per_h'] * perh
    # ---- field and laser spectra
    S_el = sum_c2 * S_V(f, E) + sum_cV2 * S_frac(f, Zi) + E_dc ** 2 * S_frac(f, Yc)
    S_su = S_surf(f, Q_si, noise['heat'])                                           # the environment's heating anchor (12 K / RT)
    S_vib = dk ** 2 * S_x(f, Vb)
    if var == 'bare':
        FR = P['frame']['modes'][P['frame']['mode']]
        t_h = float(FR['t_hold_s'])
        h2 = float(FR['laser_h2'])
        fc = 1 / (TWO_PI * t_h)
        W = W_bare(f, Tt) * f ** 2 / (f ** 2 + fc ** 2)                               # W_bare x R_P
        stat = lambda rate: rate ** 2 * t_h ** 2 / 3                                  # mean squared steady drift since the refresh
        cal = float(FR['sigma_cal_rad']) ** 2 + stat(float(FR.get('laser_drift_rad_per_s', 0.0)))
        Wat = lambda fk: W_bare(torch.tensor([fk], dtype=RT), Tt)[0] * fk ** 2 / (fk ** 2 + fc ** 2)
        c2 = zero
    else:
        TWt, TGt = cfg['_TW'], cfg['_TG']
        h2 = float(L['h2_free'])
        W = W_wrap(f, Tt, TWt, TGt)
        c2 = c2_wrap(Tt, TWt, TGt)
        stat = lambda rate: c2 * Tt ** 2 * rate ** 2                                  # 0.8 c2 (phidot T)^2 after the factor 0.8 below
        cal = stat(float(L.get('drift_rad_per_s', 0.0)))
        Wat = lambda fk: W_wrap(torch.tensor([fk], dtype=RT), Tt, TWt, TGt)[0]
    r_dac = 0.8 * (_trapz_log(sum_c2 * S_V(f, E) * g2 * mask * W, f) + g0sq * sum_c2 * stat(dV))
    r_gain = 0.8 * (_trapz_log(sum_cV2 * S_frac(f, Zi) * g2 * mask * W, f) + g0sq * sum_cV2 * stat(dZ))
    r_ref = 0.8 * (_trapz_log(E_dc ** 2 * S_frac(f, Yc) * g2 * mask * W, f) + g0sq * E_dc ** 2 * stat(dY))
    r_str = 0.8 * g0sq * stat(dE)
    r_su = 0.8 * _trapz_log(S_su * g2 * mask * W, f)
    r_vb = 0.8 * _trapz_log(S_vib * W, f)
    for fk, Ek in E.get('lines', []):                                                # field lines (rms V/m)
        g2k, _ = OW.chain_g2(md, dkz, torch.tensor([float(fk)], dtype=RT))
        r_dac = r_dac + 0.8 * Ek ** 2 * g2k[0] * Wat(float(fk))
    for fk, xk in Vb.get('lines', []):                                               # vibration lines (amplitude nm)
        r_vb = r_vb + 0.8 * dk ** 2 * (xk * 1e-9) ** 2 / 2 * Wat(float(fk))
    S_L = S_laser(f, L, h2)
    r_las = 0.8 * (cal + _trapz_log(S_L * W, f))
    for fk, pk in L.get('lines', []):
        r_las = r_las + 0.8 * L.get('scale', 1.0) * pk ** 2 * Wat(float(fk))
    r_car = 0.4 * S_laser(torch.as_tensor(beat, dtype=RT).reshape(1), L, h2)[0] * drive ** 2 * (Tt - 1.25 * taut)
    # ---- frequency channel: K_f from v4's own quasi-static run, effective variance from the spectra
    fcF = 1 / (TWO_PI * float(P['freqcal']['t_hold_s']))
    tF = float(P['freqcal']['t_hold_s'])
    RF = f ** 2 / (f ** 2 + fcF ** 2)
    K_f = r_freq_v4 / torch.clamp(CfV[gi, gi], min=1e-300)
    S_nu = sum_dnu2 * S_V(f, E) + sum_dnuV2 * S_frac(f, Zi) + (nu_g / 2) ** 2 * S_frac(f, Yc)
    sig2 = float(P['freqcal']['sigma_cal_Hz']) ** 2 + (sum_dnu2 * dV ** 2 + sum_dnuV2 * dZ ** 2 + (nu_g / 2) ** 2 * dY ** 2) * tF ** 2 / 3 \
        + _trapz_log(S_nu * W_nu(f, Tt) * RF, f)
    r_freq = K_f * sig2
    # ---- intensity and wrapper terms
    eps = float(P['intensity']['eps'])
    r_int = math.pi ** 2 / 5 * eps ** 2
    extra = r_car + r_int
    lin.update(r_pos_dac=r_dac, r_pos_gain=r_gain, r_pos_ref=r_ref, r_pos_stray6=r_str, r_pos_surf6=r_su, r_pos_vib6=r_vb, r_laser6=r_las,
               r_car=r_car, r_int=torch.as_tensor(r_int, dtype=RT), r_freq6=r_freq, K_f=K_f.detach(), sig2_nu_eff=sig2.detach(),
               r_freq_v4=r_freq_v4.detach())
    if var == 'wrap':
        TWt = cfg['_TW']
        eta, nbar, om = o_spec['eta'], o_spec['nbar'], o_spec['omega']
        r_se_w = r_se * math.pi / (2 * drive * (Tt - taut)) * float((cfg_v6_wrapper().get('se_geom_factor', 1.0)))
        r_dw_w = 0.4 * (math.pi / 2) ** 2 * (eta ** 4 * (nbar * (nbar + 1))[None, :]).sum()
        Omc = (math.pi / 2) / TWt

        def J(w):
            return TWt * torch.exp(1j * w * TWt / 2) * torch.sinc(w * TWt / (2 * math.pi))
        Ig = J(om) - 0.5 * J(om + TWO_PI / TWt) - 0.5 * J(om - TWO_PI / TWt)          # sin^2 envelope (mean 1)
        r_leak = 0.8 * 2 * ((eta * Omc / 2) ** 2 * (Ig.abs() ** 2 * (2 * nbar + 1))[None, :]).sum()
        r_int_w = torch.as_tensor(math.pi ** 2 / 5 * eps ** 2, dtype=RT)
        r_cal = torch.as_tensor(float(P.get('wrapper', {}).get('r_cal', 0.0)), dtype=RT)
        r_wrap = r_se_w + r_dw_w + r_leak + r_int_w + r_cal
        extra = extra + r_wrap
        lin.update(r_wrap=r_wrap, r_wrap_se=r_se_w, r_wrap_dw=r_dw_w, r_wrap_leak=r_leak, r_wrap_int=r_int_w, r_wrap_cal=r_cal,
                   t_w_us=(TWt * 1e6).detach(), t_gap_us=(cfg['_TG'] * 1e6).detach(), c2_wrap=c2.detach())
    return dict(pos=r_dac + r_gain + r_ref + r_str + r_su + r_vb, laser=r_las, freq=r_freq, extra=extra, lin=lin)


def _cpatch_terms(md, c10, Q_si, noise, Tt, taut, dkz, dk, g2, mask, beat, drive, lin):
    """C: v4 + in-gate fluctuations (v5 CENTRAL spectra) with W_dyn = max(W_bare - sinc^2(pi f T), 0), + carrier term (v5 form)."""
    f = TAB['f']
    x = f * Tt
    x0 = float(torch.exp(TAB['bare']['lx'][0]))                                      # first tabulated x (0.01)
    f0 = (torch.as_tensor(x0, dtype=RT) / Tt).reshape(1)
    Wd0 = torch.clamp(W_bare(f0, Tt)[0] - torch.sinc(torch.as_tensor(x0, dtype=RT)) ** 2, min=0.0)
    # fluctuation about the gate average: W_bare - sinc^2(pi x) (torch.sinc(x) = sin(pi x)/(pi x)); below the table it is continued as x^2
    # (the table shows W_dyn / x^2 = 3.6-4.0 flat down to x = 0.01; a constant continuation would turn table noise into 1/f^2 divergence)
    Wd = torch.where(x < x0, Wd0 * (x / x0) ** 2, torch.clamp(W_bare(f, Tt) - torch.sinc(x) ** 2, min=0.0))
    sum_c2 = (c10 ** 2).sum()
    S_el = sum_c2 * OW.electrode_SV(f)
    S_su = OW.surface_SE(f, Q_si, noise['heat'])
    vb = OW.CFG.get('vibration', {})
    v = dict(A100=float(vb.get('A100_nm', 0.0)), a=float(vb.get('a', 2.0)), Ahf=float(vb.get('A_hf_nm', 0.0)), fhf=float(vb.get('f_hf_Hz', 2e4)))
    S_vb = dk ** 2 * S_x(f, v)
    sc = OW.CFG.get('_laser_scale', 1.0)
    S_L = sc * OW.laser_S(f)
    def Wk(fk):
        xk = torch.as_tensor(fk, dtype=RT) * Tt
        if float(xk) < x0:
            return Wd0 * (xk / x0) ** 2
        return torch.clamp(W_bare(torch.tensor([fk], dtype=RT), Tt)[0] - torch.sinc(xk) ** 2, min=0.0)
    r_el = 0.8 * _trapz_log(S_el * g2 * mask * Wd, f)
    for fk, Ek in OW.CFG.get('electrode', {}).get('lines_Vpm', []):
        g2k, _ = OW.chain_g2(md, dkz, torch.tensor([float(fk)], dtype=RT))
        r_el = r_el + 0.8 * Ek ** 2 * g2k[0] * Wk(float(fk))
    r_su = 0.8 * _trapz_log(S_su * g2 * mask * Wd, f)
    r_vb = 0.8 * _trapz_log(S_vb * Wd, f)
    for fk, xk in vb.get('lines', []):
        r_vb = r_vb + 0.8 * dk ** 2 * (xk * 1e-9) ** 2 / 2 * Wk(float(fk))
    r_la = 0.8 * _trapz_log(S_L * Wd, f)
    for fk, pk in OW.CFG.get('laser', {}).get('lines', []):
        r_la = r_la + 0.8 * sc * pk ** 2 * Wk(float(fk))
    r_car = OW.laser_fast_r(beat, drive, Tt, taut)
    r_fl = r_el + r_su + r_vb + r_la
    lin.update(r_fluct=r_fl, r_fluct_el=r_el, r_fluct_surf=r_su, r_fluct_vib=r_vb, r_fluct_laser=r_la, r_car=r_car)
    return dict(pos=None, laser=None, freq=None, extra=r_fl + r_car, lin=lin)


# ------------------------------------------------------------------------------------------------- linear_channels with the v6 terms
_LC_REP = [
    ("        S_V = float(cfg.get('electrode_noise_V_rtHz', DEFAULTS['electrode_noise'])) ** 2\n",
     "        S_V = float(cfg.get('electrode_noise_V_rtHz', DEFAULTS['electrode_noise'])) ** 2\n"
     "        if V6_CFG['variant'] in ('bare', 'wrap'):                                   # v6: DAC spectrum at each axial mode\n"
     "            S_V = V6_SVM(md['omega'])\n"),
    ("    res['freq'] = run((), Rf=gate_aligned(CfV, gi))['r0'] - r_spec\n",
     "    res['freq'] = run((), Rf=gate_aligned(CfV, gi))['r0'] - r_spec\n"
     "    _V6 = V6_TERMS(md, c_a4, V11, Ct, Q_si, noise, Tt, taut, dkz, o_spec, Jf, gi, CfV, res['freq'], 0.75 * o_spec['p_se'], cfg)\n"
     "    if _V6['pos'] is not None:\n"
     "        res['pos'] = _V6['pos']\n"
     "        res['laser'] = _V6['laser']\n"
     "        res['freq'] = _V6['freq']\n"),
    ("    r_lin = r_spec_tot + sum(res.values()) + r_se + r_rwa\n",
     "    r_lin = r_spec_tot + sum(res.values()) + r_se + r_rwa + _V6['extra']\n"),
    ("    lin = dict(r_spec=r_spec_tot, r_se=r_se, r_rwa=r_rwa, r_lin=r_lin, **{f'r_{k}': v for k, v in res.items()})\n",
     "    lin = dict(r_spec=r_spec_tot, r_se=r_se, r_rwa=r_rwa, r_lin=r_lin, **{f'r_{k}': v for k, v in res.items()})\n"
     "    lin.update(_V6['lin'])\n"),
]
_lc_src = OL._patch(textwrap.dedent(inspect.getsource(OL.linear_channels)), _LC_REP, 'objective_lin.linear_channels')
_lc_ns = dict(OL.__dict__, V6_TERMS=v6_terms, V6_SVM=SV_modes, V6_CFG=CFG)
exec(compile(_lc_src, OL.__file__ + ' [v6 patch]', 'exec'), _lc_ns)
linear_channels_v6 = _lc_ns['linear_channels']

# build3: leaf tensors t_w, t_g (wrapper length, MS-wrapper gap) next to T and tau; their gradients
_B3_REP = [
    ("    taut = torch.tensor(tauv, dtype=RT, requires_grad=want_grad)\n",
     "    taut = torch.tensor(tauv, dtype=RT, requires_grad=want_grad)\n"
     "    twv, tgv = float(cfg.get('t_w', 2e-6)), float(cfg.get('t_gap', 0.0))\n"
     "    TWt = torch.tensor(twv, dtype=RT, requires_grad=want_grad)\n"
     "    TGt = torch.tensor(tgv, dtype=RT, requires_grad=want_grad)\n"
     "    cfg['_TW'], cfg['_TG'] = TWt, TGt\n"),
    ("    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')]\n"
     "    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)\n",
     "    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')] + [TWt, TGt]\n"
     "    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf, gtw, gtg = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)\n"
     "    vals['dJ_dlntw'] = 0.0 if gtw is None else float(gtw) * twv\n"
     "    vals['dJ_dtgap'] = 0.0 if gtg is None else float(gtg)\n"),
    ("    Q_si = Qt * torch.as_tensor(NM.dqsi_dqcode(), dtype=RT)\n",
     "    Q_si = Qt * torch.as_tensor(NM.dqsi_dqcode(), dtype=RT)\n"
     "    _qpin = ((V6_CFG.get('params') or {}).get('heating') or {}).get('pin_Q00_code')\n"
     "    if _qpin:                                                     # 10/25 option: S_E at the ion pinned to the seed's (user rule 10/10)\n"
     "        Q_si = Q_si * (float(_qpin) / Qt[0, 0])\n"),
]
_b3_src = OL._patch(OL._o3_src, _B3_REP, 'objective_lin build3 (v6)')
_b3_ns = dict(O3.__dict__, linear_channels=linear_channels_v6, DEFAULTS=OL.DEFAULTS, V6_CFG=CFG)
exec(compile(_b3_src, O3.__file__ + ' [E2E10 patch, v6]', 'exec'), _b3_ns)
_build3V6 = _b3_ns['build3']


def build3V6(C, Q, spec, *a, **k):
    spec = dict(spec, e2e=dict(spec.get('e2e') or {}, **env_overrides()))         # v6 stray-drift / radial-occupation inputs
    vals, objs, dFdQ = _build3V6(C, Q, spec, *a, **k)
    vals['objective_version'] = f"{VERSION} {CFG['variant']} ({CFG.get('name', CFG.get('_path', 'dict'))})"
    return vals, objs, dFdQ


build3V6._v6 = True


def env_overrides():
    """spec['e2e'] keys the v4 machinery needs for the v6 variants (stray drift since the mode calibration, radial occupation)."""
    if CFG['variant'] == 'cpatch':
        return {}
    P = CFG['params']
    sig_s = float(P['stray']['drift_Vpm_per_h']) / 3600.0 * float(P['freqcal']['t_hold_s']) / math.sqrt(3)
    return dict(stray_sigma=sig_s, kerr=dict(nbar_radial=float(P['kerr']['nbar_radial'])))


def install(config, log=print):
    load(config)
    if getattr(OL.build3L, '_v6', False):
        return
    if getattr(OL.build3L, '_e2e16', False) or getattr(OL.build3L, '_v5', False):
        raise RuntimeError('objective_v6.install must run before e2e16_driver installs its bias wrapper (and instead of objective_wrap)')
    OL.build3L = build3V6
    OL.VERSIONS[4] = VERSION
    if log:
        log(f"[v6] {CFG['variant']} objective installed: {CFG.get('name', CFG.get('_path'))}"
            + (f", wrap table md5 {TAB['wrap']['md5'][:8]}" if 'wrap' in TAB else ''))


def settings():
    return dict(version=VERSION, config={k: v for k, v in CFG.items()}, grid=[float(TAB['f'][0]), float(TAB['f'][-1]), int(TAB['f'].shape[0])])
