"""objective_e2e20.py -- E2E20 objective (2026-10-27, user: "revert to E2E18H's objective as the baseline, wrapped Yb gate ... reduce
waist radius to 10um ... The max detuning should be limited by the most red-detuned laser ... s=1 now as well", and prune the assumed
parameters by a one-at-a-time removal study at the seed).  Runtime source patches on objective v6 (wrap variant = the run-H objective,
E2E18_CAMPAIGNS_2026-10-23/cfg/H_*.json); no existing file is edited (asserted single-occurrence replacements, the codebase's pattern).

What differs from run H:
  s = 1        e2e20.rwa_drive_scale false (default): the physical drive is the RWA-policy drive D (as E2E19 v7.1, user 10/26), so the
               carrier Rabi rate per tone is Omega = 2 D, p_SE = kappa / rho x D (T - tau_r), rho = min(rho_max, cap / (margin D));
               the RWA residual r_rwa stays.  (Run H: s(D, omega_g, T) from the RWA fit, the carrier-dressing law J1(4 s x) = 2 x of
               Roos, NJP 10, 013002 (2008).)
  waist        enters only through the gate config's drive cap (cap ~ intensity ~ 1 / w0^2 at fixed power): the E2E20 gate config carries it.
  detuning     rho bounds are driver inputs (--rho-max / --rho-min), as in run H.
  rwa          e2e20.rwa_residual false (user 10/27, 2nd round: "ditch ... r_RWA entirely"): spec['e2e']['rwa'] = False in every
               evaluation, i.e. no RWA residual term (default true = run H's term kept).
  drops        e2e20.drop: switches for the parameter removals that config values cannot express (param_ablation_e2e20.py removes each
               assumed parameter by deleting every subterm that cannot be computed without it):
                 'freq_hold'  the parts that need the mode-frequency recalibration interval t_F: in r_freq6 the high-passed spectral
                              integral and the drifts accumulated over t_F (sigma_cal^2 stays), and the v4 stray-field sigma_s = drift
                              x t_F / sqrt 3 (r_stray -> 0; the in-gate stray drift of r_pos_stray6 does not use t_F and stays)
                 'rf_trap'    the channels that need the RF pseudopotential (3-D model of the radial confinement): the thermal cross-Kerr
                              covariance (r_kerr) and the uniform-field stray covariance (the gradient part of r_stray uses only the
                              axial response and stays)

Install: install(config) after nothing else has replaced objective_lin.build3L (it calls objective_v6.install first)."""
from __future__ import annotations

import inspect
import math
import os
import sys
import textwrap

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import objective_lin as OL                                                       # noqa: E402
import objective_v6 as OV                                                        # noqa: E402
from torchphys import objective3 as O3                                           # noqa: E402

RT = torch.float64
VERSION = 'E2E20 v1.1'
DEFAULTS20 = dict(rwa_drive_scale=False, rwa_residual=True, drop=[])
DROPS = ('freq_hold', 'rf_trap')
CFG = {}                                                                         # the config's 'e2e20' block (+ defaults)
DROP = set()

# ------------------------------------------------------------------------------------------------- gate_infidelity: s = 1 option
_GI_REP = [
    ("    s_drive = rw.drive_scale(D, omega[gi], T, calib=cal) if noise['rwa'].get('enabled', True) else torch.ones((), dtype=RT)\n",
     "    s_drive = rw.drive_scale(D, omega[gi], T, calib=cal) if (noise['rwa'].get('enabled', True) and E20_CFG['rwa_drive_scale']) "
     "else torch.ones((), dtype=RT)       # E2E20: s = 1 unless e2e20.rwa_drive_scale\n"),
]
_gi_src = OL._patch(OL._md_src, _GI_REP, 'objective_lin gate_infidelity_x (E2E20)')
_gi_ns = dict(OL._md_ns, E20_CFG=CFG)
exec(compile(_gi_src, OL.__file__ + ' [E2E10 patch, E2E20]', 'exec'), _gi_ns)
gate_infidelity_20 = _gi_ns['gate_infidelity']

# ------------------------------------------------------------------------------------------------- v6_terms: the 'freq_hold' drop
_VT_REP = [
    ("    sig2 = float(P['freqcal']['sigma_cal_Hz']) ** 2 + (sum_dnu2 * dV ** 2 + sum_dnuV2 * dZ ** 2 + (nu_g / 2) ** 2 * dY ** 2) * tF ** 2 / 3 \\\n"
     "        + _trapz_log(S_nu * W_nu(f, Tt) * RF, f)\n",
     "    _hold = 0.0 if 'freq_hold' in E20_DROP else 1.0                         # E2E20 drop: the t_F-dependent parts\n"
     "    sig2 = float(P['freqcal']['sigma_cal_Hz']) ** 2 + _hold * ((sum_dnu2 * dV ** 2 + sum_dnuV2 * dZ ** 2 + (nu_g / 2) ** 2 * dY ** 2) * tF ** 2 / 3\n"
     "                                                                + _trapz_log(S_nu * W_nu(f, Tt) * RF, f))\n"),
]
_vt_src = OL._patch(textwrap.dedent(inspect.getsource(OV.v6_terms)), _VT_REP, 'objective_v6.v6_terms (E2E20)')
_vt_ns = dict(OV.__dict__, E20_DROP=DROP)
exec(compile(_vt_src, OV.__file__ + ' [E2E20]', 'exec'), _vt_ns)
v6_terms_20 = _vt_ns['v6_terms']

# ---------------------------------------------------------------------------------------------- linear_channels: the 'rf_trap' drop
_LC_REP = [
    ("    kk = model.kerr(nbar, kc['nbar_radial'])\n",
     "    kk = model.kerr(nbar, kc['nbar_radial'])\n"
     "    if 'rf_trap' in E20_DROP:                                                 # E2E20 drop: no RF pseudopotential -> no Kerr channel\n"
     "        kk = dict(kk, cov=torch.zeros_like(kk['cov']))\n"),
    ("    st = model.stray_cov(sigma_s)\n",
     "    st = model.stray_cov(sigma_s)\n"
     "    if 'rf_trap' in E20_DROP:                                                 # E2E20 drop: uniform-field stray covariance needs the 3-D model\n"
     "        st = dict(st, cov=torch.zeros_like(st['cov']))\n"),
]
_lc_src = OL._patch(OV._lc_src, _LC_REP, 'objective_v6 linear_channels (E2E20)')
_lc_ns = dict(OV._lc_ns, gate_infidelity_x=gate_infidelity_20, V6_TERMS=v6_terms_20, E20_DROP=DROP)
exec(compile(_lc_src, OL.__file__ + ' [v6 patch, E2E20]', 'exec'), _lc_ns)
linear_channels_20 = _lc_ns['linear_channels']

_b3_ns = dict(OV._b3_ns, linear_channels=linear_channels_20)
exec(compile(OV._b3_src, O3.__file__ + ' [E2E10 patch, v6, E2E20]', 'exec'), _b3_ns)
_build3E20 = _b3_ns['build3']


def env_overrides():
    """v6's spec['e2e'] inputs (stray drift since the mode calibration, radial occupation) with the 'freq_hold' drop applied."""
    e = OV.env_overrides()
    if 'freq_hold' in DROP:
        e['stray_sigma'] = 0.0
    return e


def build3E20(C, Q, spec, *a, **k):
    spec = dict(spec, e2e=dict(spec.get('e2e') or {}, **env_overrides()))
    if not CFG['rwa_residual']:
        spec['e2e']['rwa'] = False                                               # E2E20: no RWA residual term
    vals, objs, dFdQ = _build3E20(C, Q, spec, *a, **k)
    vals['objective_version'] = (f"{VERSION} on {OV.VERSION} {OV.CFG['variant']} ({OV.CFG.get('name', OV.CFG.get('_path', 'dict'))}); "
                                 f"s {'fitted' if CFG['rwa_drive_scale'] else '= 1'}; RWA residual {'on' if CFG['rwa_residual'] else 'off'}; "
                                 f"drops {sorted(DROP) or 'none'}")
    return vals, objs, dFdQ


build3E20._v6 = True
build3E20._e2e20 = True


def configure(cfg20):
    """(re)load the e2e20 block (rwa_drive_scale, drop) without reinstalling the v6 config."""
    CFG.clear()
    CFG.update(DEFAULTS20, **(cfg20 or {}))
    bad = set(CFG['drop']) - set(DROPS)
    if bad:
        raise ValueError(f'unknown e2e20 drop switches {sorted(bad)} (known: {DROPS})')
    DROP.clear()
    DROP.update(CFG['drop'])


def install(config, log=print):
    OV.install(config, log=log)
    if OV.CFG['variant'] != 'wrap':
        raise RuntimeError('E2E20 is defined on the wrapped gate (v6 variant "wrap")')
    configure(OV.CFG.get('e2e20'))
    if not getattr(OL.build3L, '_e2e20', False):
        if OL.build3L is not OV.build3V6:
            raise RuntimeError('objective_e2e20.install must run right after objective_v6.install (before the e2e16 / e2e18 wrappers)')
        OL.build3L = build3E20
        OL.VERSIONS[4] = VERSION
    if log:
        log(f"[E2E20] objective installed: s {'fitted (run H)' if CFG['rwa_drive_scale'] else '= 1'}, RWA residual "
            f"{'on' if CFG['rwa_residual'] else 'off'}, drops {sorted(DROP) or 'none'}")


def settings():
    return dict(OV.settings(), e2e20=dict(version=VERSION, cfg=dict(CFG), drops=sorted(DROP)))
