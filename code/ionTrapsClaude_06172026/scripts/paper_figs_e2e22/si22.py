"""si22.py -- evaluation layer of the E2E22 verification studies (2026-11-04, NCS manuscript update; fork A of PLAN.md).

The objective is the one the E2E22 / E2E22R campaigns ran and the E2E22 certifier used: objective_e2e22 on objective_e2e20 v1.1 on
objective v6 'wrap', with the loop's own inputs (codesign/e2e/kerr/e2e22_cert_spec.spec = E2E20_2026-10-27/scripts/
e2e22_slides_data.inputs(<env>, 'loop')).  Environments: k12 = cfg/E2E22_12K.json (campaign E2E22), rt = cfg/E2E22R_RT.json
(campaign E2E22R); the two differ only in the heating anchor Gamma0 and the radial occupation n_rad.  Nothing in the project tree is
edited: modified calibration / config files (overrides) are written to out/verify_eval/cfg/.

Symbols: C = 81 x 10 BEM multipole coefficients (per volt, 10 electrode drives), Q = 4 x 4 surface-noise tensor (BEM), z = ion height,
a2 = axial curvature (V/um^2; C2ref = 9.7095e-5, the seed's), T = MS-pulse duration, tau = its sin^2 ramp (tau_r), t_w = wrapper length,
t_gap = wrapper-MS gap, rho = Raman detuning ratio (Delta / Delta0, Delta0 = -15.3 THz), r = r_lin = sum of the channel infidelities,
J = ln r.  Feasibility (as the loop and the certifier): shim heads Hx, Hz >= 600 V/m, zigzag margin ZZ >= 0.25 MHz^2 at V_rf*/1.2,
|C22| >= 0.5655, T <= 100 us.

API (stable; fork B imports it):
  load(name)                       name in seed | E2E22 | E2E22R | E2E23B2 | E2E23R -> dict(name, C, Q, z, tau, t_w, t_gap, cert)
  evaluate(D, env, a2, T, tau=None, t_w=None, t_gap=None, overrides=None, rho='loop', want_grad=False, C=None, Q=None)
                                   -> dict of every scalar the objective returns (+ 'channels' grouped as on the E2E22 slides, 'ok')
  feas(D, a2, env='k12', overrides=None, C=None) -> dict(ok, Hx, Hz, ZZ, C22)
  overrides: list of (kind, path, value) with kind in 'params' (cfg['params']), 'cal' (calibration json), 'cfg' (top-level config),
             'e2e' (spec['e2e']), 'anchor' (factor on the environment's heating anchor), 'alpha' (surface exponent, anchor kept at
             0.97 MHz); value may be ('x', factor) for a multiplicative change.
Run with cwd /home/openam/Desktop/Nate/ionTrapsSurrogate and /bin/python3."""
import copy
import hashlib
import json
import math
import os
import sys

import numpy as np

R = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results'
CO = R + '/codesign'
E2E = R + '/e2e_fidelity'
X = E2E + '/E2E20_2026-10-27'
PF22 = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('VPT_VERIFY_OUT', PF22 + '/out/verify_eval')   # release: output folder settable for the tests
CFGD = OUT + '/cfg'
os.makedirs(CFGD, exist_ok=True)
for _p in (CO + '/e2e/kerr', CO + '/e2e', CO + '/anh_run', CO + '/pkg'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())

import torch                                                          # noqa: E402

torch.set_num_threads(int(os.environ.get('SI_THREADS', '4')))
import e2e22_cert_spec as CS                                          # noqa: E402  (imports e2e22_slides_data, param_ablation_e2e20)
import objective_lin as OL                                            # noqa: E402
import objective_e2e22 as OE22                                        # noqa: E402
import e2e_objective2 as O2                                           # noqa: E402
import e2e7_certify as C7                                             # noqa: E402
from torchphys import objective3 as O3                                # noqa: E402

SL = CS.SL
PA = sys.modules['param_ablation_e2e20']
C2REF = O2.C2_REF
ENVN = {'k12': '12K', 'rt': 'RT'}
HEAD_MIN, ZZ_MIN, C22_FLOOR = C7.HEAD_MIN, C7.ZZ_MIN, 0.5655
T_MAX = 100e-6
CHANNELS = PA.CHANNELS                                                # deck grouping (wrapper SE / DW / intensity folded in)
CH_LABEL = PA.CH_LABEL
SUM_KEYS = PA.SUM_KEYS
RUNS = dict(E2E22=('E2E22', 199), E2E22R=('E2E22R', 199), E2E23B2=('E2E23B2', 199), E2E23R=('E2E23R', 199))
CERT_DIR = dict(E2E23R='cert_it199')                                  # 12/16: E2E23R it 199 evaluated into cert_it199


def load(name):
    """closed fine-mesh BEM solution of a design (the certified geometry) with its certificate and wrapper timing."""
    if name == 'seed':
        z = np.load(E2E + '/geom_vs_tuning_fab/seed_z180.npz')
        cert = json.load(open(E2E + '/runs/E2E22/cert_seed_global/certify10_it-1.json'))
        s18 = json.load(open(CO + '/runs_anh/E2E22/scalars18_it-1.json'))
        zi = float(z['z_um']) * 1e-3
        npz = E2E + '/geom_vs_tuning_fab/seed_z180.npz'
    else:
        run, it = RUNS[name]
        npz = f'{CO}/runs_anh/{run}/closed_it{it}.npz'
        z = np.load(npz)
        cert = json.load(open(f'{E2E}/runs/{run}/{CERT_DIR.get(run, "cert_global")}/certify10_it{it}.json'))
        s18 = json.load(open(f'{CO}/runs_anh/{run}/scalars18_it{it}.json'))
        zi = float(z['z_ion'])
    return dict(name=name, C=np.asarray(z['C'], float)[:81], Q=np.asarray(z['Q'], float), z=zi, tau=float(cert['tau_us']) * 1e-6,
                t_w=float(s18['t_w']), t_gap=float(s18['t_gap']), cert=cert, npz=npz)


# ------------------------------------------------------------------------------------------------------------- inputs + overrides
def _apply(S, ov):
    kind, path, val = ov
    if kind == 'anchor':
        S['cal']['anchors'][S['e2e']['anchor']] *= float(val)
        return
    if kind == 'alpha':                     # surface exponent with the single-ion anchor kept at 0.97 MHz (param_ablation_e2e20._alpha)
        h = S['cal']['heat']
        S['cal']['anchors'][S['e2e']['anchor']] *= (2 * math.pi * 0.97e6 / h['omega0']) ** (float(val) - h['alpha_f'])
        h['alpha_f'] = float(val)
        return
    root = dict(params=S['cfg']['params'], cal=S['cal'], cfg=S['cfg'], e2e=S['e2e'])[kind]
    ks = path.split('.')
    d = root
    for k in ks[:-1]:
        d = d[k]
    if isinstance(val, tuple) and val and val[0] == 'x':
        d[ks[-1]] = d[ks[-1]] * float(val[1])
    else:
        d[ks[-1]] = val


def _h(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def inputs(env, rho='loop', overrides=None):
    """dict(cfg, cal, e2e, vmax): the campaign inputs of env (rho 'loop' = the loop's detuning rule rho = min(5.672, cap / (1.05 s D));
    a number = rho_max fixed at that value (1.0 = the conventional detuning Delta0)), with overrides applied; a changed calibration is
    written to out/verify_eval/cfg/calib_<hash>.json and referenced from the config and the spec."""
    S = SL.inputs(ENVN[env], rho if rho == 'loop' else (None if rho is None else float(rho)))
    S = copy.deepcopy(S)
    cal0 = json.load(open(S['cfg']['calib']))
    S['cal'] = copy.deepcopy(cal0)
    for ov in overrides or ():
        _apply(S, ov)
    if S['cal'] != cal0:
        p = os.path.join(CFGD, f"calib_{_h(S['cal'])}.json")
        if not os.path.exists(p):
            json.dump(S['cal'], open(p, 'w'), indent=1)
        S['cfg']['calib'] = p
    S['e2e']['calib'] = S['cfg']['calib']
    if 'e2e22' in S['cfg'] and 'rf' in S['e2e']:          # the RF limit lives in both places (rf_op refuses a mismatch)
        S['e2e']['rf'] = dict(S['e2e']['rf'], V_max=float(S['cfg']['e2e22']['V_max']))
    return S


_INST = [None]


def _install(cfg):
    key = _h(cfg)
    if _INST[0] != key:
        OE22.install(copy.deepcopy(cfg), log=None)
        CS._CUR[0] = None                                     # the certifier module re-installs on its next ensure()
        _INST[0] = key


def spec(env, a2, T, tau, t_w, t_gap, rho='loop', overrides=None):
    S = inputs(env, rho, overrides)
    S['e2e'].update(a2=float(a2), T=float(T), tau_r=float(tau), t_w=float(t_w), t_gap=float(t_gap))
    return S


def channels(v):
    rl = float(v['r_lin'])
    out = {c: float(sum(float(v[k]) for k in ks)) for c, ks in CHANNELS.items()}
    tot = sum(float(v[k]) for k in SUM_KEYS)
    if rl == rl and abs(tot / rl - 1) > 1e-9:
        raise AssertionError((tot, rl))
    return out


def evaluate(D, env, a2, T, tau=None, t_w=None, t_gap=None, overrides=None, rho='loop', want_grad=False, C=None, Q=None):
    S = spec(env, a2, T, D['tau'] if tau is None else tau, D['t_w'] if t_w is None else t_w, D['t_gap'] if t_gap is None else t_gap,
             rho, overrides)
    _install(S['cfg'])
    v, objs, dFdQ = OL.build3L(np.asarray(D['C'] if C is None else C, float), np.asarray(D['Q'] if Q is None else Q, float),
                               dict(vmax=S['vmax'], e2e=S['e2e']), want_grad=want_grad)
    out = {}
    for k, x in v.items():
        if isinstance(x, bool):
            out[k] = x
        elif isinstance(x, (int, float, np.floating)):
            out[k] = float(x)
        elif torch.is_tensor(x) and x.numel() == 1:
            out[k] = float(x)
        elif k in ('nbar', 'Gamma', 'nbar_rad', 'f_rad_MHz') and x is not None:
            out[k] = [float(y) for y in np.asarray(x, float).ravel()]
    out['channels'] = channels(out)
    out['ok'] = (not out.get('e2e_infeasible', False)) and bool(out.get('policy_feasible', True)) and float(T) <= T_MAX * (1 + 1e-9)
    if want_grad:
        out['_objs'], out['_dFdQ'] = objs, dFdQ
    return out


_FEAS = {}


def feas(D, a2, env='k12', overrides=None, C=None):
    """heads / zigzag / C22 feasibility at a2 (the inputs that matter: vmax, the RF limits; env only through them)."""
    S = spec(env, a2, 20e-6, D['tau'], D['t_w'], D['t_gap'], 'loop', overrides)
    C_ = np.ascontiguousarray(D['C'] if C is None else C, dtype=float)
    # 11/04: keyed on the content of C (was D['name'] + id(C); ids are reused after an array is freed -> stale hits, found by fork B)
    key = (hashlib.md5(C_.tobytes()).hexdigest(), C_.shape, round(float(a2) / C2REF, 6), _h(S['e2e'].get('rf')), _h(S['cfg'].get('e2e22')),
           float(S['vmax']))
    if key not in _FEAS:
        _install(S['cfg'])
        sp = dict(vmax=S['vmax'], e2e=S['e2e'])
        try:
            hx, hz, ok = O2.heads(C_, float(a2), sp)
        except RuntimeError:
            hx, hz, ok = 0.0, 0.0, False
        zz = O3.zz_at(C_, float(a2), sp)
        _FEAS[key] = dict(ok=bool(ok and min(hx, hz) >= HEAD_MIN and zz['ZZ'] >= ZZ_MIN and abs(zz['C22']) >= C22_FLOOR),
                          Hx=float(hx), Hz=float(hz), ZZ=float(zz['ZZ']), C22=float(abs(zz['C22'])))
    return _FEAS[key]


OPS = ('a2', 'T_us', 'tau_us', 't_w_us', 't_gap_us', 'rho_raman', 'f_gate_MHz', 'f_rf_MHz', 'V_rf_star', 'q_Ba_star', 'f_rad_Yb_MHz', 'C22',
       'eta_g', 'p_se', 'nbar_gate', 'Gam_gate', 'sigE_Vm', 'ZZ', 'f1_MHz', 'f2_MHz', 'f3_MHz', 'f4_MHz')


def op_params(v, D=None, f=None):
    """operating parameters of an evaluation (+ feasibility numbers): a2 / C2ref, T, tau_r, t_w, t_g, rho, lambda, z, f_gate, f_rf, ..."""
    o = {k: v.get(k) for k in OPS if k in v}
    o['a2_C2ref'] = float(v['a2']) / C2REF if 'a2' in v else None
    if 'rho_raman' in v:
        o['lambda_nm'] = lam_nm(float(v['rho_raman']))
    if D is not None:
        o['z_um'] = D['z'] * 1e3
    if f is not None:
        o.update(Hx=f['Hx'], Hz=f['Hz'], ZZ_margin=f['ZZ'], C22_feas=f['C22'], feasible_geom=f['ok'])
    return o


# Raman detuning <-> wavelength (E2E20 README): rho = h(Delta0) / h(Delta), h(Delta) = w_f / (|Delta| (|Delta| + w_f)), w_f = 99.8 THz
# (Yb+ fine structure), Delta0 = -15.3 THz at 376.6 nm; red detuning from the 2S1/2-2P1/2 line at 369.5 nm.
W_F, D0, LAM0 = 99.8e12, 15.3e12, 376.6e-9


def lam_nm(rho):
    h0 = W_F / (D0 * (D0 + W_F))
    hd = h0 / rho                                            # |Delta| (|Delta| + w_f) = w_f / hd
    a = 1.0
    d = (-W_F + math.sqrt(W_F ** 2 + 4 * W_F / hd)) / 2
    c = 299792458.0
    nu0 = c / LAM0 + D0                                      # resonance frequency implied by Delta0 at 376.6 nm (369.5 nm line)
    return c / (nu0 - d) * 1e9 * a


def jdump(obj, path):
    tmp = path + '.tmp'
    json.dump(obj, open(tmp, 'w'), indent=1, default=float)
    os.replace(tmp, path)
