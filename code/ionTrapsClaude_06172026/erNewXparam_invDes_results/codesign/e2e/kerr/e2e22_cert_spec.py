"""e2e22_cert_spec.py -- objective inputs of the E2E22 certifier (2026-10-30, user: "Please tape out ... These are our new designs of
record.  Prepare the tapeout zip as we have previous designs"; designs E2E22 it 199 / E2E22R it 199, certification "Full, as for E2E16").

Symbols: a2 = axial curvature (V/um^2; C2,ref = 9.7095e-5), T = MS-pulse duration, tau = its sin^2 ramp time (tau_r),
t_w = wrapper length, t_gap = wrapper-MS gap, r = r_lin (sum of the channel infidelities), C = BEM multipoles, Q = 4 x 4 surface-noise tensor.

  spec(env, a2, T, tau, t_w, t_gap): the loop's own inputs, E2E20_2026-10-27/scripts/e2e22_slides_data.inputs(<env>, 'loop') (calibration,
      gate configuration, detuning rule rho <= 5.672, stray and radial occupation of the campaign config, V_rf <= 150 V with Omega_rf at the
      q = 0.4 / 150 V corner, bias 0, electrode noise 0; reproduces the Lambda metrics.csv of E2E22 / E2E22R at it -1 to <= 4e-10), with the
      given scalars.  The campaign config travels in spec['_cfg'], the environment name in spec['_env'].
  ensure(spec): objective_e2e22.install(<that config>) when the installed environment differs (the 12 K and RT configs differ in the heating
      anchor, the radial occupation and the stray setting; one certifier process evaluates both environments).
  strip(spec): the spec without the private keys (what objective_lin.build3L / heads / zz_at receive).
Environments: k12 = cfg/E2E22_12K.json (campaign E2E22), rt = cfg/E2E22R_RT.json (campaign E2E22R)."""
import copy
import os
import sys

R = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results'
X = R + '/e2e_fidelity/E2E20_2026-10-27'
if X + '/scripts' not in sys.path:
    sys.path.insert(0, X + '/scripts')
_argv = sys.argv
sys.argv = sys.argv[:1]                       # e2e22_slides_data reads its environments from sys.argv at import
try:
    import e2e22_slides_data as SL            # noqa: E402
finally:
    sys.argv = _argv
import objective_e2e22 as OE22                # noqa: E402

ENVS = {'k12': '12K', 'rt': 'RT'}
RUN_ENV = {'E2E22': 'k12', 'E2E22R': 'rt'}
CFG_PATH = {e: os.path.join(X, 'cfg', SL.CFGS[n]) for e, n in ENVS.items()}
_CUR = [None]


def spec(env, a2, T, tau, t_w, t_gap):
    if env not in ENVS:
        raise SystemExit(f'e2e22_cert_spec: no E2E22 environment {env!r} (known: {sorted(ENVS)})')
    S = SL.inputs(ENVS[env], 'loop')
    e = S['e2e']
    e.update(a2=float(a2), T=float(T), tau_r=float(tau), t_w=float(t_w), t_gap=float(t_gap))
    return dict(vmax=S['vmax'], e2e=e, _cfg=S['cfg'], _env=env)


def install(env):
    OE22.install(copy.deepcopy(SL.inputs(ENVS[env], 'loop')['cfg']), log=print if _CUR[0] is None else None)
    _CUR[0] = env


def ensure(sp):
    env = sp.get('_env') if isinstance(sp, dict) else None
    if env is not None and env != _CUR[0]:
        OE22.install(copy.deepcopy(sp['_cfg']), log=None)
        _CUR[0] = env


def strip(sp):
    return {k: v for k, v in sp.items() if not k.startswith('_')} if isinstance(sp, dict) else sp


def current():
    return _CUR[0]
