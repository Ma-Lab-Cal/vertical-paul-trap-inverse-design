"""e2e22_certify.py -- certification of an E2E22 / E2E22R iterate (2026-10-30, user: "Please tape out ... These are our new designs of
record.  Prepare the tapeout zip as we have previous designs"; E2E22 + E2E22R, certification "Full, as for E2E16"): e2e18_certify.py
(e2e16_certify.py = closure + junction narrowing + pit fix + mesh repair + fine BEM; global (a2, T) search; failed evaluations and
voltage-policy failures logged as infeasible points) with
  - the E2E22 objective (objective_e2e22 on objective_e2e20 on objective v6 'wrap') and the loop's own inputs (e2e22_cert_spec.spec =
    E2E20_2026-10-27/scripts/e2e22_slides_data.inputs(env, 'loop')) instead of the certifier's e7cfg spec: environment k12 =
    cfg/E2E22_12K.json, rt = cfg/E2E22R_RT.json, the config re-installed whenever an evaluation switches environment;
  - the iterate's wrapper length t_w and gap t_gap (runs_anh/<run>/scalars18_it<it>.json) and ramp tau_r held fixed, (a2, T) scanned;
  - T capped at the campaign bound, 100 us (cfg e2e20_launch.T_max_s, the top of the T100 wrapper table);
  - the e2e16 bias-cancellation term off (E2E16_BIAS_K12 = E2E16_BIAS_RT = 0: the campaigns ran --bias 0 --electrode-noise 0);
  - no GGI cross-check (--no-ggi added: the v4 joint channel does not apply to the v6 objective);
  - mesher_tiny_accept (as the E2E18 certifications; --no-tiny-accept turns it off).
Feasibility as the loop (shim heads >= 600 V/m, zigzag margin ZZ >= 0.25, |C22| >= 0.5655; env E2E22_C22_FLOOR overrides the floor).
Symbols: a2 = axial curvature, T = MS-pulse duration, r = r_lin (sum of the channel infidelities), C22 = RF quadrupole coefficient,
ZZ = zigzag (chain-stability) margin, Omega_rf = RF drive frequency (f_rf_MHz = Omega_rf / 2 pi; set at the q = 0.4 / 150 V corner).
Usage (cwd ionTrapsSurrogate): python3 e2e22_certify.py <run> <it> --env k12|rt --others rt|k12 --a2T-global --out <dir>
                               [--cq <closed npz>] [--reuse-bem] [--objective-version 4 --no-a2-hinge: accepted, no effect]
-> <dir>/certify10_it<it>.json (+ cert_errors.json); without --cq the closure and fine BEM go to runs_anh/<run>/closed_it<it>.*"""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'drc14'), os.path.join(HERE, 'drc15'), os.path.join(HERE, 'trench16')):
    sys.path.insert(0, p)
argv = sys.argv[1:]
if '--v6-config' in argv:
    raise SystemExit('e2e22_certify: the config follows from the environment (cfg/E2E22_12K.json, cfg/E2E22R_RT.json); no --v6-config')
run, it = argv[0], argv[1]
env_d = argv[argv.index('--env') + 1]
os.environ['E2E16_BIAS_K12'] = '0'
os.environ['E2E16_BIAS_RT'] = '0'
if '--no-ggi' not in argv:
    argv.append('--no-ggi')
if '--no-tiny-accept' in argv:
    argv.remove('--no-tiny-accept')
else:
    import mesher_tiny_accept
    mesher_tiny_accept.install()
import e2e22_cert_spec as CS                                              # noqa: E402

if CS.RUN_ENV.get(run, env_d) != env_d:
    raise SystemExit(f'e2e22_certify: run {run} is the {CS.RUN_ENV[run]} campaign, --env {env_d} given')
CS.install(env_d)
import objective_lin as OL                                                # noqa: E402

T_MAX = float(json.load(open(CS.CFG_PATH[env_d]))['e2e20_launch']['T_max_s'])
_b3 = OL.build3L
ERRS = []                                                                 # failed evaluations: logged, never silent


def _err(kind, a2_, T_, ex):
    import traceback
    ERRS.append(dict(kind=kind, a2=a2_, T=T_, error=f'{type(ex).__name__}: {ex}'))
    print(f"[E2E22 certify] {kind} failed at a2 {a2_:.6e}{'' if T_ is None else f', T {T_ * 1e6:.3f} us'}: {type(ex).__name__}: {ex}", flush=True)
    if sum(e['kind'] == kind for e in ERRS) <= 3:
        traceback.print_exc()


def build3L_cert(C, Q, spec, *a, **k):
    """environment switch + T cap + (certifier evaluations, want_grad=False) a failed evaluation becomes an infeasible point (r nan)."""
    CS.ensure(spec)
    spec = CS.strip(spec)
    T_, a2_ = float(spec['e2e']['T']), float(spec['e2e']['a2'])
    try:
        vals, objs, dFdQ = _b3(C, Q, spec, *a, **k)
    except Exception as ex:
        if k.get('want_grad', True):
            raise
        _err('evaluation', a2_, T_, ex)
        vals = {key: float('nan') for key in CE.KEYS}
        vals.update(r_lin=float('nan'), J_dc=float('inf'), e2e_infeasible=True, policy_feasible=False, cert_error=f'{type(ex).__name__}: {ex}')
        return vals, None, None
    if T_ > T_MAX * (1 + 1e-9):
        vals['e2e_infeasible'] = True
        vals['above_T_max'] = True
    return vals, objs, dFdQ


build3L_cert._v6 = build3L_cert._e2e20 = build3L_cert._e2e22 = True      # re-installs (environment switches) keep this wrapper
OL.build3L = build3L_cert
sys.argv = [os.path.join(HERE, 'e2e10_certify.py')] + argv
import e2e10_certify as CE                                                # noqa: E402  (parses sys.argv at import)
import objective_v6 as OV                                                 # noqa: E402

CE.KEYS.extend(k for k in tuple(OV.METRIC_KEYS) + ('f_rf_MHz', 'r_car', 'r_int', 'r_wrap_se', 'r_wrap_dw', 'r_wrap_int', 'r_wrap_leak',
                                                    'r_wrap_cal', 't_w_us', 't_gap_us', 'policy_feasible', 'e2e_infeasible')
               if k not in CE.KEYS)
if os.environ.get('E2E22_C22_FLOOR'):
    CE.C7.C22_FLOOR = float(os.environ['E2E22_C22_FLOOR'])


class _Guarded:
    """CE.O2 / CE.O3 proxies: the spec's environment is installed and its private keys removed before heads / zz_at; a voltage-policy
    failure inside the feasibility test marks that a2 infeasible instead of aborting the certification (E2E18-B it 199, 10/24)."""
    def __init__(self, mod, name, fallback):
        self._m, self._n, self._f = mod, name, fallback

    def __getattr__(self, k):
        f = getattr(self._m, k)
        if k != self._n:
            return f

        def g(C, a2_, sp, *a, **kw):
            CS.ensure(sp)
            try:
                return f(C, a2_, CS.strip(sp), *a, **kw)
            except RuntimeError as ex:
                _err(f'feasibility ({k})', float(a2_), None, ex)
                return self._f()
        return g


CE.O2 = _Guarded(CE.O2, 'heads', lambda: (0.0, 0.0, False))
CE.O3 = _Guarded(CE.O3, 'zz_at', lambda: dict(ZZ=float('-inf'), C22=float('nan')))


def _dump_errs():
    if '--out' in argv:
        json.dump(ERRS, open(os.path.join(argv[argv.index('--out') + 1], 'cert_errors.json'), 'w'), indent=1, default=float)
    print(f'[E2E22 certify] {len(ERRS)} failed evaluations / feasibility tests (cert_errors.json)', flush=True)


import atexit                                                             # noqa: E402
atexit.register(_dump_errs)
_s18 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs_anh', run, f'scalars18_it{it}.json')))
TIMING = dict(t_w=float(_s18['t_w']), t_gap=float(_s18['t_gap']))


def spec_env(gcfg, a2, T, tau, env, log_dir=None, workers=4):
    return CS.spec(env, a2, T, tau, **TIMING)


CE.spec_env = spec_env
print(f"[E2E22 certify] {run} it {it}: objective {OL.VERSIONS[4]}; design environment {env_d} ({CS.CFG_PATH[env_d]}); wrapper timing "
      f"t_w {TIMING['t_w'] * 1e6:.2f} us, t_gap {TIMING['t_gap'] * 1e6:.2f} us; T <= {T_MAX * 1e6:.0f} us; C22 floor {CE.C7.C22_FLOOR:.5f}; "
      f"heads >= {CE.C7.HEAD_MIN:.0f} V/m; ZZ >= {CE.C7.ZZ_MIN}", flush=True)
runpy.run_path(os.path.join(HERE, 'e2e16_certify.py'), run_name='__main__')
