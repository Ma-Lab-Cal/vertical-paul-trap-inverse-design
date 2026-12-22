"""e2e16_certify.py -- certification of an E2E16 iterate (2026-10-16): e2e15_certify.py (e2e10_certify.py with the pit fix and the mesh
repair, E2E15 flush-pedestal closure convention) plus
  1. the E2E16 junction narrowing (trench16/junction16.use_narrow_convention): the closure's result is narrowed at every three-way junction
     (largest inscribed disk <= 11.8 um) and the certification mesh is built on the narrowed pads / pedestal / ground; closed_it<it>.wkt.json
     holds the narrowed geometry (what the print files use) and closed_it<it>.json 'closure' -> 'stats' -> 'junction_narrow' the record;
  2. the bias-cancellation noise model in every environment: objective_lin cfg bias_cancel_Vpm = 1 V/m (k12), 20 V/m (rt) on x and z
     (user 10/16; env E2E16_BIAS_K12 / E2E16_BIAS_RT override).
Usage: as e2e10_certify.py (same arguments)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'drc14'), os.path.join(HERE, 'drc15'), os.path.join(HERE, 'trench16')):
    sys.path.insert(0, p)
import pitfix                                                             # noqa: E402

sys.argv = [os.path.join(HERE, 'e2e10_certify.py')] + sys.argv[1:]
import e2e10_certify as CE                                                # noqa: E402  (parses sys.argv at import; puts surrogate3d on the path)
import fabclose as FC                                                     # noqa: E402
import junction16 as JN                                                   # noqa: E402

BIAS = dict(k12=float(os.environ.get('E2E16_BIAS_K12', '1.0')), rt=float(os.environ.get('E2E16_BIAS_RT', '20.0')))
_SE = CE.spec_env


def spec_env(gcfg, a2, T, tau, env, log_dir=None, workers=4):
    s = _SE(gcfg, a2, T, tau, env, log_dir=log_dir, workers=workers)
    if env not in BIAS:
        raise SystemExit(f'e2e16_certify: no bias field defined for environment {env!r}')
    s['e2e']['bias_cancel_Vpm'] = BIAS[env]
    return s


CE.spec_env = spec_env
pitfix.install()                                                          # before main() builds the certification mesh
FC.use_flush_convention()
JN.use_narrow_convention()
print(f'[E2E16 certify] junction narrowing on the closure; bias-cancellation noise {BIAS} V/m', flush=True)
CE.main()
