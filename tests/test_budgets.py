"""test_budgets.py -- re-evaluate the headline numbers from the stored fine-mesh solutions and compare with the stored results.

Runs studies22.py budgets (scripts/paper_figs_e2e22) with its output in tests/out/budgets: the gate infidelity r (sum of the error
channels of the objective) and every channel of
  seed_conventional@k12 / @rt          the conventional design and protocol (a2 = C2ref, T = 15.94085 us, tau = 1.5 us, t_w = 2 us,
                                       t_g = 0, rho = 1, ion height 180 um) in the 12 K (k12) and room-temperature (rt) environment
  seed_conventional_looprho@k12 / @rt  the same with the campaign's detuning rule (= the campaigns' starting point)
  seed_cert@k12 / @rt                  the conventional design at its own best (a2, T)
  E2E23B2_cert@k12 / @rt, E2E23R_...   the two designs at their best (a2, T) per environment (from the fine-mesh evaluation)
  E2E23B2_loopop@..., E2E23R_loopop@.. the designs at the campaign's own final (a2, T)
Symbols: a2 = axial curvature (C2ref = 9.7095e-5 V/um^2, the conventional design's); T = MS pulse duration; tau = sin^2 ramp time;
t_w = wrapper length; t_g = wrapper-MS gap; rho = Raman detuning / Delta0.
Inputs: runs/E2E22 (conventional design, iteration -1), geom_vs_tuning_fab/seed_z180.npz, runs/E2E23B2 and runs/E2E23R
(closed_it199.npz, certify10_it199.json, scalars*_it199.json).  CPU only, about 5 minutes.
usage: python3 tests/test_budgets.py"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                         # noqa: E402

TOL = 1e-6


def main():
    C.check_paths()
    out = os.path.join(C.OUT, 'budgets')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    C.log('studies22.py budgets -> tests/out/budgets (about 5 min)')
    rc = C.run([sys.executable, os.path.join(C.PF22, 'studies22.py'), 'budgets'], C.SUR, os.path.join(out, 'budgets.log'),
               env=dict(VPT_VERIFY_OUT=out, VPT_BUDGET_DESIGNS='seed E2E23B2 E2E23R'))
    if rc:
        sys.exit(f'studies22.py failed (exit {rc}); see tests/out/budgets/budgets.log')
    ref = json.load(open(os.path.join(C.PF22, 'out', 'verify_eval', 'budgets.json')))['points']
    new = json.load(open(os.path.join(out, 'budgets.json')))['points']
    worst, bad = 0.0, []
    for k, v in new.items():
        a = ref[k]
        d = max([C.rel(a['r'], v['r'])] + [C.rel(a['channels'][c], v['channels'][c]) for c in v['channels']])
        worst = max(worst, d)
        if d > TOL or a['feasible'] != v['feasible']:
            bad.append(k)
        print(f'  {k:32s} r stored {a["r"]:.6e}  recomputed {v["r"]:.6e}  largest relative difference (r, channels) {d:.1e}')
    for env, des in (('k12', 'E2E23B2'), ('rt', 'E2E23R')):
        c, d = new[f'seed_conventional@{env}']['r'], new[f'{des}_cert@{env}']['r']
        print(f'  {env}: conventional design and protocol r = {c:.4e}; {des} r = {d:.4e}; reduction x{c / d:.2f}')
    print(f'{len(new)} points, largest relative difference {worst:.1e} (tolerance {TOL:g})')
    print('PASS' if not bad else f'FAIL: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
