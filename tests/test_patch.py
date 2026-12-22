"""test_patch.py -- recompute the correlated-surface-noise study (Supplementary table of correlated patches) and compare with the
stored result.

Runs patch22.py (scripts/paper_figs_e2e22) with its output in tests/out/patch.  The study reads the stored fine-mesh solutions: the
patch responses psiQ and panel areas of closed_it199.npz of E2E23B2 and E2E23R, the conventional design's solution, and the heating
calibration geometry.  From them it builds the surface-noise tensor Q_l for patch potentials with a Gaussian correlation of length
l = 0-200 um, and evaluates r with Q_l.  It then evaluates r with the noise spectral exponent alpha = 0 or 2 and the noise amplitude
x0.1 or x10.  This covers the conventional design and protocol, the conventional design at its best (a2, T), and the two designs at
their best (a2, T), in both environments.  Every row's r and error channels are compared with
scripts/paper_figs_e2e22/out/verify_bem/patch_corr_e2e23.json, from which the table's numbers were taken.
CPU only, about an hour.
usage: python3 tests/test_patch.py"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                         # noqa: E402

TOL = 1e-6


def main():
    C.check_paths()
    out = os.path.join(C.OUT, 'patch')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    C.log('patch22.py -> tests/out/patch (about an hour)')
    rc = C.run([sys.executable, os.path.join(C.PF22, 'patch22.py')], C.SUR, os.path.join(out, 'patch22.log'),
               env=dict(VPT_PATCH_OUT=out, PATCH_DES='E2E23B2,E2E23R', PATCH_TAG='e2e23'))
    if rc:
        sys.exit(f'patch22.py failed (exit {rc}); see tests/out/patch/patch22.log')
    new = json.load(open(os.path.join(out, 'patch_corr_e2e23.json')))
    ref = json.load(open(os.path.join(C.PF22, 'out', 'verify_bem', 'patch_corr_e2e23.json')))
    key = lambda r: (r['variant'], r['design'], r['point'])                     # noqa: E731
    rr = {key(r): r for r in ref['rows']}
    worst, bad = 0.0, []
    for r in new['rows']:
        q = rr.get(key(r))
        if q is None:
            bad.append(key(r))
            continue
        d = max([C.rel(r['r_lin'], q['r_lin'])] + [C.rel(r['channels'][c], q['channels'][c]) for c in r['channels']])
        worst = max(worst, d)
        if d > TOL:
            bad.append(key(r))
    if len(new['rows']) != len(ref['rows']):
        bad.append(f'{len(new["rows"])} rows, stored {len(ref["rows"])}')
    for k in ('ell 0|k12', 'ell 50|k12', 'alpha 2|rt'):
        s = new['summary'].get(k, {})
        if s:
            print(f'  {k}: r conventional design and protocol {s["seed_conv"]:.4e}; E2E23B2 {s["E2E23B2"]:.4e}, E2E23R {s["E2E23R"]:.4e}')
    print(f'{len(new["rows"])} rows, largest relative difference (r, channels) {worst:.1e} (tolerance {TOL:g})')
    print('PASS' if not bad else f'FAIL: {bad[:10]}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
