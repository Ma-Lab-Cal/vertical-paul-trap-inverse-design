"""test_print_files.py -- re-run the independent print-file check on the print files in print/ and compare with print/checks/.

For each state (it0 = the conventional design as printed, E2E23B2_it199, E2E23R_it199) the zip is unpacked to tests/out/print/<state>
and codesign/tapeout/verify_print_1107.py checks its STL and STEP (closed manifold skin, sections every 0.25 um: smallest gap between
electrodes, widest gap in the top lip, overhangs; STEP solids and volumes).  Its summary is compared with print/checks/verify_<state>.json
(written when the files were made): every STL value, and the STEP's solids, surfaces, volumes, bounding boxes and verdict.  The STEP
check also samples the STEP surface with a gmsh surface mesh, whose node count varies slightly from run to run (multithreaded meshing);
from that sample only the largest distance of the STEP surface outside the STL skin is compared (to 0.1 um).
The test checks that the check reproduces, not that every verdict is PASS: two stored verdicts read FAIL and are superseded by finer
checks in print/checks/ (README, "Data").
Needs gmsh for the STEP part; about 3-5 minutes per state.
usage: python3 tests/test_print_files.py [state ...]"""
import json
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                         # noqa: E402

STATES = ['it0', 'E2E23B2_it199', 'E2E23R_it199']
VERIFY = os.path.join(C.R, 'codesign', 'tapeout', 'verify_print_1107.py')
STEP_KEYS = ('entities', 'solids', 'surfaces', 'solid', 'volume_um3', 'volume_stl_um3', 'volume_rel_diff', 'bbox_mm', 'n_errors', 'verdict')


def numbers(d, prefix=''):
    """flatten the numeric / boolean leaves of a json object (paths and timings left out)."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ('t_s', 'stl', 'step', 'file', 'path'):
                continue
            out.update(numbers(v, f'{prefix}{k}.'))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(numbers(v, f'{prefix}{i}.'))
    elif isinstance(d, (int, float, bool)):
        out[prefix[:-1]] = d
    return out


def main():
    C.check_paths()
    states = sys.argv[1:] or STATES
    root = os.path.join(C.OUT, 'print')
    bad = []
    for s in states:
        d = os.path.join(root, s)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(root, exist_ok=True)
        with zipfile.ZipFile(os.path.join(C.ROOT, 'print', s + '.zip')) as z:
            z.extractall(root)
        C.log(f'{s}: verify_print_1107.py')
        chk = os.path.join(root, 'checks')
        rc = C.run([sys.executable, VERIFY, d, s, chk], C.SUR, os.path.join(root, f'verify_{s}.log'))
        if rc:
            bad.append(s)
            print(f'  {s}: verify_print_1107.py failed (exit {rc}); see tests/out/print/verify_{s}.log')
            continue
        new = json.load(open(os.path.join(chk, f'verify_{s}.json')))
        ref = json.load(open(os.path.join(C.ROOT, 'print', 'checks', f'verify_{s}.json')))
        for d in (new, ref):
            d['step_main'] = {k: v for k, v in d.get('step_file', {}).items() if k in STEP_KEYS}
        n = {k: v for part in ('stl_file', 'summary', 'step_main') for k, v in numbers(new[part], part + '.').items()}
        r = {k: v for part in ('stl_file', 'summary', 'step_main') for k, v in numbers(ref[part], part + '.').items()}
        diff = [k for k in sorted(set(n) | set(r)) if k not in n or k not in r or
                (n[k] != r[k] if isinstance(n[k], bool) or isinstance(r[k], bool) else C.rel(n[k], r[k]) > 1e-6)]
        if new['step_main'].get('verdict') != ref['step_main'].get('verdict'):
            diff.append('step_file.verdict')
        mo = [d.get('step_file', {}).get('dist_to_stl_um', {}).get('max_outside') for d in (new, ref)]
        if None not in mo and abs(mo[0] - mo[1]) > 0.1:
            diff.append('step_file.dist_to_stl_um.max_outside')
        sm = new['summary']
        vs = [(x['summary']['verdict'], x['step_main'].get('verdict')) for x in (new, ref)]
        print(f'  {s}: {new["stl_file"]["triangles"]} triangles; smallest gap {sm["min_gap_um"]} um, widest top gap '
              f'{sm["widest_top_gap_um"]} um, largest overhang {sm["max_overhang_um"]} um; verdicts layout {vs[0][0]}, STEP {vs[0][1]} '
              f'(stored {vs[1][0]}, {vs[1][1]}); STEP surface at most {mo[0]:.3f} um outside the STL (stored {mo[1]:.3f}); '
              f'{len(n)} values compared, {len(diff)} differ' + (f': {diff[:8]}' if diff else ''))
        if diff:
            bad.append(s)
    print('PASS' if not bad else f'FAIL: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
