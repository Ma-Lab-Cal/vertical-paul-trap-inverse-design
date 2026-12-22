"""test_loop_step.py -- start the E2E23B2 run afresh (run_e2e23h.sh, 12 K configuration) for one iteration and compare it with the
stored run.

The launcher builds the conventional design's loop mesh, evaluates the start (iteration -1), takes one optimisation step (BEM forward +
adjoint on the server, the gate model's autograd backward, the constrained geometry update) and evaluates iteration 0.  Every numeric
column of its metrics.csv is compared with the same rows of runs/E2E23B2/metrics.csv; timing columns are skipped.
The stored run used a B200 GPU server.  Iteration -1 is held to 1e-6 (with a CPU server it agreed to 6e-10).  A different server
(another GPU or the CPU, whose multithreaded sums are not reproducible either) changes the last digits of the gradient.  The step's
constrained projection and the re-meshing amplify that, so iteration 0 is held to
  - 1e-4 in r, r_lin, a2, T, z_ion_um, C22 and f_axial_MHz;
  - 1e-2 in the other physics columns (the largest differences are in the bias voltages v_*, which the bias policy chooses along a
    nearly flat direction);
  - not at all in the layout diagnostics (panel count N, trench, DRC, closure, junction and pad areas and counts).  These are measured
    on the re-meshed layout and jump with sub-nanometre changes of the geometry: two CPU runs gave 48 and 94 um2 of trench narrower
    than 8 um (stored 49).  They are printed.
The run record is moved to tests/out/loop/ afterwards.
Needs a BEM server (README, "Installation"), given by CODESIGN_LAMBDA_URL (default http://127.0.0.1:8765/); 15-30 minutes with a
CPU server, a few minutes with a GPU.
usage: CODESIGN_LAMBDA_URL=http://127.0.0.1:8765/ python3 tests/test_loop_step.py"""
import csv
import math
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                         # noqa: E402

TAG = 'TEST_LOOP_12K'
KEY = ('r_lin', 'r', 'a2', 'T_us', 'z_ion_um', 'C22', 'f_axial_MHz')
TOL_KEY = {-1: 1e-6, 0: 1e-4}
TOL = {-1: 1e-6, 0: 1e-2}
TOL_LAYOUT = {-1: 1e-6}                                                    # iteration 0: printed, not compared
LAYOUT = ('trench_', 'drc_', 'drc40_', 'fab_', 'jn_', 'tie_', 'gap_', 'pad_', 'strip_')
LAYOUT_COLS = ('N', 'gmax_um', 'dmin_um', 'podium_fill_um2', 'guard_n', 'cbmin_n', 'n_gap_rows', 'n_push')
ZERO = 1e-9                                                                # |values| below this count as zero


def skip(k):
    return k == 'it' or k == 't_iter' or k.startswith('t_') or k.endswith('_t_s') or k == 'n_eval'


def layout(k):
    return k in LAYOUT_COLS or k.startswith(LAYOUT)


def compare(new, ref):
    """compare the rows of two metrics.csv files; returns the failures."""
    bad = []
    for it in sorted(new):
        a, b = new[it], ref[it]
        worst = dict(key=(0.0, None), phys=(0.0, None), layout=(0.0, None))
        for k in a:
            if skip(k):
                continue
            x, y = num(a[k]), num(b.get(k))
            if x is None or y is None:
                if (x is None) != (y is None) and a[k] != b.get(k):
                    bad.append(f'it {it} {k}: {a[k]} vs {b.get(k)}')
                continue
            d = C.rel(x, y) if max(abs(x), abs(y)) > ZERO else 0.0
            g = 'key' if k in KEY else 'layout' if layout(k) else 'phys'
            if d > worst[g][0]:
                worst[g] = (d, k)
        vals = ', '.join(f'{k} {num(a[k]):.6g} (stored {num(b[k]):.6g})' for k in KEY if k in a and num(a[k]) is not None)
        print(f'  it {it}: {vals}')
        for g, tol, lab in (('key', TOL_KEY, 'these columns'), ('phys', TOL, 'other physics columns'),
                            ('layout', TOL_LAYOUT, 'layout diagnostics')):
            d, k = worst[g]
            t = tol.get(it)
            print(f'    {lab}: largest relative difference {d:.1e} ({k or "-"})' + (f', tolerance {t:g}' if t else ', not compared'))
            if t and d > t:
                bad.append(f'it {it}: {k} differs by {d:.1e}')
    return bad


def rows(path):
    return {int(float(r['it'])): r for r in csv.DictReader(open(path))}


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def main():
    C.check_paths()
    url = C.server_url()
    run_dir, link = os.path.join(C.RUNS, TAG), os.path.join(C.RUNS_ANH, TAG)
    out = os.path.join(C.OUT, 'loop')
    for p in (link,):
        if os.path.islink(p):
            os.remove(p)
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    C.log(f'run_e2e23h.sh {TAG} 1 fresh (BEM server {url})')
    rc = C.run(['bash', 'run_e2e23h.sh', TAG, '1', 'fresh'], os.path.join(C.X, 'scripts'), os.path.join(out, 'launcher.log'),
               env=dict(ENVN='12K', CFG=os.path.join(C.X, 'cfg', 'E2E22_12K.json'), CODESIGN_LAMBDA_URL=url, GUARD='0', PY=sys.executable))
    if os.path.islink(link):
        os.remove(link)
    if os.path.isdir(run_dir):
        shutil.move(run_dir, os.path.join(out, TAG))
    met = os.path.join(out, TAG, 'metrics.csv')
    if rc or not os.path.exists(met):
        sys.exit(f'the run failed (exit {rc}); see tests/out/loop/{TAG}/stdout.txt')
    bad = compare(rows(met), rows(os.path.join(C.RUNS, 'E2E23B2', 'metrics.csv')))
    print('PASS' if not bad else f'FAIL: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
