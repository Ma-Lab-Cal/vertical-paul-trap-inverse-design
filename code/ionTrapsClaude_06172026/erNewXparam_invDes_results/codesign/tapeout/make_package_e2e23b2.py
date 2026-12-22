"""make_package_e2e23b2.py (2026-11-06) -- package of the 12 K rerun E2E23B2 (fresh from the CAD seed, drc40 support rule in the loop from
the start, e2e23h_driver with the pad-strip rows; user 11/06: "Rerun 12K").  make_package_e2e22s.py imported as a module: every stage
unchanged (environment as run_tapeout_e2e23b2.sh), except readme, whose design-history lines (written for the drc40-tuned E2E22 designs,
"E2E22 iteration 199 ... optimised for N more iterations") are replaced by this campaign's history, and the title names one design.
usage: python3 make_package_e2e23b2.py [stage ...]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_package_e2e22s as M22S                          # noqa: E402

MP = M22S.MP
log = MP.log


def stage_readme():
    M22S.stage_readme()
    p = os.path.join(MP.PKG, 'README.txt')
    lines = open(p).read().split('\n')
    out, i = [], 0
    while i < len(lines):
        s = lines[i]
        hit = [l for l in MP.LABELS if s.startswith(f'  {l:<13}  {MP.RUNS[l][0]}, iteration {MP.RUNS[l][1]}:')]
        if hit:
            run, it, env = MP.RUNS[hit[0]]
            assert lines[i + 1].lstrip().startswith('more iterations with the LLNL support rule'), lines[i + 1]
            what = '12 K trap' if env == 'k12' else 'room-temperature trap'
            out.append(f'  {hit[0]:<13}  {run}, iteration {it} (the final iterate): designed for a {what}.  Optimised from the CAD seed for')
            out.append(f'                 {it} iterations with the LLNL support rule below enforced throughout; objective of the E2E22 designs.')
            i += 2
            continue
        out.append(s)
        i += 1
    n = len(MP.LABELS)
    if n == 1:
        out[0] = out[0].replace('ion-trap designs', 'ion-trap design')
        out[1] = '=' * len(out[0])
    txt = '\n'.join(out)
    assert 'more iterations with the LLNL support rule' not in txt
    open(p, 'w').write(txt)
    log('README.txt: design history lines rewritten for the fresh campaign')


STAGES = dict(M22S.STAGES, readme=stage_readme)

if __name__ == '__main__':
    for s in (sys.argv[1:] or ['stl', 'fix', 'step', 'clear', 'it0', 'render', 'drcheck', 'stlgaps', 'seamcheck', 'support40', 'meshgate',
                               'readme', 'zip']):
        log(f'--- stage {s}')
        STAGES[s]()
