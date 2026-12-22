"""test_figures.py -- regenerate the manuscript's figures and Supplementary tables and compare them with reference/.

Runs the figure scripts of scripts/paper_figs_e2e22 with VPT_FIGURES=tests/out/figures, renders every page of each new PDF and of
reference/figures/<name>.pdf at 100 dpi (pdftoppm, from poppler-utils) and compares the pixels; then runs make_numbers22.py and
make_si_tables22.py (they write out/tex/ in the script folder) and compares the .tex files with reference/tex/.
Figure PDFs: fig1_concept (fig1_overview.py), fig2_results, fig4_devices, si_filter (si_filter22.py), si_fullbudget, si_params,
si_traces.  The Supplementary tables of the manuscript are si_tables/fullbudget.tex and si_tables/patch.tex; the other generated
files are kept for completeness.  Pixel-identical output needs the library versions of requirements.txt (fonts and anti-aliasing
differ between matplotlib / VTK versions).
usage: python3 tests/test_figures.py"""
import filecmp
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                         # noqa: E402

FIGS = [('fig1_overview', 'fig1_concept'), ('fig2_results', 'fig2_results'), ('fig4_devices', 'fig4_devices'),
        ('si_filter22', 'si_filter'), ('si_fullbudget22', 'si_fullbudget'), ('si_params22', 'si_params'), ('si_traces22', 'si_traces')]
TABLES = ['make_numbers22', 'make_si_tables22']


def render(pdf, stem):
    subprocess.run(['pdftoppm', '-r', '100', '-png', pdf, stem], check=True)
    return sorted(glob.glob(stem + '*.png'))


def main():
    C.check_paths()
    if shutil.which('pdftoppm') is None:
        sys.exit('pdftoppm not found (install poppler-utils)')
    out = os.path.join(C.OUT, 'figures')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    bad = []
    for script, name in FIGS:
        C.log(f'{script}.py')
        rc = C.run([sys.executable, script + '.py'], C.PF22, os.path.join(out, script + '.log'), env=dict(VPT_FIGURES=out))
        new = os.path.join(out, name + '.pdf')
        if rc or not os.path.exists(new):
            bad.append(name)
            print(f'  {name}: script failed (exit {rc}); see tests/out/figures/{script}.log')
            continue
        a = render(new, os.path.join(out, 'new_' + name))
        b = render(os.path.join(C.REF, 'figures', name + '.pdf'), os.path.join(out, 'ref_' + name))
        if len(a) != len(b):
            bad.append(name)
            print(f'  {name}: {len(a)} pages, reference {len(b)}')
            continue
        for pa, pb in zip(a, b):
            ia, ib = np.asarray(Image.open(pa).convert('RGB'), int), np.asarray(Image.open(pb).convert('RGB'), int)
            if ia.shape != ib.shape:
                bad.append(name)
                print(f'  {name}: image size {ia.shape[:2]}, reference {ib.shape[:2]}')
                continue
            frac = float(np.any(ia != ib, axis=2).mean())
            msg = 'pixel-identical' if frac == 0 else f'{100 * frac:.3f} % of the pixels differ (largest {np.abs(ia - ib).max()} / 255)'
            print(f'  {name}: {msg}')
            if frac:
                bad.append(name)
    for script in TABLES:
        C.log(f'{script}.py')
        rc = C.run([sys.executable, script + '.py'], C.PF22, os.path.join(out, script + '.log'))
        if rc:
            bad.append(script)
            print(f'  {script}: failed (exit {rc}); see tests/out/figures/{script}.log')
    ref = os.path.join(C.REF, 'tex')
    for p in sorted(glob.glob(ref + '/**/*.tex', recursive=True)):
        q = os.path.join(C.PF22, 'out', 'tex', os.path.relpath(p, ref))
        same = os.path.exists(q) and filecmp.cmp(p, q, shallow=False)
        print(f'  tex {os.path.relpath(p, ref)}: {"identical" if same else "DIFFERS"}')
        if not same:
            bad.append(os.path.relpath(p, ref))
    print('PASS' if not bad else f'FAIL: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
