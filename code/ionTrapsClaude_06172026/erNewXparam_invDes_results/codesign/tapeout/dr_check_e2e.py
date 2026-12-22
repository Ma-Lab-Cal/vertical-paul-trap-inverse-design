"""dr_check_e2e.py -- 8-12 um separation-rule check (dr_check.check, unchanged) of an E2E tape-out layout built from the CERTIFIED
closed geometry (build_fov_e2e.make_layout_closed), 2026-10-11.
Usage (cwd = codesign): python3 tapeout/dr_check_e2e.py <outdir> <label> <run> <it> <closed wkt json>"""
import os
import sys

outdir, label, run, it, closed = sys.argv[1:6]
sys.argv = [sys.argv[0], '--ground-fill', '--ground-profile']        # build_fov reads its flags from argv at import
os.environ['TAPEOUT_CLOSED_WKT'] = os.path.abspath(closed)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_fov_e2e                                                 # noqa: E402,F401  (patches build_fov.make_layout)
import dr_check as DC                                                # noqa: E402
os.makedirs(outdir, exist_ok=True)
DC.check(label, run, int(it), outdir)
