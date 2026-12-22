"""with_layout40.py (2026-11-05) -- with_seam_layout.py e2e with layout40 on top: the rule-check scripts (dr_check_e2e.py, dr_wide_map.py;
unchanged) run on the same 40-um-legal layout that build_fov_e2e40.py builds.
usage: python3 with_layout40.py <script.py> [script arguments ...]   (environment as with_seam_layout.py e2e)"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
script, args = os.path.abspath(sys.argv[1]), sys.argv[2:]
sys.argv = [script, '--ground-fill', '--ground-profile']
if not os.environ.get('TAPEOUT_TRIMMED_OUT'):
    raise SystemExit('with_layout40: set TAPEOUT_TRIMMED_OUT to a scratch path')
for k in ('TAPEOUT_LAYOUT_OUT', 'TAPEOUT_SEAM_RECORD'):           # checks never overwrite the build's layout dump / record
    os.environ.pop(k, None)
import build_fov_e2e as BE                                         # noqa: E402
import seam_layout as SL                                           # noqa: E402
import layout40 as L4                                              # noqa: E402
SL.install_e2e(BE.BF)
L4.install_e2e(BE.BF)
sys.argv = [script] + args
runpy.run_path(script, run_name='__main__')
