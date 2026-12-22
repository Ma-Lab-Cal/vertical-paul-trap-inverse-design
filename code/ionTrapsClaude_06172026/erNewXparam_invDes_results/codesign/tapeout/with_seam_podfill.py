"""with_seam_podfill.py (2026-11-06) -- run a builder script with seam_podfill installed (pinholes < 1 um2 in the seam-joined RF pedestals
filled before the layout seam check; see seam_podfill.py).
usage: python3 with_seam_podfill.py <script.py> [script arguments ...]   (composes with drc40/with_tipmargin40.py in front and
with_smooth_minstep.py behind)"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seam_podfill  # noqa: E402,F401

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
