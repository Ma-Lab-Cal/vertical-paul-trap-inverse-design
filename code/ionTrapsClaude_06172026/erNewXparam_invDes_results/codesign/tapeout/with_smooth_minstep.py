"""with_smooth_minstep.py (2026-11-06) -- run a builder script with smooth_walls_minstep installed (absolute floor SMOOTH_MIN_STEP_UM,
default 0.1 um, on the sample spacing of the inner loft rings; see smooth_walls_minstep.py).
usage: python3 with_smooth_minstep.py <script.py> [script arguments ...]   (composes with drc40/with_tipmargin40.py in front)"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import smooth_walls_minstep  # noqa: E402,F401

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
