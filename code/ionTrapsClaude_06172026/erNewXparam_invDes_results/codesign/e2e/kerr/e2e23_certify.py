"""e2e23_certify.py -- certification of an E2E23 / E2E23R iterate (2026-11-05, LLNL 40-um support rule; user: "That unsupported lip is
really bad.  We can't have that, and we also need the 10um overhang"): e2e22_certify.py (E2E22 objective and configs cfg/E2E22_12K.json /
cfg/E2E22R_RT.json, the iterate's t_w / t_gap, pit fix, mesh repair, fine BEM, global (a2, T) search) under the E2E23 closure convention
(drc40/cert40.py: drc40 ground and check, flush pedestal, junction narrowing, then the printable closure).  The certification mesh,
closed_it<it>.wkt.json and the print files use the printable geometry; closed_it<it>.json 'closure' -> 'stats' -> 'print_closure' holds
the tip trims / regrowth, the widest gap and the drc40 verdict of the certified geometry.
Usage (cwd ionTrapsSurrogate): as e2e22_certify.py, e.g.  python3 e2e23_certify.py E2E23 199 --env k12 --others rt --a2T-global --out <dir>"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'drc40'))
import cert40                                                             # noqa: E402

cert40.install()
runpy.run_path(os.path.join(HERE, 'e2e22_certify.py'), run_name='__main__')
