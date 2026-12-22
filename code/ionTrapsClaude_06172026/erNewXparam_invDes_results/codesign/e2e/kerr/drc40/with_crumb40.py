"""with_crumb40.py (2026-11-07) -- run a script with the drc40 width scan (drc40.narrowest, cert40.narrowest_inner) ignoring erosion crumbs:
eroded pieces smaller than DRC40_CRUMB_UM2 (default 0.001 um2) no longer count as a split.
Why: both scans erode a part in 0.5-um steps and report 2 x d at the first d where the part falls into more pieces, counting every piece
above 1e-12 mm2 (1e-6 um2).  E2E23R it 199 (printable closure): at d = 15.5 um GEOS left a 4.4e-5 um2 crumb under a 115-deg corner of the
IN pad top edge at (410, 325) um (absent at 15.0 and 16.0 um), so the verdict read "narrowest pad 31.0 um" (drc40 FAIL) for a pad whose
narrowest section is 40.8 um (scan with crumbs ignored: 41.0 um, as the loop's own pad).  drc40.py and cert40.py are unchanged (other
runs import them); the opening-loss test (> 5 % of the part) is untouched.
usage: [DRC40_CRUMB_UM2=0.001] python3 with_crumb40.py <script.py> [script arguments ...]"""
import os
import runpy
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drc40 as D4                                          # noqa: E402
import cert40                                               # noqa: E402
from shapely.geometry import box                            # noqa: E402

CRUMB = float(os.environ.get('DRC40_CRUMB_UM2', '0.001')) * 1e-6       # mm2


def narrowest(P, step=0.0005, top=0.030):
    """drc40.narrowest, eroded pieces < CRUMB not counted."""
    a0, n0 = P.area, len(D4.pieces(P))
    for d in np.arange(step, top, step):
        E = P.buffer(-d, quad_segs=8)
        ps = [p for p in D4.pieces(E) if p.area > CRUMB]
        if len(ps) > n0:
            return 2 * d * 1e3
        if P.difference(E.buffer(d, quad_segs=8)).area > 0.05 * a0 or not ps:
            return 2 * d * 1e3
    return 2 * top * 1e3


def narrowest_inner(P, step=0.0005, top=0.030):
    """cert40.narrowest_inner, eroded pieces < CRUMB not counted."""
    ib = box(-D4.CELL + D4.EDGE, -D4.CELL + D4.EDGE, D4.CELL - D4.EDGE, D4.CELL - D4.EDGE)
    a0 = P.area
    n0 = len([p for p in D4.pieces(P) if p.intersects(ib)])
    for d in np.arange(step, top, step):
        E = P.buffer(-d, quad_segs=8)
        ps = [p for p in D4.pieces(E) if p.area > CRUMB]
        if len([p for p in ps if p.intersects(ib)]) > n0:
            return 2 * d * 1e3
        lost = P.difference(E.buffer(d, quad_segs=8))
        if lost.intersection(ib).area > 0.05 * a0 or not ps:
            return 2 * d * 1e3
    return 2 * top * 1e3


D4.narrowest = narrowest
cert40.narrowest_inner = narrowest_inner
print(f'[crumb40] drc40 width scan ignores eroded pieces < {CRUMB * 1e6:g} um2', flush=True)

if __name__ == '__main__':
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name='__main__')
