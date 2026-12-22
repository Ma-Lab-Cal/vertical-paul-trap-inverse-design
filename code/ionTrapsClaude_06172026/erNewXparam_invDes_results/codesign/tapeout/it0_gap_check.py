"""it0_gap_check.py (2026-11-07) -- top-face gaps of the it0 STL with the centre box taken apart.
The CAD seed's centre box is a frustum (base 80 um, top 64 um square, as in the model): on the top face (z = 29.99 um) it stands 18 um from the
IN pads and 19.8 um from the RF pedestal tips, while seen from above (base included) the openings are 10 and 8.45 um.  Reports, on a raster
(PX um; widest gap = diameter of the largest disk in the gap that touches no metal):
  - widest top-face gap away from the centre box (disk centre outside the square |x|, |y| < CB_HALF);
  - widest top-face gap at the centre box (disk centre inside it);
  - widest gap of the footprint seen from above (union of the sections at z = 0.5, 10, 29.99 um) at the centre box.
The chip outside its 1350 um square counts as metal (trenches end at the chip edge).
With the build's layout dump (layout_it0.wkt.json): the same widest spot away from the centre box measured on the layout polygons (local
maximum of the distance to the metal, Nelder-Mead from the raster spot; on the STL section the NREF = 40 largest raster local maxima away
from the centre box are refined and the widest is reported) and the layout distance from the centre-box top to the IN pads.
usage: python3 it0_gap_check.py <stl> <out.json> [layout.wkt.json]"""
import json
import os
import subprocess
import sys

import numpy as np
from shapely import wkt
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stl_support_lip import Raster          # noqa: E402
import stl_support_lip as SL                # noqa: E402

PX = 0.25e-3
CB_HALF = 0.060
NREF = 40
HALF = 0.675


def widest(R, metal, sel):
    from scipy.ndimage import distance_transform_edt
    m = R.mask(metal)
    ys, xs = np.mgrid[0:R.ny, 0:R.nx]
    X, Y = R.x0 + xs * PX, R.y0 + ys * PX
    m |= (np.abs(X) > HALF) | (np.abs(Y) > HALF)
    d = distance_transform_edt(~m) * PX
    k = sel(X, Y) & ~m
    i = np.argmax(np.where(k, d, -1))
    return round(2 * float(d.flat[i]) * 1e3, 2), [round(float(X.flat[i]) * 1e3, 1), round(float(Y.flat[i]) * 1e3, 1)]


def local_maxima(R, metal, sel, n):
    """centres (mm) of the n largest local maxima (> 6.5 um from metal, 10-um neighbourhood) of the raster distance to metal inside sel."""
    from scipy.ndimage import distance_transform_edt, maximum_filter
    m = R.mask(metal)
    ys, xs = np.mgrid[0:R.ny, 0:R.nx]
    X, Y = R.x0 + xs * PX, R.y0 + ys * PX
    m |= (np.abs(X) > HALF) | (np.abs(Y) > HALF)
    d = np.where(sel(X, Y) & ~m, distance_transform_edt(~m) * PX, -1.0)
    loc = (d == maximum_filter(d, size=int(round(0.010 / PX)) + 1)) & (d > 0.0065)
    k = np.flatnonzero(loc.ravel())
    k = k[np.argsort(-d.ravel()[k])][:n]
    return [np.array([X.flat[i], Y.flat[i]]) for i in k]


def main(stl, out, lay=None):
    sec = out.replace('.json', '_sections.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'stl_sections.py'), stl, sec, '0.5', '10.0', '29.99'], check=True, stdout=subprocess.DEVNULL)
    sl = {k: wkt.loads(v).buffer(0) for k, v in json.load(open(sec))['slices'].items()}
    top = sl['29.99']
    foot = unary_union([sl['0.5'], sl['10.0'], top]).buffer(0)
    SL.PX = PX
    R = Raster((-HALF, -HALF, HALF, HALF))
    far = lambda X, Y: (np.abs(X) >= CB_HALF) | (np.abs(Y) >= CB_HALF)
    near = lambda X, Y: (np.abs(X) < CB_HALF) & (np.abs(Y) < CB_HALF)
    res = dict(stl=stl, px_um=PX * 1e3, cb_half_um=CB_HALF * 1e3)
    res['widest_top_gap_away_from_cb_um'], res['at_away_um'] = widest(R, top, far)
    res['widest_top_gap_at_cb_um'], res['at_cb_um'] = widest(R, top, near)
    res['widest_gap_seen_from_above_at_cb_um'], res['at_cb_above_um'] = widest(R, foot, near)
    from scipy.optimize import minimize
    from shapely.geometry import Point
    best = []
    for q0 in local_maxima(R, top, far, NREF):                      # every candidate junction, not only the raster maximum
        r = minimize(lambda q: -top.distance(Point(q)), q0, method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-12))
        if far(np.array(r.x[0]), np.array(r.x[1])):
            best.append((2 * -r.fun * 1e3, [round(float(v) * 1e3, 3) for v in r.x]))
    best.sort(reverse=True)
    res['widest_top_gap_away_exact_um'], res['at_away_exact_um'] = round(best[0][0], 3), best[0][1]
    res['next_widest_away_exact_um'] = [[round(w, 3), at] for w, at in best[1:6]]
    res['refined_candidates'] = len(best)
    if lay:
        L = json.load(open(lay))
        pads = [wkt.loads(v) for _, v in L['pads']]
        topL = unary_union(pads + [wkt.loads(x[1]) for x in L['ledges']] + [wkt.loads(v) for _, v in L['pods']] + [wkt.loads(L['cb_top'])]).buffer(0)
        r = minimize(lambda q: -topL.distance(Point(q)), np.array(res['at_away_um']) * 1e-3, method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-12))
        res['layout_widest_away_um'] = round(2 * -r.fun * 1e3, 3)
        cbt = wkt.loads(L['cb_top'])
        res['layout_cb_top_to_in_pads_um'] = round(min(p.distance(cbt) for n, p in zip([n for n, _ in L['pads']], pads) if n.startswith('IN')) * 1e3, 3)
    json.dump(res, open(out, 'w'), indent=1)
    print(res, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
