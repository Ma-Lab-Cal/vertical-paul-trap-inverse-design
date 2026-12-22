"""support_drc.py -- printability check of the closed electrode tops for the 20/5/5 mushroom profile (2026-10-13).
Every top is printed on a neck = the top eroded by R_NECK (10 um). A part of the top is UNSUPPORTED if it lies farther than
R_NECK + TOL from the neck (an overhang wider than the profile's lip, e.g. a strip narrower than 2 R_NECK has no neck at all);
a neck that falls apart into several pieces (or vanishes) marks a pinch (E2E12's 14 um IN pad). Also reports the narrowest
width of each part (largest inscribed-disc diameter along the medial axis, via an erosion scan).
check(parts) -> dict per part: area, neck_parts, unsupported_um2, narrowest_um.  CLI: python3 support_drc.py <closed wkt json> ..."""
import json
import sys

import numpy as np
from shapely import wkt
from shapely.affinity import rotate
from shapely.geometry import box
from shapely.ops import unary_union

R_NECK = 0.010
TOL = 0.002
CELL = 0.500                                    # half size of the simulated cell (mm)
EDGE = 0.003


def pieces(g):
    if g.is_empty:
        return []
    return list(g.geoms) if hasattr(g, 'geoms') else [g]


def narrowest(P, step=0.0005, top=0.030):
    """smallest erosion distance d at which P splits or (a significant part) vanishes -> width ~ 2 d (um)."""
    a0, n0 = P.area, len(pieces(P))
    for d in np.arange(step, top, step):
        E = P.buffer(-d, quad_segs=8)
        ps = [p for p in pieces(E) if p.area > 1e-12]
        if len(ps) > n0:
            return 2 * d * 1e3
        lost = P.difference(E.buffer(d, quad_segs=8)).area
        if lost > 0.05 * a0 or not ps:
            return 2 * d * 1e3
    return 2 * top * 1e3


SLIVER_UM2, SLIVER_EXT_UM = 150.0, 25.0          # an unsupported piece is a SLIVER if larger than this or longer than this; smaller
W_PAD_UM, W_MIN_UM = 34.5, 24.0                    # pieces are convex-corner tips (rounded at tape-out); minimum widths (pads / others)


def check_part(P):
    neck = P.buffer(-R_NECK, quad_segs=16)
    nps = [p for p in pieces(neck) if p.area > 1e-10]
    covered = neck.buffer(R_NECK + TOL, quad_segs=16)
    uns = P.difference(covered)
    edge = box(-CELL + EDGE, -CELL + EDGE, CELL - EDGE, CELL - EDGE)       # pieces touching the cut at the simulated cell edge are
    big = [p for p in pieces(uns) if p.area > 1e-12 and p.within(edge)]    # artifacts: the printed chip continues them to 1350 um
    ext = lambda p: max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) * 1e3
    sl = [(p.area * 1e6, ext(p), (p.centroid.x * 1e3, p.centroid.y * 1e3)) for p in big if p.area * 1e6 > SLIVER_UM2 or ext(p) > SLIVER_EXT_UM]
    return dict(area_um2=P.area * 1e6, neck_parts=len(nps), unsupported_um2=sum(p.area for p in big) * 1e6,
                unsupported_pieces=len([p for p in big if p.area > 5e-12]), slivers=sl, narrowest_um=narrowest(P))


def verdict(res):
    """pass / fail of a closed geometry: every neck connected, no sliver, pads >= W_PAD_UM, every other part >= W_MIN_UM."""
    split = [k for k, v in res.items() if v['neck_parts'] != 1]
    slivers = [(k, *s) for k, v in res.items() for s in v['slivers']]
    w_pad = min(res[k]['narrowest_um'] for k in ('cap_OUT', 'cap_IN') if k in res)
    others = [v['narrowest_um'] for k, v in res.items() if k not in ('cap_OUT', 'cap_IN')]
    w_oth = min(others) if others else float('nan')
    ok = not split and not slivers and w_pad >= W_PAD_UM and (not others or w_oth >= W_MIN_UM)
    return dict(ok=bool(ok), neck_split=split, slivers=slivers, w_pad_um=w_pad, w_other_um=w_oth,
                sliver_um2=sum(s[1] for s in slivers), worst=(slivers[0] if slivers else (split[0] if split else None)))


def closed_dict_parts(cl):
    out = {'cap_OUT': cl['cap_OUT'], 'cap_IN': cl['cap_IN'], 'pod': cl['pod']}
    for k, g in enumerate(sorted(pieces(cl['gnd_full']), key=lambda g: -g.area)):
        out[f'gnd_{k}'] = g
    return out


def check(parts):
    return {n: check_part(P) for n, P in parts.items()}


def closed_parts(path):
    w = json.load(open(path))
    out = {'cap_OUT': wkt.loads(w['cap_OUT']), 'cap_IN': wkt.loads(w['cap_IN']), 'pod': wkt.loads(w['pod'])}
    for k, g in enumerate(sorted(pieces(wkt.loads(w['gnd_full'])), key=lambda g: -g.area)):
        out[f'gnd_{k}'] = g
    return out


if __name__ == '__main__':
    for path in sys.argv[1:]:
        res = check(closed_parts(path))
        vd = verdict(res)
        print(path.split('/')[-1], f"{len(res)} parts; VERDICT {'PASS' if vd['ok'] else 'FAIL'}: neck splits {vd['neck_split']}, "
              f"slivers {[(k, round(a), round(e)) for k, a, e, _ in vd['slivers']]}, narrowest pad {vd['w_pad_um']:.1f} um, other {vd['w_other_um']:.1f} um")
        for k, v in sorted(res.items(), key=lambda kv: -kv[1]['unsupported_um2'])[:8]:
            print(f"   {k:8s} area {v['area_um2']:9.0f} um2  neck parts {v['neck_parts']}  unsupported {v['unsupported_um2']:7.1f} um2 "
                  f"({v['unsupported_pieces']} pieces)  narrowest {v['narrowest_um']:5.1f} um")
