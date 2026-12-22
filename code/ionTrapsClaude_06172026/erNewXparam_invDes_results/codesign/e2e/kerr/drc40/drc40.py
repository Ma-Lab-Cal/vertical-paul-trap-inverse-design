"""drc40.py (2026-11-05) -- the LLNL support rule for the 20/5/5 print profile, as a check and as the ground rule of the mesher.
LLNL 11/05 (thin ground tongue of E2E22R): "it is sticking too far out and doesn't have support under it.  you need to have at least
20micro wide support that connects to the bottom substrate to support 10micron overhangs on each side."  User 11/05: "That unsupported
lip is really bad.  We can't have that, and we also need the 10um overhang, just filling it is no good either."
So the 10-um overhang stays and every printed top part must carry a neck (= top eroded by 10 um) at least 20 um wide, i.e. be >= 40 um
wide.  The E2E14 support DRC (drc14/support_drc.py) only flagged slivers > 150 um2 or > 25 um long and parts < 24 um (pads < 34.5 um),
and since E2E17W the loop only logged it; the mesher dropped ground narrower than 15 um only (mesh_v2.GND_MIN_W).

check_part(P), per closed top part:
  - unsupported: the top farther than R_NECK + TOL from the neck, pieces > CORNER_UM2 (a convex 90-deg corner leaves ~21 um2, a 60-deg
    tip ~70 um2, a 45-deg tip ~145 um2), pieces touching the simulated-cell edge excluded (the printed chip continues them);
  - thin neck: the neck minus its (W_NECK - W_TOL)/2 opening (neck narrower than 19.5 um, consistent with narrowest >= 39.5 um), pieces
    > CORNER_UM2 (the opening rounds a convex 90-deg neck corner by ~20 um2);
  - neck split: the neck in more than one piece;
  - narrowest: as support_drc (erosion scan).
verdict: no split, no unsupported piece, no thin neck, every part's narrowest >= W_TOP_UM - 0.5.
install_ground(MV): mesh_v2.GND_MIN_W = W_TOP (mitre opening by 20 um: ground strips narrower than 40 um are dropped) and the ground
pieces not supported by a >= 20-um neck (unsupported_cut: tips, and top carried only by a thin neck) cut, repeated until none is left.
The dropped ground becomes a wide trench in the loop, which the gap rows (--gap-reach 61) and the fab push close by growing the pads,
and is regrown by the pads in the certifier's closure (stage B).
install_check(SD): support_drc's check / verdict replaced by these (the E2E14 monitor, e2e15_pick and the certifier gate use them)."""
import json
import sys

import numpy as np
from shapely import wkt
from shapely.geometry import box
from shapely.ops import unary_union

R_NECK = 0.010
TOL = 0.0002
W_NECK = 0.020
W_TOL = 0.0005                  # width tolerance: thin neck = narrower than W_NECK - W_TOL (19.5 um), as narrowest >= W_TOP - 0.5 um
W_TOP = 0.040
CORNER_UM2 = 30.0
CELL = 0.500
EDGE = 0.025                    # pieces within 25 um of the simulated-cell edge: the cut at the edge (the printed chip continues the part)
QS = 16


def pieces(g):
    if g is None or g.is_empty:
        return []
    return [p for p in (g.geoms if hasattr(g, 'geoms') else [g]) if not p.is_empty]


def _open(g, r, join=1):
    return g.buffer(-r, quad_segs=QS, join_style=join).buffer(r, quad_segs=QS, join_style=join)


def narrowest(P, step=0.0005, top=0.030):
    a0, n0 = P.area, len(pieces(P))
    for d in np.arange(step, top, step):
        E = P.buffer(-d, quad_segs=8)
        ps = [p for p in pieces(E) if p.area > 1e-12]
        if len(ps) > n0:
            return 2 * d * 1e3
        if P.difference(E.buffer(d, quad_segs=8)).area > 0.05 * a0 or not ps:
            return 2 * d * 1e3
    return 2 * top * 1e3


def _inner(p, cell=CELL, edge=EDGE):
    return p.within(box(-cell + edge, -cell + edge, cell - edge, cell - edge))


def faults(P, cell=CELL):
    """(unsupported pieces, thin-neck pieces, neck pieces) of one top part."""
    neck = P.buffer(-R_NECK, quad_segs=QS)
    nps = [p for p in pieces(neck) if p.area > 1e-10]
    uns = [p for p in pieces(P.difference(neck.buffer(R_NECK + TOL, quad_segs=QS))) if p.area * 1e6 > CORNER_UM2 and _inner(p, cell)]
    thin = [p for p in pieces(neck.difference(_open(neck, (W_NECK - W_TOL) / 2).buffer(1e-4))) if p.area * 1e6 > CORNER_UM2 and _inner(p, cell)]
    return uns, thin, nps


def check_part(P):
    uns, thin, nps = faults(P)
    ext = lambda p: max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) * 1e3
    rec = lambda p: (p.area * 1e6, ext(p), (p.centroid.x * 1e3, p.centroid.y * 1e3))
    return dict(area_um2=P.area * 1e6, neck_parts=len(nps), unsupported_um2=sum(p.area for p in uns) * 1e6, unsupported_pieces=len(uns),
                slivers=[rec(p) for p in uns], thin_neck=[rec(p) for p in thin], thin_neck_um2=sum(p.area for p in thin) * 1e6,
                narrowest_um=narrowest(P))


def check(parts):
    return {n: check_part(P) for n, P in parts.items()}


def verdict(res):
    split = [k for k, v in res.items() if v['neck_parts'] != 1]
    slivers = [(k, *s) for k, v in res.items() for s in v['slivers']]
    thin = [(k, *s) for k, v in res.items() for s in v.get('thin_neck', [])]
    pads = [res[k]['narrowest_um'] for k in ('cap_OUT', 'cap_IN') if k in res]
    others = [v['narrowest_um'] for k, v in res.items() if k not in ('cap_OUT', 'cap_IN')]
    w_pad = min(pads) if pads else float('nan')
    w_oth = min(others) if others else float('nan')
    wmin = (W_TOP - W_TOL) * 1e3
    ok = not split and not slivers and not thin and (not pads or w_pad >= wmin) and (not others or w_oth >= wmin)
    return dict(ok=bool(ok), neck_split=split, slivers=slivers, thin_neck=thin, w_pad_um=w_pad, w_other_um=w_oth,
                sliver_um2=sum(s[1] for s in slivers) + sum(s[1] for s in thin),
                worst=(slivers[0] if slivers else (thin[0] if thin else (split[0] if split else None))))


def install_check(SD):
    """support_drc -> the 40-um rule (module attributes, so every caller of SD.check / SD.verdict uses it)."""
    if getattr(SD, '_drc40', False):
        return
    SD.check_part, SD.check, SD.verdict = check_part, check, verdict
    SD.SLIVER_UM2, SD.SLIVER_EXT_UM, SD.W_PAD_UM, SD.W_MIN_UM, SD.TOL = CORNER_UM2, 0.0, W_TOP * 1e3 - 0.5, W_TOP * 1e3 - 0.5, TOL
    SD._drc40 = True


def unsupported_cut(P, cell=CELL):
    """pieces (> CORNER_UM2, away from the cell edge) of the top P that lie farther than R_NECK + TOL from the GOOD neck (the neck minus
    its thin pieces): the unsupported lip and the top carried only by a neck narrower than W_NECK."""
    neck = P.buffer(-R_NECK, quad_segs=QS)
    if neck.is_empty:
        return [P] if _inner(P, cell) else []
    thin = [p for p in pieces(neck.difference(_open(neck, (W_NECK - W_TOL) / 2).buffer(1e-4))) if p.area * 1e6 > CORNER_UM2]
    good = neck.difference(unary_union(thin).buffer(1e-5)) if thin else neck
    sup = good.buffer(R_NECK + TOL, quad_segs=QS)
    return [p for p in pieces(P.difference(sup)) if p.area * 1e6 > CORNER_UM2 and _inner(p, cell)]


def cut_tips(g, chip_half, max_pass=6, keep=None):
    """g minus its unsupported_cut pieces, repeated until none is left (no re-opening: a mitre opening after the cut regrew the sharp
    tip from the two long edges, 11/05 dry run).  keep: region never cut (e.g. the raw RF podium)."""
    for _ in range(max_pass):
        cut = []
        for P in pieces(g):
            cut += unsupported_cut(P, cell=chip_half)
        if keep is not None:
            cut = [c.difference(keep) for c in cut]
            cut = [c for c in cut if c.area * 1e6 > CORNER_UM2]
        if not cut:
            break
        g = g.difference(unary_union(cut).buffer(2e-4, quad_segs=QS)).buffer(0)
    return g


def install_ground(MV):
    """mesh_v2.ground_fill with ground >= 40 um wide and no unsupported tips (every caller: loop mesher, layout_of, closures)."""
    if getattr(MV.ground_fill, '_drc40', False):
        return
    MV.GND_MIN_W = W_TOP
    g0 = MV.ground_fill

    def ground_fill(tops_full, chip):
        g = g0(tops_full, chip)
        half = max(abs(v) for v in chip.bounds)
        return cut_tips(g, half).intersection(chip).buffer(0)

    ground_fill._drc40 = True
    ground_fill._orig = g0
    MV.ground_fill = ground_fill
    for modname in ('gap_closure', 'ground_variants', 'kr3_driver'):          # modules that imported the function object by name
        m = sys.modules.get(modname)
        if m is not None and getattr(m, 'ground_fill', None) is g0:
            m.ground_fill = ground_fill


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
        print(path.split('/runs_anh/')[-1], f"VERDICT {'PASS' if vd['ok'] else 'FAIL'}: unsupported {len(vd['slivers'])} pieces "
              f"{[(k, round(a), round(e)) for k, a, e, _ in vd['slivers']][:6]}, thin neck {len(vd['thin_neck'])} pieces "
              f"{[(k, round(a), tuple(round(c) for c in xy)) for k, a, e, xy in vd['thin_neck']][:6]}, splits {vd['neck_split']}, "
              f"narrowest pad {vd['w_pad_um']:.1f} um, other {vd['w_other_um']:.1f} um")
