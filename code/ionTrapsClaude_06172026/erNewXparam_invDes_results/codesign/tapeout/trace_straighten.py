"""trace_straighten.py (2026-11-07) -- straighten the RF trace edge and the ground edge beside it near the cell corner of a certified
printable closure, so seam_layout.trace_edges (edges straight to 0.01 um over STRAIGHT = 40 um before the cut at u_cut) accepts it.
E2E23R it 199: on the low-w side of the quadrant-0 trace (frame rotated by -45 deg: u along the trace, w across) the ground edge beside
the trace runs at a slant of 0.086 deg (w -45.69 um at u 550 um to -45.85 um at u 657 um; it 197: -45.51 um, straight) and the print
closure regrew the trace to keep the trench exactly 10.242 um, so the trace edge slants the same way (-35.45 -> -35.61 um; the other edge
+35.267 um) and the build stopped ("certified RF trace edges not straight before the cut (spread 0.060 um)").
Fix: from u_a = u_cut - STRAIGHT - 5 um to u_end (before the corner-pad flare) both edges are held at their values at u_a: the trace edge at
w_a (metal beyond it removed, a sliver <= 0.1 um wide) and the ground edge at w_a - trench(u_a) (ground added up to it, the same sliver),
in all four C4 copies of the ground (the closure file holds one pedestal and the whole ground).  The trench keeps its width.
Nothing is written over the certified file; the result goes to <out> and the cell build reads it through TAPEOUT_CLOSED_WKT.
usage: python3 trace_straighten.py <closed_it.wkt.json> <out.wkt.json>"""
import json
import sys

import numpy as np
from shapely import wkt
from shapely.affinity import rotate
from shapely.geometry import LineString, box
from shapely.ops import unary_union

sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign/tapeout')
import seam_layout as SL                                      # noqa: E402

HALF0, POD_HALF_W = 0.5, 0.035
UC = HALF0 * np.sqrt(2)
U_CUT = UC - 2.0 * POD_HALF_W
U_A = U_CUT - SL.STRAIGHT - 0.005
U_END = U_CUT + 0.002                                         # 2 um past the cut (the corner-pad flare starts at ~665 um; beyond u_cut the builder rebuilds the trace)
BAND = 0.0006                                                 # mm: band within which the slivers lie (the slant is <= 0.4 um)


def sec(P, u):
    I = LineString([(u, -0.3), (u, 0.3)]).intersection(P)
    return sorted((min(c[1] for c in g.coords), max(c[1] for c in g.coords)) for g in getattr(I, 'geoms', [I]) if not g.is_empty and g.length > 1e-9)


def edges(P_r, G_r, u):
    s = [iv for iv in sec(P_r, u) if iv[0] < 0 < iv[1]]
    assert len(s) == 1, (u, s)
    g = sec(G_r, u)
    lo = [b for a, b in g if b <= s[0][0] + 1e-9]
    up = [a for a, b in g if a >= s[0][1] - 1e-9]
    return s[0], (max(lo) if lo else None), (min(up) if up else None)


def main(src, out):
    d = json.load(open(src))
    pod, gnd = wkt.loads(d['pod']), wkt.loads(d['gnd_full'])
    P_r, G_r = rotate(pod, -45.0, origin=(0, 0)), rotate(gnd, -45.0, origin=(0, 0))
    us = np.linspace(U_A, U_END, 15)
    before = [edges(P_r, G_r, u) for u in us]
    (w_lo, w_hi), g_lo, g_hi = before[0]
    spread_lo = np.ptp([b[0][0] for b in before]) * 1e3
    spread_hi = np.ptp([b[0][1] for b in before]) * 1e3
    print(f'u_a {U_A * 1e3:.2f} um, u_cut {U_CUT * 1e3:.2f} um, u_end {U_END * 1e3:.2f} um; trace edges at u_a {w_lo * 1e3:.4f} / {w_hi * 1e3:.4f} um, '
          f'ground {None if g_lo is None else round(g_lo * 1e3, 4)} / {None if g_hi is None else round(g_hi * 1e3, 4)} um; spread over '
          f'[u_a, u_end]: low edge {spread_lo:.4f} um, high edge {spread_hi:.4f} um')
    rec = dict(src=src, u_a_um=U_A * 1e3, u_cut_um=U_CUT * 1e3, u_end_um=U_END * 1e3, sides={})
    newP, fills = P_r, []
    for side, w_a, g_a, spread in (('low', w_lo, g_lo, spread_lo), ('high', w_hi, g_hi, spread_hi)):
        if spread < 0.005:
            continue
        sgn = -1 if side == 'low' else 1
        assert g_a is not None, f'no ground beside the {side} edge at u_a'
        t_a = (w_a - g_a) if side == 'low' else (g_a - w_a)
        cut = box(U_A, min(w_a, w_a + sgn * BAND), U_END, max(w_a, w_a + sgn * BAND))        # trace metal beyond w_a
        removed = newP.intersection(cut)
        newP = newP.difference(cut)
        gfill = box(U_A, min(g_a, g_a + sgn * BAND), U_END, max(g_a, g_a + sgn * BAND))      # from the ground side up to g_a
        gfill = gfill.intersection(G_r.buffer(BAND))                                        # only next to existing ground
        added = []
        for k in range(4):                                                                  # C4 copies (xy)
            fk = rotate(rotate(gfill, 45.0, origin=(0, 0)), 90.0 * k, origin=(0, 0))
            added.append(fk.difference(gnd).area * 1e6)
            fills.append(fk)
        rec['sides'][side] = dict(w_a_um=w_a * 1e3, ground_a_um=g_a * 1e3, trench_um=t_a * 1e3, removed_rf_um2=removed.area * 1e6,
                                  added_ground_um2_per_copy=added)
        print(f'{side} edge: held at w {w_a * 1e3:.4f} um, ground at {g_a * 1e3:.4f} um (trench {t_a * 1e3:.4f} um); RF removed '
              f'{removed.area * 1e6:.3f} um2, ground added {[round(a, 3) for a in added]} um2 per copy')
    newG = rotate(unary_union([gnd] + fills), -45.0, origin=(0, 0))
    pod2 = rotate(newP, 45.0, origin=(0, 0))
    gnd2 = rotate(newG, 45.0, origin=(0, 0))
    us = np.linspace(U_A, U_CUT, 9)                           # the zone seam_layout.trace_edges checks (and 5 um more upstream)
    after = [edges(rotate(pod2, -45.0, origin=(0, 0)), rotate(gnd2, -45.0, origin=(0, 0)), u) for u in us]
    for k in range(1, 4):                                      # every copy of the ground beside its trace copy
        Pk, Gk = rotate(rotate(pod2, 90.0 * k, origin=(0, 0)), -45.0 - 90.0 * k, origin=(0, 0)), rotate(gnd2, -45.0 - 90.0 * k, origin=(0, 0))
        ek = [edges(Pk, Gk, u) for u in us]
        lo_t = [e[0][0] - e[1] for e in ek if e[1] is not None]
        hi_t = [e[2] - e[0][1] for e in ek if e[2] is not None]
        rec[f'copy{k}_trench_spread_um'] = [float(np.ptp(lo_t) * 1e3) if lo_t else None, float(np.ptp(hi_t) * 1e3) if hi_t else None,
                                            len(lo_t), len(hi_t)]
    rec['after'] = dict(low_edge_spread_um=float(np.ptp([a[0][0] for a in after]) * 1e3), high_edge_spread_um=float(np.ptp([a[0][1] for a in after]) * 1e3),
                        trench_low_spread_um=float(np.ptp([a[0][0] - a[1] for a in after]) * 1e3),
                        trench_high_spread_um=float(np.ptp([a[2] - a[0][1] for a in after]) * 1e3))
    print('after:', rec['after'], {k: v for k, v in rec.items() if k.startswith('copy')})
    # separations to the other bodies unchanged?
    cap = unary_union([wkt.loads(d['cap_OUT']), wkt.loads(d['cap_IN'])])
    rec['pod_to_pads_um'] = [pod.distance(cap) * 1e3, pod2.distance(cap) * 1e3]
    rec['gnd_to_pod_um'] = [gnd.distance(pod) * 1e3, gnd2.distance(pod2) * 1e3]
    print('pedestal-pad distance before/after (um):', [round(v, 3) for v in rec['pod_to_pads_um']],
          '; ground-pedestal distance before/after (um):', [round(v, 3) for v in rec['gnd_to_pod_um']])
    d2 = dict(d)
    d2['pod'], d2['gnd_full'] = pod2.wkt, gnd2.wkt
    d2['trace_straighten'] = rec
    json.dump(d2, open(out, 'w'))
    json.dump(rec, open(out.replace('.wkt.json', '_record.json'), 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
