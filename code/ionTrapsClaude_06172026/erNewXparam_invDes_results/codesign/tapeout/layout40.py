"""layout40.py (2026-11-05) -- the LLNL 40-um support rule (codesign/e2e/kerr/drc40/drc40.py) on the finished tape-out layout (E2E23).
LLNL 11/05: >= 20-um support under every 10-um overhang of the 20/5/5 profile; user 11/05: the 10-um overhang stays, no fill.  So every
printed top part must be >= 40 um wide (neck = top eroded by 10 um, >= 20 um).  The E2E23 designs are legal inside the simulated cell (loop
rows + print_closure at certification), but the tape-out adds geometry the loop never saw:
  - outside the 1000-um cell, the ground between each RF trace and the 1350-um chip edge ends in a 45-deg wedge at the chip edge
    ((+-661, +-576) um and C4 copies; 116 um2 of unsupported tip each, found on the 11/04 rev 2 layouts);
  - the 8.25-um rule trims of build_fov_e2e (ground / pedestal against the centre box) and the centre-box flank trim can leave small tips.
install_e2e(BF, namespaces) wraps the seam-clean make_layout (seam_layout.install_e2e must be installed first) and legalizes the layout:
  1. every top part of the 20/5/5 profile (pads, ground, RF pedestals; the centre box is a frustum, base wider than its top, and needs no
     support) loses its unsupported / thin-neck tips (drc40.cut_tips over the whole chip: the 1350-um chip edge is a real edge);
  2. chip corners: where 1 cut a ground tip within CORNER_REACH of an RF trace's chip corner, the trace ends in a CORNER_PAD x CORNER_PAD
     square at that corner (outside the 1000-um cell) and the ground keeps the trench TRENCH to it (square-joined offset), so the ground
     meets the chip edge at 90 deg (a corner drc40 tolerates) and the trench stays 10.24 um instead of opening at the chip edge (growing
     the trace into the freed tip, as print_closure does, adds < 1 um2 there: the tip region tapers to the chip edge and holds no 40-um
     part); the ground tips are cut again after this;
  3. check: drc40 over the whole chip (no faults), the smallest top-outline separation (never below the pre-legalization value or 8.25
     um), metal changed inside the cell (recorded), then seam_layout's seam check + layout dump again (TAPEOUT_LAYOUT_OUT) and the record
     in TAPEOUT_SEAM_RECORD under 'layout40'.
legalize(lay, half0, half1) is the pure function (lay as build_fov: pads [(n, P)], ledges [(n, P, None)], pods [(n, P)], cb_top, cb_base).
Edge bands (install_edge_bands, 11/05 late): seam_layout's chip-corner ground fill keeps 10.24 um from the pads' straight extensions,
while the certified ground crosses the cell edge at the certified trench; where a pad / ground trench crosses the cell edge at a slant
(E2E23 it 47: ~20 deg, 12 um along the edge) the fill reached 1.8-2.2 um closer than the ground's own extension: wall jumps at the
edge.  Every trench interval at the cell edge between two non-RF bodies (pads, ground, centre box) is kept free outside the cell at
exactly its width at the edge (the part bounds within EDGE_TOL of the edge, as build_fov.extend), so the outside walls continue the
inside walls; the RF-trace trenches keep seam_layout's own bands."""
import json
import os
import sys

from shapely.geometry import box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e2e', 'kerr', 'drc40'))
import drc40 as D4                                          # noqa: E402

TRENCH = 0.01024
MIN_GAP = 0.00825
WHOLE = 10.0                                                # drc40 'cell' half size that excludes nothing (the chip edge is real)
ISLAND = 1e-6                                               # mm2: pieces dropped by a cut below this area are recorded and removed
CORNER_PAD = 0.100                                          # mm: side of the RF corner pad (ground strip beside it >= 46 um at the edge)
CORNER_REACH = 0.150                                        # mm: a cut ground tip this close to a trace's chip corner triggers the pad


EDGE_TOL = 2e-4                                             # mm: build_fov.extend's band at the cell edge
EDGE_REC = []


def edge_bands(half0, half1, nonrf, gnd, pods):
    """keep-out boxes outside the cell continuing each non-RF trench interval of the cell edge at its width there."""
    from shapely.affinity import rotate
    out = []
    EDGE_REC[:] = []
    for q in range(4):
        band = rotate(box(half0 - EDGE_TOL, -half0 - 1e-3, half0 + 1e-3, half0 + 1e-3), 90 * q, origin=(0, 0))
        segs = []
        for kind, G in (('body', nonrf), ('ground', gnd), ('rf', pods)):
            for g in D4.pieces(G.intersection(band)):
                b = rotate(g, -90 * q, origin=(0, 0)).bounds
                segs.append((b[1], b[3], kind))
        segs.sort()
        hi, k_hi = -1e9, None
        for lo1, hi1, k1 in segs:
            if k_hi is not None and lo1 - hi > 1e-6 and 'rf' not in (k_hi, k1):
                out.append(rotate(box(half0, hi, half1 + 0.2, lo1), 90 * q, origin=(0, 0)))
                EDGE_REC.append(dict(side=q, from_um=round(hi * 1e3, 3), to_um=round(lo1 * 1e3, 3), width_um=round((lo1 - hi) * 1e3, 3), between=(k_hi, k1)))
            if hi1 > hi:
                hi, k_hi = hi1, k1
    return out


def install_edge_bands(SL):
    """seam_layout.corner_fill with the edge bands added to its keep-out (reads the certified ground from TAPEOUT_TRIMMED_OUT, as
    make_layout_seam)."""
    cf0 = SL.corner_fill
    if getattr(cf0, '_edge40', False):
        return
    from shapely import wkt as _wkt

    def corner_fill(BF, nonrf, pods, t_rf, bands):
        gnd = _wkt.loads(json.load(open(os.environ['TAPEOUT_TRIMMED_OUT']))['gnd_full'])
        eb = edge_bands(BF.HALF0, BF.HALF1, nonrf, gnd, pods)
        BF.log(f"[layout40] edge bands: {len(eb)} trench intervals continued across the cell edge at their width there "
               f"({min([r['width_um'] for r in EDGE_REC], default=float('nan')):.2f}-{max([r['width_um'] for r in EDGE_REC], default=float('nan')):.2f} um)")
        return cf0(BF, nonrf, pods, t_rf, list(bands) + eb)

    corner_fill._edge40 = True
    SL.corner_fill = corner_fill


def _fault_list(name, P):
    uns, thin, _ = D4.faults(P, cell=WHOLE)
    return [(name, 'unsupported' if p in uns else 'thin', round(p.area * 1e6, 1), round(p.centroid.x * 1e3, 1), round(p.centroid.y * 1e3, 1))
            for p in uns + thin]


def _sep(named):
    best = (float('inf'), None, None)
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            d = named[i][1].distance(named[j][1])
            if d < best[0]:
                best = (d, named[i][0], named[j][0])
    return best


def _named(lay):
    return [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + [(n, p) for n, p in lay['pods']] + [('CENTER', lay['cb_top'])]


def legalize(lay, half0, half1, log=print):
    cell = box(-half0, -half0, half0, half0)
    chip = box(-half1, -half1, half1, half1)
    rec = dict(faults_before=[], cut=[], grow=[], faults_after=[])
    for n, P in [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + [(n, p) for n, p in lay['pods']]:
        rec['faults_before'] += _fault_list(n, P)
    sep0 = _sep(_named(lay))
    old_metal = unary_union([p for _, p in _named(lay)])

    def cut(n, P, keep=None):
        P2 = D4.cut_tips(P, WHOLE, keep=keep)
        ps = sorted(D4.pieces(P2), key=lambda g: -g.area)
        drop = [g for g in ps[1:] if g.area < ISLAND]
        P2 = unary_union([g for g in ps if g.area >= ISLAND]).buffer(0)
        rem = P.difference(P2)
        if rem.area > 1e-12:
            rec['cut'].append(dict(body=n, um2=round(rem.area * 1e6, 2), inside_cell_um2=round(rem.intersection(cell).area * 1e6, 3),
                                   dropped_islands_um2=[round(g.area * 1e6, 3) for g in drop],
                                   at_um=[(round(g.centroid.x * 1e3), round(g.centroid.y * 1e3), round(g.area * 1e6)) for g in D4.pieces(rem) if g.area > 1e-9]))
        return P2, rem

    lay = dict(lay)
    led0 = list(lay['ledges'])
    freed = []
    led = []
    for n, t, nk in lay['ledges']:
        t2, rem = cut(n, t)
        freed.append(rem.difference(cell))
        led.append((n, t2, nk))
    lay['ledges'] = led
    lay['pads'] = [(n, cut(n, p)[0]) for n, p in lay['pads']]
    lay['pods'] = [(n, cut(n, p)[0]) for n, p in lay['pods']]
    F = unary_union([f for f in freed if not f.is_empty])
    if not F.is_empty and F.area > 1e-10:
        from shapely.affinity import rotate
        from shapely.geometry import Point
        pods, pads_q = [], []
        for n, p in lay['pods']:
            q = int(n[-1]) if n[-1].isdigit() else 0
            corner = rotate(Point(half1, half1), 90 * q, origin=(0, 0))
            if not p.buffer(1e-6).contains(corner) or F.distance(corner) > CORNER_REACH:
                pods.append((n, p))
                continue
            Q = rotate(box(half1 - CORNER_PAD, half1 - CORNER_PAD, half1, half1), 90 * q, origin=(0, 0))
            g = unary_union([p, Q]).buffer(1e-7, join_style=2).buffer(-1e-7, join_style=2)
            g = max(D4.pieces(g), key=lambda r: r.area)
            rec['grow'].append(dict(body=n, um2=round((g.area - p.area) * 1e6, 2), inside_cell_um2=round(g.difference(p).intersection(cell).area * 1e6, 3),
                                    corner_pad_um=CORNER_PAD * 1e3))
            pods.append((n, g))
            pads_q.append(Q)
        lay['pods'] = pods
        if pads_q:
            K = unary_union(pads_q).buffer(TRENCH, join_style=2)
            rec['cut'] = [c for c in rec['cut'] if c['body'] not in set(n for n, _, _ in led0)]   # ground redone from the input outlines
            led = []
            for n, t, nk in led0:                                                     # (a tip cut first would leave a notch beside the pad)
                t2 = t.difference(K).buffer(0)
                rem0 = t.difference(t2)
                if rem0.area > 1e-12:
                    rec['cut'].append(dict(body=n, um2=round(rem0.area * 1e6, 2), inside_cell_um2=round(rem0.intersection(cell).area * 1e6, 3),
                                           reason='trench to the corner pad'))
                t2, _ = cut(n, t2)
                led.append((n, t2, nk))
            lay['ledges'] = led
    for n, P in [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + [(n, p) for n, p in lay['pods']]:
        rec['faults_after'] += _fault_list(n, P)
    sep1 = _sep(_named(lay))
    new_metal = unary_union([p for _, p in _named(lay)])
    d = old_metal.symmetric_difference(new_metal).intersection(cell)
    rec.update(min_sep_before_um=round(sep0[0] * 1e3, 3), min_sep_after_um=round(sep1[0] * 1e3, 3), min_sep_pair=sep1[1:],
               changed_inside_cell_um2=round(d.area * 1e6, 3), removed_um2=round(old_metal.difference(new_metal).area * 1e6, 2),
               added_um2=round(new_metal.difference(old_metal).area * 1e6, 2),
               verdict='PASS' if not rec['faults_after'] and sep1[0] >= min(sep0[0], MIN_GAP) - 1e-7 else 'FAIL')
    log(f"[layout40] 40-um rule on the layout: {len(rec['faults_before'])} faults before, {len(rec['faults_after'])} after; cut "
        f"{sum(c['um2'] for c in rec['cut']):.1f} um2 ({sum(c['inside_cell_um2'] for c in rec['cut']):.2f} inside the cell), pedestal growth "
        f"{sum(g['um2'] for g in rec['grow']):.1f} um2; min separation {rec['min_sep_before_um']} -> {rec['min_sep_after_um']} um "
        f"{rec['min_sep_pair']}; {rec['verdict']}")
    return lay, rec


def install_e2e(BF, namespaces=()):
    """wrap the seam-clean make_layout (seam_layout.install_e2e first) in BF and the namespace copies."""
    import seam_layout as SL
    install_edge_bands(SL)
    prev = BF.make_layout

    def make_layout_40(bld, spec, pod, phi, W):
        lay, gaps, trims, gmin = prev(bld, spec, pod, phi, W)
        label = sys.argv[sys.argv.index('--label') + 1] if '--label' in sys.argv else 'layout'
        lay, r40 = legalize(lay, BF.HALF0, BF.HALF1, log=BF.log)
        rf = os.environ.get('TAPEOUT_SEAM_RECORD')
        rec = json.load(open(rf)) if rf and os.path.exists(rf) else dict(label=label)
        rec['layout40'] = dict(r40, edge_bands=list(EDGE_REC))
        SL._check_and_dump(BF, lay, label, rec)                 # seam check again + layout dump + record
        if r40['verdict'] != 'PASS':
            raise RuntimeError(f"{label}: layout fails the 40-um support rule after legalization: {r40['faults_after'][:6]}, "
                               f"min separation {r40['min_sep_after_um']} um")
        gaps, gmin = SL._gaps(lay)
        return lay, gaps, trims, gmin

    BF.make_layout = make_layout_40
    for ns in namespaces:
        ns['make_layout'] = make_layout_40
    return make_layout_40
