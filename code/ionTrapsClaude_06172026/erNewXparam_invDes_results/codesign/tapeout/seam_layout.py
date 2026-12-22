"""seam_layout.py (2026-11-04) -- seam-clean tape-out layouts at the edge of the simulated 1000 um cell (user 11/04, ~/Downloads/problem:
"a problematic artifact in both final invDes tapeouts. Get rid of it, and make sure it does not happen again ... in the it0 tapeout file,
make sure the elevated BASE plates extend to the edge, there should be no large regions of exposed lower BASE").
build_fov.py, build_fov_e2e.py and build_fov_e2e_smooth.py are not edited; install_e2e() / install_seed() wrap the make_layout they set up.

E2E designs (install_e2e, after build_fov_e2e.make_layout_closed).  The 10/31 cells joined each certified RF pedestal (closed 'pod', which
ends at the cell edge) to build_fov's extension strip (podium_polygon_extended outside the cell) with a 0.1-nm closing, which left at each
trace / cell-edge crossing:
  - a crack: the certified trace end lies up to 0.125 um inside the cell edge (closure raster), so a 0-0.125 um wedge stayed open along
    one cell edge per trace; the 10 um neck erosion opened it into a ~20 um slot under the lip (the slit seen in the STL);
  - a step: the strip is G.POD_HALF_W = 35.0 um wide each side, the certified trace 35.44 um, and the closure flares the certified trace to
    38.1 um within ~9 um of the cell edge (where the cell ground ends): a 2.3-4.6 um jump of the trace wall at the cell edge;
  - a bite: the chip-corner ground fill keeps 10.24 um from every RF body, so it was cut by a 10.24 um arc around the flare corner.
Here the certified pedestal (the trimmed print polygon, TAPEOUT_TRIMMED_OUT) is cut across its trace at U_CUT = (cell-corner u) - 2
POD_HALF_W, i.e. before the flare, and continued by a straight strip with the certified trace's own edges (measured there and asserted
straight over the 40 um before the cut), overlapping 2 um, to the 1350 um chip corner (pointed end on the chip edges, as build_fov).  The
chip-corner ground fill (TAPEOUT_CORNER_MERGE recipe) is recomputed with these pedestals and keeps, along each strip, the certified
trench to the cell ground measured at the cut (so the ground wall runs straight across the cell edge), 10.24 um elsewhere; it is merged with
the certified ground extended to the chip edge.  Pinholes < 1 um2 in the closed polygons are filled (the lofts use outer rings only, so
they were never printed).  Metal changed inside the cell: the removed flare and the filled crack, within 45 um of the cell corner.

CAD seed (install_seed, after build_fov.make_layout of the seed): the ground plates are build_fov's straight continuations across the cell
edge, which left the chip corners on both sides of each RF trace bare (lower BASE).  The corners are filled with ground at the seed's own
trench to the trace (measured, 10.0 um) and 10.24 um to every other body, slivers < 15 um dropped, merged with the plates they touch (one
BASE body each, names kept).

Both: the finished layout must pass seam_check (no crack, pinhole, or wall jump / bend across the cell edge), else RuntimeError; the
polygons are written to TAPEOUT_LAYOUT_OUT and a record to TAPEOUT_SEAM_RECORD (json) when set."""
import json
import os
import sys

import numpy as np
from shapely.affinity import rotate as _rot
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seam_check as SC                                    # noqa: E402

S2 = np.sqrt(2.0)
OVERLAP = 2e-3                                             # mm: strip overlap with the cut certified trace
STRAIGHT = 40e-3                                           # mm: certified edges asserted straight over this length before the cut
TRENCH = 0.01024                                           # mm: model trench (chip-corner fill keep-out from non-ground bodies)
PINHOLE = 1e-6                                             # mm2


def _parts(g):
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty and p.area > 1e-12]


def _fill_pinholes(P, amax=PINHOLE):
    out, filled = [], []
    for p in _parts(P):
        keep = [h for h in p.interiors if Polygon(h).area >= amax]
        filled += [Polygon(h).area for h in p.interiors if Polygon(h).area < amax]
        out.append(Polygon(p.exterior, keep))
    return (out[0] if len(out) == 1 else unary_union(out)), filled


def _section(P_r, u):
    """intervals in w of the polygon P_r (trace frame: u along the trace, w across) on the line u = const"""
    I = LineString([(u, -0.3), (u, 0.3)]).intersection(P_r)
    return sorted((min(c[1] for c in g.coords), max(c[1] for c in g.coords)) for g in getattr(I, 'geoms', [I]) if not g.is_empty and g.length > 1e-9)


def trace_edges(pod0, gnd, u_cut, label):
    """edges (w_bot, w_top) of the quadrant-0 trace at u_cut and the trench to the ground on each side (None: no ground there);
    raises unless the edges are straight (< 0.01 um) over STRAIGHT before the cut."""
    P_r = _rot(pod0, -45.0, origin=(0, 0))
    G_r = _rot(gnd, -45.0, origin=(0, 0)) if gnd is not None else None
    us = np.linspace(u_cut - STRAIGHT, u_cut, 9)
    W, T = [], []
    for u in us:
        s = _section(P_r, u)
        s0 = [iv for iv in s if iv[0] < 0 < iv[1]]
        if len(s0) != 1:
            raise RuntimeError(f'{label}: the RF trace is not one interval across u = {u*1e3:.1f} um: {s}')
        W.append(s0[0])
        if G_r is not None:
            g = _section(G_r, u)
            up = [a for a, b in g if a >= s0[0][1] - 1e-9]
            lo = [b for a, b in g if b <= s0[0][0] + 1e-9]
            T.append((s0[0][0] - max(lo) if lo else np.nan, min(up) - s0[0][1] if up else np.nan))
    W, T = np.array(W), np.array(T)
    if np.ptp(W, axis=0).max() > 1e-5:
        raise RuntimeError(f'{label}: certified RF trace edges not straight before the cut (spread {np.ptp(W, axis=0) * 1e3} um)')
    t = []
    for k in range(2):
        col = T[:, k] if len(T) else np.array([np.nan])
        if np.isnan(col).any():
            t.append(None)
            continue
        if np.ptp(col) > 1e-5:
            raise RuntimeError(f'{label}: certified trench beside the RF trace not uniform before the cut (spread {np.ptp(col) * 1e3:.4f} um)')
        t.append(float(col[-1]))
    return float(W[-1, 0]), float(W[-1, 1]), t[0], t[1]


def strip_and_bands(w_bot, w_top, t_bot, t_top, u0, half1):
    """quadrant-0 trace continuation (pointed end on the chip edges u -/+ w = half1 sqrt2) and the trench bands beside it (mm)."""
    cc = half1 * S2
    strip = Polygon([(u0, w_bot), (cc + w_bot, w_bot), (cc, 0.0), (cc - w_top, w_top), (u0, w_top)])
    bands = []
    if t_bot is not None:
        bands.append(box(u0, w_bot - t_bot, cc + 0.2, w_bot))
    if t_top is not None:
        bands.append(box(u0, w_top, cc + 0.2, w_top + t_top))
    return _rot(strip, 45.0, origin=(0, 0)), [_rot(b, 45.0, origin=(0, 0)) for b in bands]


def corner_fill(BF, nonrf, pods, t_rf, bands):
    """chip-corner ground: outside the 1000 um cell, TRENCH from the non-RF bodies, t_rf from the RF bodies plus the exact trench bands,
    slivers < 15 um dropped (as make_layout_closed's TAPEOUT_CORNER_MERGE fill)."""
    keep = unary_union([nonrf.buffer(TRENCH, join_style=1), pods.buffer(t_rf, join_style=1)] + bands)
    rgn = box(-BF.HALF1, -BF.HALF1, BF.HALF1, BF.HALF1).difference(box(-BF.HALF0, -BF.HALF0, BF.HALF0, BF.HALF0))
    fill = rgn.difference(keep)
    fill = fill.buffer(-0.0075, join_style=2).buffer(0.0075, join_style=2)
    return [g for g in BF.parts(fill) if g.area > 1e-4]


def _check_and_dump(BF, lay, label, rec):
    named = [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + [(n, p) for n, p in lay['pods']] + [('CENTER', lay['cb_top'])]
    nu = [(n, SC.um(p)) for n, p in named]
    f = SC.crack_check(nu) + SC.hole_check(nu)
    s, tr = SC.seam_check(unary_union([p for _, p in nu]))
    rec.update(layout_check=dict(findings=f + s, trenches_tracked=len(tr), verdict='PASS' if not (f + s) else 'FAIL'))
    if os.environ.get('TAPEOUT_LAYOUT_OUT'):
        json.dump(dict(pads=[(n, p.wkt) for n, p in lay['pads']], ledges=[(n, t.wkt) for n, t, _ in lay['ledges']],
                       pods=[(n, p.wkt) for n, p in lay['pods']], cb_top=lay['cb_top'].wkt, cb_base=lay['cb_base'].wkt),
                  open(os.environ['TAPEOUT_LAYOUT_OUT'], 'w'))
    if os.environ.get('TAPEOUT_SEAM_RECORD'):
        json.dump(rec, open(os.environ['TAPEOUT_SEAM_RECORD'], 'w'), indent=1)
    if f + s:
        raise RuntimeError(f'{label}: layout fails the seam check ({len(f + s)} findings): ' + '; '.join(str(x) for x in (f + s)[:6]))
    BF.log(f'seam check of the layout: PASS ({len(tr)} trenches tracked across the cell edge)')


def _gaps(lay):
    allp = [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + lay['pods'] + [('CB', lay['cb_base'])]
    gaps = sorted((allp[i][1].distance(allp[j][1]), allp[i][0], allp[j][0]) for i in range(len(allp)) for j in range(i + 1, len(allp)))
    return gaps, gaps[0][0]


def install_e2e(BF, namespaces=()):
    """wrap BF.make_layout (= build_fov_e2e.make_layout_closed) and the copies in `namespaces` (dicts, e.g. build_fov_e2e_smooth._ns)."""
    prev = BF.make_layout
    from shapely import wkt as _wkt

    def make_layout_seam(bld, spec, pod, phi, W):
        assert os.environ.get('TAPEOUT_CORNER_MERGE', '0') == '1', 'seam_layout.install_e2e needs TAPEOUT_CORNER_MERGE=1'
        tw = os.environ.get('TAPEOUT_TRIMMED_OUT')
        assert tw, 'seam_layout.install_e2e needs TAPEOUT_TRIMMED_OUT (the trimmed print polygons written by make_layout_closed)'
        if os.path.exists(tw):
            os.remove(tw)                                              # must be rewritten by this call
        lay, gaps, trims, gmin = prev(bld, spec, pod, phi, W)
        cl = {k: _wkt.loads(v) for k, v in json.load(open(tw)).items() if k in ('pod', 'gnd_full')}
        label = sys.argv[sys.argv.index('--label') + 1] if '--label' in sys.argv else os.path.basename(tw)
        uc = BF.HALF0 * S2
        u_cut = uc - 2.0 * BF.G.POD_HALF_W
        pod0, ph_pod = _fill_pinholes(cl['pod'])
        gnd, ph_gnd = _fill_pinholes(cl['gnd_full'])
        w_bot, w_top, t_bot, t_top = trace_edges(pod0, gnd, u_cut, label)
        for t in (t_bot, t_top):
            if t is not None and t < 0.00825 - 1e-9:
                raise RuntimeError(f'{label}: certified trench beside the RF trace {t*1e3:.3f} um < 8.25 um')
        strip0, bands0 = strip_and_bands(w_bot, w_top, t_bot, t_top, u_cut - OVERLAP, BF.HALF1)
        cut0 = _rot(box(-1.0, -1.0, u_cut, 1.0), 45.0, origin=(0, 0))
        new0 = unary_union([pod0.intersection(cut0), strip0]).buffer(1e-7, join_style=2).buffer(-1e-7, join_style=2)
        ps = sorted(BF.parts(new0), key=lambda g: -g.area)
        if len(ps) != 1:
            raise RuntimeError(f'{label}: seam-joined pedestal has {len(ps)} parts')
        new0 = ps[0]
        cell = box(-BF.HALF0, -BF.HALF0, BF.HALF0, BF.HALF0)
        old_in, new_in = cl['pod'].intersection(cell), new0.intersection(cell)
        # 5-nm opening: the 0.1-nm closing above leaves zero-width slivers along the trace in the difference (record only)
        dif = old_in.symmetric_difference(new_in).buffer(-5e-6, join_style=2).buffer(5e-6, join_style=2)
        xy = np.array([c for g in BF.parts(dif) if g.area > 1e-7 for c in g.exterior.coords]).reshape(-1, 2)
        rec = dict(label=label, u_cut_um=u_cut * 1e3, cell_corner_u_um=uc * 1e3, trace_w_um=[w_bot * 1e3, w_top * 1e3],
                   strip_half_width_build_fov_um=BF.G.POD_HALF_W * 1e3,
                   trench_to_ground_um=[None if t is None else t * 1e3 for t in (t_bot, t_top)],
                   pedestal_inside_cell_removed_um2_per_quadrant=old_in.difference(new_in).area * 1e6,
                   pedestal_inside_cell_added_um2_per_quadrant=new_in.difference(old_in).area * 1e6,
                   changed_within_um_of_cell_corner=float(np.hypot(*(xy - BF.HALF0).T).max()) * 1e3 if len(xy) else 0.0,
                   changed_u_range_um=[float(xy.sum(1).min() / S2) * 1e3, float(xy.sum(1).max() / S2) * 1e3] if len(xy) else None,
                   pinholes_filled=dict(pod_um2=[a * 1e6 for a in ph_pod], ground_um2=[a * 1e6 for a in ph_gnd]))
        lay['pods'] = [(f'RF{q}', _rot(new0, 90 * q, origin=(0, 0))) for q in range(4)]
        bands = [_rot(b, 90 * q, origin=(0, 0)) for q in range(4) for b in bands0]
        ts = [t for t in (t_bot, t_top) if t is not None]
        base = [BF.extend(g.simplify(1e-5, preserve_topology=True).buffer(0)) for g in BF.parts(gnd) if g.area > 1e-6]
        nonrf = unary_union([p for _, p in lay['pads']] + [lay['cb_top']]).buffer(0)
        fill = corner_fill(BF, nonrf, unary_union([p for _, p in lay['pods']]), min(ts + [TRENCH]), bands)
        g_all = unary_union(base + fill).buffer(1e-7, join_style=2).buffer(-1e-7, join_style=2)
        lay['ledges'] = [(f'GROUND_{j}', g.simplify(1e-5, preserve_topology=True), None) for j, g in enumerate(BF.parts(g_all)) if g.area > 1e-6]
        lay['pads'] = [(n, _fill_pinholes(p)[0]) for n, p in lay['pads']]
        rec.update(ground_parts=len(lay['ledges']), corner_fill_parts=len(fill), corner_fill_um2=sum(g.area for g in fill) * 1e6)
        gaps, gmin = _gaps(lay)
        rec.update(min_top_outline_gap_um=gmin * 1e3, tightest=[(a, b, g_ * 1e3) for g_, a, b in gaps[:5]])
        BF.log(f'seam join: trace cut at u = {u_cut*1e3:.1f} um (cell corner {uc*1e3:.1f}), edges w {w_bot*1e3:.3f} / {w_top*1e3:.3f} um '
               f'(build_fov strip {BF.G.POD_HALF_W*1e3:.1f}), trench to ground ' + ' / '.join('-' if t is None else f'{t*1e3:.3f}' for t in (t_bot, t_top))
               + f' um; pedestal inside the cell -{rec["pedestal_inside_cell_removed_um2_per_quadrant"]:.2f} / +{rec["pedestal_inside_cell_added_um2_per_quadrant"]:.2f} um2 '
               f'per quadrant; {len(lay["ledges"])} ground parts; min top-outline gap {gmin*1e3:.2f} um')
        _check_and_dump(BF, lay, label, rec)
        return lay, gaps, trims, gmin

    BF.make_layout = make_layout_seam
    for ns in namespaces:
        ns['make_layout'] = make_layout_seam
    return make_layout_seam


def install_seed(BF, namespaces=(), label='it0'):
    """wrap build_fov.make_layout (CAD seed, --ground-fill): fill the bare chip corners with ground merged with the plates."""
    prev = BF.make_layout

    def make_layout_seed_fill(bld, spec, pod, phi, W):
        lay, gaps, trims, gmin = prev(bld, spec, pod, phi, W)
        uc = BF.HALF0 * S2
        u_cut = uc - 2.0 * BF.G.POD_HALF_W
        pod0 = dict(lay['pods'])['RF0']
        gnd = unary_union([t for _, t, _ in lay['ledges']])
        w_bot, w_top, t_bot, t_top = trace_edges(pod0, gnd, u_cut, label)
        _, bands0 = strip_and_bands(w_bot, w_top, t_bot, t_top, u_cut - OVERLAP, BF.HALF1)
        bands = [_rot(b, 90 * q, origin=(0, 0)) for q in range(4) for b in bands0]
        ts = [t for t in (t_bot, t_top) if t is not None]
        nonrf = unary_union([p for _, p in lay['pads']] + [lay['cb_top']]).buffer(0)
        fill = corner_fill(BF, nonrf, unary_union([p for _, p in lay['pods']]), min(ts + [TRENCH]), bands)
        plates = [(n, t) for n, t, _ in lay['ledges']]
        g_all = unary_union([t for _, t in plates] + fill).buffer(1e-7, join_style=2).buffer(-1e-7, join_style=2)
        merged, used = [], set()
        for g in BF.parts(g_all):
            own = [n for n, t in plates if g.buffer(1e-6).contains(t.representative_point()) and g.intersection(t).area > 0.5 * t.area]
            nm = own[0] if own else f'GROUND_CORNER_{len(merged)}'
            used.update(own)
            merged.append((nm, g.simplify(1e-5, preserve_topology=True), None, own))
        assert used == set(n for n, _ in plates), 'a ground plate was lost in the corner merge'
        lay['ledges'] = [(n, g, nk) for n, g, nk, _ in merged]
        old_g = unary_union([t for _, t in plates])
        net = unary_union([g for _, g, _, _ in merged]).difference(old_g)       # what the fill adds (the plates' own extensions excluded)
        cell = box(-BF.HALF0, -BF.HALF0, BF.HALF0, BF.HALF0)
        rec = dict(label=label, u_cut_um=u_cut * 1e3, trace_w_um=[w_bot * 1e3, w_top * 1e3],
                   trench_to_plates_um=[None if t is None else t * 1e3 for t in (t_bot, t_top)], fill_trench_rf_um=min(ts + [TRENCH]) * 1e3,
                   fill_trench_other_um=TRENCH * 1e3, corner_fill_parts=len(fill), corner_fill_um2=sum(g.area for g in fill) * 1e6,
                   added_um2=net.area * 1e6, added_parts_gt_100um2=len([g for g in BF.parts(net) if g.area > 1e-4]),
                   added_inside_cell_um2=net.intersection(cell).area * 1e6, removed_um2=old_g.difference(unary_union([g for _, g, _, _ in merged])).area * 1e6,
                   merged=[dict(name=n, plates=o, area_um2=g.area * 1e6) for n, g, _, o in merged if len(o) != 1 or g.area > dict(plates)[o[0]].area + 1e-9])
        gaps, gmin = _gaps(lay)
        rec.update(min_top_outline_gap_um=gmin * 1e3, tightest=[(a, b, g_ * 1e3) for g_, a, b in gaps[:5]])
        BF.log(f'seed corner fill: {len(fill)} pieces, {rec["corner_fill_um2"]:.0f} um2 (adds {rec["added_um2"]:.0f} um2 in {rec["added_parts_gt_100um2"]} '
               f'bare regions, {rec["added_inside_cell_um2"]:.1f} um2 inside the cell), trench to the RF trace {rec["fill_trench_rf_um"]:.3f} um '
               f'(seed plates {"/".join("-" if t is None else f"{t*1e3:.3f}" for t in (t_bot, t_top))}); merged into '
               + ', '.join(m['name'] for m in rec['merged']) + f'; min top-outline gap {gmin*1e3:.2f} um')
        _check_and_dump(BF, lay, label, rec)
        return lay, gaps, trims, gmin

    BF.make_layout = make_layout_seed_fill
    for ns in namespaces:
        ns['make_layout'] = make_layout_seed_fill
    return make_layout_seed_fill
