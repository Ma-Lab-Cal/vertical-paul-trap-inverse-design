"""build_fov_e2e.py -- tape-out cell of an E2E design from its CERTIFIED closed geometry (2026-10-11, E2E12 / E2E12R package).
The E2E designs are gap-closed at certification (e2e7_certify: two-stage gap_closure.close_gaps; closed_it<it>.wkt.json = DC-pad tops
cap_OUT / cap_IN, the RF pedestal pod and the full-chip ground gnd_full, i.e. exactly the polygons of the certified BEM mesh, mesh DRC
PASS).  For E2E12R it 92 the export-cleaned file closed_it92_clean.wkt.json is used: four pedestal-corner slivers that the BEM mesher
dropped are removed, so the fabricated metal equals the solved mesh.
build_fov.py runs unchanged, with make_layout wrapped:
  - pads    = the closed pad tops (W.cap), then build_fov's own 10 um trims and extension to the 1350 um chip;
  - pedestals = the closed pedestal united with build_fov's extended podium (RF trace to the new chip corner);
  - ground  = the closed ground gnd_full (extended to the new chip edge), plus the chip corners outside the simulated 1000 um cell
              filled with ground at the 10.24 um trench, slivers < 15 um dropped (the --bem-layout recipe of the KR3 package).
Usage (cwd = codesign): TAPEOUT_CLOSED_WKT=<closed wkt json> python3 tapeout/build_fov_e2e.py <build_fov.py arguments>
  e.g. --tag E2E12 --it 139 --label E2E12_it139 --run-dir runs_anh/E2E12 --outroot tapeout/work_10112026_E2E12
       --ground-fill --ground-profile --podium-fallback"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CLOSED = os.environ['TAPEOUT_CLOSED_WKT']
import build_fov as BF                                     # noqa: E402  (reads its flags from sys.argv at import)
from shapely.affinity import rotate as _rot               # noqa: E402
from shapely.geometry import box                          # noqa: E402
from shapely.ops import unary_union                       # noqa: E402

assert BF.GROUND_FILL and BF.GROUND_PROFILE, 'run with --ground-fill --ground-profile (rev c construction)'
assert not BF.BEM_LAYOUT, '--bem-layout rebuilds the ground from the mesh model: not used for the closed geometry'
_orig = BF.make_layout
if os.environ.get('TAPEOUT_PAD_TRIM_UM'):
    # 10/16 (E2E16 narrowed junctions): build_fov.make_layout trims the pads to G10 = 10 um from the raw extended podium and IN to 10 um
    # from OUT, which would re-widen the junctions narrowed to 9.4 um (E2E16 trench16/junction16).  TAPEOUT_PAD_TRIM_UM sets that trim
    # distance (8.25 um = the minimum-gap rule); build_fov.py itself is not edited (runtime source patch).  Default: unchanged (10 um).
    import inspect as _insp
    import textwrap as _tw
    _src = _tw.dedent(_insp.getsource(BF.make_layout))
    _a = "    G10 = 0.0100\n"
    if _src.count(_a) != 1:
        raise RuntimeError('build_fov.make_layout changed: cannot set the pad trim distance')
    _src = _src.replace(_a, f"    G10 = {float(os.environ['TAPEOUT_PAD_TRIM_UM']) * 1e-3!r}\n")
    _ns = dict(BF.__dict__)
    exec(compile(_src, BF.__file__ + ' [E2E16 pad trim]', 'exec'), _ns)
    _orig = _ns['make_layout']
MIN_GAP = float(os.environ.get('TAPEOUT_MIN_GAP_UM', '8.25')) * 1e-3
TRIM = {}


def make_layout_closed(bld, spec, pod, phi, W):
    w = json.load(open(CLOSED))
    cl = {k: BF._wkt.loads(w[k]) for k in ('cap_OUT', 'cap_IN', 'pod', 'gnd_full')}
    # 8 um minimum separation (Nanoscribe / metallisation rule): the closure only GROWS metal, so gaps the optimiser had already
    # narrowed below the 10.24 um trench stay narrow (E2E12: pedestal tips 7.26 um from the centre box, IN pads 7.59 um from the
    # ground; E2E12R: IN pads 7.76 um from the ground).  Trim to MIN_GAP: the ground (passive fill) everywhere, the pedestal only where
    # it faces the centre box.  Removed: E2E12 ground 3.1 um2 total + pedestal 6.6 um2 per quadrant; E2E12R ground 0.6 um2 total.
    rot4 = lambda P: unary_union([_rot(P, 90 * q, origin=(0, 0)) for q in range(4)])        # = surrogate3d.mesh_v2.rot4
    from shapely.geometry import Polygon
    import numpy as np
    cb = rot4(Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0))
    a_pod, a_gnd = cl['pod'].area, cl['gnd_full'].area
    cl['pod'] = max(BF.parts(cl['pod'].difference(cb.buffer(MIN_GAP, join_style=1)).buffer(0)), key=lambda g: g.area)
    others = unary_union([rot4(cl['cap_IN']), rot4(cl['cap_OUT']), cb] + [_rot(cl['pod'], 90 * q, origin=(0, 0)) for q in range(4)])
    lip_um = float(os.environ.get('TAPEOUT_CB_LIP_TRIM_UM', '0'))
    if lip_um > 0:
        # 10/13: the centre box is a frustum (base 8 um wider than the top) and the pedestal's full outline is its lip at z 25-30 um, so the
        # 3-D clearance pedestal lip - centre-box flank is smaller than the top-outline gap (E2E12: 6.63 um vs 8.23 um). Trim the pedestal
        # against the centre-box cross-section at the lip's lower edge (z = 25 um), from the rings the 3-D loft uses (star_ring, 64 angles)
        # and from the exact outlines (2880 angles), buffered by lip_um (> MIN_GAP: the flank is inclined, the closest point lies below).
        import numpy as _np
        rot4b = lambda P: unary_union([_rot(P, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(1e-7).simplify(1e-6)
        cbt_l, cbb_l = rot4b(W.cb_top_poly), rot4b(W.cb_base_poly)
        secs = []
        for n_ang in (64, 2880):
            rt_, rb_ = BF.star_ring(cbt_l, n_ang), BF.star_ring(cbb_l, n_ang)
            secs.append(Polygon(rb_ + (rt_ - rb_) * (25.0 / 30.0)).buffer(0))
        cb25 = unary_union(secs)
        a0 = cl['pod'].area
        cl['pod'] = max(BF.parts(cl['pod'].difference(cb25.buffer(lip_um * 1e-3, join_style=1)).buffer(0)), key=lambda g: g.area)
        TRIM['pedestal_lip_um2_per_quadrant'] = (a0 - cl['pod'].area) * 1e6
        TRIM['pedestal_lip_trim_um'] = lip_um
        BF.log(f'centre-box flank trim (z = 25 um section + {lip_um:.2f} um): pedestal {TRIM["pedestal_lip_um2_per_quadrant"]:.2f} um2 per quadrant')
        if os.environ.get('TAPEOUT_PAD_LIP_TRIM', '0') == '1':
            # 10/14: the same flank trim for the DC pads (E2E14: the inner pads' lips came 7.8-8.2 um from the centre-box flank in 3-D;
            # the four C4 copies differ by ~0.3 um from the per-copy solid construction), so every pad keeps lip_um from the z = 25 um section
            for k in ('cap_IN', 'cap_OUT'):
                a0 = cl[k].area
                cl[k] = max(BF.parts(cl[k].difference(cb25.buffer(lip_um * 1e-3, join_style=1)).buffer(0)), key=lambda g: g.area)
                TRIM[f'{k}_lip_um2'] = (a0 - cl[k].area) * 1e6
            BF.log(f'centre-box flank trim of the pads: IN {TRIM["cap_IN_lip_um2"]:.2f} um2, OUT {TRIM["cap_OUT_lip_um2"]:.2f} um2 per copy')
    cl['gnd_full'] = cl['gnd_full'].difference(others.buffer(MIN_GAP, join_style=1)).buffer(0)
    TRIM.update(pedestal_um2_per_quadrant=(a_pod - cl['pod'].area) * 1e6, ground_um2=(a_gnd - cl['gnd_full'].area) * 1e6)
    BF.log(f'8 um rule trim to {MIN_GAP*1e3:.2f} um: pedestal {TRIM["pedestal_um2_per_quadrant"]:.2f} um2 per quadrant, ground {TRIM["ground_um2"]:.2f} um2')
    if os.environ.get('TAPEOUT_TRIMMED_OUT'):                     # the trimmed closed geometry, for re-certification of exactly what is built
        w2 = dict(w); w2.update({k: v.wkt for k, v in cl.items()}); w2['min_gap_trim'] = dict(TRIM, min_gap_um=MIN_GAP * 1e3, source=CLOSED)
        json.dump(w2, open(os.environ['TAPEOUT_TRIMMED_OUT'], 'w'))
    W.cap['OUT'], W.cap['IN'] = cl['cap_OUT'], cl['cap_IN']
    lay, gaps, trims, gmin = _orig(bld, spec, cl['pod'], phi, W)
    # build_fov's extended podium is used ONLY outside the simulated 1000 um cell (the RF trace to the new chip corner): inside the cell
    # it is the loop podium recomputed from phi, which lacks the closure and still carries E2E12R's dropped corner slivers.
    pod_ext = BF.podium_polygon_extended(bld, phi)
    ext_only = pod_ext.difference(box(-BF.HALF0, -BF.HALF0, BF.HALF0, BF.HALF0))
    lay['pods'] = []
    for q in range(4):
        u = unary_union([_rot(cl['pod'], 90 * q, origin=(0, 0)), _rot(ext_only, 90 * q, origin=(0, 0))]).buffer(1e-7).buffer(-1e-7)
        ps = sorted(BF.parts(u), key=lambda g: -g.area)
        lay['pods'].append((f'RF{q}', ps[0]))
        if len(ps) > 1:
            BF.log(f'  RF{q}: pedestal union has {len(ps)} parts; dropped {sum(g.area for g in ps[1:]) * 1e6:.1f} um2')
    lay['ledges'] = [(f'GROUND_{j}', BF.extend(g.simplify(1e-5, preserve_topology=True).buffer(0)), None)
                     for j, g in enumerate(BF.parts(cl['gnd_full'])) if g.area > 1e-6]
    others = unary_union([p for _, p in lay['pads']] + [t for _, t, _ in lay['ledges']] + [p for _, p in lay['pods']] + [lay['cb_top']]).buffer(0)
    k0 = len(lay['ledges'])
    if os.environ.get('TAPEOUT_CORNER_MERGE', '0') == '1':
        # 10/16 (E2E16, handoff packet 08 section 2): the chip-corner fill is the same BASE net as the cell ground, so it keeps the trench
        # only from the NON-ground bodies and is merged with the cell ground (no pointless BASE/BASE trench meeting the RF trace: the
        # class-I 12-um junction spots just outside the cell).  Default off: old builds reproduce.
        nonbase = unary_union([p for _, p in lay['pads']] + [p for _, p in lay['pods']] + [lay['cb_top']]).buffer(0)
        corner_rgn = box(-BF.HALF1, -BF.HALF1, BF.HALF1, BF.HALF1).difference(box(-BF.HALF0, -BF.HALF0, BF.HALF0, BF.HALF0))
        fill = corner_rgn.difference(nonbase.buffer(0.01024, join_style=1))
        fill = fill.buffer(-0.0075, join_style=2).buffer(0.0075, join_style=2)
        gnd = unary_union([t for _, t, _ in lay['ledges']] + [g for g in BF.parts(fill) if g.area > 1e-4]).buffer(1e-7, join_style=2).buffer(-1e-7, join_style=2)
        lay['ledges'] = [(f'GROUND_{j}', g.simplify(1e-5, preserve_topology=True), None) for j, g in enumerate(BF.parts(gnd)) if g.area > 1e-6]
        k0 = len(lay['ledges'])
        BF.log(f'chip-corner fill merged with the cell ground (TAPEOUT_CORNER_MERGE): {k0} ground parts')
    else:
        corners = box(-BF.HALF1, -BF.HALF1, BF.HALF1, BF.HALF1).difference(box(-BF.HALF0, -BF.HALF0, BF.HALF0, BF.HALF0)).difference(
            others.buffer(0.01024, join_style=1))
        for g0 in BF.parts(corners):
            g = g0.buffer(-0.0075, join_style=2).buffer(0.0075, join_style=2)
            for gg in BF.parts(g):
                if gg.area > 1e-4:
                    lay['ledges'].append((f'GROUND_{len(lay["ledges"])}', gg.simplify(1e-5, preserve_topology=True), None))
    lay['closed'] = dict(source=CLOSED, min_gap_trim=dict(TRIM, min_gap_um=MIN_GAP * 1e3), ground_parts=len(lay['ledges']), corner_ground_parts=len(lay['ledges']) - k0,
                         ground_area_um2=float(cl['gnd_full'].area * 1e6), pedestal_area_um2=float(cl['pod'].area * 1e6))
    allp = [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + lay['pods'] + [('CB', lay['cb_base'])]
    gaps = sorted((allp[i][1].distance(allp[j][1]), allp[i][0], allp[j][0]) for i in range(len(allp)) for j in range(i + 1, len(allp)))
    gmin = gaps[0][0]
    BF.log(f'CLOSED layout ({os.path.basename(CLOSED)}): {len(lay["pads"])} pads, {len(lay["ledges"])} ground parts '
           f'({len(lay["ledges"]) - k0} chip-corner fills), 4 pedestals; min top-outline gap {gmin*1e3:.2f} um; tightest: '
           + ', '.join(f'{a}-{b} {g_*1e3:.2f}' for g_, a, b in gaps[:5]))
    return lay, gaps, trims, gmin


# 10/14: exact C4 copies of the pad solids (TAPEOUT_C4_COPIES=1). Every pad is otherwise lofted from its own rotated outline, and the
# resampled-polyline construction then differs between the four copies by up to ~1.4 um near sharp tips (E2E14R: IN3 6.97 um from the centre
# box against 8.32-8.38 um for IN0-IN2). With the option, the first pad of each C4 orbit is built and the other three are rotated copies of
# that solid, so all four have the clearances of copy 0 (the copy inside the BEM fundamental domain).
_ES0 = BF.P3.electrode_solid
_C4 = []


def _electrode_solid_c4(T, *a, **k):
    import math
    for p0, v0, inf0 in _C4:
        for q in (1, 2, 3):
            if _rot(p0, 90 * q, origin=(0, 0)).symmetric_difference(T).area < 1e-8:          # mm2: the same outline, rotated
                cp = BF.occ.copy([(3, v0)])
                BF.occ.rotate(cp, 0, 0, 0, 0, 0, 1, math.pi / 2 * q)
                BF.log(f'   C4 copy: rotated copy ({90 * q} deg) of the first pad of this orbit')
                return cp[0][1], dict(inf0)
    v, inf = _ES0(T, *a, **k)
    _C4.append((T, v, inf))
    return v, inf


if os.environ.get('TAPEOUT_C4_COPIES', '0') == '1':
    BF.P3.electrode_solid = _electrode_solid_c4

_fallback_orig = BF.fallback_solid_clean
STAIRS_N = int(os.environ.get('TAPEOUT_SPLIT_NECK_STAIRS', '10'))
SPLIT = []


def _neck_parts(Trc, d):
    g = Trc.buffer(-d, quad_segs=16).buffer(-1e-3).buffer(1e-3).buffer(0)          # erosion + the 1-um opening of fallback_solid_clean
    return [p.simplify(1e-4, preserve_topology=True) for p in BF.parts(g) if p.area > 1e-6]


def fallback_split_neck(Tr, z=BF.P3.Z, open_um=float(os.environ.get('TAPEOUT_OPEN_UM', '0.3'))):
    """2026-10-12 (E2E12 it 139 package): an electrode whose top is narrower than 2 x 10 um somewhere (E2E12's IN pads: 14.4 um) has a
    10-um neck erosion in SEVERAL parts.  fallback_solid_clean keeps only the largest part and lofts it to the whole top outline: the
    ruled slope then twists over the narrow section and pinches (non-manifold STL edges at z 20-30 um, unrepairable by welding), and the
    part of the top beyond the narrow section loses its own neck.  Here such an electrode is built from PRISMS on NESTED erosions, every
    part kept: neck 0-20 um on the 10-um erosion, STAIRS_N slabs between 20 and 25 um on the erosion at each slab's mid-height (the sloped
    underside as a staircase, 0.5 um x 1 um steps), lip 25-30 um on the top.  The erosions are nested, so the fused solid is manifold; the
    overhang (shadowing lip) is kept everywhere, including over the narrow section, which has no stem below its slabs.  Electrodes with a
    single-part neck keep the original construction."""
    Trc = max(BF.parts(Tr.buffer(-open_um * 1e-3).buffer(open_um * 1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)
    neck = _neck_parts(Trc, BF.P3.D_NECK)
    if len(neck) <= 1:
        return _fallback_orig(Tr, z, open_um)
    pr = [BF.prism(p, z[0], z[1]) for p in neck]
    nsl = []
    for k in range(STAIRS_N):
        z0 = z[1] + (z[2] - z[1]) * k / STAIRS_N
        z1 = z[1] + (z[2] - z[1]) * (k + 1) / STAIRS_N
        sl = _neck_parts(Trc, BF.P3.D_NECK * (1.0 - (k + 0.5) / STAIRS_N))
        nsl.append(len(sl))
        pr += [BF.prism(p, z0, z1) for p in sl]
    pr.append(BF.prism(Trc, z[2], z[3]))
    out, _ = BF.occ.fuse([(3, pr[0])], [(3, t) for t in pr[1:]], removeObject=True, removeTool=True)
    vv = BF.vols(out)
    if len(vv) != 1:
        raise RuntimeError(f'split-neck staircase fused into {len(vv)} solids')
    SPLIT.append(dict(neck_parts=len(neck), neck_areas_um2=[round(p.area * 1e6, 1) for p in neck], slab_parts=nsl, prisms=len(pr)))
    BF.log(f'   split neck ({len(neck)} parts, {[round(p.area * 1e6) for p in neck]} um2): nested-erosion staircase, {len(pr)} prisms '
           f'(slab parts {nsl}) -> 1 solid')
    return vv[0]


BF.fallback_solid_clean = fallback_split_neck

# 10/16: exact C4 copies of the fallback-built solids too (TAPEOUT_C4_COPIES=1). With --podium-fallback every RF pedestal is lofted on its
# own by fallback_solid_clean, whose ruled 20-25 um slope depends on where GEOS starts each copy's ring: E2E15 / E2E15R RF1-RF3 bulged
# 2.5-3.9 um (OUT2-RF1 7.22 / 6.71 um < 8 um, while OUT1-RF0 was 9.86 / 9.73 um; the 10/15 cells were repaired by patch_rf_c4.py). As for
# the pads: the first solid of each C4 orbit is built, the other three are rotated copies of it (if it still exists in the model).
# Not yet exercised by a full build (written 10/16; the next rebuild is its test: check 'C4 copy ... fallback' lines in the build log).
_FB0 = BF.fallback_solid_clean
_C4F = []


def _fallback_c4(Tr, *a, **k):
    import math
    live = set(BF.occ.getEntities(3))
    for p0, v0 in _C4F:
        if (3, v0) not in live:
            continue
        for q in (1, 2, 3):
            if _rot(p0, 90 * q, origin=(0, 0)).symmetric_difference(Tr).area < 1e-8:            # mm2: the same outline, rotated
                cp = BF.occ.copy([(3, v0)])
                BF.occ.rotate(cp, 0, 0, 0, 0, 0, 1, math.pi / 2 * q)
                BF.log(f'   C4 copy: rotated copy ({90 * q} deg) of the first fallback solid of this orbit')
                return cp[0][1]
    v = _FB0(Tr, *a, **k)
    _C4F.append((Tr, v))
    return v


if os.environ.get('TAPEOUT_C4_COPIES', '0') == '1':
    BF.fallback_solid_clean = _fallback_c4
BF.make_layout = make_layout_closed
if __name__ == '__main__':
    BF.main()
