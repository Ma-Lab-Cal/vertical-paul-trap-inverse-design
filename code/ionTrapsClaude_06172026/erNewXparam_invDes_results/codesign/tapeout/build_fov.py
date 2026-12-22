"""build_fov.py -- nanoscribe tape-out of a co-designed cell (method A state) as 3 x 3 FoV boxes of
450 um: full 3-D electrodes with the fab profile (neck 20 um vertical = top eroded 10 um, underside
slope 10 um out / 5 um up, 5 um lip, top at 30 um; ledges 25 um with a one-sided overhang and a sheer
inner wall; centerbox frustum; RF podium like a pad; spline blades z 30-300 um), the chip extended
from 1000 to 1350 um (every body touching the old chip edge is continued straight to the new edge,
the RF trace to the new corner), a substrate slab z -20..0 um, cut into 9 boxes; one STEP (named
solids) + one fused-skin STL per box.
usage: python3 tapeout/build_fov.py --tag A_coupled --it -1|39|84 [--label it0] [--run-dir <dir>] [--outroot <dir>]
(2026-09-24: --run-dir / --outroot added for the ANH12 tape-out from runs_anh/ANH12 into tapeout/work_09242026/)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import gmsh
from shapely.affinity import rotate as _rot
from shapely.geometry import Polygon, box, LineString
from shapely.ops import unary_union
from shapely import wkt as _wkt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pkg'))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'cad_init_study', 'tapeout_2x2', 'scripts'))
import co_geom as G                                   # noqa: E402
import profile3d as P3                                # noqa: E402
import torch                                          # noqa: E402
from scipy.interpolate import CubicSpline             # noqa: E402

occ = gmsh.model.occ
HALF0, HALF1 = 0.5, 0.675            # old / new chip half-size (mm)
FOV = 0.450
Z_SUB = -0.020
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)


def parts(p):
    return [g for g in (p.geoms if hasattr(p, 'geoms') else [p]) if g.geom_type == 'Polygon' and not g.is_empty and g.area > 1e-9]


def extend(P, h0=HALF0, h1=HALF1, tol=2e-4):
    """Continue every part of polygon P that touches the old chip edge straight to the new edge."""
    add = []
    for side in range(4):
        band = box(h0 - tol, -h0 - 1e-3, h0 + 1e-3, h0 + 1e-3)          # +x side band
        band = _rot(band, 90 * side, origin=(0, 0))
        for g in parts(P.intersection(band)):
            b = g.bounds
            if side % 2 == 0:
                lo, hi = b[1], b[3]
                r = box(h0 - tol, lo, h1, hi) if side == 0 else box(-h1, lo, -h0 + tol, hi)
            else:
                lo, hi = b[0], b[2]
                r = box(lo, h0 - tol, hi, h1) if side == 1 else box(lo, -h1, hi, -h0 + tol)
            add.append(r)
    if not add:
        return P
    return unary_union([P] + add).buffer(1e-6).buffer(-1e-6)


def podium_polygon_extended(bld, phi):
    fd = bld.foot_dense(phi)
    x_back = float(fd[:, 0].max())
    ring = Polygon(fd).buffer(G.POD_R, join_style=1, resolution=32)
    x0 = min(x_back + G.POD_R - 0.030, G.POD_X_END - 0.05)
    corner = HALF1 * np.sqrt(2.0)
    strip = Polygon([(x0, -G.POD_HALF_W), (corner - G.POD_HALF_W, -G.POD_HALF_W), (corner, 0.0),
                     (corner - G.POD_HALF_W, G.POD_HALF_W), (x0, G.POD_HALF_W)])
    pod = unary_union([ring, strip]).buffer(0)
    pod = max(parts(pod), key=lambda g: g.area)
    return _rot(pod, 45.0, origin=(0, 0)).buffer(0)


def vols(out):
    return [t for d, t in out if d == 3]


def clean_ring(P, tol=1e-5, simp=1e-6):
    """CCW exterior ring without the closing point: consecutive duplicates (incl. wrap-around) closer than tol
    removed, collinear / spike vertices (turning angle < 0.05 deg or > 179.9 deg) removed."""
    _min = float(os.environ.get('TAPEOUT_MIN_SIMP', '0'))       # FEM builds: coarser outlines (no nm-scale sliver faces)
    simp, tol = max(simp, _min), max(tol, 2.0 * _min)
    ring = P3._ccw(np.array(P.simplify(simp, preserve_topology=True).exterior.coords)[:-1])
    for _ in range(3):
        keep = [ring[0]]
        for q in ring[1:]:
            if np.linalg.norm(q - keep[-1]) > tol:
                keep.append(q)
        while len(keep) > 3 and np.linalg.norm(keep[-1] - keep[0]) <= tol:
            keep.pop()
        ring = np.array(keep)
        n = len(ring)
        if n < 4:
            break
        a = ring - np.roll(ring, 1, axis=0)
        b = np.roll(ring, -1, axis=0) - ring
        cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        dt = (a * b).sum(1)
        ang = np.abs(np.degrees(np.arctan2(cr, dt)))
        ok = (ang > 0.05) & (ang < 179.9)
        if ok.all():
            break
        ring = ring[ok]
    return ring


def _entities():
    return set(occ.getEntities())


def _rollback(before):
    new = [e for e in occ.getEntities() if e not in before]
    if new:
        occ.remove(new, recursive=True)


def prism(P, z0, z1, simp=2e-4):
    """extruded polygon; the ring is simplified to `simp` (0.2 um) so OCC's wire fixer never sees tiny arcs."""
    ring = clean_ring(P, simp=simp)
    tags = [occ.addPoint(float(x), float(y), z0) for x, y in ring]
    lines = [occ.addLine(tags[k], tags[(k + 1) % len(tags)]) for k in range(len(tags))]
    s = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    return vols(occ.extrude([(2, s)], 0, 0, z1 - z0))[0]


def ruled_loft(Pa, za, Pb, zb):
    """Ruled loft between two rings (arc-length resampled with a common phase) -- profile3d's fallback idea."""
    from shapely.geometry import LinearRing, Point
    ra, rb = LinearRing(clean_ring(Pa)), LinearRing(clean_ring(Pb))
    n = max(200, int(ra.length / 0.002))
    A = P3._resample(ra, n)
    s0 = rb.project(Point(A[0]))
    B = P3._resample(rb, n, s0)
    return vols(occ.addThruSections([P3._poly_loop(A, za), P3._poly_loop(B, zb)], makeSolid=True, makeRuled=True))[0]


N_STEPS = 10   # 0.5-um steps over the 5-um / 10-um underside slope of the ledges
GROUND_FILL = '--ground-fill' in sys.argv     # 2026-09-28: ground as in the BEM (full raised fill) instead of ledge rims
BEM_LAYOUT = '--bem-layout' in sys.argv           # 2026-09-28 rev d (KR3): ground fill and flush RF pedestals taken from the BEM mesh polygons (mesh_v2 + podium_flush)
GROUND_PROFILE = '--ground-profile' in sys.argv   # 2026-09-28 rev c: raised ground fill WITH the 20/5/5 fab profile (10-um neck erosion, sloped underside, 5-um lip = overhang)


def ledge_solid(T, N):
    """One-sided overhang ledge (top 25 um) as a staircase of prisms: neck N from 0 to 20 um, then N_STEPS
    slabs whose outline widens linearly from N to T' = T trimmed to N+10 (the 10-um overhang on the trench side;
    the inner wall stays sheer because T' coincides with N there).  Prisms only -> no loft/Boolean fragility;
    the slabs are fused into one solid when OCC agrees, else kept as separate named parts."""
    N = N.buffer(0)
    if N.is_empty or N.area < 4e-6 or os.environ.get('TAPEOUT_LEDGE_SHEER', '0') == '1':   # FEM builds: sheer ledges
        return [prism(T.buffer(-3e-4).buffer(3e-4).buffer(0) if os.environ.get('TAPEOUT_LEDGE_SHEER', '0') == '1' else T, 0.0, 0.025)], 'sheer(no neck)'
    N = max(parts(N), key=lambda g: g.area)
    N10 = N.buffer(0.010, quad_segs=16, join_style='round')
    Tp = max(parts(T.intersection(N10).buffer(0)), key=lambda g: g.area)
    before = _entities()
    try:
        # staircase v1 (neck prism 0-20 + full-outline slabs), with every slab vertex within 5 nm of the true top
        # outline T' snapped EXACTLY onto T' (identical sheer-side edges for all slabs -> the fragment merges them)
        from shapely.geometry import Point as _Pt
        ringT = Tp.exterior

        def snap(P):
            ring = clean_ring(P, simp=1e-7)
            out = []
            for q in ring:
                pt = _Pt(q)
                if ringT.distance(pt) < 5e-6:
                    q = np.array(ringT.interpolate(ringT.project(pt)).coords[0])
                out.append(q)
            return Polygon(out).buffer(0)
        pieces = [prism(N, 0.0, 0.020)]
        dz = 0.005 / N_STEPS
        for k in range(1, N_STEPS + 1):
            ring = max(parts(N.buffer(0.010 * k / N_STEPS, quad_segs=16, join_style='round').intersection(Tp).buffer(0)), key=lambda g: g.area)
            ring = max(parts(snap(ring)), key=lambda g: g.area)
            pieces.append(prism(ring, 0.020 + (k - 1) * dz, 0.020 + k * dz))
        occ.synchronize()
        try:
            out, _ = occ.fuse([(3, pieces[0])], [(3, v) for v in pieces[1:]], removeObject=True, removeTool=True)
            vv = vols(out)
            occ.synchronize()
            if vv:
                return vv, f'staircase({N_STEPS}{"" if len(vv) == 1 else f",{len(vv)} parts"})'
        except Exception as ex:
            log(f'   ledge staircase fuse failed ({str(ex)[:50]}) -> separate slabs')
            occ.synchronize()
        return pieces, f'staircase({N_STEPS} slabs, unfused)'
    except Exception as ex:
        log(f'   ledge staircase failed ({str(ex)[:60]}) -> sheer prism')
        _rollback(before)
        v = prism(Tp.simplify(5e-5, preserve_topology=True).buffer(0), 0.0, 0.025)
        occ.synchronize()
        return [v], 'sheer(fallback)'


def valid_solid(v, tol=0.02):
    """OCC writes invalid solids to STEP silently as nothing and Booleans on them return nothing: test a copy
    against a big box (common) and compare the masses."""
    try:
        occ.synchronize()
        m0 = float(occ.getMass(3, v))
        cp = occ.copy([(3, v)])
        bx = occ.addBox(-2, -2, -1, 4, 4, 2)
        out, _ = occ.intersect(cp, [(3, bx)], removeObject=True, removeTool=True)
        vv = vols(out)
        ok = bool(vv) and abs(float(occ.getMass(3, vv[0])) - m0) <= tol * max(abs(m0), 1e-12)
        if vv:
            occ.remove([(3, t) for t in vv], recursive=True)
        occ.synchronize()
        return ok
    except Exception as ex:
        log(f'   validity test error ({str(ex)[:50]})')
        try:
            occ.synchronize()
        except Exception:
            pass
        return False


def star_ring(P, n=64):
    """Polygon ring sampled at n equal angles from the origin (for star-shaped polygons about (0,0))."""
    from shapely.geometry import LineString as _LS
    R = 1.0
    pts = []
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        ray = _LS([(0, 0), (R * np.cos(th), R * np.sin(th))])
        inter = ray.intersection(P.exterior)
        cand = [inter] if inter.geom_type == 'Point' else [g for g in getattr(inter, 'geoms', []) if g.geom_type == 'Point']
        if not cand:
            pts.append((1e-9 * np.cos(th), 1e-9 * np.sin(th)))
            continue
        q = max(cand, key=lambda g: g.x ** 2 + g.y ** 2)
        pts.append((q.x, q.y))
    return np.array(pts)


def stairs_solid(Tr, n_steps=5, z=P3.Z, open_um=0.5):
    """FEM builds: the mushroom profile as PRISMS only (neck 0-20 on the 10-um erosion, n_steps slabs between
    z 20 and 25 whose outline is the erosion at the slab's mid-height, lip 25-30 on the top outline): every face
    planar, so sector-plane cuts never produce sliver faces.  Returns a list of separate solids."""
    Trc = max(parts(Tr.buffer(-open_um * 1e-3).buffer(open_um * 1e-3).buffer(0)), key=lambda g: g.area).simplify(2e-4, preserve_topology=True)

    def ero(d):
        g = Trc.buffer(-d, quad_segs=8).buffer(-1e-3).buffer(1e-3).buffer(0)
        return max(parts(g), key=lambda gg: gg.area).simplify(2e-4, preserve_topology=True)
    out = [prism(ero(P3.D_NECK), z[0], z[1])]
    for k in range(n_steps):
        z0 = z[1] + (z[2] - z[1]) * k / n_steps
        z1 = z[1] + (z[2] - z[1]) * (k + 1) / n_steps
        out.append(prism(ero(P3.D_NECK * (1.0 - (k + 0.5) / n_steps)), z0, z1))
    out.append(prism(Trc, z[2], z[3]))
    return out


def fallback_solid_clean(Tr, z=P3.Z, open_um=float(os.environ.get('TAPEOUT_OPEN_UM', '0.3'))):
    """profile3d._fallback_solid with a cleaned neck: the 10-um erosion of a pointed outline leaves hair-thin
    spikes that become zero-thickness fins in the prism; a 0.3-um morphological opening + 0.1-um simplification
    of both rings removes them.  Exact prisms (neck 0-20 on N, lip 25-30 on T) + ruled slope between
    arc-length-resampled N and T."""
    from shapely.geometry import LinearRing, Point
    Trc = max(parts(Tr.buffer(-open_um * 1e-3).buffer(open_um * 1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)
    N = max(parts(Trc.buffer(-P3.D_NECK, quad_segs=16).buffer(-1e-3).buffer(1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)   # 1-um opening of the neck
    rt = LinearRing(clean_ring(Trc, simp=1e-4))
    rn = LinearRing(clean_ring(N, simp=1e-4))
    n = max(400, int(rt.length / 0.002))
    Pt = P3._resample(rt, n)
    s0 = rn.project(Point(Pt[0]))
    Pn = P3._resample(rn, n, s0)
    a = vols(occ.extrude([(2, occ.addPlaneSurface([P3._poly_loop(Pn, z[0])]))], 0, 0, z[1] - z[0]))
    c = vols(occ.extrude([(2, occ.addPlaneSurface([P3._poly_loop(Pt, z[2])]))], 0, 0, z[3] - z[2]))
    b = vols(occ.addThruSections([P3._poly_loop(Pn, z[1]), P3._poly_loop(Pt, z[2])], makeSolid=True, makeRuled=True))
    out, _ = occ.fuse([(3, t) for t in b], [(3, t) for t in a + c], removeObject=True, removeTool=True)
    vv = vols(out)
    if len(vv) == 1:
        return vv[0]
    out, _ = occ.fragment([(3, t) for t in vv], [])
    return vols(out)[0]


def inverted_solids(cell_step, info):
    """2026-09-24: re-import the written STEP into a probe model and return the names of the solids whose OCC mass is
    NEGATIVE there (inside-out shells).  A matched-piece loft can pass valid_solid() and have a positive mass in the
    building model yet come back inverted from the STEP round trip (ANH12 it61, pad IN3): every Boolean downstream
    (box cut, full-skin fragment) is then corrupted.  Names are matched by bounding box as in cut_boxes."""
    ref = {n: np.array(v['bbox']) for n, v in info.items() if 'bbox' in v}
    cur = gmsh.model.getCurrent()
    gmsh.model.add('probe')
    gmsh.model.setCurrent('probe')
    imp = occ.importShapes(cell_step)
    occ.synchronize()
    bad, used = [], set()
    for d, t in imp:
        if d != 3:
            continue
        bb = np.array(gmsh.model.getBoundingBox(3, t))
        best = min((np.abs(bb - r).max(), n) for n, r in ref.items() if n not in used)
        used.add(best[1])
        try:
            m = float(occ.getMass(3, t))
        except Exception:
            m = 0.0
        if m < 0:
            bad.append(best[1])
    gmsh.model.remove()
    gmsh.model.setCurrent(cur)
    return bad


def blade_sections(bld, phi, n_u=None, n_rows=25):
    """Uniform-chart samples of the spline loops at n_rows z-levels (design frame)."""
    with torch.no_grad():
        lp = bld.loops(torch.as_tensor(np.asarray(phi, float), dtype=torch.float64)).numpy()
    L = lp.shape[1]
    n_u = n_u or 6 * L
    from invdes_tools import _periodic_cubic_eval_matrix
    Wu = _periodic_cubic_eval_matrix(np.arange(L) / L, np.linspace(0, 1, n_u, endpoint=False))
    dense = np.einsum('ul,klx->kux', Wu, lp)
    zr = np.linspace(bld.zs[0], bld.zs[-1], n_rows)
    S = CubicSpline(bld.zs, dense, axis=0, bc_type='natural')(zr)
    return S, zr


def make_layout(bld, spec, pod, phi, W):
    """2-D layout (layout frame, mm) of the full 1350-um cell: pads, ground parts (top, neck), podiums, centre box; gap report."""
    # ---------------- 2-D layout (layout frame, mm), full cell, extended to 1350 um
    lay = dict(pads=[], ledges=[], pod=None, cb_top=None, cb_base=None)
    pod_ext = podium_polygon_extended(bld, phi)
    pods4 = unary_union([_rot(pod_ext, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)
    G10 = 0.0100
    caps = {}
    trims = {}
    for nm in ('OUT', 'IN'):
        c0 = W.cap[nm]
        c1 = c0.difference(pods4.buffer(G10, join_style=1)).buffer(0)
        caps[nm] = max(parts(c1), key=lambda g: g.area)
        trims[nm + '_vs_podium_um2'] = (c0.area - caps[nm].area) * 1e6
    out4 = unary_union([_rot(caps['OUT'], 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)
    c1 = caps['IN'].difference(out4.buffer(G10, join_style=1)).buffer(0)
    trims['IN_vs_OUT_um2'] = (caps['IN'].area - max(parts(c1), key=lambda g: g.area).area) * 1e6
    caps['IN'] = max(parts(c1), key=lambda g: g.area)
    log(f'design-rule trim (10 um to podiums, IN to OUT): ' + ', '.join(f'{k} {v:.1f}' for k, v in trims.items()))
    for q in range(4):
        for nm in ('OUT', 'IN'):
            lay['pads'].append((f'{nm}{q}', extend(_rot(caps[nm], 90 * q, origin=(0, 0)).buffer(0))))
        for k, L in W.ledges.items():
            if GROUND_FILL:                                   # BEM model: the whole ground pad raised (top 30 um), no rim/depression
                for j, g in enumerate(parts(L['G'])):
                    lay['ledges'].append((f'GROUND_{k.replace("+", "_")}_{j}_{q}', extend(_rot(g, 90 * q, origin=(0, 0))), None))
                continue
            for j, g in enumerate(parts(L['top'])):
                nk = L['neck'].intersection(g).buffer(0)
                lay['ledges'].append((f'LEDGE_{k.replace("+", "_")}_{j}_{q}', extend(_rot(g, 90 * q, origin=(0, 0))), extend(_rot(nk, 90 * q, origin=(0, 0)))))
    lay['pods'] = [(f'RF{q}', _rot(pod_ext, 90 * q, origin=(0, 0)).buffer(0)) for q in range(4)]
    if BEM_LAYOUT:
        # the polygons the optimiser meshed: JointMeshV2 ground (after the driver's island sanitising) and the flush pedestal
        sys.path.insert(0, os.path.join(ROOT, 'anh_run'))
        import anh_driver as AD
        import ground_variants as GV
        from surrogate3d.mesh_v2 import rot4
        pod_f, fill, _ = GV.podium_flush(W, pod)
        jm = AD.MV.JointMeshV2(W, bld, phi, pod_f, 0.006)
        jm, n_isl = AD.sanitize_ground(jm, W, 0.006)
        gnd4 = rot4(jm.polys['gnd'])
        lay['ledges'] = [(f'GROUND_{j}', extend(g.simplify(1e-5, preserve_topology=True).buffer(0)), None) for j, g in enumerate(parts(gnd4))]
        lay['pods'] = [(f'RF{q}', unary_union([_rot(pod_ext, 90 * q, origin=(0, 0)), _rot(fill, 90 * q, origin=(0, 0))]).buffer(0)) for q in range(4)]   # pod_ext already reaches the new corner
        lay['pods'] = [(n, max(parts(p), key=lambda g: g.area)) for n, p in lay['pods']]
        # chip corners outside the simulated 1000 um cell: ground fill with the same 10.24 um trench to every extended body
        others = unary_union([p for _, p in lay['pads']] + [t for _, t, _ in lay['ledges']] + [p for _, p in lay['pods']] + [lay['cb_top']]).buffer(0)
        corners = box(-HALF1, -HALF1, HALF1, HALF1).difference(box(-HALF0, -HALF0, HALF0, HALF0)).difference(others.buffer(0.01024, join_style=1))
        k0 = len(lay['ledges'])                                                                    # (no buffer(0) on the difference: it drops a CW-oriented part)
        for g0 in parts(corners):
            g = g0.buffer(-0.0075, join_style=2).buffer(0.0075, join_style=2)                       # slivers < 15 um dropped (as the BEM fill)
            for gg in parts(g):
                if gg.area > 1e-4:
                    lay['ledges'].append((f'GROUND_{len(lay["ledges"])}', gg.simplify(1e-5, preserve_topology=True), None))
        lay['bem'] = dict(pedestal_fill_um2=float(fill.area * 1e6), ground_parts=len(lay['ledges']), islands_to_floor=n_isl, ground_area_um2=float(gnd4.area * 1e6), corner_ground_parts=len(lay['ledges']) - k0)
        log(f'BEM layout: pedestal fill {fill.area*1e6:.0f} um2 per quadrant, ground {len(lay["ledges"])} parts ({gnd4.area*1e6:.0f} um2), {n_isl} islands modelled as floor')
    c = spec.c
    lay['cb_top'] = unary_union([_rot(W.cb_top_poly, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(1e-7).simplify(1e-6)
    lay['cb_base'] = unary_union([_rot(W.cb_base_poly, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(1e-7).simplify(1e-6)
    # gap report (top outlines)
    allp = [(n, p) for n, p in lay['pads']] + [(n, t) for n, t, _ in lay['ledges']] + lay['pods'] + [('CB', lay['cb_base'])]
    gmin, gaps = 1e9, []
    for i in range(len(allp)):
        for j in range(i + 1, len(allp)):
            g_ = allp[i][1].distance(allp[j][1])
            gaps.append((g_, allp[i][0], allp[j][0]))
            gmin = min(gmin, g_)
    gaps.sort()
    log(f'layout: {len(lay["pads"])} pads, {len(lay["ledges"])} ledge parts, 4 podiums; min top-outline gap {gmin*1e3:.2f} um; '
        f'tightest pairs: ' + ', '.join(f'{a}-{b} {g_*1e3:.2f}' for g_, a, b in gaps[:5]))
    return lay, gaps, trims, gmin


def layout_figure(lay, bld, phi, label, outdir):
    # layout figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    for n, p in lay['pads']:
        ax.fill(*p.exterior.xy, color='#4c78a8' if n.startswith('OUT') else '#54c6d6', alpha=0.85, lw=0)
    for n, t, nk in lay['ledges']:
        ax.fill(*t.exterior.xy, color='#5bb85b', alpha=0.85, lw=0)
        for g in (parts(nk) if nk is not None else []):
            ax.plot(*g.exterior.xy, 'k:', lw=0.3)
    for n, p in lay['pods']:
        ax.fill(*p.exterior.xy, color='#f2c744', alpha=0.9, lw=0)
    ax.fill(*lay['cb_top'].exterior.xy, color='k')
    for q in range(4):
        f = _rot(Polygon(G.to_layout(bld.foot_dense(phi))), 90 * q, origin=(0, 0))
        ax.fill(*f.exterior.xy, color='#d62728')
    for k in range(4):
        ax.axvline(-HALF1 + k * FOV, color='r', lw=0.8)
        ax.axhline(-HALF1 + k * FOV, color='r', lw=0.8)
    ax.plot([-HALF0, HALF0, HALF0, -HALF0, -HALF0], [-HALF0, -HALF0, HALF0, HALF0, -HALF0], 'k--', lw=0.6)
    ax.set_xlim(-0.7, 0.7)
    ax.set_ylim(-0.7, 0.7)
    ax.set_aspect('equal')
    ax.set_title(f'{label}: tape-out layout, 1350 um chip = 3 x 3 FoV of 450 um (red grid); dashed = original 1 mm cell')
    fig.savefig(os.path.join(outdir, f'layout_{label}.png'), dpi=130)
    plt.close(fig)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='A_coupled')
    ap.add_argument('--it', type=int, required=True)
    ap.add_argument('--label', default='')
    ap.add_argument('--skip-boxes', action='store_true')
    ap.add_argument('--ground-fill', action='store_true', help='ground as the BEM models it: full raised fill (top 30 um, sheer walls) instead of 25-um ledge rims')
    ap.add_argument('--bem-layout', action='store_true', help='KR3: ground fill = the BEM ground (mesh_v2 ground_fill, islands sanitised) and RF pedestals = podium + flush fill (ground_variants.podium_flush), i.e. exactly the polygons the optimiser meshed')
    ap.add_argument('--ground-profile', action='store_true', help='rev c: the raised ground fill gets the 20/5/5 electrode profile (neck eroded 10 um, sloped underside, 5 um lip overhang) like every pad')
    ap.add_argument('--podium-fallback', action='store_true', help='build the RF podiums with the resampled-polyline construction (prisms + ruled slope) instead of the matched-piece loft')
    ap.add_argument('--boxes-only', action='store_true', help='reuse the existing cell STEP, only cut the FoV boxes')
    ap.add_argument('--run-dir', default='', help='run directory holding phi_it/spec_gen/podium_it files (default runs/<tag>)')
    ap.add_argument('--outroot', default=HERE, help='parent of the <label>/ output folder (default: this tapeout/ folder)')
    args = ap.parse_args()
    label = args.label or f'it{max(args.it, 0)}'
    outdir = os.path.join(args.outroot, label)
    os.makedirs(outdir, exist_ok=True)
    d = args.run_dir or os.path.join(ROOT, 'runs', args.tag)
    zs, phi0 = G.load_rf_init()
    bld = G.BladeBuilder(zs, phi0, n_u=80, n_v=40)
    spec = G.PadSpec.from_npz(os.path.join(d, f'spec_gen{args.it}.npz'))
    pod = _wkt.loads(open(os.path.join(d, f'podium_it{args.it}.wkt')).read())
    phi = np.loadtxt(os.path.join(d, f'phi_it{args.it}.txt')).reshape(13, 30, 2)
    cell_step = os.path.join(outdir, f'cell_{label}.step')
    if args.boxes_only and os.path.exists(cell_step):
        cut_boxes(cell_step, outdir, label)
        return
    W = G.CoPadWedge(pod, spec, h_pad=0.006)
    log(f'{label}: state loaded (gen {spec.generation}, OUT {W.cap["OUT"].area*1e6:.0f} um2, CB half {spec.c*1e3:.1f} um)')
    lay, gaps, trims, gmin = make_layout(bld, spec, pod, phi, W)
    layout_figure(lay, bld, phi, label, outdir)

    # ---------------- 3-D solids (gmsh OCC)
    gmsh.initialize()
    gmsh.model.add('cell')
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.option.setNumber('Geometry.OCCParallel', 1)
    solids, info = {}, {}
    for n, p in lay['pads']:
        before = _entities()
        if os.environ.get('TAPEOUT_PAD_STAIRS'):                          # FEM builds: planar staircase profile
            for k, v in enumerate(stairs_solid(p, int(os.environ['TAPEOUT_PAD_STAIRS']))):
                nm = n if k == 0 else f'{n}_s{k+1}'
                solids[nm] = v
                info[nm] = dict(kind='pad', how='stairs')
            occ.synchronize()
            log(f'  {n}: pad staircase ({len([k for k in solids if k.startswith(n)])} prisms)')
            continue
        try:
            if os.environ.get('TAPEOUT_PAD_FALLBACK', '0') == '1':        # FEM builds: opened + simplified outlines, no fins
                raise RuntimeError('pad fallback requested')
            v, inf = P3.electrode_solid(p)
            occ.synchronize()
            if not valid_solid(v):
                raise RuntimeError('loft is not a valid solid (Boolean/STEP test)')
            solids[n] = v
            info[n] = dict(kind='pad', pieces=inf['n_pieces'], fans=inf['n_fans'])
            log(f'  {n}: pad solid (pieces {inf["n_pieces"]}, fans {inf["n_fans"]})')
        except Exception as ex:
            log(f'  {n}: pad loft failed at sync ({str(ex)[:50]}) -> resampled-polyline fallback')
            _rollback(before)
            solids[n] = fallback_solid_clean(p)
            occ.synchronize()
            info[n] = dict(kind='pad', how='fallback', valid=valid_solid(solids[n]))
    for n, t, nk in lay['ledges']:
        if GROUND_FILL and GROUND_PROFILE:
            before = _entities()
            try:
                v = fallback_solid_clean(t)
                occ.synchronize()
                if not valid_solid(v):
                    raise RuntimeError('profiled ground solid invalid')
                vv, how = [v], 'ground fill with the 20/5/5 profile (neck = top eroded 10 um, ruled underside slope, 5 um lip overhang; resampled-polyline construction)'
            except Exception as ex:
                log(f'  {n}: profiled ground solid failed ({str(ex)[:60]}) -> sheer prism')
                _rollback(before)
                vv, how = [prism(t.simplify(5e-5, preserve_topology=True).buffer(0), 0.0, 0.030)], 'ground fill: sheer prism 0-30 um (profile construction failed)'
                occ.synchronize()
        elif GROUND_FILL:
            vv, how = [prism(t.simplify(5e-5, preserve_topology=True).buffer(0), 0.0, 0.030)], 'ground fill: sheer prism 0-30 um (BEM model)'
        else:
            vv, how = ledge_solid(t, nk)
        for k, v in enumerate(vv):
            nm = n if k == 0 else f'{n}_p{k+1}'
            solids[nm] = v
            info[nm] = dict(kind='ledge', how=how)
        log(f'  {n}: ledge solid ({how})')
    S, zr = blade_sections(bld, phi)
    for q, (n, p) in enumerate(lay['pods']):
        before = _entities()
        if os.environ.get('TAPEOUT_PAD_STAIRS'):
            for k, v in enumerate(stairs_solid(p, int(os.environ['TAPEOUT_PAD_STAIRS']))):
                nm = n if k == 0 else f'{n}_s{k+1}'
                solids[nm] = v
                info[nm] = dict(kind='rf podium', pieces=0, how='stairs')
            Sq = np.stack([G.to_layout(S[k]) for k in range(len(zr))])
            Sq = np.stack([np.asarray(_rot(LineString(Sq[k]), 90 * q, origin=(0, 0)).coords) for k in range(len(zr))])
            solids[n + '_blade'] = P3.blade_solid(Sq, zr)
            info[n + '_blade'] = dict(kind='rf blade (spline loft, 25 sections)')
            occ.synchronize()
            log(f'  {n}: podium staircase + blade')
            continue
        try:
            if args.podium_fallback:
                raise RuntimeError('podium fallback requested')
            v, inf = P3.electrode_solid(p)
            occ.synchronize()
            if not valid_solid(v):
                raise RuntimeError('loft is not a valid solid (Boolean/STEP test)')
        except Exception as ex:
            log(f'  {n}: podium loft not used ({str(ex)[:50]}) -> resampled-polyline construction')
            _rollback(before)
            v, inf = fallback_solid_clean(p), dict(n_pieces=0)
            occ.synchronize()
            log(f'  {n}: fallback podium valid: {valid_solid(v)}')
        if q == 0 or os.environ.get('TAPEOUT_BLADES_SEPARATE'):
            Sq = np.stack([G.to_layout(S[k]) for k in range(len(zr))])
            Sq = np.stack([np.asarray(_rot(LineString(Sq[k]), 90 * q, origin=(0, 0)).coords) for k in range(len(zr))])
            vb = P3.blade_solid(Sq, zr)
            how_b = 'rf blade (spline loft, 25 sections)'
        else:                                                                  # rev c: exact rotated copies of the q = 0 loft (identical B-rep)
            vb = occ.copy([(3, solids['RF0_blade'])])[0][1]
            occ.rotate([(3, vb)], 0, 0, 0, 0, 0, 1, np.pi / 2 * q)
            how_b = f'rf blade (rotated copy of RF0_blade by {90 * q} deg)'
        occ.synchronize()
        solids[n] = v
        solids[n + '_blade'] = vb
        info[n] = dict(kind='rf podium', pieces=inf['n_pieces'])
        info[n + '_blade'] = dict(kind=how_b)
        log(f'  {n}: podium (pieces {inf["n_pieces"]}) + blade (separate solids)')
    # centerbox frustum
    def loop_of(P, z):
        ring = clean_ring(P.simplify(2e-7, preserve_topology=True))
        tags = [occ.addPoint(float(x), float(y), z) for x, y in ring]
        return occ.addCurveLoop([occ.addLine(tags[k], tags[(k + 1) % len(tags)]) for k in range(len(tags))])
    before = _entities()
    try:
        rb, rt = star_ring(lay['cb_base']), star_ring(lay['cb_top'])
        out = occ.addThruSections([P3._poly_loop(rb, 0.0), P3._poly_loop(rt, 0.030)], makeSolid=True, makeRuled=True)
        solids['CENTER'] = vols(out)[0]
        occ.synchronize()
        if not valid_solid(solids['CENTER']):
            raise RuntimeError('frustum loft invalid')
        log('  CENTER: frustum loft (64 matched angles)')
    except Exception as ex:
        _rollback(before)
        log(f'  CENTER: loft failed ({str(ex)[:50]}) -> square frustum from the corner half-sizes')
        c_t, c_b = spec.c, spec.c + 0.008
        def sq(h, z):
            pts = [occ.addPoint(sx * h, sy * h, z) for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
            return occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])])
        out = occ.addThruSections([sq(c_b, 0.0), sq(c_t, 0.030)], makeSolid=True, makeRuled=True)
        solids['CENTER'] = vols(out)[0]
    info['CENTER'] = dict(kind='centerbox frustum')
    solids['SUBSTRATE'] = occ.addBox(-HALF1, -HALF1, Z_SUB, 2 * HALF1, 2 * HALF1, -Z_SUB)
    info['SUBSTRATE'] = dict(kind='substrate slab z -20..0 um')
    occ.synchronize()
    for n, v in solids.items():
        gmsh.model.setEntityName(3, v, n)
        info[n]['bbox'] = list(gmsh.model.getBoundingBox(3, v))
        try:
            info[n]['mass_mm3'] = float(occ.getMass(3, v))
        except Exception:
            info[n]['mass_mm3'] = None
    cell_step = os.path.join(outdir, f'cell_{label}.step')
    gmsh.write(cell_step)
    log(f'full cell written: {cell_step} ({os.path.getsize(cell_step)/1e6:.1f} MB, {len(solids)} solids)')
    # 2026-09-24: inside-out lofts after the STEP round trip -> rebuild those pads / podiums with the polyline construction
    pad_poly = dict(lay['pads'])
    pod_poly = dict(lay['pods'])
    for _attempt in range(3):
        bad = inverted_solids(cell_step, info)
        if not bad:
            break
        log(f'  inverted after the STEP round trip: {bad} -> rebuilt with the resampled-polyline construction')
        for n in bad:
            p = pad_poly.get(n, pod_poly.get(n))
            if p is None:
                log(f'   {n}: no polygon outline to rebuild from (left as is)')
                continue
            occ.remove([(3, solids[n])], recursive=True)
            solids[n] = fallback_solid_clean(p)
            occ.synchronize()
            info[n].update(how='fallback (loft inverted after STEP round trip)', pieces=0, valid=valid_solid(solids[n]))
            gmsh.model.setEntityName(3, solids[n], n)
            info[n]['bbox'] = list(gmsh.model.getBoundingBox(3, solids[n]))
            try:
                info[n]['mass_mm3'] = float(occ.getMass(3, solids[n]))
            except Exception:
                info[n]['mass_mm3'] = None
        gmsh.write(cell_step)
        log(f'full cell re-written: {cell_step} ({os.path.getsize(cell_step)/1e6:.1f} MB)')
    if bad:
        log(f'  WARNING: still inverted after 3 attempts: {bad}')
    json.dump(dict(label=label, tag=args.tag, it=args.it, solids=info, solid_order=list(solids.keys()), min_gap_um=gmin * 1e3, design_rule_trims_um2=trims, tightest_pairs=[(a, b, g_ * 1e3) for g_, a, b in gaps[:10]], chip_half_mm=HALF1, fov_mm=FOV),
              open(os.path.join(outdir, f'summary_{label}.json'), 'w'), indent=1, default=float)
    gmsh.finalize()
    if args.skip_boxes:
        return

    cut_boxes(cell_step, outdir, label)


def cut_boxes(cell_step, outdir, label):
    # ---------------- FoV boxes: import the cell, intersect with each box, STEP + skin STL
    summ = {}
    for i in range(3):
        for j in range(3):
            x0, y0 = -HALF1 + j * FOV, -HALF1 + (2 - i) * FOV        # row i from the top (+y), column j from the left (-x)
            name = f'{label}_fov_r{i}c{j}'
            gmsh.initialize()
            gmsh.option.setNumber('General.Terminal', 0)
            gmsh.option.setNumber('Geometry.OCCParallel', 1)
            imp = occ.importShapes(cell_step)
            occ.synchronize()
            summ_ = json.load(open(os.path.join(outdir, f'summary_{label}.json')))
            ref = {n: np.array(v['bbox']) for n, v in summ_['solids'].items() if 'bbox' in v}
            vtags = sorted(t for d_, t in imp if d_ == 3)
            names, used = {}, set()
            for t in vtags:                          # names are lost on STEP import: match by bounding box
                bb = np.array(gmsh.model.getBoundingBox(3, t))
                best = min((np.abs(bb - r).max(), n) for n, r in ref.items() if n not in used)
                names[t] = best[1]
                used.add(best[1])
                if best[0] > 1e-4:
                    log(f'   {name}: bbox mismatch {best[0]*1e3:.2f} um for {best[1]}')
            missing = [n for n in ref if n not in used]
            if missing and (i, j) == (0, 0):
                log(f'   WARNING: {len(missing)} solid(s) of the cell are absent from the STEP: {missing}')
            bx = occ.addBox(x0, y0, Z_SUB - 0.001, FOV, FOV, 0.35)
            big = occ.addBox(-2, -2, Z_SUB - 0.002, 4, 4, 0.5)
            comp, _ = occ.cut([(3, big)], [(3, bx)], removeObject=True, removeTool=False)
            comp = [x for x in comp if x[0] == 3]
            kept = {}
            for t, nm in names.items():
                bb = gmsh.model.getBoundingBox(3, t)
                if bb[3] < x0 or bb[0] > x0 + FOV or bb[4] < y0 or bb[1] > y0 + FOV:
                    continue
                got = []
                try:
                    out, _ = occ.intersect([(3, t)], [(3, bx)], removeObject=False, removeTool=False)
                    got = vols(out)
                except Exception as ex:
                    log(f'   {name}: intersect failed for {nm} ({str(ex)[:40]})')
                if not got:
                    # OCC 'common' sometimes returns nothing for a valid solid -> cut by the box complement instead
                    try:
                        out, _ = occ.cut([(3, t)], comp, removeObject=False, removeTool=False)
                        got = vols(out)
                        log(f'   {name}: {nm} via complement cut ({len(got)} piece(s))')
                    except Exception as ex:
                        log(f'   {name}: complement cut failed for {nm} ({str(ex)[:40]})')
                if not got:
                    log(f'   {name}: WARNING {nm} overlaps the box but produced no piece')
                for k, tt in enumerate(got):
                    kept[tt] = nm if k == 0 else f'{nm}_{k+1}'
            occ.remove([(3, t) for t in names if t not in kept] + [(3, bx)] + comp, recursive=True)
            occ.synchronize()
            for t, nm in kept.items():
                gmsh.model.setEntityName(3, t, nm)
            step = os.path.join(outdir, f'{name}.step')
            gmsh.write(step)
            bbs = np.array([gmsh.model.getBoundingBox(3, t) for t in kept]) if kept else np.zeros((0, 6))
            mass = {nm: gmsh.model.occ.getMass(3, t) for t, nm in kept.items()}
            # fused outer-skin STL (fragment the box's solids, keep the faces with a single adjacent volume);
            # if OCC's fragment fails, fall back to all faces of all solids (touching solids then keep their
            # shared faces inside the STL -- flagged in boxes_<label>.json as skin='all-faces')
            skin = 'outer-skin'
            try:
                occ.fragment([(3, t) for t in kept], [])
                occ.synchronize()
                ext = [f for d_, f in gmsh.model.getEntities(2) if len(gmsh.model.getAdjacencies(2, f)[0]) == 1]
                gmsh.model.addPhysicalGroup(2, ext, 1)
                gmsh.option.setNumber('Mesh.SaveAll', 0)
            except Exception as ex:
                log(f'   {name}: fragment failed ({str(ex)[:40]}) -> all-faces STL')
                skin = 'all-faces'
                occ.synchronize()
                gmsh.option.setNumber('Mesh.SaveAll', 1)
            gmsh.option.setNumber('Mesh.MeshSizeMax', 0.020)
            gmsh.option.setNumber('Mesh.MeshSizeMin', 0.0005)
            gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 24)
            gmsh.option.setNumber('Mesh.Binary', 1)
            gmsh.model.mesh.generate(2)
            gmsh.model.mesh.removeDuplicateNodes()
            stl = os.path.join(outdir, f'{name}.stl')
            gmsh.write(stl)
            ntri = len(gmsh.model.mesh.getElementsByType(2)[0])
            gmsh.finalize()
            summ[name] = dict(box=[x0, y0, x0 + FOV, y0 + FOV], solids=list(kept.values()), n_solids=len(kept),
                              bbox=(bbs.min(0)[:3].tolist() + bbs.max(0)[3:].tolist()) if len(bbs) else None,
                              step_MB=os.path.getsize(step) / 1e6, stl_MB=os.path.getsize(stl) / 1e6, stl_tris=int(ntri), mass_mm3=mass, skin=skin)
            log(f'  {name}: {len(kept)} solids, STEP {summ[name]["step_MB"]:.1f} MB, STL {summ[name]["stl_MB"]:.1f} MB ({ntri} tris)')
            json.dump(summ, open(os.path.join(outdir, f'boxes_{label}.json'), 'w'), indent=1, default=float)
    log('DONE', label)


if __name__ == '__main__':
    main()
