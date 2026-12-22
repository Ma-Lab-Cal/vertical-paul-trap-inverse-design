"""support_neck.py (2026-11-05) -- smooth_walls.profile_solid with a supported neck under thin electrode parts.
LLNL 11/05 (~/Downloads/image (6).png): a thin electrode tongue "is sticking too far out and doesn't have support under it.  you need to have
at least 20micro wide support that connects to the bottom substrate to support 10micron overhangs on each side."
The 20/5/5 profile puts the neck at the top outline T eroded by 10 um, so where T is narrower than 40 um the neck is narrower than 20 um, and
where T is narrower than 20 um there is no neck at all (the lip floats).  Here, only at those places, the neck is widened inside T:
  - problem regions: parts of T farther than 10 um from the neck N0 = T - 10 um (floating lip) and parts of N0 narrower than W_SUP (N0 minus
    its W_SUP/2 opening), each larger than Q_MIN (smaller ones are the rounding of convex corners); nearby ones share a zone (+ ZONE);
  - per zone Z: the largest overhang e in 10, 9, ..., E_MIN um for which P = open_{W_SUP/2}((T - e) & Z) puts the whole top of the problem
    region within 10 um of N0 | P and contains its thin neck (so the support there is >= W_SUP wide); if none, P = (T - E_MIN) & Z
    (the tongue is narrower than W_SUP + 2 E_MIN: support as wide as the tongue allows, logged as not meeting W_SUP);
  - neck N = N0 | P; intermediate ring at depth d: (T - d) | ((N + (10 um - d)) & (T - E_MIN d / 10 um)).
The top outline (lip, z 25-30 um) is unchanged, so the electrodes look the same from the top; away from the zones the profile is the old one.
Used by build_fov_e2e_support.py (sets smooth_walls.profile_solid = profile_solid)."""
import os

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

import smooth_walls as SW
from smooth_walls import _ccw, _loop, matched_pieces, slope_bulge, smooth_outline

W_SUP = float(os.environ.get('SUPPORT_W_UM', '20')) * 1e-3
E_MIN = float(os.environ.get('SUPPORT_E_MIN_UM', '1')) * 1e-3
Q_MIN = float(os.environ.get('SUPPORT_Q_MIN_UM2', '30')) * 1e-6
ZONE = float(os.environ.get('SUPPORT_ZONE_UM', '15')) * 1e-3
E_LIST = [k * 1e-3 for k in range(10, 0, -1) if k * 1e-3 >= E_MIN - 1e-9]
TOL = 2e-4                                                          # 0.2 um coverage tolerance
QS = 32
RECORDS = []                                                        # one entry per zone (build_fov_e2e_support.py dumps them)


def _parts(g):
    return [p for p in getattr(g, 'geoms', [g]) if not p.is_empty and p.area > 0]


def _open(g, r):
    return g.buffer(-r, quad_segs=QS).buffer(r, quad_segs=QS)


def supported_neck(Tsp, D=SW.D_NECK):
    """(N, zones): the neck of the old construction, widened inside Tsp where it is narrower than W_SUP or absent."""
    N0 = Tsp.buffer(-D, quad_segs=QS).buffer(-1e-3).buffer(1e-3).buffer(0)       # as smooth_walls.profile_solid.ring
    flo = Tsp.difference(N0.buffer(D + TOL, quad_segs=QS))
    thin = N0.difference(_open(N0, W_SUP / 2).buffer(1e-4))
    Q = [p for p in _parts(unary_union([flo, thin]).buffer(0)) if p.area > Q_MIN]
    zones = []
    if not Q:
        return N0, zones
    patches = []
    for Zc in _parts(unary_union([q.buffer(ZONE, quad_segs=QS) for q in Q])):
        qc = unary_union([q for q in Q if q.intersects(Zc)])
        need_top, need_thin = qc.intersection(Tsp), qc.intersection(N0)
        hit = None
        for e in E_LIST:
            P = _open(Tsp.buffer(-e, quad_segs=QS).intersection(Zc), W_SUP / 2).buffer(0)
            if P.is_empty:
                continue
            S = unary_union([N0, P])
            if (need_top.difference(S.buffer(D + TOL, quad_segs=QS)).area < 1e-7
                    and need_thin.difference(P.buffer(1e-4)).area < 1e-7):
                hit = (e, P, True)
                break
        if hit is None:
            hit = (E_MIN, Tsp.buffer(-E_MIN, quad_segs=QS).intersection(Zc).buffer(0), False)
        e, P, ok = hit
        patches.append(P)
        c = qc.centroid
        zones.append(dict(x_um=c.x * 1e3, y_um=c.y * 1e3, problem_um2=qc.area * 1e6, floating_um2=need_top.difference(
            N0.buffer(D + TOL, quad_segs=QS)).area * 1e6, overhang_um=e * 1e3, meets_w_sup=ok, patch_um2=P.difference(N0).area * 1e6))
    N = unary_union([N0] + patches).buffer(1e-5).buffer(-1e-5).buffer(0)
    ps = [p for p in _parts(N) if p.area > 1e-6]
    if len(ps) != 1:
        raise RuntimeError(f'supported neck in {len(ps)} parts')
    N = ps[0]
    for z in zones:                                                  # width of the support under each zone (2 x max inscribed radius)
        Zp = Polygon().union(N.intersection(Polygon.from_bounds(z['x_um'] * 1e-3 - 0.03, z['y_um'] * 1e-3 - 0.03,
                                                                    z['x_um'] * 1e-3 + 0.03, z['y_um'] * 1e-3 + 0.03)))
        z['support_open_ok'] = bool(Zp.difference(_open(N, W_SUP / 2 - 1e-4)).area < 1e-7)
    return N, zones


def profile_solid(occ, Tr, z=(0.0, 0.020, 0.025, 0.030), open_um=0.3, ccw_ring=None):
    """smooth_walls.profile_solid with the neck from supported_neck (identical where no zone is found).  Returns (volume tag, info)."""
    from build_fov import clean_ring, parts
    D_NECK = SW.D_NECK
    Trc = max(parts(Tr.buffer(-open_um * 1e-3).buffer(open_um * 1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)
    X = _ccw(np.array(clean_ring(Trc, simp=1e-4)))
    Ts, Tc, dev, nfail = smooth_outline(X)
    stairs = list(SW.LAST_STAIRS)
    Tsp = Polygon(Ts)
    if not Tsp.is_valid:
        raise RuntimeError('smoothed outline self-intersects')
    Nsup, zones = supported_neck(Tsp)

    def one(g, what):
        ps = [q for q in parts(g) if q.area > 1e-6]
        if len(ps) != 1:
            raise RuntimeError(f'{what} in {len(ps)} parts')
        return ps[0].simplify(2e-5, preserve_topology=True)

    def ring_geom(d):
        g = Tsp.buffer(-d, quad_segs=32).buffer(-1e-3).buffer(1e-3).buffer(0)
        if zones:
            g = unary_union([g, Nsup.buffer(D_NECK - d, quad_segs=32).intersection(Tsp.buffer(-E_MIN * d / D_NECK, quad_segs=32))]).buffer(0)
        return g

    def ring(d, what):
        return one(ring_geom(d), what)

    N = one(Nsup, 'neck') if zones else ring(D_NECK, 'neck')
    h = z[2] - z[1]

    def area(d):
        return Tsp.area if d <= 0 else (N.area if d >= D_NECK else ring_geom(d).area)

    why = []
    tries = [('normal', K) for K in dict.fromkeys((SW.SLOPE_BANDS, 1))] + [('arc', 1)]
    for mode, K in tries:
        tag = f'{mode}/{K}'
        try:
            rings = [N] + [ring(D_NECK * (1 - k / K), f'{D_NECK * (1 - k / K) * 1e3:.1f}-um erosion') for k in range(1, K)]
            pieces = matched_pieces(Ts, Tc, rings, mode)
        except Exception as ex:
            why.append(f'{tag}: {ex}')
            continue
        R = [np.vstack([p[k][:-1] for p in pieces]) for k in range(K + 1)]
        pr = [Polygon(A) for A in R]
        pm = [Polygon(0.5 * (A + B)) for A, B in zip(R[:-1], R[1:])]
        if not all(g.is_valid for g in pr + pm):
            why.append(f'{tag}: matched rings or a slope mid-section self-intersect')
            continue
        bulge, rl = slope_bulge(pieces, Tsp)
        if bulge > SW.BULGE_TOL:
            why.append(f'{tag}: slope {bulge * 1e3:.2f} um outside the top outline')
            continue
        ds = [D_NECK * (1 - k / K) for k in range(K + 1)]
        vexp = area(D_NECK) * (z[1] - z[0]) + area(0) * (z[3] - z[2]) + sum(
            h / K * (area(ds[k]) + 4 * area(0.5 * (ds[k] + ds[k + 1])) + area(ds[k + 1])) / 6 for k in range(K))
        vring = pr[0].area * (z[1] - z[0]) + pr[K].area * (z[3] - z[2]) + sum(
            h / K * (pr[k].area + 4 * pm[k].area + pr[k + 1].area) / 6 for k in range(K))
        if abs(vring / vexp - 1) > SW.VOL_TOL:
            why.append(f'{tag}: ruled volume {vring * 1e9:.0f} um3 vs expected {vexp * 1e9:.0f} um3')
            continue
        break
    else:
        raise RuntimeError('; '.join(why))
    loops = ([_loop(occ, pieces, 0, z[0])] + [_loop(occ, pieces, k, z[1] + h * k / K) for k in range(K + 1)]
             + [_loop(occ, pieces, K, z[3])])
    out = occ.addThruSections(loops, makeSolid=True, makeRuled=True)
    vv = [t for d, t in out if d == 3]
    if len(vv) != 1:
        raise RuntimeError(f'loft gave {len(vv)} volumes')
    info = dict(how='smooth B-spline profile', pieces=len(pieces), corners=len(Tc), max_dev_um=dev * 1e3, unsmoothed_pieces=nfail,
                v_expected_mm3=vexp, v_ruled_mm3=vring, area_change_um2=(Tsp.area - Trc.area) * 1e6, neck_map=mode, slope_bands=K,
                rejected=why, slope_outside_um=bulge * 1e3,
                ruling_um=[float(rl.min() * 1e3), float(np.median(rl) * 1e3), float(rl.max() * 1e3)], stairs=stairs,
                support_zones=zones, neck_area_um2=N.area * 1e6)
    SW.STATS.append(info)
    RECORDS.append(dict(top_area_um2=Tsp.area * 1e6, zones=zones, neck_map=mode, slope_bands=K))
    return vv[0], info
