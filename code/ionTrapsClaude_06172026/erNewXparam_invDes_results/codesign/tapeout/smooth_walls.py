"""smooth_walls.py (2026-10-31) -- smooth (B-spline) side walls for the 20/5/5 electrode profile and the centre-box frustum.
User 10/31: "The STEP and STL DC electrode sidewalls look too panelized. Can we make them smoother curves?"
Before: every profiled body (DC pads, ground, RF pedestals) came from the resampled-polyline construction (profile3d's matched-piece
B-spline loft fails with "Curve loop is not closed" on the closed E2E outlines), i.e. one planar strip per 2 um of outline, on outlines
that still carry the 0.25 um raster staircase of the gap closure; the centre box was a 64-angle polyline frustum.
Here:
  1. top outline T (same 0.3 um opening and 0.1 um simplification as build_fov.fallback_solid_clean) -> corners = vertices of its
     Douglas-Peucker simplification (0.3 um, removes the 0.25 um raster stairs) that turn by more than CORNER_DEG;
  2. between consecutive corners a cubic smoothing spline through the outline points (RMS SIGMA_UM, ends pinned to the corners), so the
     corners stay sharp and the stairs are smoothed; max deviation from the opened outline is checked (<= MAX_DEV_UM, else less smoothing);
  3. neck N = smoothed T eroded 10 um (+ the 1 um opening of the old construction) and SLOPE_BANDS - 1 intermediate erosions; each
     top sample is matched to its nearest point on the next ring inwards (monotone), so the slope rulings follow the wall normal; the
     slope must stay inside T (<= BULGE_TOL);
  4. one ruled loft through matched loops of cubic B-spline curves (N at 0 and 20 um, the intermediate rings across the slope, T at 25
     and 30 um), one curve per piece: vertical neck and lip walls and each slope band are single smooth B-spline faces per
     corner-to-corner piece.
Any failure falls back to the old construction for that body (logged).  Centre box: base and top outlines smoothed as in 1-2, B-spline loops through matched-angle rays of
them (N_CB angles + all corner angles), split at the corners, one ruled loft.
Used by build_fov_e2e_smooth.py (runtime patch of build_fov / profile3d, both unchanged)."""
import os

import numpy as np
from scipy.interpolate import splev, splprep
from shapely.geometry import LinearRing, Point, Polygon

H_CTRL = float(os.environ.get('SMOOTH_H_UM', '1.0')) * 1e-3          # B-spline control-point spacing
SIGMA = float(os.environ.get('SMOOTH_SIGMA_UM', '0.08')) * 1e-3      # smoothing-spline RMS deviation target
MAX_DEV = float(os.environ.get('SMOOTH_MAX_DEV_UM', '0.30')) * 1e-3  # accepted max deviation from the opened outline
DP_TOL = float(os.environ.get('SMOOTH_DP_UM', '0.30')) * 1e-3        # Douglas-Peucker tolerance for corner detection
CORNER_DEG = float(os.environ.get('SMOOTH_CORNER_DEG', '30'))
N_CB = int(os.environ.get('SMOOTH_CB_ANGLES', '720'))
VOL_TOL = float(os.environ.get('SMOOTH_VOL_TOL', '0.01'))     # accepted |loft volume / expected - 1|
BULGE_TOL = float(os.environ.get('SMOOTH_BULGE_UM', '0.05')) * 1e-3  # accepted slope excursion outside the top outline
NECK_MIN_STEP = float(os.environ.get('SMOOTH_NECK_MIN_STEP', '0.05'))  # min neck step / (top step * mean length ratio)
SLOPE_BANDS = int(os.environ.get('SMOOTH_SLOPE_BANDS', '2'))           # ruled bands of the sloped underside
D_NECK = 0.010
# 11/04 (user: "ripple near the center" of E2E22): at the narrowed junctions the gap closure leaves 0.5-1 um raster stairs, above DP_TOL,
# whose steps became sharp corners (vertical creases ~1 um apart).  STAIR > 0: DP corners closer than STAIR along the outline with
# alternating turn sign are stair steps, not corners; the outline is averaged over a STAIR-long window there before the spline fit, and the
# wall may leave the outline by up to MAX_DEV_STAIR (else that outline keeps the corners).  0 = off (10/31 behaviour).
STAIR = float(os.environ.get('SMOOTH_STAIR_UM', '0')) * 1e-3
MAX_DEV_STAIR = float(os.environ.get('SMOOTH_MAX_DEV_STAIR_UM', '0.8')) * 1e-3
STATS = []
LAST_STAIRS = []                                                     # stair runs of the last smooth_outline call (records)


def _ccw(P):
    a = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if a > 0 else P[::-1]


def _turn(X):
    a = X - np.roll(X, 1, axis=0)
    b = np.roll(X, -1, axis=0) - X
    return np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))


def corners(X, stair=0.0, spans=None):
    """Indices (into the closed ring X, no closing point) of the genuine corners.  stair > 0: zig-zag runs of DP corners (consecutive
    corners closer than `stair` along the outline, turn sign alternating at least once) are dropped; their (first, last) X indices are
    appended to `spans`."""
    dp = np.array(LinearRing(X).simplify(DP_TOL, preserve_topology=False).coords)[:-1]
    if len(dp) < 3:
        return []
    dp = _ccw(dp)
    t = _turn(dp)
    ci = np.where(np.abs(t) > CORNER_DEG)[0]
    keep = np.ones(len(ci), bool)
    if stair > 0 and len(ci) > 2:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([dp, dp[:1]]), axis=0), axis=1))]
        gap = np.r_[np.diff(s[ci]), s[-1] - s[ci[-1]] + s[ci[0]]]          # gap[i]: corner i -> corner i+1 (cyclic)
        brk = np.where(gap >= stair)[0]
        if len(brk):
            order = np.roll(np.arange(len(ci)), -(brk[0] + 1))                # start just after a break
            runs, cur = [], [order[0]]
            for a, b in zip(order[:-1], order[1:]):
                if gap[a] < stair:
                    cur.append(b)
                else:
                    runs.append(cur)
                    cur = [b]
            runs.append(cur)
            for r in runs:
                sg = np.sign(t[ci[r]])
                if len(r) >= 2 and (sg[1:] != sg[:-1]).any():
                    keep[r] = False
                    if spans is not None:
                        spans.append(tuple(int(np.argmin(np.linalg.norm(X - dp[ci[k]], axis=1))) for k in (r[0], r[-1])) + (len(r),))
    cand = dp[ci[keep]]
    idx = sorted({int(np.argmin(np.linalg.norm(X - c, axis=1))) for c in cand})
    return idx


def _destair(X, spans, w):
    """X with the points of each stair span (+ 0.5 um margin) replaced by the mean of the outline over an arc window w around them."""
    seg = np.linalg.norm(np.diff(np.vstack([X, X[:1]]), axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    per = s[-1]
    ds = 2e-5
    su = np.arange(0, per, ds)
    U = np.c_[np.interp(su, s, np.r_[X[:, 0], X[0, 0]]), np.interp(su, s, np.r_[X[:, 1], X[0, 1]])]
    cs = np.vstack([np.zeros(2), np.cumsum(np.vstack([U, U, U]), axis=0)])            # three laps: windows may wrap
    h = int(round(0.5 * w / ds))
    Y = X.copy()
    mask = np.zeros(len(X), bool)
    for a, b, _ in spans:
        s0 = s[a] - 5e-4
        L = (s[b] - s[a]) % per + 1e-3
        d = (s[:-1] - s0) % per
        for i in np.where(d <= L)[0]:
            k = int(round((s0 + d[i]) / ds)) + len(su)
            Y[i] = (cs[k + h + 1] - cs[k - h]) / (2 * h + 1)
            mask[i] = True
    return Y, mask


def _fit_piece(P):
    """Smoothing spline through the open polyline P (ends pinned), fitted to a uniform 0.25 um resampling of P; returns samples at
    <= 0.5 um spacing and the max deviation from P (both directions)."""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) < 4 or L[-1] < 2e-3:
        return P, 0.0
    R = _resample(P, int(np.ceil(L[-1] / 0.25e-3)) + 1)
    u = np.linspace(0, 1, len(R))
    w = np.ones(len(R))
    w[0] = w[-1] = 1e3
    uu = np.linspace(0, 1, max(int(np.ceil(L[-1] / 0.5e-3)) + 1, 8))
    ref = LineStringish(P)
    for sig in (SIGMA, SIGMA / 2, SIGMA / 4):
        try:
            tck, _ = splprep([R[:, 0], R[:, 1]], u=u, w=w, s=len(R) * sig ** 2, k=3)
        except Exception:
            continue
        Q = np.array(splev(uu, tck)).T
        Q[0], Q[-1] = P[0], P[-1]
        dev = max(ref.dist(Q), LineStringish(Q).dist(P))
        if dev <= MAX_DEV:
            return Q, dev
    return P, -1.0


class LineStringish:
    """max distance of points to a polyline (vectorised segment distance)."""
    def __init__(self, P):
        self.A, self.B = P[:-1], P[1:]

    def dist(self, Q):
        d = self.B - self.A
        l2 = np.maximum((d ** 2).sum(1), 1e-30)
        best = np.full(len(Q), np.inf)
        for i in range(0, len(self.A), 2000):
            A, D, L2 = self.A[i:i + 2000], d[i:i + 2000], l2[i:i + 2000]
            t = np.clip(((Q[:, None, :] - A[None]) * D[None]).sum(2) / L2[None], 0, 1)
            best = np.minimum(best, np.linalg.norm(Q[:, None, :] - (A[None] + t[..., None] * D[None]), axis=2).min(1))
        return float(best.max())


def smooth_outline(X, stair=None):
    """X: closed CCW ring (no closing point).  Returns (smoothed dense ring, corner points, max deviation from X, unsmoothed pieces);
    the stair runs smoothed are left in LAST_STAIRS."""
    stair = STAIR if stair is None else stair
    spans = []
    ci = corners(X, stair, spans)
    Xf, mask = _destair(X, spans, stair) if spans else (X, None)
    nfail = [0]
    if len(ci) < 2:
        n = len(X)
        ci = sorted(set(ci + [0, n // 2]))
    out, dev = [], 0.0
    for k in range(len(ci)):
        a, b = ci[k], ci[(k + 1) % len(ci)]
        seq = np.r_[np.arange(a, b if b > a else b + len(X)) % len(X), b]
        Q, d = _fit_piece(Xf[seq])
        if d < 0:
            nfail[0] += 1
        dev = max(dev, d)
        out.append(Q[:-1])
    S = np.vstack(out)
    LAST_STAIRS[:] = []
    if spans:                                    # deviation from the outline itself where it was averaged (elsewhere Xf = X)
        Xs = X[mask]
        lo, hi = Xs.min(0) - 3e-3, Xs.max(0) + 3e-3
        Sn = S[np.all((S >= lo) & (S <= hi), axis=1)]
        dst = max(LineStringish(np.vstack([S, S[:1]])).dist(Xs), LineStringish(np.vstack([X, X[:1]])).dist(Sn) if len(Sn) else 0.0)
        if dst > MAX_DEV_STAIR:
            out = smooth_outline(X, stair=0.0)
            LAST_STAIRS[:] = [dict(kept_corners=True, why=f'stair smoothing would leave the outline by {dst * 1e3:.2f} um')]
            return out
        dev = max(dev, dst)
        for a, b, nc in spans:
            c = 0.5 * (X[a] + X[b]) * 1e3
            LAST_STAIRS.append(dict(at_um=[round(float(c[0]), 1), round(float(c[1]), 1)], corners_dropped=int(nc),
                                    max_dev_um=round(dst * 1e3, 3)))
    return S, Xf[ci], dev, nfail[0]


def _resample(P, n):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], n)
    return np.c_[np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])]


def _ring_piece(ring, s0, s1, n):
    """n points along LinearRing `ring` from arc length s0 to s1 (s1 > s0, may wrap)."""
    Lr = ring.length
    return np.array([ring.interpolate((s0 + (s1 - s0) * j / (n - 1)) % Lr).coords[0] for j in range(n)])


def _nearest_map(P, s, Ls, ring):
    """Arc positions on the CCW LinearRing `ring` of the nearest points to the closed sample chain P (last sample = first), unwrapped
    and made strictly increasing (minimum step NECK_MIN_STEP x source step x length ratio); s = the samples' arc positions on their own
    ring of length Ls."""
    import shapely
    L = ring.length
    p = shapely.line_locate_point(ring, shapely.points(P))
    d = (np.diff(p) + L / 2) % L - L / 2
    u = p[0] + np.r_[0, np.cumsum(d)]
    if abs(u[-1] - u[0] - L) > 1e-3 * L:
        raise RuntimeError(f'nearest-point map winds {(u[-1] - u[0]) / L:.3f} times')
    hmin = NECK_MIN_STEP * np.diff(s) * L / Ls
    for j in range(1, len(u)):
        u[j] = max(u[j], u[j - 1] + hmin[j - 1])
    u[-1] = u[0] + L
    for j in range(len(u) - 2, 0, -1):
        u[j] = min(u[j], u[j + 1] - hmin[j])
    if np.any(np.diff(u) <= 0):
        raise RuntimeError('nearest-point map not monotone')
    return u


def matched_pieces(Ts, Tc, rings, mode='normal'):
    """Pieces of matched points on the rings R_0 (neck), R_1 .. R_{K-1} (intermediate erosions of the slope) and R_K = top.  Top: each
    corner-to-corner piece of the smoothed ring Ts sampled uniformly at <= H_CTRL with the corners as exact samples.  Mode 'normal': each
    sample is matched to its nearest point on the next ring inwards (top -> R_{K-1} -> .. -> neck), unwrapped and made strictly
    increasing, so the slope rulings follow the wall normal (at convex corners they fan from the inner corner; across concave corners
    the inner arc is spanned by the corner's ruling; where an inner ring ends short of a thin lobe the lobe's rulings fan from its tip).
    Mode 'arc' (one band only): the same arc-length fractions on the neck ring, phase = projection of the first corner (the
    correspondence of the old resampled-polyline construction; it drifts where the neck/top length ratio varies along the ring: rulings
    up to 63 um long and the slope up to 10 um outside the top outline on E2E22R ground bodies).
    Returns [(P_0, .., P_K)] (consecutive pieces share their end points)."""
    rT = LinearRing(Ts)
    rR = [LinearRing(_ccw(np.array(R.exterior.coords)[:-1])) for R in rings]
    LT = rT.length
    sT = np.sort(np.array([rT.project(Point(c)) for c in Tc]))
    s0 = sT[0]
    spans = []
    for k in range(len(sT)):
        t0, t1 = sT[k], (sT[k + 1] if k + 1 < len(sT) else sT[0] + LT)
        if t1 - t0 < 1e-7:
            continue
        n = int(np.ceil((t1 - t0) / H_CTRL)) + 1
        n = 2 if n < 4 else n
        spans.append(np.linspace(t0, t1, n))
    sa = np.r_[np.concatenate([ss[:-1] for ss in spans]), spans[-1][-1]]          # all samples, closing sample = first corner + LT
    if mode == 'arc':
        if len(rR) != 1:
            raise ValueError('arc correspondence is for one slope band')
        LN = rR[0].length
        U = [rR[0].project(rT.interpolate(s0)) + (sa - s0) * LN / LT]
    else:
        U = []
        P, s, Ls = np.array([rT.interpolate(x % LT).coords[0] for x in sa]), sa, LT
        for r in rR[::-1]:
            u = _nearest_map(P, s, Ls, r)
            U.insert(0, u)
            P, s, Ls = np.array([r.interpolate(x % r.length).coords[0] for x in u]), u, r.length
    pts = [np.array([r.interpolate(x % r.length).coords[0] for x in u]) for r, u in zip(rR + [rT], U + [sa])]
    pieces, i = [], 0
    for ss in spans:
        pieces.append(tuple(Q[i:i + len(ss)] for Q in pts))
        i += len(ss) - 1
    return pieces


def slope_bulge(pieces, Tsp):
    """Max distance outside the top outline Tsp of the slope rulings (every band, at 10..90 % of its height), and the horizontal
    neck -> top distances of the matched samples."""
    import shapely
    R = [np.vstack([p[k] for p in pieces]) for k in range(len(pieces[0]))]
    Q = np.vstack([(1 - t) * A + t * B for A, B in zip(R[:-1], R[1:]) for t in np.linspace(0.1, 0.9, 9)])
    ins = shapely.contains_xy(Tsp, Q[:, 0], Q[:, 1])
    out = 0.0
    if not ins.all():
        out = float(shapely.distance(Tsp.exterior, shapely.points(Q[~ins])).max())
    return out, np.linalg.norm(R[0] - R[-1], axis=1)


def _loop(occ, pieces, which, z):
    first = None
    prev = None
    curves = []
    for k, p in enumerate(pieces):
        P = p[which]
        t0 = prev if prev is not None else occ.addPoint(float(P[0, 0]), float(P[0, 1]), z)
        if first is None:
            first = t0
        t1 = first if k == len(pieces) - 1 else occ.addPoint(float(P[-1, 0]), float(P[-1, 1]), z)
        if len(P) <= 3:
            curves.append(occ.addLine(t0, t1))
        else:
            mid = [occ.addPoint(float(x), float(y), z) for x, y in P[1:-1]]
            curves.append(occ.addBSpline([t0] + mid + [t1], degree=3))
        prev = t1
    return occ.addCurveLoop(curves)


def profile_solid(occ, Tr, z=(0.0, 0.020, 0.025, 0.030), open_um=0.3, ccw_ring=None):
    """20/5/5 electrode from top outline Tr with B-spline walls.  Returns (volume tag, info).  Raises on failure."""
    from build_fov import parts, clean_ring
    Trc = max(parts(Tr.buffer(-open_um * 1e-3).buffer(open_um * 1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)
    X = _ccw(np.array(clean_ring(Trc, simp=1e-4)))
    Ts, Tc, dev, nfail = smooth_outline(X)
    stairs = list(LAST_STAIRS)
    Tsp = Polygon(Ts)
    if not Tsp.is_valid:
        raise RuntimeError('smoothed outline self-intersects')

    def ring(d, what):
        g = Tsp.buffer(-d, quad_segs=32).buffer(-1e-3).buffer(1e-3).buffer(0)          # + the 1 um opening of the old neck
        ps = [q for q in parts(g) if q.area > 1e-6]
        if len(ps) != 1:
            raise RuntimeError(f'{what} in {len(ps)} parts')
        return ps[0].simplify(2e-5, preserve_topology=True)

    N = ring(D_NECK, 'neck')
    h = z[2] - z[1]

    def area(d):
        return Tsp.area if d <= 0 else (N.area if d >= D_NECK else Tsp.buffer(-d, quad_segs=32).area)

    # check of the matched rings before building (OCC's getMass is unreliable on long B-spline faces: its fixed-order integration
    # misses the many spans, e.g. +1.9 % on a pad's neck face whose meshed area matches to 4e-5): every ring and every band's
    # mid-height section must be a simple polygon, the slope must stay inside the top outline (else it eats into the printed gap), and
    # the volume of the ruled solid through the samples (exact for the ruled bands) must match the erosion-based prismatoid estimate
    # within VOL_TOL.  The slope is SLOPE_BANDS ruled bands through intermediate erosions (on a straight wall the same plane as one
    # band; at a thin lobe the fan from the neck tip ends on the inner ring, inside the outline); then one band; then the arc-length map.
    why = []
    tries = [('normal', K) for K in dict.fromkeys((SLOPE_BANDS, 1))] + [('arc', 1)]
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
        if bulge > BULGE_TOL:
            why.append(f'{tag}: slope {bulge * 1e3:.2f} um outside the top outline')
            continue
        ds = [D_NECK * (1 - k / K) for k in range(K + 1)]
        vexp = area(D_NECK) * (z[1] - z[0]) + area(0) * (z[3] - z[2]) + sum(
            h / K * (area(ds[k]) + 4 * area(0.5 * (ds[k] + ds[k + 1])) + area(ds[k + 1])) / 6 for k in range(K))
        vring = pr[0].area * (z[1] - z[0]) + pr[K].area * (z[3] - z[2]) + sum(
            h / K * (pr[k].area + 4 * pm[k].area + pr[k + 1].area) / 6 for k in range(K))
        if abs(vring / vexp - 1) > VOL_TOL:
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
                ruling_um=[float(rl.min() * 1e3), float(np.median(rl) * 1e3), float(rl.max() * 1e3)], stairs=stairs)
    STATS.append(info)
    return vv[0], info


def _rays(P, ths):
    """outermost intersection of rays from the origin at angles ths with the exterior of P (as build_fov.star_ring)."""
    from shapely.geometry import LineString
    pts = []
    for th in ths:
        inter = LineString([(0, 0), (np.cos(th), np.sin(th))]).intersection(P.exterior)
        cand = [inter] if inter.geom_type == 'Point' else [g for g in getattr(inter, 'geoms', []) if g.geom_type == 'Point']
        if not cand:
            raise RuntimeError('centre-box ray without intersection')
        q = max(cand, key=lambda g: g.x ** 2 + g.y ** 2)
        pts.append((q.x, q.y))
    return np.array(pts)


def centre_box(occ, cb_base, cb_top, z0=0.0, z1=0.030):
    """Centre-box frustum with B-spline walls: base and top outlines smoothed as the electrode tops (smooth_outline: corners kept, the
    ~250-vertex polygon facets and raster stairs smoothed within MAX_DEV; ray samples of the raw polygons were rough by 40-150 nm rms),
    sampled at matched angles (N_CB uniform + the corner angles of both outlines), split at those corners, one ruled loft."""
    from build_fov import clean_ring
    sm, tcs, devs = [], [], []
    for P in (cb_base, cb_top):
        X = _ccw(np.array(clean_ring(P, simp=1e-5)))
        S, C, dev, nfail = smooth_outline(X)
        Q = Polygon(S)
        if not Q.is_valid or nfail:
            raise RuntimeError('centre-box outline smoothing failed')
        sm.append(Q)
        tcs.append(np.mod(np.arctan2(C[:, 1], C[:, 0]), 2 * np.pi))
        devs.append(dev)
    tc = list(tcs[1])                                    # top corners, then base corners not within 0.25 deg of one already kept
    for t in tcs[0]:
        if min(abs((t - u + np.pi) % (2 * np.pi) - np.pi) for u in tc) > np.radians(0.25):
            tc.append(t)
    tc = np.sort(np.array(tc))
    uni = np.linspace(0, 2 * np.pi, N_CB, endpoint=False)
    far = np.array([np.min(np.abs((u - tc + np.pi) % (2 * np.pi) - np.pi)) > np.pi / N_CB / 2 for u in uni])
    ths = np.sort(np.r_[uni[far], tc])
    cut = sorted({int(np.argmin(np.abs(ths - t))) for t in tc})
    rb, rt = _rays(sm[0], ths), _rays(sm[1], ths)
    if len(cut) < 2:
        cut = sorted(set(cut + [0, len(ths) // 2]))
    pieces = []
    for k in range(len(cut)):
        a, b = cut[k], cut[(k + 1) % len(cut)]
        seq = np.r_[np.arange(a, b if b > a else b + len(ths)) % len(ths), b]
        pieces.append((rb[seq], rt[seq]))
    out = occ.addThruSections([_loop(occ, pieces, 0, z0), _loop(occ, pieces, 1, z1)], makeSolid=True, makeRuled=True)
    vv = [t_ for d, t_ in out if d == 3]
    if len(vv) != 1:
        raise RuntimeError(f'centre-box loft gave {len(vv)} volumes')
    return vv[0], dict(how=f'centre box: smoothed outlines (max deviation base {devs[0] * 1e3:.3f} / top {devs[1] * 1e3:.3f} um), B-spline '
                           f'ruled loft ({len(ths)} matched angles, {len(pieces)} pieces, {len(tcs[0])} base + {len(tcs[1])} top corners)',
                       max_dev_um=max(devs) * 1e3)
