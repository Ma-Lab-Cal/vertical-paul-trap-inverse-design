"""OCC (gmsh) builders.
(1) electrode_solid(T): standard-profile electrode from top outline T (shapely Polygon, no holes):
    neck N = T eroded 10 um; z 0-20 vertical wall on N, 20-25 sloped (10 um over 5 um), 25-30 vertical wall on T.
    Built from explicit faces (caps, wall strips, ruled slope strips, planar fan triangles where a short T edge
    vanished in the erosion) sewn into one solid.  Reflex corners of T are rounded by EPS (0.2 um) so no ruling degenerates.
(2) blade_solid(S, z): exact-BEM blade loft through periodic uniform B-spline sections that interpolate the samples."""
import numpy as np, gmsh
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import nearest_points
from scipy.linalg import solve_circulant
occ = gmsh.model.occ
D_NECK = 0.010; Z = (0.0, 0.020, 0.025, 0.030); EPS = 0.0002
BSPLINE_MIN = 40      # pieces with fewer points are exact polylines
H_SUB = 0.002         # max control-point spacing (mm) inside B-spline pieces
FORCE_POLY = [False]
def _ccw(P):
    a = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]); return P if a > 0 else P[::-1]
def outline_pieces(T, d=D_NECK, tol=1e-5, qs=16, corner_deg=5.0, eps=EPS, delta=1e-4):
    """Matched (neck, top) piece lists for polygon T.  Each piece = (Nseq (k,2), Tseq (k,2), is_poly).
    Regular pieces are B-splines through matched points; 'fan' pieces (a short T edge that vanished in the erosion)
    are polylines: a delta-long chamfer of the neck corner subdivided against the surviving T path."""
    T = T.simplify(tol, preserve_topology=True).buffer(0)
    T = T.buffer(eps, quad_segs=8, join_style='round').buffer(-eps, quad_segs=8, join_style='round').simplify(1e-6, preserve_topology=True)
    assert T.geom_type == 'Polygon' and len(T.interiors) == 0, (T.geom_type, len(T.interiors))
    N = T.buffer(-d, quad_segs=qs, join_style='round'); assert N.geom_type == 'Polygon', N.geom_type
    q = _ccw(np.array(N.exterior.coords)[:-1]); q = q[np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1) > 1e-7]; m = len(q)
    e = np.roll(q, -1, axis=0) - q; u = e / np.linalg.norm(e, axis=1)[:, None]; n_out = np.stack([u[:, 1], -u[:, 0]], 1)
    cr = np.roll(u[:, 0], 1) * u[:, 1] - np.roll(u[:, 1], 1) * u[:, 0]; dt = (np.roll(u, 1, axis=0) * u).sum(1)
    ang = np.degrees(np.arctan2(cr, dt)); ring = T.exterior
    tv = _ccw(np.array(ring.coords)[:-1]); ring_ccw = LineString(np.vstack([tv, tv[:1]])); Lr = ring_ccw.length
    sv = np.array([ring_ccw.project(Point(t)) for t in tv])
    top = np.zeros_like(q); kind = np.zeros(m, int); fans = {}
    for i in range(m):
        if ang[i] > corner_deg:
            n1, n2 = n_out[i - 1], n_out[i]; p = q[i] + d * (n1 + n2) / (1.0 + float(n1 @ n2))
            if np.linalg.norm(tv - p, axis=1).min() < 5e-6:      # a genuine outline vertex -> regular corner
                top[i] = p; kind[i] = 1; continue
            f1 = q[i] + d * n1; f2 = q[i] + d * n2
            s1 = ring_ccw.project(Point(f1)); s2 = ring_ccw.project(Point(f2))
            if s2 <= s1: s2 += Lr
            inner = [tv[j] for j in np.argsort(sv) if (s1 < sv[j] < s2) or (s1 < sv[j] + Lr < s2)]
            path = [np.array(ring_ccw.interpolate(s1 % Lr).coords[0])] + inner + [np.array(ring_ccw.interpolate(s2 % Lr).coords[0])]
            pp = [path[0]]
            for p_ in path[1:]:
                if np.linalg.norm(p_ - pp[-1]) > 5e-6: pp.append(p_)
                else: pp[-1] = p_                      # merge nm-close vertices, keep the later one (the foot at the end)
            path = pp
            if len(path) < 2: path = [np.array(f1), np.array(f2)]
            fans[i] = np.array(path); kind[i] = 2; continue
        top[i] = np.array(nearest_points(ring, Point(q[i]))[0].coords[0])
    dfan = {i: max(delta, 0.01 * LineString(fans[i]).length) for i in fans}      # neck chamfer ~1% of the fan path (>= delta)
    idx = list(np.where(kind > 0)[0])
    if len(idx) < 2: idx = sorted(set(idx + [0, m // 2]))
    pieces = []
    for k in range(len(idx)):
        a, b = idx[k], idx[(k + 1) % len(idx)]
        seq = [j % m for j in range(a, b if b > a else b + m)] + [b]
        Ns = q[seq].copy(); Ts = top[seq].copy()
        if kind[a] == 2: Ns[0] = q[a] + dfan[a] * u[a]; Ts[0] = fans[a][-1]          # start just after the chamfered corner
        if kind[b] == 2: Ns[-1] = q[b] - dfan[b] * u[b - 1]; Ts[-1] = fans[b][0]     # end just before it
        if len(Ns) < BSPLINE_MIN:      # polyline piece: no zero-length segments allowed (B-spline pieces tolerate repeated poles)
            keep = [0] + [j for j in range(1, len(Ns)) if np.linalg.norm(Ns[j] - Ns[j - 1]) > 5e-6 and np.linalg.norm(Ts[j] - Ts[j - 1]) > 5e-6]
            if keep[-1] != len(Ns) - 1: keep[-1] = len(Ns) - 1
            Ns, Ts = Ns[keep], Ts[keep]
        else:                          # B-spline piece: subdivide long control segments (both sequences alike) so the pole polygon hugs the outline
            No, To = [Ns[0]], [Ts[0]]
            for j in range(1, len(Ns)):
                k_ = int(max(1, np.ceil(max(np.linalg.norm(Ns[j] - Ns[j - 1]), np.linalg.norm(Ts[j] - Ts[j - 1])) / H_SUB)))
                for r_ in range(1, k_ + 1):
                    No.append(Ns[j - 1] + (Ns[j] - Ns[j - 1]) * r_ / k_); To.append(Ts[j - 1] + (Ts[j] - Ts[j - 1]) * r_ / k_)
            Ns, Ts = np.array(No), np.array(To)
        pieces.append((Ns, Ts, False))
        if kind[b] == 2:
            path = fans[b]; s_ = len(path) - 1; dl = dfan[b]
            Nf = np.array([q[b] - dl * u[b - 1] + (q[b] + dl * u[b] - (q[b] - dl * u[b - 1])) * j / s_ for j in range(s_ + 1)])
            pieces.append((Nf, path, True))
    return pieces, T, int((kind == 2).sum())
BSPLINE_MIN = 40      # pieces with fewer points are exact polylines
H_SUB = 0.002         # max control-point spacing (mm) inside B-spline pieces
FORCE_POLY = [False]
def _loop_curves(pieces, which, z):
    """Curves of one closed loop with SHARED end-point tags between consecutive pieces (topologically closed).
    Zero-length pieces (both ends coincide, no distinct interior) are skipped; coincident piece starts share one tag."""
    n = len(pieces); starts = []
    for k, p in enumerate(pieces):
        P0 = p[which][0]
        if k and np.linalg.norm(P0 - pieces[k - 1][which][0]) < 1e-6: starts.append(starts[-1])
        else: starts.append(occ.addPoint(float(P0[0]), float(P0[1]), z))
    if np.linalg.norm(pieces[-1][which][0] - pieces[0][which][0]) < 1e-6: starts[-1] = starts[0]
    curves = []
    for k, p in enumerate(pieces):
        P = p[which]; t0, t1 = starts[k], starts[(k + 1) % n]
        inner = [pt for pt in P[1:-1] if np.linalg.norm(pt - P[0]) > 1e-6 and np.linalg.norm(pt - P[-1]) > 1e-6]
        if t0 == t1 and not inner: continue
        tags = [t0] + [occ.addPoint(float(x), float(y), z) for x, y in inner] + [t1]
        if p[2] or len(tags) < BSPLINE_MIN or FORCE_POLY[0]:
            for j in range(len(tags) - 1):
                if tags[j] != tags[j + 1]: curves.append(occ.addLine(tags[j], tags[j + 1]))
        else: curves.append(occ.addBSpline(tags, degree=3))
    return curves
def electrode_solid(T, z=Z):
    """One ruled loft through 4 matched multi-piece sections: N@0, N@20, T@25, T@30."""
    pieces, Tr, nfan = outline_pieces(T)
    def loop(which, zz): return occ.addCurveLoop(_loop_curves(pieces, which, zz))
    try:
        out = occ.addThruSections([loop(0, z[0]), loop(0, z[1]), loop(1, z[2]), loop(1, z[3])], makeSolid=True, makeRuled=True)
    except Exception as e:
        print('   electrode loft failed (%s) -> resampled-polyline fallback' % str(e)[:40], flush=True)
        return _fallback_solid(Tr, z), dict(n_pieces=0, n_fans=0, v_expected=0.0, Tr=Tr)
    vols = [t for dd, t in out if dd == 3]; assert len(vols) == 1, out
    N = Tr.buffer(-D_NECK, quad_segs=16); M = Tr.buffer(-D_NECK / 2, quad_segs=16)
    vexp = N.area * (z[1] - z[0]) + (z[2] - z[1]) * (N.area + 4 * M.area + Tr.area) / 6 + Tr.area * (z[3] - z[2])
    return vols[0], dict(n_pieces=len(pieces), n_fans=nfan, v_expected=vexp, Tr=Tr)
# ---------------- blade
def periodic_ctrl(S):
    n = len(S); c = np.zeros(n); c[0] = 4 / 6; c[1] = 1 / 6; c[-1] = 1 / 6
    return np.column_stack([solve_circulant(c, S[:, 0]), solve_circulant(c, S[:, 1])])
def section_loop(S, z):
    P = periodic_ctrl(S); tags = [occ.addPoint(float(x), float(y), z) for x, y in P]; tags.append(tags[0])
    return occ.addCurveLoop([occ.addBSpline(tags, degree=3)])
def blade_solid(Sc, zrows):
    wires = [section_loop(Sc[k], float(zrows[k])) for k in range(len(zrows))]
    out = occ.addThruSections(wires, makeSolid=True, makeRuled=False)
    vols = [t for d, t in out if d == 3]; assert len(vols) == 1, out
    return vols[0]

def keepout_solid(F, d_top, d_bot, zs):
    """Inverse-profile keep-out around the foot polygon F: outline F+d_bot at zs[0], zs[1]; F+d_top at zs[2], zs[3]
    (ruled).  2-section variant when len(zs) == 2 (F+d_bot at zs[0] -> F+d_top at zs[1])."""
    outer = F.buffer(max(d_top, d_bot), quad_segs=64, join_style='round')
    pieces, Tr, nfan = outline_pieces(outer, d=abs(d_bot - d_top))       # 'top' seq = outer outline, 'neck' seq = inner (eroded)
    big, small = (1, 0) if d_bot >= d_top else (0, 1)                     # which sequence sits at the bottom
    if len(zs) == 4: loops = [_loop_curves(pieces, big, zs[0]), _loop_curves(pieces, big, zs[1]), _loop_curves(pieces, small, zs[2]), _loop_curves(pieces, small, zs[3])]
    else: loops = [_loop_curves(pieces, big, zs[0]), _loop_curves(pieces, small, zs[1])]
    out = occ.addThruSections([occ.addCurveLoop(l) for l in loops], makeSolid=True, makeRuled=True)
    vols = [t for dd, t in out if dd == 3]; assert len(vols) == 1, out
    return vols[0]

def _resample(ring, n, s0=0.0):
    L = ring.length; return np.array([ring.interpolate((s0 + L * k / n) % L).coords[0] for k in range(n)])
def _poly_loop(P, z):
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]]
    tags = [occ.addPoint(float(x), float(y), z) for x, y in P]
    return occ.addCurveLoop([occ.addLine(tags[k], tags[(k + 1) % len(tags)]) for k in range(len(tags))])
def _fallback_solid(Tr, z):
    """Emergency profile: exact prisms (neck 0-20 on N, lip 25-30 on T) + ruled slope between arc-length-resampled N and T."""
    from shapely.geometry import LinearRing, Point
    N = Tr.buffer(-D_NECK, quad_segs=16); rt = LinearRing(_ccw(np.array(Tr.exterior.coords)[:-1])); rn = LinearRing(_ccw(np.array(N.exterior.coords)[:-1]))
    n = max(400, int(rt.length / 0.002))
    Pt = _resample(rt, n); s0 = rn.project(Point(Pt[0])); Pn = _resample(rn, n, s0)
    a = [x for x in occ.extrude([(2, occ.addPlaneSurface([_poly_loop(Pn, z[0])]))], 0, 0, z[1] - z[0]) if x[0] == 3]
    c = [x for x in occ.extrude([(2, occ.addPlaneSurface([_poly_loop(Pt, z[2])]))], 0, 0, z[3] - z[2]) if x[0] == 3]
    b = [x for x in occ.addThruSections([_poly_loop(Pn, z[1]), _poly_loop(Pt, z[2])], makeSolid=True, makeRuled=True) if x[0] == 3]
    try:
        out, _ = occ.fuse(b, a + c, removeObject=True, removeTool=True); vols = [t for dd, t in out if dd == 3]
        if len(vols) == 1: return vols[0]
    except Exception: pass
    out, _ = occ.fragment(a + b + c, []); return [t for dd, t in out if dd == 3][0]
