"""build_it0_support.py (2026-11-07) -- build_fov_seed_clean.py (it0 = the CAD seed, rev 2 of 11-06) with the support under its acute tips
widened, the top outline unchanged.
User 11/07: every state of the combined package must have no overhang above 20 um and gaps within 5-15 um.  The CAD seed meets the
diagonal RF traces with 45-degree tips (pads, ground, chip corners); the 20/5/5 profile puts the neck at the top outline T eroded by 10 um,
so a 45-degree tip ends 10 / sin(22.5 deg) = 26.1 um from its neck: a 26-um overhang on a neck that thins to nothing (stl_support40 on the
11-06 it0 STL: 56 findings, 16,360 um2 of top beyond the 10.2-um reach of a >= 19.5-um neck, 4,759 um2 of neck narrower than 19.5 um).
Fix (support_neck.py's zones, as the 11-05 rev 3 E2E22 tape-out, but added to the existing solids instead of re-lofting them):
  - problem regions of T: top farther than 10.2 um from N0 = T - 10 um, and parts of N0 narrower than 20 um, each > 30 um2 (a 90-degree
    corner leaves ~21 um2); nearby ones share a zone (problem region + 15 um);
  - per zone Zc: the largest overhang e in 10, 9, ..., 1 um for which P = open_10um((T - e) & Zc) puts the whole problem top within 10.2 um
    of N0 | P and contains its thin neck (support >= 20 um wide); if none (the tip is narrower than 22 um), P = (T - 1 um) & Zc: the tip is
    solid to the substrate with a 1-um lip;
  - the solid of each electrode is fused with the prism of P from z = 0 to z_top(e), where the sloped underside (offset 10 um at z = 20 um,
    0 at 25 um) is still MARGIN = 1.5 um farther in than the prism wall: z_top = 20 um + (10 um - e - MARGIN) / 2 (23.75 um for e = 1 um).
    The prism wall never meets the slope, so the fuse makes no sliver faces (first try, prism to z = 25.5 um: the wall met the slope at
    exactly z = 24.5 um and the STL got 6 edge-through-triangle self-intersections there).  Above z_top the slope rises over the prism top
    and ends at most e from the prism wall (the lip overhangs the support by e).
The top face (z 25-30 um) is unchanged, so the gaps on the top face and the electrode outlines seen from above are those of the 11-06 it0.
Wraps profile3d.electrode_solid (pads) and build_fov.fallback_solid_clean (ground, RF pedestal) before build_fov_seed_clean.py runs.
Also: the z-invariant seed RF blade is extruded instead of lofted (blade_solid below; the 11-06 it0 STEP blade has a wrong OCC volume).
Gap fixes (off unless set; run_tapeout_it0print.sh sets both).  User 11/07: every gap of the package within 5-15 um on the STL slices.  The
11072026c it0 STL (it0_gap_check.py) has
  - IT0_CB_VERTICAL=1: top-face gaps of 18-20.1 um at the centre box: the seed's centre box is a ruled frustum from its base outline (80 um
    square) at z = 0 to its top (64 um) at z = 30 um, so on the top face it stands 18 um from the IN pads and up to 20.1 um from the RF
    pedestal tips (seen from above, base included, the widest opening there is 12.54 um).  Here the top polygon is the base polygon
    (co_geom.CoPadWedge.cb_top_poly := cb_base_poly): vertical walls, the footprint seen from above unchanged, the top 80 um;
  - IT0_EXACT_CORNERS=1: a 15.02-um junction (layout 14.82 um) at (162.3, -293.5) um: fallback_solid_clean resamples the top ring of every
    ground plate and RF pedestal uniformly by arc length (2-um steps), which cuts every corner by up to ~0.9 um (there the ground tip by
    0.55-0.68 um, 1.12 um2).  Here the top-ring vertices turning by >= CORNER_DEG are added to the resampled top ring (uniform samples within
    SNAP_UM of one dropped), and the neck ring gets the matching points at the same fraction of its length, so both rings keep one-to-one
    points for the ruled slope; consecutive points >= MIN_STEP_UM apart on both rings (else the uniform sample, or the gentler corner, goes).
    Layout model (open 0.3 um, exact corners, pads simplified 0.2 um): widest junction 14.85 um.
Blade (off unless set; run_tapeout_it0print_sb.sh sets it).  IT0_SMOOTH_BLADE=1, user 11/08 "the pillars look too faceted": the blade
is the model's closed cubic spline extruded (two smooth side faces) instead of the 121-face prism of its sample polygon (smooth_blade).
Record: <outroot>/<label>/support_it0_<label>.json.  Usage: as build_fov_seed_clean.py."""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SCRIPT = os.path.join(HERE, 'build_fov_seed_clean.py')
sys.argv = [SCRIPT] + sys.argv[1:]                          # build_fov reads its flags from sys.argv at import
import build_fov as BF                                      # noqa: E402
import numpy as np                                          # noqa: E402
import support_neck as SN                                   # noqa: E402
from shapely.geometry import Polygon                        # noqa: E402
from shapely.ops import unary_union                         # noqa: E402

P3 = BF.P3
occ = BF.occ
D = P3.D_NECK
MARGIN = float(os.environ.get('IT0_SUPPORT_MARGIN_UM', '1.5')) * 1e-3
z_top = lambda e: 0.020 + (D - e - MARGIN) / 2
REC = []


def patches(T):
    """support_neck.supported_neck's zones for top outline T -> list of (P, zone record); empty when T needs no support."""
    T = T.buffer(0)
    N0 = T.buffer(-D, quad_segs=SN.QS).buffer(-1e-3).buffer(1e-3).buffer(0)
    flo = T.difference(N0.buffer(D + SN.TOL, quad_segs=SN.QS))
    thin = N0.difference(SN._open(N0, SN.W_SUP / 2).buffer(1e-4))
    Q = [p for p in SN._parts(unary_union([flo, thin]).buffer(0)) if p.area > SN.Q_MIN]
    out = []
    for Zc in SN._parts(unary_union([q.buffer(SN.ZONE, quad_segs=SN.QS) for q in Q])):
        qc = unary_union([q for q in Q if q.intersects(Zc)])
        need_top, need_thin = qc.intersection(T), qc.intersection(N0)
        hit = None
        for e in SN.E_LIST:
            P = SN._open(T.buffer(-e, quad_segs=SN.QS).intersection(Zc), SN.W_SUP / 2).buffer(0)
            if P.is_empty:
                continue
            S = unary_union([N0, P])
            if need_top.difference(S.buffer(D + SN.TOL, quad_segs=SN.QS)).area < 1e-7 and need_thin.difference(P.buffer(1e-4)).area < 1e-7:
                hit = (e, P, True)
                break
        if hit is None:
            hit = (SN.E_MIN, T.buffer(-SN.E_MIN, quad_segs=SN.QS).intersection(Zc).buffer(0), False)
        e, P, ok = hit
        c = qc.centroid
        out.append((P, dict(x_um=round(c.x * 1e3, 1), y_um=round(c.y * 1e3, 1), problem_um2=round(qc.area * 1e6, 1),
                            floating_um2=round(need_top.difference(N0.buffer(D + SN.TOL, quad_segs=SN.QS)).area * 1e6, 1),
                            overhang_um=round(e * 1e3, 1), meets_w_sup=ok, patch_um2=round(P.difference(N0).area * 1e6, 1),
                            outside_top_um=round(P.difference(T).area * 1e6, 4))))
    return out


def supported(v, T, what):
    """fuse the support prisms of T into solid v -> (volume tag, zone records)."""
    ps = patches(T)
    if not ps:
        return v, []
    tools = []
    for P, z in ps:
        z['prism_top_um'] = round(z_top(z['overhang_um'] * 1e-3) * 1e3, 3)
        for g in SN._parts(P):
            if g.area > 1e-8:
                tools.append(BF.prism(g, 0.0, z['prism_top_um'] * 1e-3))
    out, _ = occ.fuse([(3, v)], [(3, t) for t in tools], removeObject=True, removeTool=True)
    occ.synchronize()
    vv = [t for d, t in out if d == 3]
    if len(vv) != 1:
        raise RuntimeError(f'{what}: support fuse gave {len(vv)} volumes')
    zs = [z for _, z in ps]
    BF.log(f'   {what}: support widened in {len(zs)} zones (overhang {sorted(set(z["overhang_um"] for z in zs))} um, '
           f'{sum(not z["meets_w_sup"] for z in zs)} solid tips, +{sum(z["patch_um2"] for z in zs):.0f} um2 of neck)')
    return vv[0], zs


_es = P3.electrode_solid


def electrode_solid(T, *a, **kw):
    v, inf = _es(T, *a, **kw)
    occ.synchronize()
    v, zs = supported(v, T, 'pad')
    REC.append(dict(kind='pad', how='loft', top_um2=round(T.area * 1e6, 1), zones=zs))
    return v, inf


CB_VERTICAL = os.environ.get('IT0_CB_VERTICAL') == '1'
EXACT_CORNERS = os.environ.get('IT0_EXACT_CORNERS') == '1'
SMOOTH_BLADE = os.environ.get('IT0_SMOOTH_BLADE') == '1'
CORNER_DEG, SNAP_UM, MIN_STEP_UM = 5.0, 0.4, 0.1
CB_REC, CORNERS = {}, []


def corner_samples(xy, n):
    """arc positions (mm) on the closed ring xy (no closing point): n uniform samples (the first at vertex 0) with every vertex turning by
    >= CORNER_DEG added and the uniform samples within SNAP_UM of an added vertex dropped -> (sorted positions, is-corner flags, turning)."""
    P = np.asarray(xy)
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    L = seg.sum()
    sv = np.r_[0.0, np.cumsum(seg)[:-1]]
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    turn = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    cs = [(float(sv[i]), float(turn[i])) for i in np.flatnonzero(turn >= CORNER_DEG) if i > 0]
    s = [(0.0, True, float(turn[0]))]
    for k in range(1, n):
        x = L * k / n
        if all(min(abs(x - c), L - abs(x - c)) >= SNAP_UM * 1e-3 for c, _ in cs):
            s.append((x, False, 0.0))
    s = sorted(s + [(c, True, t) for c, t in cs])
    return s, L


def thin_steps(s, Lt, Ln):
    """drop points until consecutive positions are >= MIN_STEP_UM apart on both rings (top: s, neck: s Ln / Lt); a uniform sample goes
    before a corner, the gentler of two corners before the sharper; point 0 (vertex 0, the seam of both rings) stays."""
    h = MIN_STEP_UM * 1e-3 / min(1.0, Ln / Lt)
    while True:
        x = np.array([p[0] for p in s])
        d = np.diff(np.r_[x, Lt])
        k = int(np.argmin(d))
        if d[k] >= h:
            return s
        j = (k + 1) % len(s)
        cand = [i for i in (k, j) if i != 0]
        drop = min(cand, key=lambda i: (s[i][1], s[i][2]))
        s = s[:drop] + s[drop + 1:]


def fallback_solid_corners(Tr, z=P3.Z, open_um=float(os.environ.get('TAPEOUT_OPEN_UM', '0.3'))):
    """build_fov.fallback_solid_clean with the top-ring corners kept (see IT0_EXACT_CORNERS above); otherwise identical: 0.3-um opening +
    0.1-um simplification of T, neck = 10-um erosion with a 1-um opening, exact prisms (neck 0-20 on N, lip 25-30 on T) + ruled slope."""
    from shapely.geometry import LinearRing, Point
    Trc = max(BF.parts(Tr.buffer(-open_um * 1e-3).buffer(open_um * 1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)
    N = max(BF.parts(Trc.buffer(-P3.D_NECK, quad_segs=16).buffer(-1e-3).buffer(1e-3).buffer(0)), key=lambda g: g.area).simplify(1e-4, preserve_topology=True)
    ct = BF.clean_ring(Trc, simp=1e-4)
    rt = LinearRing(ct)
    rn = LinearRing(BF.clean_ring(N, simp=1e-4))
    n = max(400, int(rt.length / 0.002))
    s, Lt = corner_samples(ct, n)
    s = thin_steps(s, Lt, rn.length)
    Pt = np.array([rt.interpolate(x).coords[0] for x, _, _ in s])
    s0 = rn.project(Point(Pt[0]))
    Pn = np.array([rn.interpolate((s0 + rn.length * x / Lt) % rn.length).coords[0] for x, _, _ in s])
    st = np.linalg.norm(np.diff(np.vstack([Pt, Pt[:1]]), axis=0), axis=1)
    sn = np.linalg.norm(np.diff(np.vstack([Pn, Pn[:1]]), axis=0), axis=1)
    nc = sum(1 for p in s if p[1])
    CORNERS.append(dict(top_um2=round(Trc.area * 1e6, 1), uniform_n=n, points=len(s), corners_kept=nc,
                        top_ring_vs_trc_um2=round(Polygon(Pt).symmetric_difference(Trc).area * 1e6, 4),
                        uniform_ring_vs_trc_um2=round(Polygon(P3._resample(rt, n)).symmetric_difference(Trc).area * 1e6, 4),
                        min_step_um=[round(float(st.min()) * 1e3, 4), round(float(sn.min()) * 1e3, 4)]))
    if min(st.min(), sn.min()) < 0.999 * MIN_STEP_UM * 1e-3:
        raise RuntimeError(f'corner-kept rings: step below {MIN_STEP_UM} um: {CORNERS[-1]}')
    a = BF.vols(occ.extrude([(2, occ.addPlaneSurface([P3._poly_loop(Pn, z[0])]))], 0, 0, z[1] - z[0]))
    c = BF.vols(occ.extrude([(2, occ.addPlaneSurface([P3._poly_loop(Pt, z[2])]))], 0, 0, z[3] - z[2]))
    b = BF.vols(occ.addThruSections([P3._poly_loop(Pn, z[1]), P3._poly_loop(Pt, z[2])], makeSolid=True, makeRuled=True))
    out, _ = occ.fuse([(3, t) for t in b], [(3, t) for t in a + c], removeObject=True, removeTool=True)
    vv = BF.vols(out)
    if len(vv) == 1:
        return vv[0]
    out, _ = occ.fragment([(3, t) for t in vv], [])
    return BF.vols(out)[0]


_fb = fallback_solid_corners if EXACT_CORNERS else BF.fallback_solid_clean


def fallback_solid_clean(Tr, *a, **kw):
    v = _fb(Tr, *a, **kw)
    occ.synchronize()
    v, zs = supported(v, Tr, 'fallback solid')
    REC.append(dict(kind='fallback', top_um2=round(Tr.area * 1e6, 1), zones=zs))
    return v


_bs = P3.blade_solid


def smooth_blade(S, z0, z1):
    """IT0_SMOOTH_BLADE=1 (user 11/08: the it0 pillars look faceted).  The prism of the sample polygon below has 121 planar side faces
    (polygon simplified to 10 nm) meeting at up to 14 deg.  The samples are the model's closed uniform cubic B-spline (L control points)
    evaluated 6 times per span, so its control points are recovered exactly (least squares).  The section is that spline written as one
    clamped cubic B-spline over a full period (the model's knots inside, both ends at the sharpest point of the loop, the 0.5-um-radius
    blade crest, as two coincident vertices that the wire joins), and the blade is its plane section extruded from z0 to z1: one smooth
    side face whose seam runs up the crest, and two caps.  (A periodic gmsh B-spline through the control points does not reproduce the
    model: 0.89 um off.)  Checked: the gmsh curve against the model at the same parameter.  OCC's volume is only recorded: its mass
    properties are approximate on B-spline-bounded faces (this prism reads -10 % to +7 % depending on where the seam is put, while its
    surface mesh encloses area x height to 1e-4)."""
    from scipy.interpolate import make_lsq_spline
    PM = BF.G._periodic_cubic_eval_matrix
    n = len(S)
    L = n // 6
    if 6 * L != n:
        raise RuntimeError(f'blade: {n} samples, not 6 per span')
    Wu = PM(np.arange(L) / L, np.linspace(0, 1, n, endpoint=False))
    C = np.linalg.lstsq(Wu, S, rcond=None)[0]
    res = np.abs(Wu @ C - S).max()
    if res > 1e-12:
        raise RuntimeError(f'blade: the samples are not a {L}-point periodic cubic ({res * 1e3:.2e} um)')
    model = lambda t: PM(np.arange(L) / L, np.asarray(t) % 1.0) @ C

    def curvature(t):
        P = model(t)
        d1, d2 = np.gradient(P, t, axis=0), None
        d2 = np.gradient(d1, t, axis=0)
        return np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3

    t = np.linspace(0, 1, 400 * L + 1)
    t0 = t[curvature(t).argmax()]
    tf = np.linspace(t0 - 2 / (400 * L), t0 + 2 / (400 * L), 4001)
    a = float(tf[curvature(tf).argmax()]) % 1.0
    b = a + 1.0
    inner = np.arange(np.floor(a * L) + 1, np.ceil(b * L)) / L
    inner = inner[(inner > a + 1e-9) & (inner < b - 1e-9)]
    x = np.unique(np.r_[np.linspace(a, b, 40 * L + 1), inner])
    sp = make_lsq_spline(x, model(x), np.r_[[a] * 4, inner, [b] * 4], k=3)
    fit = np.abs(sp(x) - model(x)).max()
    c, k = sp.c, np.r_[a, inner, b]
    if fit > 1e-12 or np.abs(c[0] - c[-1]).max() > 1e-12:
        raise RuntimeError(f'blade: clamped spline does not reproduce the closed model loop ({fit * 1e3:.2e} um)')
    tags = [occ.addPoint(float(x_), float(y_), z0) for x_, y_ in c[:-1]] + [occ.addPoint(float(c[0, 0]), float(c[0, 1]), z0)]
    cv = occ.addBSpline(tags, degree=3, knots=list(k), multiplicities=[4] + [1] * (len(k) - 2) + [4])   # distinct end tags: not periodic
    v = BF.vols(occ.extrude([(2, occ.addPlaneSurface([occ.addCurveLoop([cv])]))], 0, 0, z1 - z0))[0]
    occ.synchronize()
    lo, hi = BF.gmsh.model.getParametrizationBounds(1, cv)
    u = np.linspace(0, 1, 8001)
    X = np.array(BF.gmsh.model.getValue(1, cv, list(lo[0] + u * (hi[0] - lo[0])))).reshape(-1, 3)
    err = np.abs(X[:, :2] - model(a + u)).max()
    D_ = model(np.linspace(0, 1, 4000 * L, endpoint=False))
    A = abs(0.5 * np.sum(D_[:, 0] * np.roll(D_[:, 1], -1) - np.roll(D_[:, 0], -1) * D_[:, 1]))
    nf = len(BF.gmsh.model.getBoundary([(3, v)], oriented=False))
    vol = occ.getMass(3, v)
    BLADES.append(dict(construction='extruded closed cubic B-spline of the model (one face, seam on the crest)', control_points=L, samples=n,
                       seam_at_period_fraction=round(a, 6), crest_radius_um=round(1e3 / float(curvature(tf).max()), 4),
                       crest_at_um=[round(float(x_) * 1e3, 3) for x_ in model(np.array([a]))[0]], faces=nf,
                       curve_vs_model_um=float(err * 1e3), section_area_um2=round(A * 1e6, 3), height_um=round((z1 - z0) * 1e3, 3),
                       occ_volume_over_area_x_height=round(vol / (A * (z1 - z0)), 6)))
    BF.log(f'   blade: z-invariant, smooth extrusion of the model spline ({BLADES[-1]})')
    if err > 1e-9 or nf != 3:
        raise RuntimeError(f'blade spline off the model or not 3 faces: {BLADES[-1]}')
    return v


def blade_solid(Sc, zrows):
    """The CAD seed's RF blade is z-invariant (all 25 sections identical).  profile3d.blade_solid lofts it (ThruSections, smooth), and on the
    11-06 it0 STEP that solid is inconsistent: OCC gives 810,635 um3 for a blade whose caps read 5,848 um2 and whose lateral surface (meshed
    into the STL) has a constant 5,668 um2 section over 270 um (1.53e6 um3), so the STEP volume is 3.4 % below the STL's.  The periodic
    B-spline through the samples (profile3d.section_loop) is itself ill-formed at the blade's sharp tip (extruded: cap 5,626 um2 against
    the samples' 5,667.8 um2, OCC volume 3.1 % above cap x height).  For identical sections the blade is built here as the prism of the
    sample polygon (the samples are the model's periodic cubic evaluated 6 times per span; the 11-06 STL section is the same 5,667.7 um2),
    checked: OCC volume = polygon area x height.  Varying sections go to the loft as before."""
    Sc = np.asarray(Sc)
    if np.abs(Sc - Sc[:1]).max() > 1e-9:
        return _bs(Sc, zrows)
    S = Sc[0]
    z0, z1 = float(zrows[0]), float(zrows[-1])
    if SMOOTH_BLADE:
        return smooth_blade(S, z0, z1)
    P = Polygon(S)
    if not P.is_valid:
        raise RuntimeError('blade sample polygon self-intersects')
    v = BF.prism(P, z0, z1, simp=1e-5)
    occ.synchronize()
    vol = occ.getMass(3, v)
    BLADES.append(dict(samples=len(S), polygon_area_um2=round(P.area * 1e6, 3), height_um=round((z1 - z0) * 1e3, 3), volume_um3=round(vol * 1e9, 1),
                       volume_over_area_x_height=round(vol / (P.area * (z1 - z0)), 6)))
    BF.log(f'   blade: z-invariant, prism of the sample polygon ({BLADES[-1]})')
    if abs(vol / (P.area * (z1 - z0)) - 1) > 1e-3:
        raise RuntimeError(f'blade prism inconsistent: {BLADES[-1]}')
    return v


BLADES = []
P3.electrode_solid = electrode_solid
BF.fallback_solid_clean = fallback_solid_clean
P3.blade_solid = blade_solid
if CB_VERTICAL:
    _W = BF.G.CoPadWedge

    class CoPadWedgeCB(_W):
        """co_geom.CoPadWedge with the centre-box top polygon set to its base polygon (IT0_CB_VERTICAL above)."""
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            t, b = self.cb_top_poly, self.cb_base_poly
            CB_REC.update(seed_top_quadrant_um2=round(t.area * 1e6, 2), base_quadrant_um2=round(b.area * 1e6, 2),
                          seed_top_bounds_um=[round(x * 1e3, 3) for x in t.bounds], base_bounds_um=[round(x * 1e3, 3) for x in b.bounds],
                          top_within_base=bool(b.buffer(1e-7).contains(t)))
            self.cb_top_poly = b
            BF.log(f'   centre box: top polygon := base polygon (vertical walls) {CB_REC}')

    BF.G.CoPadWedge = CoPadWedgeCB


def _dump():
    a = sys.argv
    try:
        out, label = a[a.index('--outroot') + 1], a[a.index('--label') + 1]
        zs = [z for r in REC for z in r['zones']]
        os.makedirs(os.path.join(out, label), exist_ok=True)
        json.dump(dict(settings=dict(w_sup_um=SN.W_SUP * 1e3, e_min_um=SN.E_MIN * 1e3, q_min_um2=SN.Q_MIN * 1e6, zone_um=SN.ZONE * 1e3,
                                     margin_um=MARGIN * 1e3, cb_vertical=CB_VERTICAL, exact_corners=EXACT_CORNERS, smooth_blade=SMOOTH_BLADE, corner_deg=CORNER_DEG,
                                     snap_um=SNAP_UM, min_step_um=MIN_STEP_UM),
                       solids=REC, blades=BLADES, cb=CB_REC, corner_rings=CORNERS, n_zones=len(zs), n_solid_tips=sum(not z['meets_w_sup'] for z in zs),
                       max_overhang_um=max([z['overhang_um'] for z in zs], default=None)),
                  open(os.path.join(out, label, f'support_it0_{label}.json'), 'w'), indent=1)
        print(f'it0 support: {len(zs)} zones widened, {sum(not z["meets_w_sup"] for z in zs)} solid tips (1-um lip)', flush=True)
    except Exception as ex:
        print('it0 support record not written:', ex, flush=True)


if __name__ == '__main__':
    import atexit
    atexit.register(_dump)
    runpy.run_path(SCRIPT, run_name='__main__')
