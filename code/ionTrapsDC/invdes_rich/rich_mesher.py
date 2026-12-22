"""rich_mesher.py -- as-fabricated (texLadder2 / M2 rich bare-wall) wedge
mesh for the INVDES_RICH campaign, with a fixed-topology deformation field
for the two designable trench boundaries.

Frame: layout frame, mm.  Fundamental wedge W0 = {x > |y|}.
Texture (measured on the COMSOL M2 mesh, invdes_rich/anatomy*.py):
  pads     cap top z=30 um (footprint = drawn island), vertical skirt
           25-30, sloped underside 25 -> 20 over REACH = 10 um inward,
           neck 0-20 BARE (absent), bottom face at z=0 (metal, pad V)
  trench   10 um between cap outlines (all pad-pad / pad-field edges)
  centerbox truncated pyramid, top 64 um square at z=30, base 80 um at
           z=0, walls 15 deg from vertical; grounded (part of the FLOOR
           body in the STEP); gap to INNER: 18 um at the top edge, 10 um
           base-edge-to-INNER-cap (the "wider gap" of the brief)
  floor    z=0 grounded base wherever no body stands (face 6)
  field    raised 25-um ribbons (FLOOR group + FIELD_* bodies), pillars
           (podium + tower, full STEP) -- all static, from COMSOL's mesh

Designable boundaries (invDes110926_description.png):
  A  OUTER(E01)-INNER(E02) trench: IN edge (100,-61)->(100,10.7)->
     (231.1,110.9)->(290,169.8) um; OUT edge 10 um away.  Designable
     range: the full extent of the facing pads, OUT's lower corner
     (y=-68.7) to IN's upper corner; the rigid width shrinks near the
     ends (rigid_width) and the ends are clamped to zero.
  B  CENTERBOX(+x face)-INNER trench: CB top edge x=32, base x=40, IN
     cap x=50, the full IN face |y| <= 33.1 designable (clamped zero at
     the notch corners; the CB corners at +-32/40, shared with the
     rotated images, are pinned by the diagonal guard).

Deformation field (affine in the design vector a):
  p -> p + sum_k a_k B_k(s(p)) psi(p) m(s(p))
  s,d: chart on the (Gaussian-smoothed) init centreline; m = unit normal
  (+d = INNER side); psi = 1 for |d| <= D_RIGID (cap edge, skirt,
  underside, neck edge, floor strip) and tapers linearly to 0 at the
  pad-dependent width w(s) (never beyond a pad's other edges).  B_k =
  clamped cubic B-spline basis with zero ends.  Only OUT(c=0), IN(c=0),
  centerbox and floor vertices are subject to the field.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely import wkt as _wkt
from shapely.affinity import scale as _scale
from shapely.geometry import (LineString, MultiLineString, MultiPolygon,
                              Point, Polygon, box)
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
DC = os.path.dirname(HERE)
sys.path.insert(0, DC)
from dc_bem_engine import mesh_polygon, rot_z               # noqa: E402

UM = 1e-3
G = 0.010            # trench (cap-to-cap), mm
REACH = 0.010        # overhang reach (cap outline -> neck), mm
Z_TOP, Z_SK, Z_UN = 0.030, 0.025, 0.020
CB_T, CB_B = 0.032, 0.040                # centerbox half-widths top/base
HALF = 0.5
D_RIGID = 0.0155     # |d| <= D_RIGID moves rigidly (neck edge at 15 um)
CB_TAPER_X = (0.004, 0.030)   # centerbox side: psi 0 at x=4um, 1 at x>=30
CB_GUARD = 0.016     # centerbox diagonal guard length (mm)
CB_FADE = 0.016      # B-field fade length from the centerbox corners (mm)
S_MAX = 0.025        # cumulative |trench displacement| cap over all remesh generations (mm)
CURV_MAX = 40.0      # max |delta''| of the trench displacement, 1/mm (radius >= 25 um)


GROUP_FAMILY = {}
for _n, _c in (('px', 0), ('py', 1), ('mx', 2), ('my', 3)):
    GROUP_FAMILY[f'OUTER_{_n}'] = ('OUT', _c)
    GROUP_FAMILY[f'INNER_{_n}'] = ('IN', _c)
for _n, _c in (('pxpy', 0), ('mxpy', 1), ('mxmy', 2), ('pxmy', 3)):
    GROUP_FAMILY[f'PILLAR_{_n}'] = ('PIL', _c)
for _n in ('FIELD_pp', 'FIELD_mp', 'FIELD_mm', 'FIELD_pm', 'FLOOR',
           'CENTERBOX'):
    GROUP_FAMILY[_n] = ('GND', 0)
FAMILIES = ['OUT', 'IN', 'PIL', 'GND']
CB_FACES = {272, 273, 274, 275, 284, 332}      # centerbox faces (FLOOR grp)
FLOOR_FACE = 6


# ----------------------------------------------------------------- utils
def _log(*a):
    print('[mesher]', *a, flush=True)


def clip_halfplane(tris, nvec, c):
    """Keep the part of each triangle with nvec.(x,y) + c >= 0 (3D tris,
    Sutherland-Hodgman + fan).  (T,3,3) -> (M,3,3)."""
    out = []
    nvec = np.asarray(nvec, float)
    for tri in tris:
        poly = [tuple(v) for v in tri]
        res = []
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            da = nvec[0] * a[0] + nvec[1] * a[1] + c
            db = nvec[0] * b[0] + nvec[1] * b[1] + c
            if da >= 0:
                res.append(a)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                res.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(3)))
        if len(res) < 3:
            continue
        P = np.array(res)
        for k in range(1, len(P) - 1):
            t = np.array([P[0], P[k], P[k + 1]])
            ar = 0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))
            if ar > 1e-9:
                out.append(t)
    return np.array(out) if out else np.zeros((0, 3, 3))


def clip_wedge(tris, snap=0.01):
    """W0 = {x - y >= 0} & {x + y >= 0}.  Vertices within snap*(longest
    edge) of a seam line are first projected onto it, so the clip never
    produces sub-panel slivers (which give near-coincident collocation
    points)."""
    T = np.array(tris, float)
    if len(T) == 0:
        return T
    e = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1)
    diam = np.linalg.norm(e, axis=-1).max(1)
    for nvec in ((1.0, -1.0), (1.0, 1.0)):
        n = np.array(nvec) / np.sqrt(2.0)
        d = T[:, :, 0] * n[0] + T[:, :, 1] * n[1]           # signed dist
        close = np.abs(d) < snap * diam[:, None]
        T[:, :, 0] -= np.where(close, d * n[0], 0.0)
        T[:, :, 1] -= np.where(close, d * n[1], 0.0)
    t = clip_halfplane(T, (1.0, -1.0), 0.0)
    return clip_halfplane(t, (1.0, 1.0), 0.0)


def tri_areas(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                         tris[:, 2] - tris[:, 0]), axis=1)


def patch(L, R, n_rows):
    """Structured strip between matched 3D polylines L, R (n+1,3)."""
    L = np.asarray(L, float)
    R = np.asarray(R, float)
    assert L.shape == R.shape
    t = np.linspace(0, 1, n_rows + 1)
    Vg = L[:, None, :] * (1 - t)[None, :, None] + R[:, None, :] * t[None, :, None]
    out = []
    for i in range(L.shape[0] - 1):
        for j in range(n_rows):
            a, b, c, d = Vg[i, j], Vg[i + 1, j], Vg[i + 1, j + 1], Vg[i, j + 1]
            out.append([a, b, c])
            out.append([a, c, d])
    return np.array(out)


def resample(P, spacing):
    """Polyline (n,2) -> equally spaced points (m+1,2) at ~spacing."""
    P = np.asarray(P, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = seg.sum()
    m = max(1, int(np.ceil(L / spacing)))
    s = np.linspace(0, L, m + 1)
    cs = np.concatenate([[0], np.cumsum(seg)])
    x = np.interp(s, cs, P[:, 0])
    y = np.interp(s, cs, P[:, 1])
    return np.stack([x, y], axis=1)


def graded_mesh(poly, h, z, rings=((0.15, 1.0), (0.30, 1.6), (9.0, 2.5)),
                h_bnd_fac=0.6):
    """mesh_polygon with radial grading: h * factor inside successive
    radii (about the origin)."""
    if poly.is_empty:
        return np.zeros((0, 3, 3))
    out = []
    r_in = 0.0
    for r_out, fac in rings:
        ann = Point(0, 0).buffer(r_out, 64).difference(
            Point(0, 0).buffer(r_in, 64)) if r_in > 0 else \
            Point(0, 0).buffer(r_out, 64)
        part = poly.intersection(ann)
        if not part.is_empty and part.area > 1e-9:
            hh = h * fac
            out.append(mesh_polygon_exact(part, hh, z=z, h_bnd=h_bnd_fac * hh))
        r_in = r_out
    return np.concatenate([o for o in out if len(o)]) if out else \
        np.zeros((0, 3, 3))


def _snap_edge(poly, tol=1e-3):
    """Snap vertices within tol of the chip edge x = HALF onto it (the cut is
    faceless; vertices drifting off it by <1 um would otherwise grow skirt
    panels on the cut plane, which makes the BEM system ill-conditioned)."""
    def snap_ring(coords):
        P = np.array(coords, float)
        P[np.abs(P[:, 0] - HALF) < tol, 0] = HALF
        return P
    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    out = [Polygon(snap_ring(g.exterior.coords), [snap_ring(r.coords) for r in g.interiors])
           for g in geoms if not g.is_empty]
    return unary_union(out).buffer(0) if out else poly


def _fill_thin_holes(poly, w=5e-4):
    """Remove interior rings thinner than 2w (sliver holes left by boolean
    operations between differently sampled boundaries)."""
    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    out = []
    for g in geoms:
        if g.is_empty:
            continue
        keep = [r for r in g.interiors if not Polygon(r).buffer(-w).is_empty]
        out.append(Polygon(g.exterior, keep))
    return unary_union(out).buffer(0) if out else poly


def _clean_poly(poly, tol=1e-4):
    """Remove near-duplicate / collinear vertices (tol mm) -- keeps CAD
    corners, kills sub-0.1-um segments that would force sliver panels."""
    p = poly.buffer(0).simplify(tol, preserve_topology=True).buffer(0)
    return p


# ---------------------------------------------------------------------------------------------------------------
# 2026-09-22 (Claude Fable 5.1, at the user's request): process isolation of the CDT + fallback.  On some pad
# outlines Shewchuk's triangle fails ("invalid geometry on input") and the in-process retry / Delaunay fallback then
# allocates without bound (120 GB RSS in ~90 s, then bad_alloc / SIGSEGV / the kernel OOM killer taking an
# arbitrary process; seen 2026-09-20..22 in the surrogate label loop and in the codesign driver).  The same outline
# meshes normally in a fresh process, i.e. the trigger is the C library's state after a failure.  So every piece is
# now triangulated in a FORKED child with an address-space limit and a watchdog; a runaway becomes a RuntimeError
# in the parent.  Env: RICH_MESH_FORK=0 disables the isolation, RICH_MESH_MEM_GB (default 8), RICH_MESH_TIMEOUT (s, 120).
# ---------------------------------------------------------------------------------------------------------------
_MESH_IN_CHILD = False


def _fork_mesh(fn, timeout, mem_gb):
    """Run fn() in a forked child (RLIMIT_AS = mem_gb) and return its pickled result; raise RuntimeError on failure."""
    import pickle
    import select
    import resource
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:                                                   # child
        os.close(rfd)
        try:
            lim = int(mem_gb * 1e9)
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
            payload = pickle.dumps(('ok', fn()), protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException as ex:                                # noqa: BLE001  (MemoryError included)
            payload = pickle.dumps(('err', f'{type(ex).__name__}: {str(ex)[:300]}'))
        try:
            with os.fdopen(wfd, 'wb') as fw:
                fw.write(payload)
        finally:
            os._exit(0)
    os.close(wfd)
    chunks, t0 = [], time.time()
    with os.fdopen(rfd, 'rb') as fr:
        while True:
            left = timeout - (time.time() - t0)
            if left <= 0:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                raise RuntimeError(f'mesh_polygon_exact: child exceeded {timeout:.0f} s (killed)')
            rl, _, _ = select.select([fr], [], [], min(left, 1.0))
            if rl:
                data = fr.read1(1 << 20)
                if not data:
                    break
                chunks.append(data)
    os.waitpid(pid, 0)
    if not chunks:
        raise RuntimeError('mesh_polygon_exact: child died without a result (memory limit?)')
    status, val = pickle.loads(b''.join(chunks))
    if status == 'err':
        raise RuntimeError(f'mesh_polygon_exact (isolated child): {val}')
    return val


def mesh_polygon_exact(poly, h, z=0.0, h_bnd=None, min_angle=28.0, _retry=True):
    """Quality constrained-Delaunay mesh of a shapely (Multi)Polygon (see _mesh_polygon_exact_impl), executed in a
    memory-limited forked child unless RICH_MESH_FORK=0 or already inside such a child."""
    global _MESH_IN_CHILD
    if _MESH_IN_CHILD or os.environ.get('RICH_MESH_FORK', '1') == '0' or not hasattr(os, 'fork'):
        return _mesh_polygon_exact_impl(poly, h, z=z, h_bnd=h_bnd, min_angle=min_angle, _retry=_retry)

    def _child():
        global _MESH_IN_CHILD
        _MESH_IN_CHILD = True
        return _mesh_polygon_exact_impl(poly, h, z=z, h_bnd=h_bnd, min_angle=min_angle, _retry=_retry)
    return _fork_mesh(_child, float(os.environ.get('RICH_MESH_TIMEOUT', '120')), float(os.environ.get('RICH_MESH_MEM_GB', '8')))


def _mesh_polygon_exact_impl(poly, h, z=0.0, h_bnd=None, min_angle=28.0, _retry=True):
    """Quality constrained-Delaunay mesh (Shewchuk's triangle) of a shapely
    (Multi)Polygon: exact boundary conformance (no slivers, no gaps),
    max triangle area from h.  (T,3,3) at height z."""
    sys.path.insert(0, os.path.join(HERE, 'pylib'))
    import triangle as _tr
    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    geoms = [g for g in geoms if isinstance(g, Polygon) and not g.is_empty
             and g.area > 1e-9]
    out = []
    a_max = 0.5 * h * h * 0.866            # equilateral of edge h
    for g in geoms:
        g = _clean_poly(g)
        if g.is_empty or g.area < 1e-9:
            continue
        for gg in getattr(g, 'geoms', [g]):
            if gg.area < 1e-9:
                continue
            verts, segs, holes = [], [], []
            for ring in [gg.exterior] + list(gg.interiors):
                pts = np.asarray(ring.coords)[:-1]
                # drop consecutive near-duplicates
                keep = [pts[0]]
                for p in pts[1:]:
                    if np.linalg.norm(p - keep[-1]) > 1e-6:
                        keep.append(p)
                if np.linalg.norm(keep[0] - keep[-1]) <= 1e-6 and len(keep) > 1:
                    keep.pop()
                if len(keep) < 3:
                    continue
                i0 = len(verts)
                n = len(keep)
                verts.extend(keep)
                segs.extend([[i0 + i, i0 + (i + 1) % n] for i in range(n)])
            for ring in gg.interiors:
                hp = Polygon(ring).representative_point()
                holes.append([hp.x, hp.y])
            A = dict(vertices=np.array(verts, float), segments=np.array(segs, int))
            if holes:
                A['holes'] = np.array(holes, float)
            opts = f'pq{min_angle:.0f}a{a_max:.14f}'
            try:
                t = _tr.triangulate(A, opts)
                V = t['vertices'][t['triangles']]
            except Exception as ex:
                if not _retry:
                    raise
                # invalid input for the CDT (pinched / self-touching ring):
                # retry on an opened + simplified copy, then fall back to the
                # repo's Delaunay mesher for this piece (never abort a run)
                _log(f'triangle failed on a piece (area {gg.area*1e6:.1f} um2): {ex}; retrying')
                if os.environ.get('RICH_DUMP_FAIL'):
                    import pickle
                    pickle.dump(dict(A=A, gg=gg, opts=opts), open(os.environ['RICH_DUMP_FAIL'] + f'_{int(gg.area*1e6)}.pkl', 'wb'))
                V = None
                for op in (1e-4, 3e-4, 1e-3):
                    gg2 = gg.buffer(-op).buffer(op).simplify(op).buffer(0)
                    if gg2.is_empty:
                        continue
                    try:
                        V = _mesh_polygon_exact_impl(gg2, h, z=0.0, h_bnd=h_bnd,
                                                     min_angle=min_angle, _retry=False)[:, :, :2]
                        break
                    except Exception:
                        V = None
                if V is None:
                    V = mesh_polygon(gg.buffer(-1e-4).buffer(1e-4).buffer(0), h, z=0.0, h_bnd=h_bnd)[:, :, :2]
                    _log('  -> Delaunay fallback used for this piece')
                # sanity: no degenerate / duplicate panels, area covered
                if len(V):
                    e1, e2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
                    ar = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
                    V = V[ar > 1e-14]
                    _, ui = np.unique(np.round(V.mean(1), 9), axis=0, return_index=True)
                    V = V[np.sort(ui)]
                    ar = ar[ar > 1e-14] if False else None
                cov = (0.5 * np.abs((V[:, 1, 0] - V[:, 0, 0]) * (V[:, 2, 1] - V[:, 0, 1])
                                    - (V[:, 1, 1] - V[:, 0, 1]) * (V[:, 2, 0] - V[:, 0, 0]))).sum() if len(V) else 0.0
                if cov < 0.9 * gg.area:
                    raise RuntimeError(f'polygon piece (area {gg.area*1e6:.1f} um2) could not be '
                                       f'triangulated: fallback covered {cov/gg.area*100:.1f}%')
                out.append(V)
                continue
            if len(V) > 40 * max(gg.area / a_max, 1.0) + 200:
                raise RuntimeError(f'triangle over-refined: {len(V)} tris for '
                                   f'area {gg.area:.3e} (expected ~{gg.area/a_max:.0f})')
            out.append(V)
    if not out:
        return np.zeros((0, 3, 3))
    V = np.concatenate(out)
    res = np.zeros((len(V), 3, 3))
    res[:, :, :2] = V
    res[:, :, 2] = z
    return res


def simplify_ring(coords, tol=2e-7):
    return np.asarray(Polygon(coords).simplify(tol, preserve_topology=True)
                      .exterior.coords)


# --------------------------------------------------------------- CAD data
def extract_cad(npz='m2_mesh_h6.npz', out='cad_polygons.json'):
    """Exact CAD footprints from a COMSOL mesh (nodes lie on CAD edges)."""
    path = os.path.join(HERE, out)
    if os.path.exists(path):
        return json.load(open(path))
    z = np.load(os.path.join(HERE, npz), allow_pickle=True)
    V, T, ent, grp = z['V'], z['T'], z['ent'], z['group']
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    A2 = np.linalg.norm(n, axis=1)
    nz = n[:, 2] / np.clip(A2, 1e-30, None)
    zmn, zmx = tri[:, :, 2].min(1), tri[:, :, 2].max(1)

    def face_poly(mask):
        p = unary_union([Polygon(t[:, :2]) for t in tri[mask]])
        return p.buffer(1e-8).buffer(-1e-8).simplify(2e-7,
                                                     preserve_topology=True)
    cad = {}
    for g, key in (('OUTER_px', 'cap_OUT'), ('INNER_px', 'cap_IN')):
        m = (grp == g) & (nz > 0.99) & (np.abs(zmx - Z_TOP) < 1e-6)
        cad[key] = face_poly(m).wkt
        m = (grp == g) & (nz < -0.99) & (zmx < 1e-9)
        cad[key.replace('cap', 'neck_comsol')] = face_poly(m).wkt
    cad['floor'] = face_poly((grp == 'FLOOR') & (ent == FLOOR_FACE)).wkt
    json.dump(cad, open(path, 'w'))
    return cad


def chip_ext(cap):
    """Extend the pad beyond the chip edge x = 0.5 so the mitre inset does
    not inset from the (open, faceless) cut."""
    strip = cap.intersection(box(HALF - 0.001, -1, HALF, 1))
    if strip.is_empty:
        return cap
    ext = _scale(strip, xfact=25.0, yfact=1.0, origin=(HALF - 0.001, 0.0))
    return unary_union([cap, ext]).buffer(0)


def neck_of(cap):
    ext = chip_ext(cap)
    nk = ext.buffer(-REACH, join_style='mitre', mitre_limit=20.0)
    return nk.intersection(box(-1, -1, HALF, 1)).buffer(0)


# -------------------------------------------------------------- pad mesh
def pad_mesh(cap, h, name, neck=None, top_skirt_only=False, z_top=Z_TOP, z_sk=Z_SK):
    """Mushroom pad from its cap footprint (+ the CAD neck footprint if
    given, else the mitre inset). Returns dict of (T,3,3) arrays:
    top, skirt, under, bottom.  top_skirt_only: corrected-metallization
    bodies (no underside / bottom panels); z_top/z_sk: cap heights (the
    25-um ground ribbons use 0.025 / 0.020)."""
    capx = chip_ext(cap)
    neck = neck_of(cap) if neck is None else neck
    top = graded_mesh(cap, h, z_top)
    bottom = graded_mesh(neck, h, 0.0) if not top_skirt_only else np.zeros((0, 3, 3))
    # skirt along the outline (excluding the chip-edge cut)
    rings = [np.asarray(cap.exterior.coords)] + \
        [np.asarray(r.coords) for r in cap.interiors]
    skirt = []
    for ring in rings:
        # split at chip-edge segments
        segs, cur = [], [ring[0]]
        for a, b in zip(ring[:-1], ring[1:]):
            on_edge = abs(a[0] - HALF) < 1e-3 and abs(b[0] - HALF) < 1e-3   # faceless cut: no skirt within 1 um of x = HALF
            if on_edge:
                if len(cur) > 1:
                    segs.append(np.array(cur))
                cur = [b]
            else:
                cur.append(b)
        if len(cur) > 1:
            segs.append(np.array(cur))
        for sg in segs:
            # local spacing: graded with radius
            r = np.linalg.norm(sg, axis=1).mean()
            fac = 1.0 if r < 0.15 else (1.6 if r < 0.3 else 2.5)
            P = resample(sg, h * fac)
            L = np.column_stack([P, np.full(len(P), z_top)])
            R = np.column_stack([P, np.full(len(P), z_sk)])
            skirt.append(patch(L, R, 1))
    skirt = np.concatenate(skirt) if skirt else np.zeros((0, 3, 3))
    if top_skirt_only:
        return dict(top=top, skirt=skirt, under=np.zeros((0, 3, 3)), bottom=bottom, neck=neck)
    # underside band: cap minus neck, z by distance to the (extended) cap rim
    band = cap.difference(neck).difference(box(HALF - 2e-4, -1, 1, 1)).buffer(0)
    # morphological opening (0.3 um) removes pinches / slivers that make the
    # constrained triangulation fail on remeshed geometry
    band = band.buffer(-1.5e-4).buffer(1.5e-4).buffer(0)
    under = graded_mesh(band, h, Z_SK, h_bnd_fac=0.5)
    if len(under):
        rim = capx.boundary
        nrim = chip_ext(neck).boundary
        flat = under.reshape(-1, 3)
        d1 = np.array([rim.distance(Point(p[0], p[1])) for p in flat])
        d2 = np.array([nrim.distance(Point(p[0], p[1])) for p in flat])
        flat[:, 2] = Z_SK - (Z_SK - Z_UN) * np.clip(d1 / np.maximum(d1 + d2, 1e-12), 0, 1)
        under = flat.reshape(-1, 3, 3)
    _log(f'{name}: top {len(top)} skirt {len(skirt)} under {len(under)} '
         f'bottom {len(bottom)}  (cap {cap.area*1e6:.0f} um2, neck '
         f'{neck.area*1e6:.0f} um2)')
    return dict(top=top, skirt=skirt, under=under, bottom=bottom, neck=neck)


def centerbox_mesh(h):
    """Quarter of the truncated pyramid in W0: top, +x wall, bottom."""
    top_poly = Polygon([(0, 0), (CB_T, -CB_T), (CB_T, CB_T)])
    bot_poly = Polygon([(0, 0), (CB_B, -CB_B), (CB_B, CB_B)])
    top = mesh_polygon_exact(top_poly, h, z=Z_TOP, h_bnd=0.6 * h)
    bottom = mesh_polygon_exact(bot_poly, h, z=0.0, h_bnd=0.6 * h)
    n = max(4, int(np.ceil(2 * CB_B / h)))
    yt = np.linspace(-CB_T, CB_T, n + 1)
    L = np.column_stack([np.full(n + 1, CB_T), yt, np.full(n + 1, Z_TOP)])
    R = np.column_stack([np.full(n + 1, CB_B), yt * CB_B / CB_T,
                         np.zeros(n + 1)])
    wall = patch(L, R, max(2, int(np.ceil(0.031 / h))))
    return dict(top=top, wall=wall, bottom=bottom)


# ----------------------------------------------------------- geometry spec
W_MIN_CAP = 0.030      # fab: minimum cap width of a designable pad (neck >= 10 um)
CB_MIN_HALF = 0.020    # fab: minimum centerbox top half-width (top >= 40 um square)
STATIC_CLEAR = (0.009, 0.025)   # pad edges never closer than 9 um to static bodies (16-um ramp)


class GeomSpec:
    """Everything that defines the designable geometry: the two pads' cap
    and neck footprints, the centerbox +x edges (top/base, as (M,2) point
    curves over y), and the two trench centrelines (mm).  from_cad() gives
    the as-fabricated init; deformed(W, a) gives the geometry reached by a
    design vector (for periodic remeshing)."""

    SGRID = np.linspace(-0.4, 1.4, 721)      # s grid for the shift functions

    def __init__(self, cap_OUT, cap_IN, neck_OUT, neck_IN, cb_top, cb_base,
                 clA, clB, sigA_um=20.0, sigB_um=0.0, generation=0,
                 shiftA=None, shiftB=None, floor=None):
        self.floor = floor                     # z=0 ground-plane region (None = CAD face 6)
        self.shiftA = np.zeros_like(self.SGRID) if shiftA is None else np.asarray(shiftA, float)
        self.shiftB = np.zeros_like(self.SGRID) if shiftB is None else np.asarray(shiftB, float)
        self.cap_OUT, self.cap_IN = cap_OUT, cap_IN
        self.neck_OUT, self.neck_IN = neck_OUT, neck_IN
        self.cb_top = np.asarray(cb_top, float)
        self.cb_base = np.asarray(cb_base, float)
        self.clA = np.asarray(clA, float)
        self.clB = np.asarray(clB, float)
        self.sigA_um, self.sigB_um = float(sigA_um), float(sigB_um)
        self.generation = int(generation)

    @classmethod
    def from_cad(cls, cad):
        cap_OUT = _clean_poly(_wkt.loads(cad['cap_OUT']))
        cap_IN = _clean_poly(_wkt.loads(cad['cap_IN']))
        neck_OUT = _clean_poly(_wkt.loads(cad['neck_comsol_OUT']))
        neck_IN = _clean_poly(_wkt.loads(cad['neck_comsol_IN']))
        yt = np.linspace(-CB_T, CB_T, 65)
        cb_top = np.column_stack([np.full(65, CB_T), yt])
        yb = np.linspace(-CB_B, CB_B, 81)
        cb_base = np.column_stack([np.full(81, CB_B), yb])
        A_in = np.array([[100, -61], [100, 10.7], [231.1, 110.9], [290, 169.8]])
        A_out = np.array([[110, -68.7], [110, 5.7], [237.7, 103.4], [290, 155.6]])
        cl = 0.5 * (A_in + A_out)
        cl[0] = [105, -68.7]
        cl[-1] = [293.55, 166.25]
        clB = np.array([[45.0, -33.1], [45.0, 33.1]])
        return cls(cap_OUT, cap_IN, neck_OUT, neck_IN, cb_top, cb_base,
                   cl * UM, clB * UM, sigA_um=20.0, sigB_um=0.0, generation=0)

    def to_npz(self, path):
        np.savez(path, cap_OUT=self.cap_OUT.wkt, cap_IN=self.cap_IN.wkt,
                 neck_OUT=self.neck_OUT.wkt, neck_IN=self.neck_IN.wkt,
                 cb_top=self.cb_top, cb_base=self.cb_base, clA=self.clA, clB=self.clB,
                 sigA_um=self.sigA_um, sigB_um=self.sigB_um, generation=self.generation,
                 shiftA=self.shiftA, shiftB=self.shiftB,
                 floor=(self.floor.wkt if self.floor is not None else ''))

    @classmethod
    def from_npz(cls, path):
        z = np.load(path, allow_pickle=True)
        return cls(_wkt.loads(str(z['cap_OUT'])), _wkt.loads(str(z['cap_IN'])),
                   _wkt.loads(str(z['neck_OUT'])), _wkt.loads(str(z['neck_IN'])),
                   z['cb_top'], z['cb_base'], z['clA'], z['clB'],
                   float(z['sigA_um']), float(z['sigB_um']), int(z['generation']),
                   z['shiftA'] if 'shiftA' in z.files else None,
                   z['shiftB'] if 'shiftB' in z.files else None,
                   _wkt.loads(str(z['floor'])) if ('floor' in z.files and str(z['floor'])) else None)


def ray_width(poly, p, direction, tmax=0.3):
    """Distance from p along `direction` to the first crossing of poly's
    boundary (inf if none within tmax).  p is meant to lie ON/inside poly."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    seg = LineString([tuple(p + 1e-6 * d), tuple(p + tmax * d)])
    hit = seg.intersection(poly.exterior)
    if hit.is_empty:
        return np.inf
    pts = [hit] if hit.geom_type == 'Point' else list(getattr(hit, 'geoms', [hit]))
    return min(np.hypot(g.x - p[0], g.y - p[1]) for g in pts if g.geom_type == 'Point') if pts else np.inf


def lipschitz_envelope(w, x, L):
    """Largest function <= w with |dw/dx| <= L (two-pass min envelope)."""
    w = np.array(w, float)
    for i in range(1, len(w)):
        w[i] = min(w[i], w[i - 1] + L * (x[i] - x[i - 1]))
    for i in range(len(w) - 2, -1, -1):
        w[i] = min(w[i], w[i + 1] + L * (x[i + 1] - x[i]))
    return w


def _deform_ring(W, a, coords, is_cb=False, spacing=1e-3):
    P = resample(np.asarray(coords), spacing)
    Phi = W.phi_at(P, np.full(len(P), is_cb))
    return P + (Phi @ a)[:, :2]


def _deform_poly(W, a, poly):
    ext = _deform_ring(W, a, poly.exterior.coords)
    ints = [_deform_ring(W, a, r.coords) for r in poly.interiors]
    return Polygon(ext, ints).buffer(0).simplify(5e-5, preserve_topology=True).buffer(0)


def _snap_to_offsets(coords, C, offsets, band=3.0e-3, s_range=None):
    """Snap polyline vertices lying near |offset| of the dense centreline C
    (K,2) onto the exact offset curves along C's LOCAL normal.  offsets: list
    of signed nominal distances (mm).  Vertices farther than `band` from any
    nominal offset, or whose foot lies outside s_range, are untouched."""
    P = np.asarray(coords, float).copy()
    tang = np.gradient(C, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    tree = cKDTree(C)
    dist, idx = tree.query(P[:, :2])
    rel = P[:, :2] - C[idx]
    dsig = (rel * nrm[idx]).sum(1)
    along = (rel * tang[idx]).sum(1)
    inside = (idx > 0) & (idx < len(C) - 1)
    if s_range is not None:
        inside &= (idx >= s_range[0]) & (idx <= s_range[1])
    for off in offsets:
        m = inside & (np.abs(dsig - off) < band) & (np.abs(along) < 2e-3)
        if _SNAP_DEBUG and m.any():
            print(f'    snap off={off*1e3:+.1f}: {int(m.sum())} verts, dsig before '
                  f'{dsig[m].min()*1e3:.2f}..{dsig[m].max()*1e3:.2f} um', flush=True)
        P[m, :2] = C[idx[m]] + off * nrm[idx[m]]
    return P


_SNAP_DEBUG = False


def _snap_poly(poly, C, offsets, s_range=None):
    ext = _snap_to_offsets(np.asarray(poly.exterior.coords), C, offsets, s_range=s_range)
    ints = [_snap_to_offsets(np.asarray(r.coords), C, offsets, s_range=s_range) for r in poly.interiors]
    return Polygon(ext, ints).buffer(0)


def centerbox_mesh_curved(cb_top, cb_base, h):
    """Quarter centerbox with (possibly curved) +x edges: top, wall, bottom."""
    top_poly = Polygon(np.vstack([[0, 0], cb_top])).buffer(0)
    bot_poly = Polygon(np.vstack([[0, 0], cb_base])).buffer(0)
    top = mesh_polygon_exact(top_poly, h, z=Z_TOP, h_bnd=0.6 * h)
    bottom = mesh_polygon_exact(bot_poly, h, z=0.0, h_bnd=0.6 * h)
    n = max(4, int(np.ceil(2 * CB_B / h)))
    yt = np.linspace(cb_top[0, 1], cb_top[-1, 1], n + 1)
    L = np.column_stack([np.interp(yt, cb_top[:, 1], cb_top[:, 0]), yt, np.full(n + 1, Z_TOP)])
    yb = yt * (cb_base[-1, 1] / cb_top[-1, 1])
    R = np.column_stack([np.interp(yb, cb_base[:, 1], cb_base[:, 0]), yb, np.zeros(n + 1)])
    wall = patch(L, R, max(2, int(np.ceil(0.031 / h))))
    return dict(top=top, wall=wall, bottom=bottom)


# ----------------------------------------------------------- boundaries
class Chart:
    """(s, d, m) chart on a smoothed centreline; s in [0,1] over the
    designable range, d signed (+ = left of the direction of travel)."""

    def __init__(self, verts_um, sigma_um=20.0, s0_um=None, s1_um=None,
                 spacing_um=0.5):
        P = np.asarray(verts_um, float) * UM
        if sigma_um > 0:
            # extend both ends linearly by 4 sigma so the smoothing does not
            # pull the end points inward; cut back afterwards
            ext = 4.0 * sigma_um * UM
            t0 = P[0] - P[1]
            t0 /= np.linalg.norm(t0)
            t1 = P[-1] - P[-2]
            t1 /= np.linalg.norm(t1)
            Pp = np.vstack([P[0] + ext * t0, P, P[-1] + ext * t1])
            dense = resample(Pp, spacing_um * UM)
            sig = sigma_um / spacing_um
            sm = np.stack([gaussian_filter1d(dense[:, k], sig, mode='nearest')
                           for k in range(2)], axis=1)
            n_cut = int(round(ext / (spacing_um * UM)))
            sm = sm[n_cut:len(sm) - n_cut]
        else:
            dense = resample(P, spacing_um * UM)
            sm = dense
        seg = np.linalg.norm(np.diff(sm, axis=0), axis=1)
        arc = np.concatenate([[0], np.cumsum(seg)])
        self.P = sm
        # deviation of the smoothed chart from the true (raw) centreline:
        # the rigid zone is widened by it so the pad edges stay rigid
        raw = dense[n_cut:len(dense) - n_cut] if sigma_um > 0 else dense
        raw = raw[:len(sm)] if len(raw) >= len(sm) else np.vstack([raw, np.repeat(raw[-1:], len(sm) - len(raw), 0)])
        self.dev = np.linalg.norm(raw - sm, axis=1)
        self.P_raw = raw
        self.arc = arc
        self.L = arc[-1]
        tang = np.gradient(sm, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        self.n = np.stack([-tang[:, 1], tang[:, 0]], axis=1)  # left normal
        self.tree = cKDTree(sm)
        self.a0 = 0.0 if s0_um is None else s0_um * UM
        self.a1 = self.L if s1_um is None else self.L - s1_um * UM

    def project(self, xy):
        """s (normalised, extrapolated linearly beyond the polyline ends by
        the true along-distance), signed d, and the unit normal."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        _, idx = self.tree.query(xy)
        rel = xy - self.P[idx]
        d = (rel * self.n[idx]).sum(1)
        tang = np.stack([self.n[idx][:, 1], -self.n[idx][:, 0]], axis=1)  # along
        along = (rel * tang).sum(1)
        arc = self.arc[idx].copy()
        first = idx == 0
        last = idx == len(self.P) - 1
        arc[first] += np.minimum(along[first], 0.0)
        arc[last] += np.maximum(along[last], 0.0)
        s = (arc - self.a0) / (self.a1 - self.a0)
        self._last_dev = self.dev[idx]
        return s, d, self.n[idx]

    def point_raw(self, s, d=0.0):
        """Point on the RAW (unsmoothed) centreline at normalised s, offset
        d along the smoothed normal."""
        a = self.a0 + s * (self.a1 - self.a0)
        i = int(np.clip(np.searchsorted(self.arc, a), 1, len(self.arc) - 1))
        t = (a - self.arc[i - 1]) / max(self.arc[i] - self.arc[i - 1], 1e-30)
        p = self.P_raw[i - 1] * (1 - t) + self.P_raw[i] * t
        nn = self.n[i - 1] * (1 - t) + self.n[i] * t
        nn /= np.linalg.norm(nn)
        return p + d * nn

    def point(self, s, d=0.0):
        a = self.a0 + s * (self.a1 - self.a0)
        i = np.clip(np.searchsorted(self.arc, a), 1, len(self.arc) - 1)
        t = (a - self.arc[i - 1]) / max(self.arc[i] - self.arc[i - 1], 1e-30)
        p = self.P[i - 1] * (1 - t) + self.P[i] * t
        nn = self.n[i - 1] * (1 - t) + self.n[i] * t
        nn /= np.linalg.norm(nn)
        return p + d * nn


def spline_basis_deriv(n_knots, n_eval_s, anchored=None):
    if anchored is None:
        anchored = ANCHOR_ENDS
    """d/ds of the same basis (per unit normalised s)."""
    k = 3
    n_basis = n_knots + 2
    t = np.concatenate([np.zeros(k), np.linspace(0, 1, n_basis - k + 1),
                        np.ones(k)])
    s = np.asarray(n_eval_s, float)
    eps = 1e-6
    sc = np.clip(s, eps, 1 - eps)
    Bp = BSpline.design_matrix(sc + eps, t, k).toarray()
    Bm = BSpline.design_matrix(sc - eps, t, k).toarray()
    B = (Bp - Bm) / (2 * eps)
    B[(s < 0) | (s > 1)] = 0.0
    if anchored:
        return B[:, 1:-1]
    return B


ANCHOR_ENDS = True     # True: drop the two end functions (zero ends)


def spline_basis_deriv2(n_knots, n_eval_s, anchored=None):
    """d2/ds2 of the basis (per unit normalised s), central differences."""
    if anchored is None:
        anchored = ANCHOR_ENDS
    s = np.asarray(n_eval_s, float)
    eps = 2e-4
    sc = np.clip(s, eps, 1 - eps)
    Bp, _ = spline_basis(n_knots, sc + eps, anchored=anchored)
    B0, _ = spline_basis(n_knots, sc, anchored=anchored)
    Bm, _ = spline_basis(n_knots, sc - eps, anchored=anchored)
    return (Bp - 2 * B0 + Bm) / (eps * eps)


def spline_basis(n_knots, n_eval_s, anchored=None):
    """Clamped cubic B-spline basis on [0,1].  anchored=True drops the two
    end functions (zero at both ends, n_knots values); anchored=False keeps
    all n_knots+2 functions (free ends) and evaluates the end value beyond
    [0,1] (the field's s-taper provides the decay there).
    Returns (B (S, n), greville (n,))."""
    if anchored is None:
        anchored = ANCHOR_ENDS
    k = 3
    n_basis = n_knots + 2
    t = np.concatenate([np.zeros(k), np.linspace(0, 1, n_basis - k + 1),
                        np.ones(k)])
    s = np.asarray(n_eval_s, float)
    B = BSpline.design_matrix(np.clip(s, 0, 1), t, k).toarray()
    grev = np.array([t[i + 1:i + k + 1].mean() for i in range(n_basis)])
    if anchored:
        B[(s < 0) | (s > 1)] = 0.0
        return B[:, 1:-1], grev[1:-1]
    return B, grev


def psi_taper(d, w, d_r=D_RIGID):
    """1 for |d| <= d_r, linear to 0 at |d| = w (w > d_r), 0 beyond.
    d_r may be an array (s-dependent rigid width near the trench ends)."""
    ad = np.abs(d)
    d_r = np.asarray(d_r, float)
    w = np.maximum(w, d_r + 1e-6)
    return np.clip((w - ad) / (w - d_r), 0.0, 1.0) * (ad > d_r) + (ad <= d_r)


def rigid_width(w, taper_min=0.008, d_min=0.004):
    """Rigid half-width as a function of the available width w: the full
    D_RIGID where the pad is wide, shrinking near the trench ends so the
    taper keeps at least taper_min of room (no step in the field)."""
    return np.clip(w - taper_min, d_min, D_RIGID)


# ------------------------------------------------------------ the model
class RichWedge:
    """Init mesh + deformation basis.  build(level) once; tris(a) per eval."""

    def __init__(self, h_pad, comsol_npz, n_knots_A=22, n_knots_B=10,
                 w_out=0.045, w_in_A=0.026, w_in_B=0.024, h_cb=None,
                 h_floor=None, cb_shrink=0.008, verbose=True,
                 floor=False, anchored=False, ext_um=20.0, spec=None, metal='m2'):
        """metal='m2': pad caps+skirts+sloped undersides+z=0 bottoms are metal,
        floor only if floor=True (the campaigns up to rm6).
        metal='m3' (metallization_correction.png, 2026-09-13): the z=0
        ground plane between the bodies (COMSOL face 6) IS metallized and is
        meshed (it follows the moved pads across remesh generations); the
        underhangs (sloped undersides), the electrode bottoms and all body
        bottoms at z=0 are unmetallized dielectric and are NOT meshed."""
        t0 = time.time()
        self.metal = str(metal)
        if self.metal == 'm3':
            floor = True
        global ANCHOR_ENDS
        ANCHOR_ENDS = bool(anchored)
        self.anchored = bool(anchored)
        self.ext = float(ext_um) * UM
        self.with_floor = bool(floor)
        self.h = h_pad
        self.comsol_npz = comsol_npz
        self.opts = dict(n_knots_A=n_knots_A, n_knots_B=n_knots_B, w_out=w_out,
                         w_in_A=w_in_A, w_in_B=w_in_B, h_cb=h_cb, h_floor=h_floor,
                         cb_shrink=cb_shrink, floor=floor, anchored=anchored, ext_um=ext_um,
                         metal=metal)
        self.cad = extract_cad()
        self.spec = spec if spec is not None else GeomSpec.from_cad(self.cad)
        cap_OUT, cap_IN = self.spec.cap_OUT, self.spec.cap_IN
        W0 = Polygon([(0, 0), (1.5, -1.5), (1.5, 1.5)])
        floor = (self.spec.floor if self.spec.floor is not None
                 else _clean_poly(_wkt.loads(self.cad['floor'])).intersection(W0).buffer(0))
        self.floor_poly = floor
        self.cap = dict(OUT=cap_OUT, IN=cap_IN)

        parts, fam, cpy, tag = [], [], [], []

        def add(T, f, c, t):
            if len(T):
                parts.append(T)
                fam.append(np.full(len(T), FAMILIES.index(f)))
                cpy.append(np.full(len(T), c))
                tag.append(np.full(len(T), t))

        # ---- designable pads
        for nm, cap, neck in (('OUT', cap_OUT, self.spec.neck_OUT),
                              ('IN', cap_IN, self.spec.neck_IN)):
            pm = pad_mesh(cap, h_pad, nm, neck=neck)
            self.__dict__[f'neck_{nm}'] = pm['neck']
            keys = ('top', 'skirt') if self.metal == 'm3' else ('top', 'skirt', 'under', 'bottom')
            for key in keys:
                add(pm[key], nm, 0, f'{nm}_{key}')
        # ---- centerbox quarter (grounded)
        cb = centerbox_mesh_curved(self.spec.cb_top, self.spec.cb_base, h_cb or 0.7 * h_pad)
        for key in (('top', 'wall') if self.metal == 'm3' else ('top', 'wall', 'bottom')):
            add(cb[key], 'GND', 0, f'CB_{key}')
        # ---- floor (face 6): the z=0 ground plane between the bodies.
        # m2: omitted unless floor=True; m3: always meshed (metallized ground)
        if self.with_floor:
            fl = floor.intersection(W0).buffer(0)
            add(graded_mesh(fl, h_floor or 1.2 * h_pad, 0.0), 'GND', 0, 'FLOOR')
        # ---- COMSOL static parts
        z = np.load(comsol_npz, allow_pickle=True)
        V, T, ent, grp = z['V'], z['T'], z['ent'], z['group']
        tri = V[T]
        drop = np.zeros(len(tri), bool)
        for g in np.unique(grp):
            if g.startswith('OUTER') or g.startswith('INNER'):
                drop |= (grp == g)
        drop |= (grp == 'FLOOR') & (np.isin(ent, list(CB_FACES) + [FLOOR_FACE]))
        # bare faces are already absent from the COMSOL surface? No: the
        # M2 model keeps the neck faces as geometry (Zero Charge).  Drop
        # them: faces listed as 'bare' in the faces json.
        fj = json.load(open(os.path.join(
            DC, 'validation_data/texladder/texLadder2_richBareWall_faces.json')))
        drop |= np.isin(ent, fj['bare'])
        if self.metal == 'm3':
            # body bottoms at z=0 (downward faces on the substrate) are not metal
            _n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            _nz = _n[:, 2] / np.maximum(np.linalg.norm(_n, axis=1), 1e-30)
            drop |= (_nz < -0.99) & (tri[:, :, 2].max(1) < 1e-9)
        n_static = 0
        for g in np.unique(grp):
            m = (grp == g) & ~drop
            if not m.any():
                continue
            f, c = GROUP_FAMILY[g]
            Tc = clip_wedge(tri[m])
            if len(Tc):
                add(Tc, f, c, f'S_{g}')
                n_static += len(Tc)
        # sanity: OUTER/INNER copies other than px must contribute nothing
        for g in np.unique(grp):
            if (g.startswith('OUTER') or g.startswith('INNER')) and \
                    not g.endswith('px'):
                Tc = clip_wedge(tri[grp == g])
                assert tri_areas(Tc).sum() < 1e-9 if len(Tc) else True, g

        self.tris0 = np.concatenate(parts)
        self.family = np.concatenate(fam)
        self.copy = np.concatenate(cpy)
        self.tag = np.concatenate(tag)
        self.N = len(self.tris0)
        if verbose:
            _log(f'init mesh N={self.N} (static COMSOL {n_static}) '
                 f'in {time.time()-t0:.1f}s')

        # ---- charts and deformation basis
        self.n_knots = (n_knots_A, n_knots_B)
        self.w = dict(out=w_out, in_A=w_in_A, in_B=w_in_B)
        self.cb_shrink = float(cb_shrink)
        self._build_field()

    # ------------------------------------------------------------------
    def _build_field(self):
        cap_OUT, cap_IN = self.cap['OUT'], self.cap['IN']
        sp = self.spec
        # charts on the (current) trench centrelines
        cad0 = GeomSpec.from_cad(self.cad)
        self.chartA = Chart(cad0.clA / UM, sigma_um=cad0.sigA_um, s0_um=0.0, s1_um=0.0)
        self.chartB = Chart(cad0.clB / UM, sigma_um=cad0.sigB_um, s0_um=0.0, s1_um=0.0)
        self.anchored_A = self.anchored
        self.anchored_B = True                # B ends anchored (corner/notch clearance)
        # B chart: left normal of a +y line is -x; +dB_in = toward IN (+x)
        nB0 = self.chartB.n.mean(axis=0)
        self.signB = -1.0 if nB0[0] < 0 else 1.0
        # ---- static-body clearance: densified outline of the static tops
        st = np.char.startswith(self.tag.astype(str), 'S_')
        Ts = self.tris0[st]
        nrm = np.cross(Ts[:, 1] - Ts[:, 0], Ts[:, 2] - Ts[:, 0])
        nz = nrm[:, 2] / np.clip(np.linalg.norm(nrm, axis=1), 1e-30, None)
        zc = Ts[:, :, 2].mean(1)
        tops = Ts[(nz > 0.99) & (zc > 0.024)]
        polys = unary_union([Polygon(t[:, :2]) for t in tops]).buffer(1e-6).buffer(-1e-6)
        pts = []
        for g in getattr(polys, 'geoms', [polys]):
            for ring in [g.exterior] + list(g.interiors):
                pts.append(resample(np.asarray(ring.coords), 1e-3))
        self._static_tree = cKDTree(np.concatenate(pts))
        # ---- pad-side widths along A and the physical width limits
        clA_line = LineString(np.array([self.chartA.point_raw(s_, float(self.shiftA_at(s_)))
                                        for s_ in np.linspace(-0.02, 1.02, 220)]))
        clB_line = LineString(np.array([self.chartB.point_raw(s_, -self.signB * float(self.shiftB_at(s_)))
                                        for s_ in np.linspace(0, 1, 60)]))
        other_IN = cap_IN.exterior.difference(clA_line.buffer(8.0e-3))
        other_OUT = cap_OUT.exterior.difference(clA_line.buffer(8.0e-3))
        ss = np.linspace(0, 1, 200)
        wIN = np.empty_like(ss)
        wOUT = np.empty_like(ss)
        widIN = np.empty_like(ss)
        widOUT = np.empty_like(ss)
        rayIN = np.empty_like(ss)
        statA = np.empty_like(ss)
        c0, c1 = STATIC_CLEAR
        for i, s_ in enumerate(ss):
            sh = float(self.shiftA_at(s_))
            pin = self.chartA.point_raw(s_, sh + 0.5 * G)
            pout = self.chartA.point_raw(s_, sh - 0.5 * G)
            q_in = Point(pin)
            q_out = Point(pout)
            dsi, _ = self._static_tree.query(pin)
            dso, _ = self._static_tree.query(pout)
            statA[i] = np.clip((min(dsi, dso) - c0) / (c1 - c0), 0.0, 1.0)
            widIN[i] = other_IN.distance(q_in)
            widOUT[i] = other_OUT.distance(q_out)
            # IN strip shared with boundary B's taper: each side gets half
            # of the gap between the two trench centrelines (continuous)
            rayIN[i] = clB_line.distance(q_in) - 0.5 * G
            wIN[i] = min(self.w['in_A'], 0.5 * G + widIN[i] - 0.003, 0.5 * G + 0.5 * rayIN[i])
            wOUT[i] = min(self.w['out'], 0.5 * G + widOUT[i] - 0.003)
        self.rayA_in = rayIN
        wIN = lipschitz_envelope(wIN, ss * (self.chartA.a1 - self.chartA.a0), 0.5)
        wOUT = lipschitz_envelope(wOUT, ss * (self.chartA.a1 - self.chartA.a0), 0.5)
        if not self.anchored:            # free ends: the corners may move
            wIN = np.maximum(wIN, 0.0135)   # rigid 5.5 + taper 8 -> 6 um cap
            wOUT = np.maximum(wOUT, 0.0135)
        self.wA_s = ss
        self.wA_in = wIN
        self.wA_out = wOUT
        self.statA = statA
        self.widA_in = widIN
        self.widA_out = widOUT
        # ---- B: IN width beyond the B edge and the centerbox top half-width
        clB_line = LineString(sp.clB)
        other_IN_B = cap_IN.exterior.difference(clB_line.buffer(8.0e-3))
        cbo = np.argsort(sp.cb_top[:, 1])
        self._cbx_y, self._cbx_x = sp.cb_top[cbo, 1], sp.cb_top[cbo, 0]
        widINB = np.empty_like(ss)
        xtop = np.empty_like(ss)
        wBin = np.empty_like(ss)
        statB = np.empty_like(ss)
        for i, s_ in enumerate(ss):
            shb = float(self.shiftB_at(s_))
            p = self.chartB.point_raw(s_, self.signB * shb)
            pin = self.chartB.point_raw(s_, self.signB * (shb + 0.5 * G))   # IN cap edge point
            q = Point(pin)
            dsi, _ = self._static_tree.query(pin)
            statB[i] = np.clip((dsi - c0) / (c1 - c0), 0.0, 1.0)
            widINB[i] = other_IN_B.distance(q)
            ray = clA_line.distance(q) - 0.5 * G
            wBin[i] = min(self.w['in_B'], 0.5 * G + 0.5 * ray)
            xtop[i] = float(np.interp(p[1], self._cbx_y, self._cbx_x))
        widINB = lipschitz_envelope(widINB, ss * (self.chartB.a1 - self.chartB.a0), 1.0)
        wBin = lipschitz_envelope(wBin, ss * (self.chartB.a1 - self.chartB.a0), 0.5)
        self.widB_in = widINB
        self.wB_in = wBin
        self.statB = statB
        self.xB_top = xtop
        _log(f'A widths: IN side {wIN.min()*1e3:.1f}..{wIN.max()*1e3:.1f} um, '
             f'OUT side {wOUT.min()*1e3:.1f}..{wOUT.max()*1e3:.1f} um; IN cap width '
             f'{widIN.min()*1e3:.1f}..{widIN.max()*1e3:.1f} um (A side), '
             f'{widINB.min()*1e3:.1f}..{widINB.max()*1e3:.1f} um (B side); centerbox top '
             f'half-width {xtop.min()*1e3:.1f}..{xtop.max()*1e3:.1f} um')

        # movable vertex sets
        mov_tags = {'OUT_top', 'OUT_skirt', 'OUT_under', 'OUT_bottom',
                    'IN_top', 'IN_skirt', 'IN_under', 'IN_bottom',
                    'CB_top', 'CB_wall', 'CB_bottom', 'FLOOR'}
        self.movable = np.isin(self.tag, list(mov_tags))
        Vm = self.tris0[self.movable].reshape(-1, 3)
        tagv = np.repeat(self.tag[self.movable], 3)
        is_cb = np.char.startswith(tagv.astype(str), 'CB')
        nA, nB = self.n_knots
        _, self.grevA = spline_basis(nA, np.zeros(1), anchored=self.anchored_A)
        _, self.grevB = spline_basis(nB, np.zeros(1), anchored=self.anchored_B)
        Phi = self.phi_at(Vm[:, :2], is_cb)
        self.nA_b = nA + (0 if self.anchored_A else 2)
        self.nB_b = nB + (0 if self.anchored_B else 2)
        self.Phi = Phi
        self.n_par = self.nA_b + self.nB_b
        # per-knot displacement bounds from the taper capacity
        self.bounds = self._knot_bounds()

    def _knot_bounds(self):
        nA, nB = self.n_knots
        nAb, nBb = self.nA_b, self.nB_b
        lo = np.zeros(nAb + nBb)
        hi = np.zeros(nAb + nBb)
        ss = np.linspace(0, 1, 400)
        BA, _ = spline_basis(nA, ss, anchored=self.anchored_A)
        for k in range(nAb):
            sup = BA[:, k] > 0.3 * BA[:, k].max()
            w_in = np.interp(ss[sup], self.wA_s, self.wA_in)
            w_out = np.interp(ss[sup], self.wA_s, self.wA_out)
            cap_in = np.maximum(w_in - rigid_width(w_in), 0.0)
            cap_out = np.maximum(w_out - rigid_width(w_out), 0.0)
            hi[k] = 0.75 * cap_in.min()      # + = toward IN (IN shrinks)
            lo[k] = -min(0.75 * cap_out.min(), 0.015)
        for k in range(nBb):
            hi[nAb + k] = 0.75 * (self.w['in_B'] - D_RIGID)
            lo[nAb + k] = -self.cb_shrink
        return lo, hi

    # ------------------------------------------------------------------
    def shiftA_at(self, s):
        return np.interp(s, GeomSpec.SGRID, self.spec.shiftA)

    def shiftB_at(self, s):
        return np.interp(s, GeomSpec.SGRID, self.spec.shiftB)

    def _ps(self, s, L, anchored):
        if anchored:
            return ((s >= 0) & (s <= 1)) * 1.0
        over = np.maximum(np.maximum(-s, s - 1.0), 0.0) * L
        return np.clip(1.0 - over / self.ext, 0.0, 1.0)

    def phi_at(self, xy, is_cb):
        """Displacement basis (P,3,n_par) at arbitrary 2D points.  The
        charts are the as-fabricated trench centrelines; the current
        trench sits at d = shift(s) (accumulated over remesh generations),
        so all rigid/taper tests use d' = d - shift(s).  Field A moves
        along the chart normal; field B along +x, summed over the four
        rotated images for the centerbox."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        is_cb = np.asarray(is_cb, bool).reshape(-1)
        nA, nB = self.n_knots
        nAb = nA + (0 if self.anchored_A else 2)
        nBb = nB + (0 if self.anchored_B else 2)
        Phi = np.zeros((len(xy), 3, nAb + nBb))
        ss, wIN, wOUT = self.wA_s, self.wA_in, self.wA_out
        # --- field A
        s, d, nrm = self.chartA.project(xy)
        LA = self.chartA.a1 - self.chartA.a0
        ps = self._ps(s, LA, self.anchored_A)
        sc = np.clip(s, 0, 1)
        psi_st = np.interp(sc, ss, self.statA)        # clearance: function of s only
        dp = d - self.shiftA_at(s)
        w_side = np.where(dp >= 0, np.interp(sc, ss, wIN), np.interp(sc, ss, wOUT))
        d_r = rigid_width(w_side)
        psi = psi_taper(dp, w_side, d_r) * ps * psi_st
        psi = np.where(is_cb, 0.0, psi)
        BA, _ = spline_basis(nA, s, anchored=self.anchored_A)
        # first-order exact offset of the moved centreline: a point at signed
        # offset d along the normal also slides along the tangent by -d*delta'
        dBA = spline_basis_deriv(nA, s, anchored=self.anchored_A) / LA
        tng = np.stack([nrm[:, 1], -nrm[:, 0]], axis=1)          # n = left normal of t
        PA = BA * psi[:, None]
        PT = -(np.clip(dp, -D_RIGID, D_RIGID) * psi)[:, None] * dBA
        Phi[:, 0, :nAb] = PA * nrm[:, 0:1] + PT * tng[:, 0:1]
        Phi[:, 1, :nAb] = PA * nrm[:, 1:2] + PT * tng[:, 1:2]

        # --- field B
        def phiB(xyq, is_cb_q):
            sB, dB, _ = self.chartB.project(xyq)
            LB = self.chartB.a1 - self.chartB.a0
            psB = self._ps(sB, LB, self.anchored_B)
            d_in = self.signB * dB - self.shiftB_at(sB)      # + = toward IN, from the current trench
            wB = np.interp(np.clip(sB, 0, 1), self.wA_s, self.wB_in)
            # non-centerbox points on BOTH sides of the trench (IN cap, the
            # z=0 ground plane in the base gap and under IN's overhang) move
            # rigidly within D_RIGID of the current trench and taper beyond
            psi_in = psi_taper(np.abs(d_in), wB)
            x = xyq[:, 0]
            x_edge = CB_T + self.shiftB_at(sB)                 # current centerbox top edge
            x0 = CB_TAPER_X[0]
            psi_cb = np.clip((x - x0) / np.maximum(x_edge - 0.002 - x0, 0.004), 0, 1)
            pst = np.interp(np.clip(sB, 0, 1), self.wA_s, self.statB)
            # corner fade: no B motion within CB_FADE of the centerbox corners
            # (|y| = CB_T), so the rotated-image sum cannot open/close the
            # trench near the corners where the IN edge cannot follow
            # the adjacent (+/-y) faces are the +x face rotated: at coordinate
            # x' the +y face sits at y = x_e(-x'), the -y face at y = -x_e(x'),
            # x_e(t) = current +x top-edge profile (so the fade follows the
            # faces as the centerbox shrinks instead of the as-built CB_T)
            xe_p = np.interp(-xyq[:, 0], self._cbx_y, self._cbx_x)
            xe_m = np.interp(xyq[:, 0], self._cbx_y, self._cbx_x)
            hw = np.where(xyq[:, 1] >= 0, xe_p, xe_m)
            gfade = np.clip((hw - np.abs(xyq[:, 1])) / CB_FADE, 0.0, 1.0)
            pB = np.where(is_cb_q, psi_cb * pst, psi_in * pst) * psB * gfade
            BB, _ = spline_basis(nB, sB, anchored=self.anchored_B)
            dBB = spline_basis_deriv(nB, sB, anchored=self.anchored_B) / LB
            Bx = BB * pB[:, None]                          # along +x (= m)
            By = -(np.clip(d_in, -D_RIGID, D_RIGID) * pB)[:, None] * dBB   # tangent slide (+y)
            return Bx, By
        Rq = [rot_z(q)[:2, :2] for q in range(4)]
        for q in range(4):
            xyq = xy @ Rq[q]
            Bx, By = phiB(xyq, is_cb)
            R = Rq[q]
            Phi[:, 0, nAb:nAb + nBb] += Bx * R[0, 0] + By * R[0, 1]
            Phi[:, 1, nAb:nAb + nBb] += Bx * R[1, 0] + By * R[1, 1]
        return Phi

    def tris(self, a):
        a = np.asarray(a, float).reshape(-1)
        assert len(a) == self.n_par
        T = self.tris0.copy()
        Vm = T[self.movable].reshape(-1, 3)
        Vm = Vm + self.Phi @ a
        T[self.movable] = Vm.reshape(-1, 3, 3)
        return T

    def constraints(self, frac=0.5, slope_max=0.4, n_s=300):
        """Linear inequalities G a <= h keeping the displacement FUNCTION
        inside frac x the local taper capacity on both sides and its
        along-trench slope below slope_max (um per um)."""
        nA, nB = self.n_knots
        nAb, nBb = self.nA_b, self.nB_b
        G, h = [], []
        ss = np.linspace(0, 1, n_s)
        # ---- A
        BA, _ = spline_basis(nA, ss, anchored=self.anchored_A)
        dBA = spline_basis_deriv(nA, ss, anchored=self.anchored_A) / (self.chartA.a1 - self.chartA.a0)
        w_in = np.interp(ss, self.wA_s, self.wA_in)
        w_out = np.interp(ss, self.wA_s, self.wA_out)
        c_in = frac * np.maximum(w_in - rigid_width(w_in), 0.0)
        c_out = frac * np.maximum(w_out - rigid_width(w_out), 0.0)
        # physical: the IN cap must keep W_MIN_CAP (moves toward IN shrink it)
        wi = np.interp(ss, self.wA_s, self.widA_in)
        wo = np.interp(ss, self.wA_s, self.widA_out)
        c_in = np.where(wi >= W_MIN_CAP, np.minimum(c_in, wi - W_MIN_CAP), c_in)
        c_out = np.where(wo >= W_MIN_CAP, np.minimum(c_out, wo - W_MIN_CAP), c_out)
        Z = np.zeros((n_s, nBb))
        d2BA = spline_basis_deriv2(nA, ss, anchored=self.anchored_A) / (self.chartA.a1 - self.chartA.a0) ** 2
        G += [np.hstack([BA, Z]), np.hstack([-BA, Z]),
              np.hstack([dBA, Z]), np.hstack([-dBA, Z]),
              np.hstack([d2BA, Z]), np.hstack([-d2BA, Z])]
        h += [c_in, c_out, np.full(n_s, slope_max), np.full(n_s, slope_max),
              np.full(n_s, CURV_MAX), np.full(n_s, CURV_MAX)]
        # ---- B (IN side capacity, centerbox side capacity)
        BB, _ = spline_basis(nB, ss, anchored=self.anchored_B)
        dBB = spline_basis_deriv(nB, ss, anchored=self.anchored_B) / (self.chartB.a1 - self.chartB.a0)
        wBi = np.interp(ss, self.wA_s, self.wB_in)
        wib = np.interp(ss, self.wA_s, self.widB_in)
        c_inB = frac * np.maximum(wBi - rigid_width(wBi), 0.0)
        c_inB = np.where(wib >= W_MIN_CAP, np.minimum(c_inB, wib - W_MIN_CAP), c_inB)
        c_cb = np.minimum(self.cb_shrink,
                          np.maximum(np.interp(ss, self.wA_s, self.xB_top) - CB_MIN_HALF, 0.0))
        Z = np.zeros((n_s, nAb))
        d2BB = spline_basis_deriv2(nB, ss, anchored=self.anchored_B) / (self.chartB.a1 - self.chartB.a0) ** 2
        G += [np.hstack([Z, BB]), np.hstack([Z, -BB]),
              np.hstack([Z, dBB]), np.hstack([Z, -dBB]),
              np.hstack([Z, d2BB]), np.hstack([Z, -d2BB])]
        h += [c_inB, c_cb, np.full(n_s, slope_max), np.full(n_s, slope_max),
              np.full(n_s, CURV_MAX), np.full(n_s, CURV_MAX)]
        self._cap_rows = 4 * n_s + 2 * n_s      # capacity rows (A in/out, B in/cb) come first
        # ---- cumulative limits on the TOTAL displacement shift(s) + delta(s)
        # (same slope / curvature numbers as per generation, plus an
        # excursion cap S_MAX): the physical trench shape stays smooth over
        # any number of remesh generations
        sg = GeomSpec.SGRID
        for (Bk, dBk, d2Bk, Zk, fsh, Lk, left) in (
                (BA, dBA, d2BA, np.zeros((n_s, nBb)), self.spec.shiftA, self.chartA.a1 - self.chartA.a0, True),
                (BB, dBB, d2BB, np.zeros((n_s, nAb)), self.spec.shiftB, self.chartB.a1 - self.chartB.a0, False)):
            f1 = np.gradient(fsh, sg * Lk)
            f2 = np.gradient(f1, sg * Lk)
            sh0, sh1, sh2 = (np.interp(ss, sg, f) for f in (fsh, f1, f2))
            rows = [np.hstack([Bk, Zk]) if left else np.hstack([Zk, Bk]) for Bk in (Bk, -Bk, dBk, -dBk, d2Bk, -d2Bk)]
            G += rows
            h += [np.maximum(S_MAX - sh0, 0.0), np.maximum(S_MAX + sh0, 0.0),
                  np.maximum(slope_max - sh1, 0.0), np.maximum(slope_max + sh1, 0.0),
                  np.maximum(CURV_MAX - sh2, 0.0), np.maximum(CURV_MAX + sh2, 0.0)]
        # ---- per-knot box (conservative caps)
        lo, hi = self.bounds
        I = np.eye(nAb + nBb)
        G += [I, -I]
        h += [hi, -lo]
        return np.vstack(G), np.concatenate(h)

    def wall_fraction(self, a):
        """max over s of |delta(s)| / capacity(s) (1 = on a wall)."""
        G, h = self.constraints()
        n_s = 300
        blocks = [(0, n_s), (n_s, 2 * n_s), (6 * n_s, 7 * n_s), (7 * n_s, 8 * n_s)]
        val = G @ np.asarray(a, float)
        fr = 0.0
        for lo, hi in blocks:
            ok = h[lo:hi] > 1e-7
            if ok.any():
                fr = max(fr, float((val[lo:hi][ok] / h[lo:hi][ok]).max()))
        return fr

    def remesh(self, a, sig_um=20.0):
        """Fresh RichWedge of the geometry reached by design vector a, with
        new charts on the moved trench centrelines (design vector resets to 0)."""
        a = np.asarray(a, float)
        sp = self.spec
        cap_OUT = _snap_edge(_deform_poly(self, a, sp.cap_OUT))
        cap_IN = _snap_edge(_deform_poly(self, a, sp.cap_IN))
        neck_OUT = _snap_edge(_deform_poly(self, a, sp.neck_OUT))
        neck_IN = _snap_edge(_deform_poly(self, a, sp.neck_IN))
        cb_top = _deform_ring(self, a, sp.cb_top, is_cb=True, spacing=0.5e-3)
        cb_base = _deform_ring(self, a, sp.cb_base, is_cb=True, spacing=0.5e-3)
        # accumulated centreline shifts (along the CAD chart normals)
        nA, nB = self.n_knots
        sg = GeomSpec.SGRID
        BA, _ = spline_basis(nA, sg, anchored=self.anchored_A)
        BB, _ = spline_basis(nB, sg, anchored=self.anchored_B)
        LA = self.chartA.a1 - self.chartA.a0
        LB = self.chartB.a1 - self.chartB.a0
        dA = (BA @ a[:self.nA_b]) * self._ps(sg, LA, self.anchored_A)
        dB = (BB @ a[self.nA_b:]) * self._ps(sg, LB, self.anchored_B)
        shiftA = sp.shiftA + dA
        shiftB = sp.shiftB + dB
        clA = np.array([self.chartA.point_raw(s_, float(np.interp(s_, sg, shiftA))) for s_ in np.linspace(0, 1, 120)])
        clB = np.array([self.chartB.point_raw(s_, self.signB * float(np.interp(s_, sg, shiftB))) for s_ in np.linspace(0, 1, 40)])
        # geometry-preserving remesh: the field already keeps the trench an
        # exact offset (to O(slope^2)) of the moved centreline, so the
        # deformed polygons are used as they are (no cuts, no re-offsets)
        # floor: the ground plane fills whatever the moved bodies vacate
        cbf_old = Polygon(np.vstack([[0, 0], sp.cb_base])).buffer(0)
        cbf_new = Polygon(np.vstack([[0, 0], cb_base])).buffer(0)
        W0 = Polygon([(0, 0), (1.5, -1.5), (1.5, 1.5)])
        # the OLD footprints are dilated by 0.2 um before the union so that no
        # sliver holes survive between the stored floor boundary and the old
        # neck / centerbox edges (their vertex samplings differ); the NEW
        # footprints then cut the exact new boundary
        old_fp = unary_union([g.buffer(2e-4) for g in (sp.neck_OUT, sp.neck_IN, cbf_old)])
        floor = unary_union([self.floor_poly, old_fp]).buffer(0)
        floor = floor.difference(unary_union([neck_OUT, neck_IN, cbf_new])).intersection(W0).buffer(0)
        floor = floor.buffer(-1e-4).buffer(1e-4).buffer(0)     # 0.1 um opening: no pinched holes
        floor = _fill_thin_holes(floor, 5e-4)                  # no holes thinner than 1 um
        spec = GeomSpec(cap_OUT, cap_IN, neck_OUT, neck_IN, cb_top, cb_base, clA, clB,
                        sigA_um=sp.sigA_um, sigB_um=sp.sigB_um, generation=sp.generation + 1,
                        shiftA=shiftA, shiftB=shiftB, floor=floor)
        return RichWedge(self.h, self.comsol_npz, spec=spec, verbose=False, **self.opts)

    def project(self, a):
        """Euclidean projection onto the feasible polytope."""
        from scipy.optimize import minimize
        G, h = self.constraints()
        a = np.asarray(a, float)
        if np.all(G @ a <= h + 1e-12):
            return a.copy()
        cons = {'type': 'ineq', 'fun': lambda x: h - G @ x, 'jac': lambda x: -G}
        res = minimize(lambda x: 0.5 * np.sum((x - a) ** 2), a, jac=lambda x: x - a,
                       constraints=[cons], method='SLSQP',
                       options={'ftol': 1e-14, 'maxiter': 500})
        x = res.x
        # final safety clip against the box
        lo, hi = self.bounds
        return np.clip(x, lo, hi)

    def mesh_health(self, a):
        """Deformed/init area ratio of the movable panels (inversion or
        collapse shows as ratio <= 0)."""
        A0 = tri_areas(self.tris0[self.movable])
        T = self.tris(a)
        A1 = tri_areas(T[self.movable])
        n0 = np.cross(self.tris0[self.movable][:, 1] - self.tris0[self.movable][:, 0],
                      self.tris0[self.movable][:, 2] - self.tris0[self.movable][:, 0])
        n1 = np.cross(T[self.movable][:, 1] - T[self.movable][:, 0],
                      T[self.movable][:, 2] - T[self.movable][:, 0])
        sign = np.sign((n0 * n1).sum(1))
        ratio = sign * A1 / np.maximum(A0, 1e-30)
        big = A0 >= 1e-7            # ratio statistics on panels >= 0.1 um2 (boundary slivers excluded)
        rb = ratio[big] if big.any() else ratio
        out = dict(min_ratio=float(rb.min()), max_ratio=float(rb.max()),
                   n_inverted=int((ratio <= 0).sum()),
                   n_squeezed=int((rb < 0.2).sum()))
        bad = np.nonzero((ratio < 0.2) & big)[0]
        if len(bad):
            cen = T[self.movable][bad].mean(1)
            tags = self.tag[self.movable][bad]
            out['bad_examples'] = [(str(t), np.round(c * 1e3, 1).tolist())
                                   for t, c in zip(tags[:6], cen[:6])]
        return out

    def knots_xy(self):
        """Greville points of the two boundaries on their centrelines."""
        A = np.array([self.chartA.point(s, float(self.shiftA_at(s))) for s in self.grevA])
        B = np.array([self.chartB.point(s, self.signB * float(self.shiftB_at(s))) for s in self.grevB])
        return A, B

    def boundary_curves(self, a, d=0.0):
        """Centreline curves (moved) for plotting: A and B."""
        nA, nB = self.n_knots
        nAb = self.nA_b
        out = {}
        for nm, ch, coef, nk, anc in (('A', self.chartA, a[:nAb], nA, self.anchored_A),
                                      ('B', self.chartB, a[nAb:], nB, self.anchored_B)):
            ss = np.linspace(0, 1, 200)
            B, _ = spline_basis(nk, ss, anchored=anc)
            delta = B @ coef
            if nm == 'B':
                pts = np.array([ch.point(s, self.signB * float(self.shiftB_at(s))) for s in ss])
                nrm = np.tile([1.0, 0.0], (len(pts), 1))   # field B acts along +x
            else:
                pts = np.array([ch.point(s, float(self.shiftA_at(s))) for s in ss])
                _, _, nrm = ch.project(pts)
            out[nm] = pts + delta[:, None] * nrm
        return out

    def plane_check(self):
        """z=0 plane of the wedge must be tiled exactly once (250000 um2);
        also report z=30 and z=25 horizontal areas."""
        T = self.tris0
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A = 0.5 * np.linalg.norm(n, axis=1)
        nz = n[:, 2] / np.clip(2 * A, 1e-30, None)
        zc = T[:, :, 2].mean(1)
        out = {}
        for zl in (0.0, Z_SK, Z_TOP):
            m = (np.abs(nz) > 0.999) & (np.abs(zc - zl) < 1e-6)
            out[zl] = float(A[m].sum() * 1e6)
        return out

    def summary(self):
        A = tri_areas(self.tris0)
        rows = []
        for f in FAMILIES:
            m = self.family == FAMILIES.index(f)
            rows.append((f, int(m.sum()), float(A[m].sum() * 1e6)))
        return rows


if __name__ == '__main__':
    cad = extract_cad()
    W = RichWedge(h_pad=0.010, comsol_npz=os.path.join(HERE, 'm2_mesh_h6.npz'))
    for r in W.summary():
        print(r)
    print('plane areas (um2):', W.plane_check())
    from shapely import wkt as _w
    for nm in ('OUT', 'IN'):
        nk = W.__dict__[f'neck_{nm}']
        nc = _w.loads(W.cad[f'neck_comsol_{nm}'])
        sd = nk.symmetric_difference(nc)
        print(nm, 'neck vs COMSOL symdiff um2', round(sd.area * 1e6, 1),
              'bounds', np.round(sd.bounds, 4) if not sd.is_empty else '')
    print('params', W.n_par, 'bounds (um)', np.round(W.bounds[0] * 1e3, 1),
          np.round(W.bounds[1] * 1e3, 1))
    T = W.tris(np.zeros(W.n_par))
    print('max |dev| at a=0:', np.abs(T - W.tris0).max())
    a = np.zeros(W.n_par)
    a[3] = 0.008
    T = W.tris(a)
    print('moved vertices:', int((np.abs(T - W.tris0).max(axis=(1, 2)) > 1e-12).sum()))
