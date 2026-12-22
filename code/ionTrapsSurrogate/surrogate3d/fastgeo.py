"""fastgeo.py -- Stage 1 of SURROGATE_100MS.md: cached / vectorised geometry bookkeeping.

Nothing here changes any semantics.  Every object is a drop-in replacement for the one it
re-implements and the equivalence is checked by `surrogate3d/test_fastgeo.py` against
`invdes_api.LightWedge`, `geometry.sd_field`, `invdes_api.dsd_da`, `co_geom._remap_samples`,
`co_geom.CoPadWedge.new_spec`, `co_geom.push_aside` and `pad_wedge.PadWedge.constraints /
.project` on the seed and on two persisted samples.

    from surrogate3d import fastgeo as FG

    W = FG.FastWedge(podium, spec, h_pad=P.H_PAD)     # 1.9 ms instead of 116 ms
    G, h = W.constraints()                            # 15 ms instead of 118 ms (constraints_np)
    a = W.project(a_raw)                              # 10 ms instead of 180 (rows + factorisation
                                                      # built once per generation, then warm-started)
    spec2 = W.new_spec(a)                             # 1.6 ms instead of 15 ms
    D = FG.dsd_da_fast(W, dcf)                        # 2.2 ms instead of 20 ms
    sd = FG.sd_field_fast(Q0, poly)                   # 1.1 ms instead of 5.5 ms per outline

What FastWedge does NOT build (nothing in the surrogate loop or in mesh_v2.JointMeshV2 reads
them): the BEM panels (tris0/family/copy/tag/N/movable/Phi are empty, exactly as LightWedge),
`ledges`, `rib_neck`, `floor_poly`.  `neck` is a lazily built property (0.5 ms) so that the
inherited `_floor_polygon()` still works if anyone asks for it.

Deviations from the originals (all measured by test_fastgeo.py, all of them are the two places
where bit-equality is impossible or meaningless):

1. `constraints_np`'s right-hand side differs from `PadWedge.constraints`' by <= 6e-17 mm on the
   cap-width rows -- the last bit of the ray/outline intersection point, which shapely computes
   through GEOS' segment intersector and `width_rays_np` from the same formula in numpy.  Every
   constraint MATRIX row is bit-identical, as are the selected sample indices.
2. `Projector` runs OSQP at eps 1e-8 WITH polish instead of the 1e-9 + polish of PadWedge.project
   (SURROGATE_100MS proposes 1e-7 without polish; see EPS_QP below) and reuses the factorisation.
   Where the original's own clean-up converges the two answers agree to 1e-12 |a| or better.  On
   `archive_A_coupled_it084` the QP is degenerate: OSQP hits max_iter (20000) at a primal residual
   of ~3e-5 and the 100 cyclic clean-up sweeps do not converge either (they still leave ~1e-4 mm,
   and 2000 sweeps do not help), so `PadWedge.project` itself returns a non-converged, start-point
   dependent iterate there and no re-implementation can reproduce it.  On that geometry the two
   answers differ by up to 6 % of |a| (0.26 um on a 4-um step) while the new point has the same
   constraint residual and an objective |x - a|^2 within 5e-4 of the old one.  `sd_field_fast`,
   `dsd_da_fast`, `remap_fast`, `new_spec_fast`, `push_aside_fast`, the samples, the sources, the
   bounds and `phi_at` are bit-identical.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import wkt as _wkt
from shapely.affinity import rotate as _rot
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from surrogate3d import paths as P                              # noqa: F401  (sys.path + env)
from surrogate3d.paths import G as CG                           # co_geom

import rich_mesher as RM                                        # noqa: E402
from rich_mesher import HALF, REACH, UM, neck_of                # noqa: E402
import pad_wedge as PW                                          # noqa: E402
from pad_wedge import CAP_FRAC, CAP_UM, DS_UM, PadSpec, _poly_parts        # noqa: E402
from pad_param import (CB_MIN_HALF, CURV_MAX, G_MIN, SLOPE_MAX, W_MIN,     # noqa: E402
                       CBFace, Outline, static_top_polygons)

__all__ = ['static_polys', 'cad', 'seed_outlines', 'clear_caches', 'FastWedge',
           'sd_field_fast', 'dsd_da_fast', 'dz_da_fast', 'remap_fast', 'new_spec_fast',
           'push_aside_fast', 'constraints_np', 'width_rays_np', 'local_gap_np', 'Projector']

# OSQP settings of Projector.  SURROGATE_100MS stage 1 item 4 proposes eps 1e-7 without polish;
# measured on this problem (2980 x 264) that leaves the FIRST projection 1.3e-2 |a| away from
# PadWedge.project's answer (the QP is nearly flat along the active face, so a 1e-7 KKT residual
# is a 25-nm displacement), while eps 1e-8 WITH polish reproduces it to 1.6e-15 |a| and is not
# slower (polish is one extra KKT solve; it removes the work of the clean-up sweeps instead).
EPS_QP = 1e-8
POLISH_QP = True


# =============================================================== 1. static input caches
_CACHE: dict = {}


def static_polys(comsol_npz='m2_mesh_L3.npz'):
    """`pad_param.static_top_polygons(npz)` (102 ms: it re-reads the COMSOL mesh), cached by npz
    name.  The returned dict is SHARED -- copy it before mutating (FastWedge does)."""
    key = ('static', comsol_npz)
    if key not in _CACHE:
        _CACHE[key] = static_top_polygons(comsol_npz)
    return _CACHE[key]


def cad():
    """`rich_mesher.extract_cad()`, cached."""
    if 'cad' not in _CACHE:
        _CACHE['cad'] = RM.extract_cad()
    return _CACHE['cad']


def seed_outlines(comsol_npz='m2_mesh_L3.npz'):
    """The two CAD `Outline` charts (OUT, IN), cached.  They depend only on the CAD, but the key
    carries the npz name so that a different static model gets its own entry."""
    key = ('outlines', comsol_npz)
    if key not in _CACHE:
        c = cad()
        _CACHE[key] = (Outline('OUT', RM._clean_poly(_wkt.loads(c['cap_OUT']))),
                       Outline('IN', RM._clean_poly(_wkt.loads(c['cap_IN']))))
    return _CACHE[key]


def clear_caches():
    _CACHE.clear()


# =============================================================== 2. the mesh-free wedge
class FastWedge(CG.CoPadWedge):
    """co_geom.CoPadWedge without the parent __init__: only what `constraints()`, `project()`,
    `new_spec()`, `phi_at()`, `push_aside()`, `remesh()` and `mesh_v2.JointMeshV2` read.

    Equal to `invdes_api.LightWedge` (checked): samples, bounds, constraints rows, phi_at,
    new_spec, project.  `constraints`, `new_spec` and `project` are overridden by the fast
    implementations of this module; the originals stay reachable as
    `co_geom.CoPadWedge.constraints(W)` etc."""

    extra_rows = None

    def __init__(self, podium, spec, h_pad=0.006, comsol_npz='m2_mesh_L3.npz', verbose=False,
                 h_floor=None, h_cb=None):
        self.podium = podium
        self.podium_neck = podium.buffer(-REACH, join_style='mitre', mitre_limit=20.0).buffer(0)
        self.h = h_pad
        self.comsol_npz = comsol_npz
        self.opts = dict(h_pad=h_pad, comsol_npz=comsol_npz, h_floor=h_floor, h_cb=h_cb, verbose=verbose)
        self.cad = cad()
        self.spec = spec
        sp = spec
        self.out0, self.inn0 = seed_outlines(comsol_npz)
        self.cbf = CBFace(sp.cb_top)
        self.n_par = self.out0.n_knots + self.inn0.n_knots + self.cbf.n_par
        self.sl = {'OUT': slice(0, self.out0.n_knots),
                   'IN': slice(self.out0.n_knots, self.out0.n_knots + self.inn0.n_knots),
                   'CB': slice(self.out0.n_knots + self.inn0.n_knots, self.n_par)}
        self.static = dict(static_polys(comsol_npz))            # copy: the two PILLAR keys move
        self.static['PILLAR_pxpy'] = podium
        self.static['PILLAR_pxmy'] = _rot(podium, -90.0, origin=(0, 0)).buffer(0)
        self.cap = {}
        for nm, Q in (('OUT', sp.Q_OUT), ('IN', sp.Q_IN)):
            parts = _poly_parts(Polygon(Q).buffer(0))
            self.cap[nm] = max(parts, key=lambda g: g.area)
        self.cb_top_poly = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
        self.cb_base_pts = sp.cb_base()
        self.cb_base_poly = Polygon(np.vstack([[0, 0], self.cb_base_pts])).buffer(0)
        self._build_sources()                                   # self.samples, src_*
        self.bounds = self._bounds()
        # empty panel bookkeeping (LightWedge semantics)
        self.tris0 = np.zeros((0, 3, 3))
        self.family = np.zeros(0, int)
        self.copy = np.zeros(0, int)
        self.tag = np.zeros(0, dtype='<U8')
        self.N = 0
        self.movable = np.zeros(0, bool)
        self.Phi = np.zeros((0, 3, self.n_par))
        self._cache = {}                                        # width rays / gaps / rows / QP

    # ---------------------------------------------------------- lazily built odds and ends
    @property
    def neck(self):
        if 'neck' not in self.__dict__:
            self.__dict__['neck'] = {k: neck_of(v) for k, v in self.cap.items()}
        return self.__dict__['neck']

    # ---------------------------------------------------------- fast overrides
    def width_rays(self, nm):
        """(w, jhit, cosj) of PadWedge._width_rays(nm), vectorised and cached per wedge."""
        key = ('wr', nm)
        if key not in self._cache:
            S = self.samples[nm]
            self._cache[key] = width_rays_np(S['xy'], S['n'])
        return self._cache[key]

    def local_gap(self, nm):
        key = ('lg', nm)
        if key not in self._cache:
            self._cache[key] = local_gap_np(self, nm)
        return self._cache[key]

    def constraints(self):
        return constraints_np(self)

    def new_spec(self, a):
        return new_spec_fast(self, a)

    def remesh(self, a, podium=None):
        return FastWedge(podium if podium is not None else self.podium, self.new_spec(a), **self.opts)

    # ---------------------------------------------------------- projection
    @property
    def projector(self):
        """`Projector` of the current generation, built once (geometric rows + OSQP setup) and
        refreshed only in its `extra_rows` block when `W.extra_rows` is reassigned."""
        pr = self._cache.get('proj')
        if pr is None:
            Gg, hg = constraints_np(self, extra_rows=None)
            pr = Projector(Gg, hg, self.bounds)
            self._cache['proj'] = pr
            self._cache['proj_er'] = 'none-yet'
        if self._cache['proj_er'] is not self.extra_rows:
            er = self.extra_rows
            pr.update_extra_rows(*(er if er is not None else (None, None)))
            self._cache['proj_er'] = er
        return pr

    def project(self, a):
        return self.projector.project(a)


# =============================================================== 3. vectorised polygon <-> chart
def sd_field_fast(Q0, poly):
    """geometry.sd_field with shapely 2 array functions (5.5 ms -> 1.1 ms per outline)."""
    parts = _poly_parts(poly)
    poly = max(parts, key=lambda g: g.area) if parts else poly
    Q0 = np.asarray(Q0, float)
    pts = shapely.points(Q0)
    d = shapely.distance(poly.exterior, pts)
    inside = shapely.contains_xy(poly, Q0[:, 0], Q0[:, 1])
    return np.where(inside, d, -d)


# ---- GEOS linear referencing in numpy -------------------------------------------------------
# shapely's `line_locate_point` / `line_interpolate_point` are O(n_vertices) per point in GEOS
# (5 ms for 544 points on a 544-vertex ring), which is what is left of `dsd_da` and `new_spec`
# after the array API.  These two reproduce GEOS bit-for-bit (checked in test_fastgeo.py):
# `Distance::pointToSegment` + `LengthIndexOfPoint::segmentNearestMeasure` for the locate and
# `LengthLocationMap::getLocationForward` + `pointAlongSegmentByFraction` for the interpolate.
def _ring_metrics(R):
    seg = R[1:] - R[:-1]
    sl = np.sqrt(seg[:, 0] ** 2 + seg[:, 1] ** 2)
    return seg, sl, np.concatenate([[0.0], np.cumsum(sl)])


def _interp_np(R, d, sl=None, cum=None):
    """shapely.line_interpolate_point(LineString(R), d) coordinates, in numpy."""
    if sl is None:
        _, sl, cum = _ring_metrics(R)
    d = np.asarray(d, float)
    k = np.searchsorted(cum[1:], d, side='right')
    beyond = k >= len(sl)
    kk = np.minimum(k, len(sl) - 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        fr = (d - cum[kk]) / sl[kk]
    p0, p1 = R[kk], R[kk + 1]
    out = (p1 - p0) * fr[:, None] + p0
    out = np.where((fr <= 0)[:, None], p0, out)
    out = np.where((fr >= 1)[:, None], p1, out)
    out[d <= 0] = R[0]
    out[beyond] = R[-1]
    return out


def _locate_np(R, q, tree=None, k_near=8):
    """shapely.line_locate_point(LineString(R), q) for an (n,2) array q, in numpy.

    Only the segments touching the `k_near` nearest ring vertices are scanned; the guard
    `d_min < d_k - max segment length` proves that no other segment can be nearer (or equally
    near, so GEOS's first-strict-minimum tie-break is reproduced too), and the points that fail
    the guard fall back to the full scan."""
    R = np.asarray(R, float)
    q = np.asarray(q, float)
    A, B = R[:-1], R[1:]
    dx, dy = B[:, 0] - A[:, 0], B[:, 1] - A[:, 1]
    len2 = dx * dx + dy * dy
    sl = np.sqrt(len2)
    cum = np.concatenate([[0.0], np.cumsum(sl)])
    ns = len(A)
    if tree is None:
        tree = cKDTree(R[:-1])
    kk = min(k_near, ns)
    dk, vk = tree.query(q, k=kk)
    if kk == 1:
        dk, vk = dk[:, None], vk[:, None]
    cand = np.concatenate([vk, (vk - 1) % ns], axis=1)                 # segments touching them
    d_cand, r_cand = _pt_seg(q[:, None, :], A[cand], B[cand], dx[cand], dy[cand], len2[cand], sl[cand])
    d_cand = np.where(np.isnan(d_cand), np.inf, d_cand)
    dmin = d_cand.min(1)
    bad = ~(dmin < dk[:, -1] - sl.max())
    rows = np.arange(len(q))
    col = np.argmin(np.where(d_cand <= dmin[:, None], cand, ns), axis=1)    # lowest index of the minima
    kbest = cand[rows, col]
    rbest = r_cand[rows, col]
    if bad.any():                                                      # full scan for the stragglers
        qb = q[bad]
        d_all, r_all = _pt_seg(qb[:, None, :], A[None], B[None], dx[None], dy[None], len2[None], sl[None])
        d_all = np.where(np.isnan(d_all), np.inf, d_all)
        kb = np.argmin(d_all, axis=1)
        kbest[bad] = kb
        rbest[bad] = r_all[np.arange(len(qb)), kb]
    # LineSegment::projectionFactor's exact end-point cases
    eq0 = (q[:, 0] == A[kbest, 0]) & (q[:, 1] == A[kbest, 1])
    eq1 = (q[:, 0] == B[kbest, 0]) & (q[:, 1] == B[kbest, 1])
    r = np.where(eq0, 0.0, np.where(eq1, 1.0, rbest))
    return np.where(r <= 0.0, cum[kbest], np.where(r <= 1.0, cum[kbest] + r * sl[kbest], cum[kbest] + sl[kbest]))


def _pt_seg(q, A, B, dx, dy, len2, sl):
    """(GEOS Distance::pointToSegment, LineSegment::projectionFactor) broadcast over q and the
    segments; q is (..., 2), the segment arrays broadcast against q[..., 0]."""
    px, py = q[..., 0], q[..., 1]
    apx, apy = px - A[..., 0], py - A[..., 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (apx * dx + apy * dy) / len2
        s = ((A[..., 1] - py) * dx - (A[..., 0] - px) * dy) / len2
    d0 = np.sqrt(apx * apx + apy * apy)
    bpx, bpy = px - B[..., 0], py - B[..., 1]
    d = np.where(r <= 0.0, d0, np.where(r >= 1.0, np.sqrt(bpx * bpx + bpy * bpy), np.abs(s) * sl))
    return np.where(len2 == 0.0, d0, d), r


def _ring_info(Q):
    """invdes_api._ring_info (kept local so that fastgeo does not import invdes_api)."""
    poly = Polygon(np.asarray(Q, float)).buffer(0)
    parts = _poly_parts(poly)
    poly = max(parts, key=lambda g: g.area) if parts else poly
    ring = poly.exterior
    R = np.asarray(ring.coords)
    if not ring.is_ccw:
        R = R[::-1]
        ring = LineString(R)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
    return ring, R, cum


def dsd_da_fast(W, dcf):
    """invdes_api.dsd_da with one vectorised locate per outline instead of 1034
    `ring.project(Point)` calls (20 ms -> 2.2 ms).  Same arithmetic, bit-identical result."""
    from surrogate3d import basis as BS
    n_sd = sum(len(dcf.samples[nm]['xy']) for nm in ('OUT', 'IN'))
    D = np.zeros((n_sd + dcf.n_cb, W.n_par))
    row0 = 0
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        Q, n, Bm = S['xy'], S['n'], S['B'][:, W.sl[nm]]
        ring, R, cum = _ring_info(Q)
        idx = cKDTree(Q).query(R)[1]
        seg = np.diff(R, axis=0)
        seg = seg / np.maximum(np.linalg.norm(seg, axis=1), 1e-12)[:, None]
        out_n = np.column_stack([seg[:, 1], -seg[:, 0]])
        seeds = np.asarray(dcf.samples[nm]['xy'], float)
        d = _locate_np(R, seeds)
        k = np.clip(np.searchsorted(cum, d, side='right') - 1, 0, len(R) - 2)
        tpar = (d - cum[k]) / np.maximum(cum[k + 1] - cum[k], 1e-12)
        k0, k1 = idx[k], idx[k + 1]
        c0 = np.einsum('ij,ij->i', n[k0], out_n[k])
        c1 = np.einsum('ij,ij->i', n[k1], out_n[k])
        D[row0:row0 + len(seeds), W.sl[nm]] = (((1.0 - tpar) * c0)[:, None] * Bm[k0]
                                               + (tpar * c1)[:, None] * Bm[k1])
        row0 += len(seeds)
    x_unit = BS.dc_ambient(np.zeros(len(dcf.samples['OUT']['xy'])),
                           np.zeros(len(dcf.samples['IN']['xy'])), np.ones(dcf.n_cb))
    D[n_sd:, W.sl['CB']] = np.diag(x_unit[n_sd:])
    return D


def dz_da_fast(W, dcf, basis):
    """invdes_api.dz_da with dsd_da_fast."""
    return basis.M_dc.T @ dsd_da_fast(W, dcf)


def remap_fast(poly, S, o0):
    """co_geom._remap_samples with the whole chart interpolated at once instead of one
    `ring.interpolate` call per sample (7.8 ms -> 0.3 ms).  Bit-identical to the original."""
    poly = PW._snap_edge(poly)
    parts = _poly_parts(poly)
    poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
    ring = poly.exterior
    if not ring.is_ccw:
        ring = LineString(np.asarray(ring.coords)[::-1])
    Lr = ring.length
    Rc = np.asarray(ring.coords)
    _, rsl, rcum = _ring_metrics(Rc)
    s0 = S['s']
    fixed_v = np.nonzero(np.abs(o0.P[:, 0] - HALF) < 1e-6)[0]
    if len(fixed_v) >= 2:
        lm_s = o0.cum[fixed_v]
        lm_t = shapely.line_locate_point(ring, shapely.points(o0.P[fixed_v]))
    else:
        lm_s = np.array([0.0])
        lm_t = shapely.line_locate_point(ring, shapely.points(np.asarray(S['xy'][0], float)[None]))
    order = np.argsort(lm_s)
    lm_s, lm_t = lm_s[order], lm_t[order]
    Qn = np.zeros_like(S['xy'])
    nl = len(lm_s)
    for k in range(nl):
        sa, sb = lm_s[k], (lm_s[(k + 1) % nl] if k + 1 < nl else lm_s[0] + o0.L)
        ta, tb = lm_t[k], lm_t[(k + 1) % nl]
        if tb <= ta:
            tb += Lr
        sel = ((s0 >= sa) & (s0 < sb)) if k + 1 < nl else ((s0 >= sa) | (s0 < lm_s[0]))
        ss = np.where(s0 < sa, s0 + o0.L, s0)[sel]
        tt = ta + (ss - sa) / max(sb - sa, 1e-12) * (tb - ta)
        if len(tt):
            Qn[sel] = _interp_np(Rc, tt % Lr, rsl, rcum)
    Qs = 0.25 * np.roll(Qn, 1, axis=0) + 0.5 * Qn + 0.25 * np.roll(Qn, -1, axis=0)
    fx = S['fixed']
    Qs[fx] = Qn[fx]
    m = np.abs(Qs[:, 0] - HALF) < 1e-3
    Qs[m, 0] = np.minimum(Qs[m, 0], HALF)
    return Qs


def new_spec_fast(W, a):
    """co_geom.CoPadWedge.new_spec with remap_fast (15 ms -> 1.6 ms; what is left is the
    shapely buffer chain, which is unchanged)."""
    a = np.asarray(a, float)
    sp = W.spec
    newQ = {}
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        delta = S['B'] @ a
        Qd = S['xy'] + delta[:, None] * S['n']
        poly = Polygon(Qd).buffer(0)
        parts = _poly_parts(poly)
        poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
        poly = poly.buffer(-1e-4).buffer(1e-4).buffer(0)
        parts = _poly_parts(poly)
        poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
        newQ[nm] = remap_fast(poly, S, W.out0 if nm == 'OUT' else W.inn0)
    c = sp.c
    t = np.linspace(0, 1, len(sp.cb_top))
    d = W.cbf.basis(t) @ a[W.sl['CB']]
    dc = a[W.sl['CB'].start]
    cb_top = np.column_stack([sp.cb_top[:, 0] + d, sp.cb_top[:, 1] * (c + dc) / c])
    return PadSpec(newQ['OUT'], newQ['IN'], cb_top, sp.gpads, sp.floor_total0,
                   sp.generation + 1, sp.s_OUT, sp.s_IN)


def push_aside_fast(W, spec, podium, podium_prev=None, margin=G_MIN):
    """co_geom.push_aside with remap_fast."""
    rot90 = lambda p: _rot(p, -90.0, origin=(0, 0)).buffer(0)                      # noqa: E731
    excl = unary_union([p.buffer(margin, join_style=1) for p in (podium, rot90(podium))]).buffer(0)
    if podium_prev is not None:
        prev = unary_union([p.buffer(margin, join_style=1) for p in (podium_prev, rot90(podium_prev))]).buffer(0)
        excl = excl.difference(prev).buffer(0)
    info = {}
    newQ = {}
    for nm, Q in (('OUT', spec.Q_OUT), ('IN', spec.Q_IN)):
        cap = max(_poly_parts(Polygon(Q).buffer(0)), key=lambda g: g.area)
        cut = cap.intersection(excl).area
        info[f'cut_{nm}_um2'] = cut * 1e6
        if cut < 1e-8:
            newQ[nm] = Q
            continue
        poly = cap.difference(excl).buffer(0)
        poly = poly.buffer(-1e-4).buffer(1e-4).buffer(0)
        parts = _poly_parts(poly)
        poly = max(parts, key=lambda g: g.area)
        S = dict(s=W.samples[nm]['s'], xy=Q, fixed=W.samples[nm]['fixed'])
        newQ[nm] = remap_fast(poly, S, W.out0 if nm == 'OUT' else W.inn0)
    c = spec.c
    corner = Point(c + 0.008, c + 0.008)
    d = podium.exterior.distance(corner) if not podium.contains(corner) else -podium.exterior.distance(corner)
    d_prev = (podium_prev.exterior.distance(corner) if podium_prev is not None and not podium_prev.contains(corner)
              else (-podium_prev.exterior.distance(corner) if podium_prev is not None else np.inf))
    cb_top = spec.cb_top
    if d < min(G_MIN, d_prev) - 1e-6:
        dc = -(min(G_MIN, d_prev) - d) / np.sqrt(2.0) - 2e-4
        dc = max(dc, 0.020 - c)
        cb_top = np.column_stack([spec.cb_top[:, 0] + dc, spec.cb_top[:, 1] * (c + dc) / c])
        info['cb_dc_um'] = dc * 1e3
    return PadSpec(newQ['OUT'], newQ['IN'], cb_top, spec.gpads, spec.floor_total0,
                   spec.generation + 1, spec.s_OUT, spec.s_IN), info


# =============================================================== 4. constraints in numpy
def _ring_coords(geom):
    """coordinate array of every ring / linestring of a polygonal or linear geometry."""
    out = []
    for g in (geom.geoms if hasattr(geom, 'geoms') else [geom]):
        if g.geom_type == 'Polygon':
            out.append(np.asarray(g.exterior.coords))
            out += [np.asarray(r.coords) for r in g.interiors]
        elif g.geom_type in ('LineString', 'LinearRing'):
            out.append(np.asarray(g.coords))
    return out


def _densify(c, step):
    A, B = c[:-1], c[1:]
    L = np.linalg.norm(B - A, axis=1)
    k = np.maximum(1, np.ceil(L / step).astype(int))
    idx = np.repeat(np.arange(len(A)), k)
    fr = (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)) / k[idx]
    return np.vstack([A[idx] + fr[:, None] * (B - A)[idx], c[-1:]])


class _DistBound:
    """Cheap two-sided bound on the distance from points to a line/polygon boundary.

    The boundary is densified to `step`, so the nearest densified point (one cKDTree query) is an
    UPPER bound `ub` of the true distance and `ub - step/2` is a LOWER bound.  GEOS is then asked
    for the exact distance only where it can matter -- the exact values that survive are the same
    ones `shapely.distance` would return for every point, just not computed where the bound already
    decides the question."""

    def __init__(self, geom, step=0.008):
        self.geom = geom
        self.eps = 0.5 * step
        self.tree = cKDTree(np.vstack([_densify(c, step) for c in _ring_coords(geom)]))

    def ub(self, xy):
        return self.tree.query(xy)[0]

    def below(self, pts, xy, cut):
        """exact distance wherever it is < cut, some value >= cut elsewhere."""
        d = self.ub(xy)
        cand = np.nonzero(d - self.eps < cut)[0]
        if len(cand):
            d[cand] = shapely.distance(self.geom, pts[cand])
        return d


_SCRATCH: dict = {}


def _buf(shape, dtype, tag):
    """A re-used work array (fresh multi-MB allocations are dominated by their page faults).
    Not re-entrant: the arrays are only alive inside width_rays_np."""
    key = (shape, np.dtype(dtype), tag)
    a = _SCRATCH.get(key)
    if a is None:
        a = _SCRATCH[key] = np.empty(shape, dtype)
    return a


def _thin_np(idx, val, k=2):
    """pad_wedge._thin, vectorised (keep the tightest of every k consecutive selected samples)."""
    idx = np.asarray(idx, int)
    n = len(idx)
    if n == 0:
        return idx
    ng = -(-n // k)
    pad = ng * k - n
    grp = np.concatenate([idx, np.full(pad, idx[-1])]) if pad else idx
    grp = grp.reshape(ng, k)
    v = np.asarray(val, float)[grp]
    if pad:
        v = v.copy()
        v[-1, k - pad:] = np.inf
    return grp[np.arange(ng), np.argmin(v, axis=1)]


def width_rays_np(xy, nrm):
    """PadWedge._width_rays as one m x m ray/segment intersection (24 ms -> 2.4 ms per outline;
    the original is also called twice per constraints() call, this one is cached).

    Same ray (from xy - 2e-6 n^ to xy - 0.2 n^), same 4-um minimum hit distance, same 15-um
    arclength neighbourhood skip, same `cosj` floor of 0.25."""
    xy = np.asarray(xy, float)
    nrm = np.asarray(nrm, float)
    m = len(xy)
    ln = np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
    u = nrm / ln[:, None]
    A = xy - 2e-6 * u
    r = (xy - 0.2 * u) - A                                   # ray vector
    sg = np.roll(xy, -1, axis=0) - xy                        # ring segment vectors
    rx, ry = r[:, 0:1], r[:, 1:2]
    ax, ay = A[:, 0:1], A[:, 1:2]
    sx, sy = np.ascontiguousarray(sg[:, 0])[None], np.ascontiguousarray(sg[:, 1])[None]
    vx, vy = np.ascontiguousarray(xy[:, 0])[None], np.ascontiguousarray(xy[:, 1])[None]
    # the m x m blocks are re-used between calls: fresh 2.4-MB buffers cost more in page faults
    # than the arithmetic itself
    den, dx, dy, t, uu, tmp = (_buf((m, m), float, i) for i in range(6))
    hit, tmpb = (_buf((m, m), bool, i) for i in (6, 7))
    np.multiply(rx, sy, out=den)
    np.multiply(ry, sx, out=tmp)
    np.subtract(den, tmp, out=den)
    np.subtract(vx, ax, out=dx)
    np.subtract(vy, ay, out=dy)
    with np.errstate(divide='ignore', invalid='ignore'):
        np.multiply(dx, sy, out=t)
        np.multiply(dy, sx, out=tmp)
        np.subtract(t, tmp, out=t)
        np.divide(t, den, out=t)
        np.multiply(dx, ry, out=uu)
        np.multiply(dy, rx, out=tmp)
        np.subtract(uu, tmp, out=uu)
        np.divide(uu, den, out=uu)
    # den == 0 gives +-inf or nan, which fails the comparisons: the explicit den != 0 test of the
    # original is implied (checked: identical hit sets)
    np.greater_equal(t, 0.0, out=hit)
    np.less_equal(t, 1.0, out=tmpb)
    np.logical_and(hit, tmpb, out=hit)
    np.greater_equal(uu, 0.0, out=tmpb)
    np.logical_and(hit, tmpb, out=hit)
    np.less_equal(uu, 1.0, out=tmpb)
    np.logical_and(hit, tmpb, out=hit)
    w = np.full(m, np.inf)
    jhit = np.full(m, -1)
    cosj = np.ones(m)
    flat = np.flatnonzero(hit.ravel())
    if len(flat) == 0:
        return w, jhit, cosj
    ii, kk = np.divmod(flat, m)
    tt = t[ii, kk]
    q = A[ii] + tt[:, None] * r[ii]
    d = np.linalg.norm(q - xy[ii], axis=1)
    keep = d >= 0.004
    ii, q, d = ii[keep], q[keep], d[keep]
    if len(ii) == 0:
        return w, jhit, cosj
    j = cKDTree(xy).query(q)[1]
    cd = np.abs(j - ii)
    cd = np.minimum(cd, m - cd)
    keep = ~((cd * DS_UM) * UM < 0.015)
    ii, d, j = ii[keep], d[keep], j[keep]
    if len(ii) == 0:
        return w, jhit, cosj
    order = np.lexsort((d, ii))                              # stable: first minimum per sample
    ii, d, j = ii[order], d[order], j[order]
    first = np.ones(len(ii), bool)
    first[1:] = ii[1:] != ii[:-1]
    ii, d, j = ii[first], d[first], j[first]
    w[ii] = d
    jhit[ii] = j
    cosj[ii] = np.maximum(np.einsum('ij,ij->i', nrm[j], -nrm[ii]) / ln[j] / ln[ii], 0.25)
    return w, jhit, cosj


def _obstacle_dist(W, nm, xy, pts, cut=0.1):
    """Exact distance to `unary_union(other cap, CB base, podium parts).boundary` (PadWedge._local_gap)
    wherever it is < `cut`, some value >= cut elsewhere.

    Two exact short-cuts.  (i) The four bodies are disjoint (trenches), so the union's boundary is
    the union of their boundaries and the distance is the minimum over the four; a component whose
    cKDTree lower bound exceeds the best upper bound cannot be the minimum and is never sent to
    GEOS.  (ii) `_local_gap` only ever uses the result through `min(d, 0.5 w)` with w <= 0.2, so a
    distance >= 0.1 is indistinguishable from any other distance >= 0.1.  If the bodies touch (then
    the union's boundary is not the union of the boundaries) the literal union boundary is used."""
    cache = getattr(W, '_cache', {})
    key = ('obst', nm)
    if key not in cache:
        onm = 'IN' if nm == 'OUT' else 'OUT'
        others = [(f'cap:{onm}', W.cap[onm]), ('cb', W.cb_base_poly)]
        others += [(f'pod{i}', g) for i, g in
                   enumerate(g for k, Pg in W.static.items() if k.startswith('PILLAR') for g in _poly_parts(Pg))]
        U = unary_union([g for _, g in others])
        if len(_poly_parts(U)) == len(others):
            cache[key] = [(g.boundary, _dist_bound(W, ('bnd', k), g.boundary)) for k, g in others]
        else:
            cache[key] = [(U.boundary, None)]
    comp = cache[key]
    if len(comp) == 1 and comp[0][1] is None:
        return shapely.distance(comp[0][0], pts)
    ub = np.stack([b.ub(xy) for _, b in comp])
    best = ub.min(0)
    near = (best - comp[0][1].eps) < cut
    d = np.where(near, np.inf, best)
    for c, (geom, b) in enumerate(comp):
        msk = np.nonzero(near & (ub[c] - b.eps <= best))[0]
        if len(msk):
            d[msk] = np.minimum(d[msk], shapely.distance(geom, pts[msk]))
    return d


def _dist_bound(W, key, geom, step=0.008):
    cache = getattr(W, '_cache', None)
    if cache is None:
        return _DistBound(geom, step)
    if key not in cache:
        cache[key] = _DistBound(geom, step)
    return cache[key]


def local_gap_np(W, nm):
    """PadWedge._local_gap with the indexed distance query and the cached width rays."""
    S = W.samples[nm]
    xy = S['xy']
    d = _obstacle_dist(W, nm, xy, shapely.points(xy))
    d = np.minimum(d, np.abs(HALF - xy[:, 0]) + 1e-3)
    w = W.width_rays(nm)[0] if hasattr(W, 'width_rays') else width_rays_np(xy, S['n'])[0]
    w = np.where(np.isfinite(w), w, 0.1)
    return np.maximum(np.minimum(d, 0.5 * w), 2e-3)


def _smoothness_np(W, nm):
    """PadWedge._outline_smoothness (already vectorised in the original; copied verbatim)."""
    S = W.samples[nm]
    o0 = W.out0 if nm == 'OUT' else W.inn0
    Q, s0 = S['xy'], S['s']
    Qp, Qm = np.roll(Q, -3, axis=0), np.roll(Q, 3, axis=0)
    e1, e2 = Q - Qm, Qp - Q
    l1 = np.maximum(np.linalg.norm(e1, axis=1), 5e-4)
    l2 = np.maximum(np.linalg.norm(e2, axis=1), 5e-4)
    t1, t2 = e1 / np.maximum(l1, 1e-12)[:, None], e2 / np.maximum(l2, 1e-12)[:, None]
    cross = t1[:, 0] * t2[:, 1] - t1[:, 1] * t2[:, 0]
    ang = np.arcsin(np.clip(cross, -1, 1))
    kap = ang / np.maximum(0.5 * (l1 + l2), 1e-9)
    _, _, ie = o0.point(s0)
    th0 = np.arctan2(o0.tang[ie, 1], o0.tang[ie, 0])
    th = np.arctan2(t2[:, 1], t2[:, 0])
    dth = np.angle(np.exp(1j * (th - th0)))
    dv = np.min(np.abs(s0[:, None] - o0.cum[None, :]), axis=1)
    dv = np.minimum(dv, np.abs(s0 - o0.L))
    return kap, dth, dv > 0.005


def constraints_np(W, extra_rows='self'):
    """PadWedge.constraints + CoPadWedge's podium/centerbox row, in numpy (118 ms -> 15 ms on
    a fresh wedge, 6 ms on a wedge whose rays and distance indexes are already cached).

    Same rows, in the same order, with the same right-hand sides.  `extra_rows` defaults to
    `W.extra_rows` (pass None to build the geometric rows only, as `Projector` does)."""
    rows, rhs = [], []
    er = W.extra_rows if isinstance(extra_rows, str) else extra_rows
    if er is not None:
        Ge, he = er
        rows.append(np.atleast_2d(np.asarray(Ge, float)))
        rhs.append(np.atleast_1d(np.asarray(he, float)).astype(float))
    sp = W.spec
    n_par = W.n_par
    others = {'OUT': 'IN', 'IN': 'OUT'}
    stat_polys = [g for k, Pg in W.static.items() if k.startswith('PILLAR') for g in _poly_parts(Pg)]
    cb_base = W.cb_base_poly
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy, nrm, B, dB, d2B = S['xy'], S['n'], S['B'], S['dB'], S['d2B']
        m = len(xy)
        pts = shapely.points(xy)
        # (a) gap >= G_MIN to the other pad (both sides move)
        O = W.samples[others[nm]]
        g, j = cKDTree(O['xy']).query(xy)
        sel = _thin_np(np.nonzero(g < 0.030)[0], g, 2)
        if len(sel):
            jj = j[sel]
            u = (O['xy'][jj] - xy[sel]) / np.maximum(g[sel], 1e-9)[:, None]
            c_s = np.einsum('ij,ij->i', nrm[sel], u)
            c_o = np.einsum('ij,ij->i', O['n'][jj], u)
            rows.append(B[sel] * c_s[:, None] - O['B'][jj] * c_o[:, None])
            rhs.append(g[sel] - np.minimum(G_MIN + 3e-4, g[sel]))
        # (b) gap to the static bodies (podiums), the chip edge and the centerbox base
        for ip, Pg in enumerate(stat_polys):
            ring = Pg.exterior
            dd = _dist_bound(W, ('stat', ip), ring).below(pts, xy, 0.030)
            sel = _thin_np(np.nonzero(dd < 0.030)[0], dd, 2)
            if not len(sel):
                continue
            d = dd[sel]
            q = shapely.get_coordinates(shapely.line_interpolate_point(
                ring, shapely.line_locate_point(ring, pts[sel])))
            u = (q - xy[sel]) / np.maximum(d, 1e-9)[:, None]
            rows.append(B[sel] * np.einsum('ij,ij->i', nrm[sel], u)[:, None])
            rhs.append(d - np.minimum(G_MIN + 3e-4, d))
        de = HALF - xy[:, 0]
        sel = _thin_np(np.nonzero((de < 0.030) & ~S['fixed'])[0], de, 2)
        if len(sel):
            rows.append(B[sel] * nrm[sel, 0][:, None])
            rhs.append(de[sel] - np.minimum(G_MIN + 3e-4, de[sel]))
        if nm == 'IN':
            ring = cb_base.exterior
            dd = _dist_bound(W, 'cbring', ring).below(pts, xy, 0.030)
            sel = _thin_np(np.nonzero(dd < 0.030)[0], dd, 2)
            if len(sel):
                d = dd[sel]
                q = shapely.get_coordinates(shapely.line_interpolate_point(
                    ring, shapely.line_locate_point(ring, pts[sel])))
                u = (q - xy[sel]) / np.maximum(d, 1e-9)[:, None]
                jb = np.argmin(np.linalg.norm(W.cb_base_pts[None] - q[:, None], axis=2), axis=1)
                row = (B[sel] * np.einsum('ij,ij->i', nrm[sel], u)[:, None]
                       - (W.samples['CB']['Bx'][jb] * u[:, 0:1] + W.samples['CB']['By'][jb] * u[:, 1:2]))
                rows.append(row)
                rhs.append(d - np.minimum(G_MIN + 3e-4, d))
        # (c) cap width >= W_MIN
        w, jhit, cosj = (W.width_rays(nm) if hasattr(W, 'width_rays') else width_rays_np(xy, nrm))
        wsel = np.nonzero(np.isfinite(w) & (jhit >= 0) & (w <= 0.060) & (cosj >= 0.8))[0]
        sel = _thin_np(wsel, w, 2)
        if len(sel):
            rows.append(-B[sel] - B[jhit[sel]] / cosj[sel][:, None])
            rhs.append(w[sel] - np.minimum(W_MIN, w[sel]))
        # (d) smoothness of the resulting outline
        kap, dth, ok = _smoothness_np(W, nm)
        ii = np.nonzero(ok)[0][::3]
        if len(ii):
            blk = np.zeros((len(ii), 4, n_par))
            blk[:, 0, W.sl[nm]] = d2B[ii]
            blk[:, 1, W.sl[nm]] = -d2B[ii]
            blk[:, 2, W.sl[nm]] = dB[ii]
            blk[:, 3, W.sl[nm]] = -dB[ii]
            rows.append(blk.reshape(-1, n_par))
            rhs.append(np.stack([np.maximum(CURV_MAX - kap[ii], 0.0), np.maximum(CURV_MAX + kap[ii], 0.0),
                                 np.maximum(SLOPE_MAX - dth[ii], 0.0), np.maximum(SLOPE_MAX + dth[ii], 0.0)],
                                axis=1).reshape(-1))
        # (e) per-generation capacity
        gap_loc = W.local_gap(nm) if hasattr(W, 'local_gap') else local_gap_np(W, nm)
        sel = _thin_np(np.arange(m), gap_loc, 2)
        cap = np.minimum(CAP_UM * UM, CAP_FRAC * gap_loc[sel])
        blk = np.stack([B[sel], -B[sel]], axis=1)
        rows.append(blk.reshape(-1, n_par))
        rhs.append(np.repeat(cap, 2))
    # (f) centerbox
    k0 = W.sl['CB'].start
    row = np.zeros((1, n_par))
    row[0, k0] = -1.0
    rows.append(row)
    rhs.append(np.array([sp.c - CB_MIN_HALF]))
    t = np.linspace(0, 1, 33)
    Bt = W.cbf.basis(t)
    y = -sp.c + 2 * sp.c * t
    xe = np.interp(y, sp.cb_top[:, 1], sp.cb_top[:, 0])
    blk = np.zeros((len(t), 3, n_par))
    blk[:, 0, W.sl['CB']] = -Bt
    blk[:, 0, k0] += np.abs(y) / sp.c
    blk[:, 1, W.sl['CB']] = Bt
    blk[:, 2, W.sl['CB']] = -Bt
    rows.append(blk.reshape(-1, n_par))
    rhs.append(np.stack([np.maximum(xe - np.abs(y) - 0.003, 0.0),
                         np.full(len(t), 6e-3), np.full(len(t), 6e-3)], axis=1).reshape(-1))
    h = np.concatenate(rhs)
    W.n_h_neg = int((h < -1e-12).sum())
    Gm = np.vstack(rows)
    h = np.maximum(h, 0.0)
    # CoPadWedge: the centerbox corner keeps G_MIN from the podium ring
    c = sp.c
    d = W.podium.exterior.distance(Point(c + 0.008, c + 0.008))
    row = np.zeros((1, n_par))
    row[0, k0] = np.sqrt(2.0)
    return np.vstack([Gm, row]), np.concatenate([h, [max(d - G_MIN, 0.0)]])


# =============================================================== 5. warm-started projection
def _osqp():
    pl = os.path.join(os.path.dirname(os.path.abspath(PW.__file__)), 'pylib')
    if pl not in sys.path:
        sys.path.insert(0, pl)
    import osqp
    return osqp


class Projector:
    """Euclidean projection onto {G a <= h, lo <= a <= hi}, built once per wedge generation.

    Same semantics as PadWedge.project (feasibility short-cut, OSQP, the cyclic clean-up of every
    violated row until none is left or 100 sweeps, the final clip), with eps_abs = eps_rel =
    EPS_QP instead of 1e-9 and the rows, the scaling and the KKT factorisation built once per
    generation and warm-started from the previous solution (SURROGATE_100MS stage 1 item 4).
    `update_extra_rows` replaces the driver's shim rows without touching the geometric ones
    (only the factorisation is redone, because A changes shape)."""

    def __init__(self, G, h, bounds, eps=EPS_QP, max_iter=20000, sweeps=100, tol=1e-9, polish=POLISH_QP):
        self.G_geo = np.ascontiguousarray(np.asarray(G, float))
        self.h_geo = np.asarray(h, float).ravel()
        self.lo, self.hi = (np.asarray(b, float) for b in bounds)
        self.n = self.G_geo.shape[1]
        self.eps, self.max_iter, self.sweeps, self.tol = eps, max_iter, sweeps, tol
        self.polish = polish
        self.Ge = self.he = None
        self._x = None
        self._y = None
        self._prob = None
        self._stack()

    # -------------------------------------------------- rows
    def _stack(self):
        if self.Ge is None or len(self.Ge) == 0:
            self.G, self.h = self.G_geo, self.h_geo
        else:
            self.G = np.vstack([self.Ge, self.G_geo])
            self.h = np.concatenate([self.he, self.h_geo])
        self._prob = None                      # A changed: OSQP needs a new factorisation
        self._y = None

    def update_extra_rows(self, Ge, he):
        """Replace the (few) driver rows; the geometric rows are kept as they are."""
        if Ge is None or he is None or len(np.atleast_1d(he)) == 0:
            self.Ge = self.he = None
        else:
            self.Ge = np.atleast_2d(np.asarray(Ge, float))
            self.he = np.atleast_1d(np.asarray(he, float)).astype(float)
        self._stack()
        return self

    @property
    def rows(self):
        return self.G, self.h

    # -------------------------------------------------- QP
    def _setup(self, q):
        """OSQP is set up with the FIRST real cost vector, never with q = 0: the Ruiz
        equilibration and the initial rho are computed from (P, q, A) at setup time and a q = 0
        setup leaves the solver so badly scaled that later `update(q=...)` calls need 3000-8000
        iterations (150-350 ms) instead of 150-800 (4-22 ms).  Measured, see test_fastgeo.py."""
        import scipy.sparse as sps
        osqp = _osqp()
        n = self.n
        A = sps.vstack([sps.csc_matrix(self.G), sps.identity(n, format='csc')], format='csc')
        l = np.concatenate([np.full(len(self.h), -np.inf), self.lo])
        u = np.concatenate([self.h, self.hi])
        prob = osqp.OSQP()
        prob.setup(P=sps.identity(n, format='csc'), q=np.asarray(q, float), A=A, l=l, u=u,
                   verbose=False, eps_abs=self.eps, eps_rel=self.eps, max_iter=self.max_iter,
                   polish=self.polish)
        self._prob = prob
        return prob

    def project(self, a):
        a = np.asarray(a, float)
        G, h, lo, hi = self.G, self.h, self.lo, self.hi
        if np.all(G @ a <= h + 1e-12) and np.all(a >= lo - 1e-12) and np.all(a <= hi + 1e-12):
            return a.copy()
        if self._prob is None:
            prob = self._setup(-a)
        else:
            prob = self._prob
            prob.update(q=-a)
            if self._x is not None:
                if self._y is not None:
                    prob.warm_start(x=self._x, y=self._y)
                else:
                    prob.warm_start(x=self._x)
        res = prob.solve()
        x = np.asarray(res.x, float)
        if not np.all(np.isfinite(x)):
            self._x = self._y = None
            return np.zeros_like(a)
        self._x = x.copy()
        y = getattr(res, 'y', None)
        self._y = np.asarray(y, float).copy() if y is not None and np.all(np.isfinite(y)) else None
        for _ in range(self.sweeps):
            r = G @ x - h
            bad = np.nonzero(r > self.tol)[0]
            if len(bad) == 0:
                break
            for i in bad:
                ri = np.dot(G[i], x) - h[i]
                if ri > 0:
                    x = x - ri * G[i] / np.dot(G[i], G[i])
        return np.clip(x, lo, hi)
