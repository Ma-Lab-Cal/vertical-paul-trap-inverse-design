"""pad_param.py -- direct pad-outline parameterisation for the phase-2
INVDES_RICH campaign (design the CENTER, IN and OUT pads directly).

Outlines (mm, layout frame, wedge W0 = {x > |y|}):
  OUT, IN : the CAD cap polygons (raw vertices, no smoothing), closed
            charts by arclength; periodic cubic B-spline delta(s) (normal
            displacement, + = outward); segments on the chip edge x = HALF
            (the lead ends) are FIXED (delta pinned to 0 around them).
  CB      : the centerbox +x top face (corner (c,-c) -> (c,c)); open cubic
            B-spline; both corners slide along the diagonals with the SAME
            displacement (C4: the +y face is the rotated +x face).
Fab constraints (linearised on outline samples, evaluated on the CURRENT
geometry every generation):
  gap >= G_MIN to every other outline (pads, centerbox BASE, pillar podium
  tops); cap width >= W_MIN (=> neck = cap - 10 um inset >= 15 um);
  delta = 0 on the fixed segments; cumulative slope / curvature limits.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from shapely import wkt as _wkt
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rich_mesher import (CB_B, CB_T, HALF, REACH, UM, GeomSpec,      # noqa: E402
                         extract_cad)

G_MIN = 0.010          # minimum trench (cap-to-cap / cap-to-static) width, mm
W_MIN = 0.035          # minimum cap width (base >= 15 um + 2 x 10 um overhang), mm
CB_MIN_HALF = 0.020    # minimum centerbox top half-size (top >= 40 um square)
KNOT_UM = 10.0         # control-point spacing along the outlines (um)
FIX_MARGIN = 0.015     # delta pinned to zero within this distance of a fixed segment (mm)
SLOPE_MAX = 0.4        # |d delta/ds| (cumulative)
CURV_MAX = 40.0        # |d2 delta/ds2| per mm (cumulative)
CB_WALL = CB_B - CB_T  # base outset of the slanted centerbox wall (8 um)


# ------------------------------------------------------------ B-splines
def _cubic_bspline_weights(u):
    """Uniform cubic B-spline blending weights for local parameter u in
    [0,1): contributions of control points k-1, k, k+1, k+2."""
    u2, u3 = u * u, u * u * u
    return np.stack([(1 - u) ** 3, 3 * u3 - 6 * u2 + 4, -3 * u3 + 3 * u2 + 3 * u + 1, u3],
                    axis=-1) / 6.0


def _cubic_bspline_dweights(u):
    u2 = u * u
    return np.stack([-3 * (1 - u) ** 2, 9 * u2 - 12 * u, -9 * u2 + 6 * u + 3, 3 * u2], axis=-1) / 6.0


def _cubic_bspline_d2weights(u):
    return np.stack([6 * (1 - u), 18 * u - 12, -18 * u + 6, 6 * u], axis=-1) / 6.0


def periodic_basis(n, t, deriv=0):
    """(len(t), n) periodic uniform cubic B-spline basis on t in [0,1)
    (n control points, knot spacing 1/n).  deriv 0/1/2 in units of 1/t."""
    t = np.asarray(t, float) % 1.0
    x = t * n
    k = np.floor(x).astype(int)
    u = x - k
    W = {0: _cubic_bspline_weights, 1: _cubic_bspline_dweights,
         2: _cubic_bspline_d2weights}[deriv](u) * (n ** deriv)
    B = np.zeros((len(t), n))
    for j, off in enumerate((-1, 0, 1, 2)):
        np.add.at(B, (np.arange(len(t)), (k + off) % n), W[:, j])
    return B


def open_basis(n, t, deriv=0):
    """Clamped (open) uniform cubic B-spline basis on t in [0,1] with n
    control points (n >= 4): endpoint-interpolating."""
    from rich_mesher import spline_basis, spline_basis_deriv, spline_basis_deriv2
    if deriv == 0:
        return spline_basis(n, np.asarray(t, float), anchored=False)[0]
    if deriv == 1:
        return spline_basis_deriv(n, np.asarray(t, float), anchored=False)
    return spline_basis_deriv2(n, np.asarray(t, float), anchored=False)


# ------------------------------------------------------------ outlines
class Outline:
    """Closed CAD outline (cap polygon exterior), charted by arclength.
    Vertex normals are mitre normals (uniform delta offsets every edge by
    delta); edge-interior samples use the edge normal."""

    def __init__(self, name, poly, knot_um=KNOT_UM, fixed_x=HALF):
        self.name = name
        P = np.asarray(poly.exterior.coords, float)[:-1]
        # ensure CCW so that the outward normal is (ty, -tx)
        if Polygon(P).exterior.is_ccw is False:
            P = P[::-1]
        self.P = P
        seg = np.diff(np.vstack([P, P[:1]]), axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.L = float(self.seg_len.sum())
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])   # arclength at vertices
        self.tang = seg / self.seg_len[:, None]
        self.edge_n = np.stack([self.tang[:, 1], -self.tang[:, 0]], axis=1)  # outward for CCW
        # mitre normals at vertices
        nprev = np.roll(self.edge_n, 1, axis=0)
        bis = nprev + self.edge_n
        bl = np.linalg.norm(bis, axis=1)
        cos_half = np.clip(0.5 * bl, 1e-3, None)
        self.vert_n = bis / np.maximum(bl, 1e-12)[:, None] / cos_half[:, None]
        # fixed segments: both endpoints on the chip edge
        self.fixed_seg = np.array([abs(P[i, 0] - fixed_x) < 1e-6 and
                                   abs(P[(i + 1) % len(P), 0] - fixed_x) < 1e-6
                                   for i in range(len(P))])
        self.n_knots = int(max(8, round(self.L / (knot_um * UM))))
        # knots (Greville abscissae for a periodic uniform spline = knot centres)
        self.knot_s = (np.arange(self.n_knots) + 0.5) / self.n_knots * self.L
        self.knot_fixed = self._fixed_mask(self.knot_s)

    # -- arclength helpers
    def _fixed_mask(self, s):
        s = np.asarray(s, float) % self.L
        m = np.zeros(len(s), bool)
        for i in np.nonzero(self.fixed_seg)[0]:
            a, b = self.cum[i] - FIX_MARGIN, self.cum[i + 1] + FIX_MARGIN
            m |= ((s >= a) & (s <= b)) | ((s + self.L >= a) & (s + self.L <= b)) | \
                 ((s - self.L >= a) & (s - self.L <= b))
        return m

    def point(self, s):
        """Outline point and displacement direction at arclength s
        (mitre normal within 1e-6 of a vertex, else the edge normal)."""
        s = np.asarray(s, float) % self.L
        i = np.clip(np.searchsorted(self.cum, s, side='right') - 1, 0, len(self.P) - 1)
        u = (s - self.cum[i]) / self.seg_len[i]
        p = self.P[i] + u[:, None] * (self.P[(i + 1) % len(self.P)] - self.P[i])
        n = self.edge_n[i].copy()
        at_v = u < 1e-9
        n[at_v] = self.vert_n[i[at_v]]
        return p, n, i

    def samples(self, ds_um=2.5):
        """Dense samples: every vertex (mitre normal) + edge interiors."""
        ss = []
        for i in range(len(self.P)):
            m = max(1, int(np.ceil(self.seg_len[i] / (ds_um * UM))))
            ss.append(self.cum[i] + self.seg_len[i] * np.arange(m) / m)
        s = np.concatenate(ss)
        p, n, i = self.point(s)
        return s, p, n, i

    def basis(self, s, deriv=0):
        B = periodic_basis(self.n_knots, np.asarray(s, float) / self.L, deriv)
        return B / (self.L ** deriv)

    def knots_xy(self):
        p, n, _ = self.point(self.knot_s)
        return p

    def offset_polygon(self, s, disp):
        """Polygon from dense samples s displaced by disp (mm, along the
        sample directions)."""
        p, n, _ = self.point(s)
        Q = p + disp[:, None] * n
        return Polygon(Q).buffer(0)


class CBFace:
    """Centerbox +x top face, y from -c to +c at x = c (as built c = CB_T).
    Displacement of a face point (x_e(y), y): (delta(t), (y/c) * delta_c),
    delta_c = delta(0) = delta(1) (both corners slide along the diagonals)."""

    def __init__(self, cb_top, n_knots=7):
        self.cb = np.asarray(cb_top, float)          # (M,2) sorted by y
        self.c = float(self.cb[-1, 1])
        self.n_knots = n_knots
        self.L = float(np.sum(np.linalg.norm(np.diff(self.cb, axis=0), axis=1)))
        self.knot_t = np.linspace(0, 1, n_knots)

    def point(self, t):
        t = np.asarray(t, float)
        y = -self.c + 2 * self.c * t
        x = np.interp(y, self.cb[:, 1], self.cb[:, 0])
        return np.stack([x, y], axis=1)

    def basis(self, t, deriv=0):
        # open spline with the two end control points tied (corner parameter)
        B = open_basis(self.n_knots, t, deriv) / (self.L ** deriv)
        Bt = np.zeros((len(B), B.shape[1] - 1))
        Bt[:, 0] = B[:, 0] + B[:, -1]          # shared corner value
        Bt[:, 1:] = B[:, 1:-1]
        return Bt

    @property
    def n_par(self):
        return open_basis(self.n_knots, np.array([0.5]), 0).shape[1] - 1

    def knots_xy(self):
        return self.point(self.knot_t[:-1])


# ------------------------------------------------------------ static bodies
def static_top_polygons(comsol_npz):
    """Top faces of the fixed bodies in the wedge: pillar podium strips
    (z=30) and the 25-um ground ribbons (z=25) -> dict name -> polygon."""
    z = np.load(os.path.join(HERE, comsol_npz), allow_pickle=True)
    V, T, grp = z['V'], z['T'], z['group']
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
    W0 = Polygon([(0, 0), (1.5, -1.5), (1.5, 1.5)])
    out = {}
    for g, zl in (('PILLAR_pxpy', 0.030), ('PILLAR_pxmy', 0.030),
                  ('FIELD_pp', 0.025), ('FIELD_pm', 0.025)):
        m = (grp == g) & (nz > 0.99) & (np.abs(tri[:, 0, 2] - zl) < 1e-6)
        P = unary_union([Polygon(t[:, :2]) for t in tri[m]]).buffer(1e-8).buffer(-1e-8)
        out[g] = P.intersection(W0).buffer(0)
    return out


# ------------------------------------------------------------ design
class PadDesign:
    """Parameterisation + fab constraints for the direct pad design."""

    def __init__(self, comsol_npz='m2_mesh_L3.npz', spec=None, knot_um=KNOT_UM,
                 ribbons_yield=True):
        self.cad = extract_cad()
        self.spec = spec if spec is not None else GeomSpec.from_cad(self.cad)
        self.out = Outline('OUT', self.spec.cap_OUT, knot_um)
        self.inn = Outline('IN', self.spec.cap_IN, knot_um)
        self.cbf = CBFace(self.spec.cb_top)
        self.static = static_top_polygons(comsol_npz)
        self.ribbons_yield = ribbons_yield
        # obstacle set for the gap constraint: pillar podiums always; the
        # ground ribbons only if they are NOT allowed to yield to the pads
        self.obstacles = {k: v for k, v in self.static.items()
                          if k.startswith('PILLAR') or not ribbons_yield}
        self.n_par = self.out.n_knots + self.inn.n_knots + self.cbf.n_par
        self.slices = {'OUT': slice(0, self.out.n_knots),
                       'IN': slice(self.out.n_knots, self.out.n_knots + self.inn.n_knots),
                       'CB': slice(self.out.n_knots + self.inn.n_knots, self.n_par)}

    # -- geometry queries ------------------------------------------------
    def cb_base_polygon(self):
        """Centerbox base footprint (top face outset by the wall)."""
        top = Polygon(np.vstack([[0, 0], self.spec.cb_top])).buffer(0)
        return Polygon(np.vstack([[0, 0], self.spec.cb_base])).buffer(0) if len(self.spec.cb_base) else top.buffer(CB_WALL)

    def width_rays(self, o, s, p, n):
        """Cap width across the interior along -n at each sample; returns
        (w, j_hit, cos_j) with j_hit the sample index of the opposite point."""
        w = np.full(len(s), np.inf)
        jhit = np.full(len(s), -1)
        cosj = np.ones(len(s))
        nv = len(o.P)
        edges = [LineString([o.P[i], o.P[(i + 1) % nv]]) for i in range(nv)]
        _, _, iedge = o.point(s)
        for k in range(len(s)):
            a = p[k] - 1e-6 * n[k]
            b = p[k] - 0.4 * n[k]
            ray = LineString([a, b])
            skip = {(iedge[k] - 1) % nv, iedge[k], (iedge[k] + 1) % nv}   # own + adjacent edges
            d, qs = [], []
            for ie, e in enumerate(edges):
                if ie in skip:
                    continue
                inter = ray.intersection(e)
                if inter.is_empty:
                    continue
                pts = [inter] if inter.geom_type == 'Point' else list(getattr(inter, 'geoms', []))
                for q in pts:
                    if q.geom_type == 'Point':
                        d.append(np.linalg.norm(np.array(q.coords[0]) - p[k]))
                        qs.append(np.array(q.coords[0]))
            if not d:
                continue
            w[k] = min(d)
            q = qs[int(np.argmin(d))]
            # opposite sample: nearest sample point to q
            jhit[k] = int(np.argmin(np.linalg.norm(p - q, axis=1)))
            cosj[k] = max(float(np.dot(n[jhit[k]], -n[k])), 0.2)
        return w, jhit, cosj

    def diagnostics(self):
        """Init geometry report: gaps to every other body, min widths."""
        rep = {}
        polys = {'OUT': Polygon(self.out.P), 'IN': Polygon(self.inn.P),
                 'CB_base': self.cb_base_polygon()}
        polys.update(self.static)
        names = list(polys)
        gaps = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                gaps[f'{a}-{b}'] = polys[a].distance(polys[b]) * 1e3
        rep['gaps_um'] = gaps
        for nm, o in (('OUT', self.out), ('IN', self.inn)):
            s, p, n, _ = o.samples()
            w, _, _ = self.width_rays(o, s, p, n)
            rep[f'{nm}_min_width_um'] = float(np.nanmin(w[np.isfinite(w)]) * 1e3)
            rep[f'{nm}_n_knots'] = o.n_knots
            rep[f'{nm}_n_fixed_knots'] = int(o.knot_fixed.sum())
            rep[f'{nm}_perimeter_um'] = o.L * 1e3
            neck = Polygon(o.P).buffer(-REACH, join_style='mitre', mitre_limit=20.0)
            rep[f'{nm}_neck_min_width_ok15'] = bool(not neck.buffer(-0.0075).is_empty)
        rep['CB_n_par'] = self.cbf.n_par
        rep['CB_half_top_um'] = self.cbf.c * 1e3
        return rep


def render_init(pd: PadDesign, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(20, 11), gridspec_kw=dict(width_ratios=[1.35, 1]))
    W0 = Polygon([(0, 0), (0.5, -0.5), (0.5, 0.5)])
    for ax, (x0, x1, y0, y1), zoom in ((axs[0], (-0.01, 0.51, -0.51, 0.51), False),
                                       (axs[1], (-0.005, 0.135, -0.075, 0.075), True)):
        # ground plane (face 6) light red, ribbons orange, pillars tan
        fl = _wkt.loads(pd.cad['floor']).intersection(W0)
        for g in getattr(fl, 'geoms', [fl]):
            ax.fill(*g.exterior.xy, color='#f6d0d0', lw=0)
            for r in g.interiors:
                ax.fill(*r.xy, color='white', lw=0)
        for k, P in pd.static.items():
            col = '#d8c890' if k.startswith('PILLAR') else '#f0b070'
            for g in getattr(P, 'geoms', [P]):
                ax.fill(*g.exterior.xy, color=col, lw=0.5, ec='0.4')
        # centerbox base + top
        cbb = pd.cb_base_polygon()
        ax.fill(*cbb.exterior.xy, color='#e0a0a0', lw=0.6, ec='0.3')
        cbt = Polygon(np.vstack([[0, 0], pd.spec.cb_top]))
        ax.fill(*cbt.exterior.xy, color='#c04040', lw=0.6, ec='k')
        # pads: cap (solid) and neck (dashed)
        for o, col in ((pd.out, '#3070d0'), (pd.inn, '#40b0c0')):
            cap = Polygon(o.P)
            ax.fill(*cap.exterior.xy, color=col, alpha=0.45, lw=1.2, ec=col)
            neck = cap.buffer(-REACH, join_style='mitre', mitre_limit=20.0)
            for g in getattr(neck, 'geoms', [neck]):
                ax.plot(*g.exterior.xy, color=col, lw=0.8, ls='--')
            # control points
            K = o.knots_xy()
            ax.plot(K[~o.knot_fixed, 0], K[~o.knot_fixed, 1], 'o', ms=3.2 if zoom else 2.2,
                    color='k', mfc=col, mew=0.5)
            ax.plot(K[o.knot_fixed, 0], K[o.knot_fixed, 1], 's', ms=4 if zoom else 3,
                    color='r', mfc='r')
            # fixed segments (chip edge)
            for i in np.nonzero(o.fixed_seg)[0]:
                a, b = o.P[i], o.P[(i + 1) % len(o.P)]
                ax.plot([a[0], b[0]], [a[1], b[1]], color='r', lw=4, solid_capstyle='butt')
        # centerbox control points
        K = pd.cbf.knots_xy()
        ax.plot(K[:, 0], K[:, 1], 'o', ms=4 if zoom else 3, color='k', mfc='#c04040', mew=0.5)
        ax.plot([pd.cbf.c, pd.cbf.c], [-pd.cbf.c, pd.cbf.c], 'D', ms=5 if zoom else 3.5,
                color='k', mfc='yellow', mew=0.6)
        ax.plot([0, 0.5], [0, -0.5], 'k--', lw=0.7)
        ax.plot([0, 0.5], [0, 0.5], 'k--', lw=0.7)
        ax.plot([0.5, 0.5], [-0.5, 0.5], 'k-', lw=1.0)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect('equal')
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
    axs[0].set_title(f'pads1 init = as-fabricated CAD: OUT ({pd.out.n_knots} control points), IN ({pd.inn.n_knots}), '
                     f'centerbox face ({pd.cbf.n_par}, yellow = corner parameter, slides on the diagonals)\n'
                     'dots = control points (10 um spacing, periodic cubic B-spline of the outward normal displacement); '
                     'red squares/bars = fixed (lead ends on the chip edge); dashed = neck (cap inset 10 um)', fontsize=9)
    axs[1].set_title('zoom: centerbox, IN notch, trenches (init trench 10 um; centerbox base-to-IN 10 um)', fontsize=9)
    handles = [Patch(color='#3070d0', alpha=0.45, label='OUT cap (designable)'),
               Patch(color='#40b0c0', alpha=0.45, label='IN cap (designable)'),
               Patch(color='#c04040', label='centerbox top (designable face, slanted wall -> base)'),
               Patch(color='#d8c890', label='pillar podium strips (fixed; gap >= 10 um)'),
               Patch(color='#f0b070', label='25-um ground ribbons (' + ('yield to the pads' if pd.ribbons_yield else 'fixed obstacles') + ')'),
               Patch(color='#f6d0d0', label='z=0 ground plane (fills whatever is free)'),
               Line2D([], [], color='r', lw=4, label='fixed outer boundary (pads must connect here)'),
               Line2D([], [], marker='o', ls='', color='k', mfc='w', label='control point (free)'),
               Line2D([], [], marker='s', ls='', color='r', label='control point pinned (delta = 0)')]
    axs[0].legend(handles=handles, fontsize=7.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return path


if __name__ == '__main__':
    pd_ = PadDesign()
    rep = pd_.diagnostics()
    print(json.dumps(rep, indent=1, default=float))
    print('saved', render_init(pd_, os.path.join(HERE, 'pads1_init.png')))
