"""pad_wedge.py -- phase-2 model: the CENTER, IN and OUT pads are designed
directly (pad_param.py parameterisation), everything is regenerated from
polygons every generation (periodic remeshing), corrected metallization
(m3 rules: cap tops + skirts, z=0 ground plane, ribbon tops + skirts,
pillars, centerbox top + wall are metal; underhangs / necks / bottoms are
bare).

Geometry state = PadSpec:
  Q_OUT, Q_IN  : current cap outlines as dense polylines (M,2) sampled at the
                 FIXED arclength grid s0 of the CAD outline (chart)
  cb_top       : centerbox +x top face points (M,2) sorted by y, corner c
  ribbons      : dict name -> current ribbon top polygon (cut back by the pads)
  floor_total0 : all consumable ground at z=0 (fixed union: z=0 floor faces +
                 ribbon necks + pad necks + centerbox foot of the CAD)
Deformation field (affine in a, per generation):
  sources = dense samples of the designable outlines (displacement
  delta(s) n(s) [+ tangent slide in the rigid band]) and of the static
  outlines (pillar podium tops, chip edge, wedge diagonals: zero);
  a mesh vertex moves with its nearest source if it lies within D_RIGID of
  its own pad's outline (cap rim, skirt, neck edge, floor under the
  overhang), else with the inverse-distance-squared (Shepard) blend of the
  sources within R_BLEND.  Centerbox vertices: (x/c) delta_c + psi (delta(t)
  - delta_c) along x, (y/c) delta_c along y (corners slide on the diagonals).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from shapely import wkt as _wkt
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rich_mesher as RM                                        # noqa: E402
from rich_mesher import (CB_B, CB_T, HALF, REACH, UM, FAMILIES, GROUP_FAMILY,   # noqa: E402
                         Z_TOP, Z_SK, _fill_thin_holes, _snap_edge, chip_ext,
                         clip_wedge, extract_cad, graded_mesh, mesh_polygon_exact,
                         neck_of, pad_mesh, patch, tri_areas, centerbox_mesh_curved, _log)
from pad_param import (G_MIN, W_MIN, CB_MIN_HALF, CB_WALL, SLOPE_MAX, CURV_MAX,   # noqa: E402
                       KNOT_UM, FIX_MARGIN, Outline, CBFace, static_top_polygons,
                       periodic_basis)

DC = os.path.dirname(HERE)
D_RIGID = 0.012        # rigid band inside a designable outline (covers the 10 um overhang)
D_BLEND = 0.004        # rigid -> Shepard transition width
R_BLEND = 0.060        # Shepard radius (mm)
R_FADE = 0.025         # full motion within this distance of the nearest source, fading to 0 at R_BLEND
MITRE_COS = float(os.environ.get('PAD_MITRE_COS', '0.7'))   # mitre clip: cos(half-angle) floor
DS_UM = 2.5            # outline sample spacing (um)
CAP_UM = 6.0           # per-generation |delta| cap (um)
CAP_FRAC = 0.35        # per-generation |delta| <= CAP_FRAC x local gap
Z_RIB, Z_RIB_SK = 0.025, 0.020
RIB_MIN_AREA = 3e-4    # drop cut ribbon pieces smaller than 300 um2 (mm2)
W0_POLY = Polygon([(0, 0), (1.5, -1.5), (1.5, 1.5)])


# ------------------------------------------------------------ spec
class PadSpec:
    """gpads: dict name -> dict(G0=Polygon (as-built ground pad = ledge + enclosed
    ground plane, closed along the chip edge), w=ledge width (mm)).  The ledge of
    each ground pad is regenerated every generation as the rim of width w along
    the ground pad's boundary (clipped at the chip edge) after the DC pads' 10-um
    exclusion zones have been removed from it."""

    def __init__(self, Q_OUT, Q_IN, cb_top, gpads, floor_total0, generation=0,
                 s_OUT=None, s_IN=None):
        self.Q_OUT = np.asarray(Q_OUT, float)
        self.Q_IN = np.asarray(Q_IN, float)
        self.cb_top = np.asarray(cb_top, float)
        self.gpads = dict(gpads)
        self.floor_total0 = floor_total0
        self.generation = int(generation)
        self.s_OUT = s_OUT
        self.s_IN = s_IN

    @classmethod
    def from_cad(cls, cad, comsol_npz):
        out = Outline('OUT', RM._clean_poly(_wkt.loads(cad['cap_OUT'])))
        inn = Outline('IN', RM._clean_poly(_wkt.loads(cad['cap_IN'])))
        sO, QO, _, _ = out.samples(DS_UM)
        sI, QI, _, _ = inn.samples(DS_UM)
        yt = np.linspace(-CB_T, CB_T, 65)
        cb_top = np.column_stack([np.full(65, CB_T), yt])
        stat = static_top_polygons(comsol_npz)
        # ground pads: each CAD ledge (FIELD ribbon piece) closed along the chip
        # edge and filled -> ledge + enclosed ground plane; ledge width from the
        # ledge's own maximum erosion radius
        pieces = []
        for k, P in stat.items():
            if not k.startswith('FIELD'):
                continue
            for i, g in enumerate(_poly_parts(P)):
                # ledge width: largest erosion radius at which a substantial part
                # of the piece survives (corner nubs excluded), w = 2 r + 1 um
                r = 0.0
                for rr in np.arange(0.002, 0.040, 0.0005):
                    if g.buffer(-rr).area < 0.02 * g.area:
                        break
                    r = rr
                pieces.append((f'{k}_{i}', g, float(2 * r + 0.001)))
        # pieces closer than 30 um belong to the same ground pad (the two CAD
        # L-pieces between the lead arms, separated by a notch): merge them with
        # a 15-um closing (also removes the notch), close each group along the
        # chip edge over its own y-extent and fill -> ground pad = ledge + enclosed
        # ground plane
        closed_all = unary_union([g for _, g, _ in pieces]).buffer(0.015, join_style='mitre').buffer(-0.015, join_style='mitre').buffer(0)
        gpads = {}
        for comp in _poly_parts(closed_all):
            members = [(nm, w) for nm, g, w in pieces if comp.intersects(g)]
            if not members:
                continue
            strip = box(HALF - 2e-4, comp.bounds[1], HALF + 0.05, comp.bounds[3])
            body = unary_union([comp, strip]).buffer(0)
            filled = unary_union([Polygon(q.exterior) for q in _poly_parts(body)])
            G0 = filled.intersection(box(-1, -1, HALF, 1)).buffer(0)
            name = '+'.join(nm for nm, _ in members) if len(members) > 1 else members[0][0]
            gpads[name] = dict(G0=G0, w=float(max(w for _, w in members)))
        # consumable ground: z=0 floor faces + ground pads + pad necks + CB foot
        z = np.load(os.path.join(HERE, comsol_npz), allow_pickle=True)
        V, T, grp = z['V'], z['T'], z['group']
        tri = V[T]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
        m = (grp == 'FLOOR') & (nz > 0.99) & (tri[:, :, 2].max(1) < 1e-9)
        fl = unary_union([Polygon(t[:, :2]) for t in tri[m]]).buffer(1e-8).buffer(-1e-8)
        parts = [fl.intersection(W0_POLY)]
        parts += [v['G0'] for v in gpads.values()]
        parts += [neck_of(Polygon(QO)), neck_of(Polygon(QI))]
        parts += [Polygon([(0, 0), (CB_B, -CB_B), (CB_B, CB_B)])]
        floor_total0 = unary_union([p.buffer(2e-4) for p in parts]).buffer(-2e-4).buffer(0)
        return cls(QO, QI, cb_top, gpads, floor_total0, 0, sO, sI)

    def to_npz(self, path):
        np.savez(path, Q_OUT=self.Q_OUT, Q_IN=self.Q_IN, cb_top=self.cb_top,
                 generation=self.generation, s_OUT=self.s_OUT, s_IN=self.s_IN,
                 gpad_names=np.array(list(self.gpads)),
                 gpad_wkts=np.array([v['G0'].wkt for v in self.gpads.values()]),
                 gpad_w=np.array([v['w'] for v in self.gpads.values()], float),
                 floor_total0=self.floor_total0.wkt)

    @classmethod
    def from_npz(cls, path):
        z = np.load(path, allow_pickle=True)
        if 'gpad_names' not in z.files:
            raise ValueError(f'{path}: old (ribbon) spec format, not supported by the ledge model')
        gpads = {str(k): dict(G0=_wkt.loads(str(w)), w=float(ww))
                 for k, w, ww in zip(z['gpad_names'], z['gpad_wkts'], z['gpad_w'])}
        return cls(z['Q_OUT'], z['Q_IN'], z['cb_top'], gpads, _wkt.loads(str(z['floor_total0'])),
                   int(z['generation']), z['s_OUT'], z['s_IN'])

    @property
    def c(self):
        return float(self.cb_top[-1, 1])

    def cb_base(self):
        c = self.c
        cb = self.cb_top
        return np.column_stack([cb[:, 0] + CB_WALL, cb[:, 1] * (c + CB_WALL) / c])


def _rib_neck(poly):
    nk = poly.buffer(-REACH, join_style='mitre', mitre_limit=20.0).buffer(0)
    return nk


def ledge_geometry(G0, w, excl):
    """Current ground pad G = G0 - excl (the DC pads' 10-um exclusion zones);
    ledge = rim of width w along dG, clipped at the chip edge; one-sided
    overhang: neck = ledge minus the 10-um band along the OUTER (trench)
    boundary, sheer on the inner boundary.  Returns dict(G, top, neck, inner)
    with inner = the sheer-wall polylines (parts of d(G (-) w) inside G)."""
    G = G0.difference(excl).buffer(0)
    G = _fill_thin_holes(G.buffer(-1e-4).buffer(1e-4).buffer(0), 5e-4)
    if G.is_empty:
        return dict(G=G, top=Polygon(), neck=Polygon(), inner=[])
    ext = box(HALF - 1e-6, -1, HALF + 0.2, 1)
    Gx = unary_union([G, G.intersection(box(HALF - 3e-4, -1, HALF, 1)).buffer(0.2, join_style='mitre') .intersection(ext)]).buffer(0) if not G.intersection(box(HALF - 3e-4, -1, HALF, 1)).is_empty else G
    # Gx: G extended across the chip edge so that insets do not erode along it
    core = Gx.buffer(-w, join_style='mitre', mitre_limit=20.0).buffer(0)
    top = G.difference(core).buffer(0)
    band = Gx.difference(Gx.buffer(-REACH, join_style='mitre', mitre_limit=20.0)).buffer(0)
    neck = top.difference(band).buffer(0)
    inner = []
    if not core.is_empty:
        bnd = core.boundary.intersection(G.buffer(1e-6))
        for ln in (bnd.geoms if hasattr(bnd, 'geoms') else [bnd]):
            if ln.geom_type == 'LineString' and ln.length > 2e-3:
                inner.append(ln)
    return dict(G=G, top=top, neck=neck, inner=inner, Gx=Gx)


def ledge_ring(L, inset):
    """Part of a ledge top farther than `inset` from its OUTER (trench-side)
    boundary (inset 0 = the whole top, REACH = the neck)."""
    if inset <= 1e-9:
        return L['top']
    return L['top'].intersection(L['Gx'].buffer(-inset, join_style='mitre', mitre_limit=20.0)).buffer(0)


def _thin(idx, val, k):
    """Keep, out of every k consecutive selected samples, the one with the
    smallest val (the tightest constraint)."""
    idx = np.asarray(idx, int)
    if len(idx) == 0:
        return idx
    out = []
    for g in range(0, len(idx), k):
        grp = idx[g:g + k]
        out.append(grp[np.argmin(val[grp])])
    return np.array(out, int)


def _poly_parts(p):
    return [g for g in (p.geoms if hasattr(p, 'geoms') else [p]) if isinstance(g, Polygon) and not g.is_empty]


def _polyline_normals(Q, closed=True):
    """Outward normals (CCW polyline) with mitre at the vertices."""
    Qn = np.vstack([Q, Q[:1]]) if closed else Q
    seg = np.diff(Qn, axis=0)
    ln = np.maximum(np.linalg.norm(seg, axis=1), 1e-12)
    t = seg / ln[:, None]
    en = np.stack([t[:, 1], -t[:, 0]], axis=1)
    if closed:
        nprev = np.roll(en, 1, axis=0)
    else:
        nprev = np.vstack([en[:1], en[:-1]])
        en = np.vstack([en, en[-1:]])
        nprev = np.vstack([nprev, en[-1:]]) if len(nprev) < len(en) else nprev
    bis = nprev + en[:len(nprev)]
    bl = np.linalg.norm(bis, axis=1)
    cos_half = np.clip(0.5 * bl, MITRE_COS, None)     # mitre length <= 1/MITRE_COS (blunted at sharp corners)
    vn = bis / np.maximum(bl, 1e-12)[:, None] / cos_half[:, None]
    tang = 0.5 * (t + np.roll(t, 1, axis=0)) if closed else t[:len(vn)]
    tang = tang / np.maximum(np.linalg.norm(tang, axis=1), 1e-12)[:, None]
    return vn, tang


# ------------------------------------------------------------ wedge
class PadWedge:
    def __init__(self, h_pad=0.0045, comsol_npz='m2_mesh_L3.npz', spec=None, verbose=False,
                 h_floor=None, h_cb=None):
        t0 = time.time()
        self.h = h_pad
        self.comsol_npz = comsol_npz
        self.opts = dict(h_pad=h_pad, comsol_npz=comsol_npz, h_floor=h_floor, h_cb=h_cb)
        self.cad = extract_cad()
        self.spec = spec if spec is not None else PadSpec.from_cad(self.cad, comsol_npz)
        sp = self.spec
        # charts on the CAD outlines (fixed); current outlines Q at the chart samples
        self.out0 = Outline('OUT', RM._clean_poly(_wkt.loads(self.cad['cap_OUT'])))
        self.inn0 = Outline('IN', RM._clean_poly(_wkt.loads(self.cad['cap_IN'])))
        self.cbf = CBFace(sp.cb_top)
        self.n_par = self.out0.n_knots + self.inn0.n_knots + self.cbf.n_par
        self.sl = {'OUT': slice(0, self.out0.n_knots),
                   'IN': slice(self.out0.n_knots, self.out0.n_knots + self.inn0.n_knots),
                   'CB': slice(self.out0.n_knots + self.inn0.n_knots, self.n_par)}
        self.static = static_top_polygons(comsol_npz)
        self.cap = {}
        for nm, Q in (('OUT', sp.Q_OUT), ('IN', sp.Q_IN)):
            parts = _poly_parts(Polygon(Q).buffer(0))
            self.cap[nm] = max(parts, key=lambda g: g.area)
        self.neck = {k: neck_of(v) for k, v in self.cap.items()}
        self.cb_top_poly = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
        self.cb_base_pts = sp.cb_base()
        self.cb_base_poly = Polygon(np.vstack([[0, 0], self.cb_base_pts])).buffer(0)
        excl = unary_union([self.cap['OUT'].buffer(G_MIN), self.cap['IN'].buffer(G_MIN)]).buffer(0)
        self.ledges = {k: ledge_geometry(v['G0'], v['w'], excl) for k, v in sp.gpads.items()}
        self.rib_neck = {k: v['neck'] for k, v in self.ledges.items()}
        self.floor_poly = self._floor_polygon()
        self._build_mesh(verbose)
        self._build_sources()
        self._build_field()
        self.bounds = self._bounds()
        if verbose:
            _log(f'PadWedge gen {sp.generation}: N={self.N} n_par={self.n_par} ({time.time()-t0:.1f}s)')

    # ---------------------------------------------------------------- geometry
    def _floor_polygon(self):
        sp = self.spec
        occ = [self.neck['OUT'], self.neck['IN'], self.cb_base_poly] + list(self.rib_neck.values())
        fl = sp.floor_total0.difference(unary_union(occ)).intersection(W0_POLY).buffer(0)
        fl = fl.buffer(-1e-4).buffer(1e-4).buffer(0)
        return _fill_thin_holes(fl, 5e-4)

    def _build_mesh(self, verbose):
        h = self.h
        parts, fam, cpy, tag = [], [], [], []

        def add(T, f, c, t):
            if len(T):
                parts.append(np.asarray(T, float))
                fam.append(np.full(len(T), FAMILIES.index(f)))
                cpy.append(np.full(len(T), c))
                tag.append(np.full(len(T), t))
        for nm in ('OUT', 'IN'):
            pm = pad_mesh(self.cap[nm], h, nm, neck=self.neck[nm], top_skirt_only=True)
            add(pm['top'], nm, 0, f'{nm}_top')
            add(pm['skirt'], nm, 0, f'{nm}_skirt')
        cb = centerbox_mesh_curved(self.spec.cb_top, self.cb_base_pts, self.opts['h_cb'] or 0.7 * h)
        add(cb['top'], 'GND', 0, 'CB_top')
        add(cb['wall'], 'GND', 0, 'CB_wall')
        for k, L in self.ledges.items():
            for j, g in enumerate(_poly_parts(L['top'])):
                rm_ = pad_mesh(g, h * 1.6, f'{k}_{j}', neck=L['neck'].intersection(g).buffer(0),
                               top_skirt_only=True, z_top=Z_RIB, z_sk=Z_RIB_SK)
                add(rm_['top'], 'GND', 0, 'RIB_top')
                add(rm_['skirt'], 'GND', 0, 'RIB_skirt')
            # sheer inner walls (z 0 -> 20 below the 20-25 skirt) along d(G (-) w)
            for ln in L['inner']:
                P = RM.resample(np.asarray(ln.coords), h * 1.6)
                Lp = np.column_stack([P, np.full(len(P), Z_RIB_SK)])
                Rp = np.column_stack([P, np.zeros(len(P))])
                add(patch(Lp, Rp, max(2, int(np.ceil(Z_RIB_SK / (h * 1.6))))), 'GND', 0, 'RIB_wall')
        add(graded_mesh(self.floor_poly, self.opts['h_floor'] or 1.2 * h, 0.0), 'GND', 0, 'FLOOR')
        # static pillars from COMSOL (bare faces and z=0 bottoms dropped)
        z = np.load(os.path.join(HERE, self.comsol_npz), allow_pickle=True)
        V, T, ent, grp = z['V'], z['T'], z['ent'], z['group']
        tri = V[T]
        fj = json.load(open(os.path.join(DC, 'validation_data/texladder/texLadder2_richBareWall_faces.json')))
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
        drop = np.isin(ent, fj['bare']) | ((nz < -0.99) & (tri[:, :, 2].max(1) < 1e-9))
        for g in np.unique(grp):
            if not g.startswith('PILLAR'):
                continue
            m = (grp == g) & ~drop
            f, c = GROUP_FAMILY[g]
            Tc = clip_wedge(tri[m])
            add(Tc, f, c, f'S_{g}')
        self.tris0 = np.concatenate(parts)
        self.family = np.concatenate(fam)
        self.copy = np.concatenate(cpy)
        self.tag = np.concatenate(tag)
        self.N = len(self.tris0)
        self.movable = ~np.char.startswith(self.tag.astype(str), 'S_')

    # ---------------------------------------------------------------- field
    def _build_sources(self):
        """Dense samples of the current designable outlines (with basis rows
        and directions) and of the static outlines (zero displacement)."""
        sp = self.spec
        src_xy, src_dir, src_tan, src_B, src_kind = [], [], [], [], []
        self.samples = {}
        for nm, o0, Q, s0 in (('OUT', self.out0, sp.Q_OUT, sp.s_OUT), ('IN', self.inn0, sp.Q_IN, sp.s_IN)):
            vn, tn = _polyline_normals(Q, closed=True)
            B = o0.basis(s0)
            dB = o0.basis(s0, 1)
            d2B = o0.basis(s0, 2)
            Bfull = np.zeros((len(s0), self.n_par))
            Bfull[:, self.sl[nm]] = B
            self.samples[nm] = dict(s=s0, xy=Q, n=vn, t=tn, B=Bfull, dB=dB, d2B=d2B,
                                    fixed=o0._fixed_mask(s0))
            src_xy.append(Q)
            src_dir.append(vn)
            src_tan.append(tn)
            src_B.append(Bfull)
            src_kind.append(np.full(len(Q), {'OUT': 0, 'IN': 1}[nm]))
        # centerbox base outline as sources (its displacement field, see class doc)
        cb = self.cb_base_pts
        t = np.linspace(0, 1, len(cb))
        Bcb = np.zeros((len(cb), self.n_par))
        Bcb[:, self.sl['CB']] = self.cbf.basis(t)
        c = sp.c
        # x-displacement = (x/c) dc + 1 * (delta(t) - dc) = delta(t) (psi = 1 on the base)
        # y-displacement = (y/c) dc ; dc = first CB parameter (corner)
        Bx = Bcb.copy()
        By = np.zeros_like(Bcb)
        By[:, self.sl['CB'].start] = cb[:, 1] / c
        self.samples['CB'] = dict(xy=cb, Bx=Bx, By=By)
        # static zero sources: pillar podium tops, chip edge, diagonals
        zs = []
        for k, P in self.static.items():
            if not k.startswith('PILLAR'):
                continue
            for g in _poly_parts(P):
                ring = np.asarray(g.exterior.coords)
                zs.append(RM.resample(ring, DS_UM * UM))
        zs.append(np.column_stack([np.full(200, HALF), np.linspace(-HALF, HALF, 200)]))
        dd = np.linspace(0.05, 0.52, 200)
        zs.append(np.column_stack([dd, dd]))
        zs.append(np.column_stack([dd, -dd]))
        self.src_xy = np.vstack(src_xy + [cb] + zs)
        n_pad = sum(len(q) for q in src_xy)
        n_cb = len(cb)
        self.src_n_pad, self.src_n_cb = n_pad, n_cb
        self.src_dir = np.vstack(src_dir)
        self.src_tan = np.vstack(src_tan)
        self.src_B = np.vstack(src_B)
        self.src_kind = np.concatenate(src_kind)
        self.src_tree = cKDTree(self.src_xy)

    def phi_at(self, xy, tags=None):
        """Affine displacement field: (n, 2, n_par)."""
        xy = np.asarray(xy, float)
        n = len(xy)
        Phi = np.zeros((n, 2, self.n_par))
        sp = self.spec
        # --- centerbox vertices (tags CB_*): explicit map
        is_cb = np.zeros(n, bool) if tags is None else np.char.startswith(tags.astype(str), 'CB')
        if is_cb.any():
            p = xy[is_cb]
            c = sp.c
            xe = np.interp(p[:, 1], sp.cb_top[:, 1], sp.cb_top[:, 0])
            psi = np.clip((p[:, 0] - np.abs(p[:, 1])) / np.maximum(xe - np.abs(p[:, 1]), 1e-6), 0, 1)
            tt = np.clip((p[:, 1] + c) / (2 * c), 0, 1)
            Bt = self.cbf.basis(tt)
            k0 = self.sl['CB'].start
            Px = np.zeros((len(p), self.n_par))
            Px[:, self.sl['CB']] = psi[:, None] * Bt
            Px[:, k0] += (p[:, 0] / c) - psi * 1.0        # (x/c) dc - psi dc
            Py = np.zeros((len(p), self.n_par))
            Py[:, k0] = p[:, 1] / c
            Phi[is_cb, 0] = Px
            Phi[is_cb, 1] = Py
        rest = np.nonzero(~is_cb)[0]
        if len(rest) == 0:
            return Phi
        P = xy[rest]
        # Shepard blend (1/d^2) of the sources within R_BLEND: exact at the
        # outlines, ~96% own-side at the neck edge of a 40 um pad, smooth
        # across corners and trenches (static sources carry zero displacement)
        nb = self.src_tree.query_ball_point(P, R_BLEND)
        dmin_all, _ = self.src_tree.query(P)
        n_pad, n_cb = self.src_n_pad, self.src_n_cb
        Bx_cb, By_cb = self.samples['CB']['Bx'], self.samples['CB']['By']
        for k, idx in enumerate(rest):
            ids = np.asarray(nb[k], int)
            if len(ids) == 0:
                continue
            d = np.sqrt(np.sum((self.src_xy[ids] - P[k]) ** 2, axis=1))
            # 1/d^2 (linear-like blend across a gap); the blended displacement is
            # then faded to zero between R_FADE and R_BLEND from the nearest source
            # (an un-normalised fade: vertices deep inside a wide pad stop moving
            # continuously)
            w = 1.0 / (d ** 2 + 1e-12)
            w /= w.sum()
            fade = float(np.clip((R_BLEND - dmin_all[k]) / (R_BLEND - R_FADE), 0.0, 1.0))
            w *= fade
            row_x = np.zeros(self.n_par)
            row_y = np.zeros(self.n_par)
            mp = ids < n_pad
            if mp.any():
                pid = ids[mp]
                wp = w[mp]
                row_x += (wp[:, None] * self.src_dir[pid, 0:1] * self.src_B[pid]).sum(0)
                row_y += (wp[:, None] * self.src_dir[pid, 1:2] * self.src_B[pid]).sum(0)
            mc = (ids >= n_pad) & (ids < n_pad + n_cb)
            if mc.any():
                j = ids[mc] - n_pad
                wc = w[mc]
                row_x += (wc[:, None] * Bx_cb[j]).sum(0)
                row_y += (wc[:, None] * By_cb[j]).sum(0)
            Phi[idx, 0] = row_x
            Phi[idx, 1] = row_y
        return Phi

    def _dB_row(self, i):
        """d delta/ds basis row (full length) for pad source i."""
        n_out = len(self.samples['OUT']['s'])
        row = np.zeros(self.n_par)
        if i < n_out:
            row[self.sl['OUT']] = self.samples['OUT']['dB'][i]
        else:
            row[self.sl['IN']] = self.samples['IN']['dB'][i - n_out]
        return row

    def _build_field(self):
        Vm = self.tris0[self.movable].reshape(-1, 3)
        tagv = np.repeat(self.tag[self.movable], 3)
        Phi2 = self.phi_at(Vm[:, :2], tagv)
        Phi = np.zeros((len(Vm), 3, self.n_par))
        Phi[:, :2, :] = Phi2
        self.Phi = Phi

    def tris(self, a):
        a = np.asarray(a, float).reshape(-1)
        T = self.tris0.copy()
        Vm = T[self.movable].reshape(-1, 3) + self.Phi @ a
        T[self.movable] = Vm.reshape(-1, 3, 3)
        return T

    # ---------------------------------------------------------------- constraints
    def _bounds(self):
        lo = np.full(self.n_par, -CAP_UM * UM)
        hi = np.full(self.n_par, CAP_UM * UM)
        for nm, o0 in (('OUT', self.out0), ('IN', self.inn0)):
            sl = self.sl[nm]
            fixed = o0.knot_fixed
            lo[sl][fixed] = 0.0
            hi[sl][fixed] = 0.0
            lo_s, hi_s = lo[sl], hi[sl]
            lo_s[fixed] = 0.0
            hi_s[fixed] = 0.0
            lo[sl] = lo_s
            hi[sl] = hi_s
        return lo, hi

    extra_rows = None      # optional (G_extra, h_extra) appended by the driver

    def constraints(self):
        """G a <= h (linearised on the current outline samples)."""
        G, h = [], []
        if self.extra_rows is not None:
            Ge, he = self.extra_rows
            G += [np.asarray(r, float) for r in np.atleast_2d(Ge)]
            h += [float(v) for v in np.atleast_1d(he)]
        sp = self.spec
        others = {'OUT': ['IN'], 'IN': ['OUT']}
        stat_polys = [g for k, P in self.static.items() if k.startswith('PILLAR') for g in _poly_parts(P)]
        cb_base = self.cb_base_poly
        cb_ring = np.asarray(cb_base.exterior.coords)
        for nm in ('OUT', 'IN'):
            S = self.samples[nm]
            xy, nrm, B, dB, d2B = S['xy'], S['n'], S['B'], S['dB'], S['d2B']
            m = len(xy)
            # (a) gap >= G_MIN to the other pad (linearised, both sides move)
            for onm in others[nm]:
                O = self.samples[onm]
                tree = cKDTree(O['xy'])
                g, j = tree.query(xy)
                sel = np.nonzero(g < 0.030)[0]
                sel = _thin(sel, g, 2)
                for i in sel:
                    u = (O['xy'][j[i]] - xy[i]) / max(g[i], 1e-9)
                    row = -B[i] * np.dot(nrm[i], u) + O['B'][j[i]] * np.dot(O['n'][j[i]], u)
                    G.append(-row)                     # gap' = g + row >= gmin  ->  -row <= g - gmin
                    h.append(g[i] - min(G_MIN + 3e-4, g[i]))
            # (b) gap to static bodies and the centerbox base
            for P in stat_polys:
                ring = P.exterior
                dd = np.array([ring.distance(Point(q)) for q in xy])
                for i in _thin(np.nonzero(dd < 0.030)[0], dd, 2):
                    d = dd[i]
                    if True:
                        q = np.array(ring.interpolate(ring.project(Point(xy[i]))).coords[0])
                        u = (q - xy[i]) / max(d, 1e-9)
                        G.append(B[i] * np.dot(nrm[i], u))
                        h.append(d - min(G_MIN + 3e-4, d))
            # chip edge x = HALF: >= G_MIN except on the fixed lead-end segments
            de = HALF - xy[:, 0]
            for i in _thin(np.nonzero((de < 0.030) & ~S['fixed'])[0], de, 2):
                G.append(B[i] * nrm[i, 0])
                h.append(de[i] - min(G_MIN + 3e-4, de[i]))
            if nm == 'IN':
                ring = cb_base.exterior
                dd = np.array([ring.distance(Point(q)) for q in xy])
                for i in _thin(np.nonzero(dd < 0.030)[0], dd, 2):
                    d = dd[i]
                    if True:
                        q = np.array(ring.interpolate(ring.project(Point(xy[i]))).coords[0])
                        u = (q - xy[i]) / max(d, 1e-9)
                        # nearest base sample for the CB displacement
                        jb = int(np.argmin(np.linalg.norm(self.cb_base_pts - q, axis=1)))
                        row = B[i] * np.dot(nrm[i], u) - (self.samples['CB']['Bx'][jb] * u[0] + self.samples['CB']['By'][jb] * u[1])
                        G.append(row)
                        h.append(d - min(G_MIN + 3e-4, d))
            # (c) cap width >= W_MIN (rays across the interior)
            w, jhit, cosj = self._width_rays(nm)
            o0 = self.out0 if nm == 'OUT' else self.inn0
            dv = np.min(np.abs(S['s'][:, None] - o0.cum[None, :]), axis=1)
            near_corner = np.minimum(dv, np.abs(S['s'] - o0.L)) < 0.005
            wsel = [i for i in range(m) if (np.isfinite(w[i]) and jhit[i] >= 0 and w[i] <= 0.060
                                            and cosj[i] >= 0.8)]
            for i in _thin(np.array(wsel, int), w, 2):
                row = -B[i] - B[jhit[i]] / cosj[i]
                G.append(row)
                h.append(w[i] - min(W_MIN, w[i]))
            # (d) smoothness of the resulting outline: |kappa + delta''| <= CURV_MAX,
            #     |dtheta + delta'| <= SLOPE_MAX, away from the CAD corners
            kap, dth, ok = self._outline_smoothness(nm)
            Bf = np.zeros((m, self.n_par))
            Bf[:, self.sl[nm]] = d2B
            Bf1 = np.zeros((m, self.n_par))
            Bf1[:, self.sl[nm]] = dB
            for i in np.nonzero(ok)[0][::3]:
                G += [Bf[i], -Bf[i], Bf1[i], -Bf1[i]]
                # where the current outline already exceeds a limit: no further increase
                h += [max(CURV_MAX - kap[i], 0.0), max(CURV_MAX + kap[i], 0.0),
                      max(SLOPE_MAX - dth[i], 0.0), max(SLOPE_MAX + dth[i], 0.0)]
            # (e) per-generation capacity: |delta_i| <= CAP_FRAC x local gap
            gap_loc = self._local_gap(nm)
            for i in _thin(np.arange(m), gap_loc, 2):
                cap = min(CAP_UM * UM, CAP_FRAC * gap_loc[i])
                G += [B[i], -B[i]]
                h += [cap, cap]
        # (f) centerbox: size >= CB_MIN_HALF, face stays right of the diagonals, capacity
        k0 = self.sl['CB'].start
        row = np.zeros(self.n_par)
        row[k0] = -1.0
        G.append(row)
        h.append(sp.c - CB_MIN_HALF)
        t = np.linspace(0, 1, 33)
        Bt = self.cbf.basis(t)
        y = -sp.c + 2 * sp.c * t
        xe = np.interp(y, sp.cb_top[:, 1], sp.cb_top[:, 0])
        for i in range(len(t)):
            row = np.zeros(self.n_par)
            row[self.sl['CB']] = -Bt[i]
            row[k0] += abs(y[i]) / sp.c
            G.append(row)
            h.append(max(xe[i] - abs(y[i]) - 0.003, 0.0))
            row2 = np.zeros(self.n_par)
            row2[self.sl['CB']] = Bt[i]
            G += [row2, -row2]
            h += [6e-3, 6e-3]
        h = np.asarray(h, float)
        self.n_h_neg = int((h < -1e-12).sum())
        return np.vstack(G), np.maximum(h, 0.0)        # a = 0 is always feasible

    def _width_rays(self, nm):
        S = self.samples[nm]
        xy, nrm = S['xy'], S['n']
        Q = Polygon(xy)
        ring = LineString(np.vstack([xy, xy[:1]]))
        m = len(xy)
        w = np.full(m, np.inf)
        jhit = np.full(m, -1)
        cosj = np.ones(m)
        tree = cKDTree(xy)
        for i in range(m):
            a = xy[i] - 2e-6 * nrm[i] / max(np.linalg.norm(nrm[i]), 1e-9)
            b = xy[i] - 0.2 * nrm[i] / max(np.linalg.norm(nrm[i]), 1e-9)
            inter = LineString([a, b]).intersection(ring)
            if inter.is_empty:
                continue
            pts = [inter] if inter.geom_type == 'Point' else [g for g in getattr(inter, 'geoms', []) if g.geom_type == 'Point']
            best = None
            for q in pts:
                qc = np.array(q.coords[0])
                d = np.linalg.norm(qc - xy[i])
                if d < 0.004:
                    continue
                j = tree.query(qc)[1]
                # skip hits on the immediate neighbourhood (< 15 um of arclength); tips are
                # handled by the antiparallel test (cos >= 0.8) in the constraint rows
                if min(abs(j - i), m - abs(j - i)) * DS_UM * UM < 0.015:
                    continue
                if best is None or d < best[0]:
                    best = (d, j)
            if best is not None:
                w[i], jhit[i] = best
                cosj[i] = max(float(np.dot(nrm[jhit[i]], -nrm[i])) / max(np.linalg.norm(nrm[jhit[i]]), 1e-9) / max(np.linalg.norm(nrm[i]), 1e-9), 0.25)
        return w, jhit, cosj

    def _outline_smoothness(self, nm):
        """Discrete curvature (1/mm) and tangent-angle change vs the CAD at
        the samples; ok = samples farther than 5 um from a CAD vertex."""
        S = self.samples[nm]
        o0 = self.out0 if nm == 'OUT' else self.inn0
        Q, s0 = S['xy'], S['s']
        m = len(Q)
        Qp, Qm = np.roll(Q, -3, axis=0), np.roll(Q, 3, axis=0)     # ~7.5 um baseline (noise-robust)
        e1, e2 = Q - Qm, Qp - Q
        l1, l2 = np.maximum(np.linalg.norm(e1, axis=1), 5e-4), np.maximum(np.linalg.norm(e2, axis=1), 5e-4)
        t1, t2 = e1 / np.maximum(l1, 1e-12)[:, None], e2 / np.maximum(l2, 1e-12)[:, None]
        cross = t1[:, 0] * t2[:, 1] - t1[:, 1] * t2[:, 0]
        ang = np.arcsin(np.clip(cross, -1, 1))
        kap = ang / np.maximum(0.5 * (l1 + l2), 1e-9)
        # tangent angle change vs CAD edge direction
        _, _, ie = o0.point(s0)
        th0 = np.arctan2(o0.tang[ie, 1], o0.tang[ie, 0])
        th = np.arctan2(t2[:, 1], t2[:, 0])
        dth = np.angle(np.exp(1j * (th - th0)))
        dv = np.min(np.abs(s0[:, None] - o0.cum[None, :]), axis=1)
        dv = np.minimum(dv, np.abs(s0 - o0.L))
        ok = dv > 0.005
        return kap, dth, ok

    def _local_gap(self, nm):
        """Distance from each sample to the nearest OTHER body (other pad,
        CB base, pillars, chip edge) -> per-generation capacity."""
        S = self.samples[nm]
        xy = S['xy']
        others = [self.cap['IN' if nm == 'OUT' else 'OUT'], self.cb_base_poly]
        others += [g for k, P in self.static.items() if k.startswith('PILLAR') for g in _poly_parts(P)]
        U = unary_union(others).boundary
        d = np.array([U.distance(Point(p)) for p in xy])
        d = np.minimum(d, np.abs(HALF - xy[:, 0]) + 1e-3)
        # also the pad's own opposite side (half width)
        w, _, _ = self._width_rays(nm)
        w = np.where(np.isfinite(w), w, 0.1)
        return np.maximum(np.minimum(d, 0.5 * w), 2e-3)

    def project(self, a):
        """Euclidean projection onto {G a <= h, lo <= a <= hi} (OSQP)."""
        import scipy.sparse as sps
        sys.path.insert(0, os.path.join(HERE, 'pylib'))
        import osqp
        G, h = self.constraints()
        lo, hi = self.bounds
        a = np.asarray(a, float)
        if np.all(G @ a <= h + 1e-12) and np.all(a >= lo - 1e-12) and np.all(a <= hi + 1e-12):
            return a.copy()
        n = self.n_par
        A = sps.vstack([sps.csc_matrix(G), sps.identity(n, format='csc')], format='csc')
        l = np.concatenate([np.full(len(h), -np.inf), lo])
        u = np.concatenate([h, hi])
        prob = osqp.OSQP()
        prob.setup(P=sps.identity(n, format='csc'), q=-a, A=A, l=l, u=u, verbose=False,
                   eps_abs=1e-9, eps_rel=1e-9, max_iter=20000, polish=True)
        res = prob.solve()
        x = np.asarray(res.x, float)
        if not np.all(np.isfinite(x)):
            return np.zeros_like(a)
        # residual clean-up: cyclic halfspace projections on any violated row
        for _ in range(100):
            r = G @ x - h
            bad = np.nonzero(r > 1e-9)[0]
            if len(bad) == 0:
                break
            for i in bad:
                ri = np.dot(G[i], x) - h[i]
                if ri > 0:
                    x = x - ri * G[i] / np.dot(G[i], G[i])
        return np.clip(x, lo, hi)

    def wall_fraction(self, a):
        return 1.0          # remesh every iteration

    def mesh_health(self, a):
        A0 = tri_areas(self.tris0[self.movable])
        T = self.tris(a)
        A1 = tri_areas(T[self.movable])
        n0 = np.cross(self.tris0[self.movable][:, 1] - self.tris0[self.movable][:, 0],
                      self.tris0[self.movable][:, 2] - self.tris0[self.movable][:, 0])
        n1 = np.cross(T[self.movable][:, 1] - T[self.movable][:, 0],
                      T[self.movable][:, 2] - T[self.movable][:, 0])
        sign = np.sign((n0 * n1).sum(1))
        ratio = sign * A1 / np.maximum(A0, 1e-30)
        big = A0 >= 1e-7
        rb = ratio[big] if big.any() else ratio
        out = dict(min_ratio=float(rb.min()), max_ratio=float(rb.max()),
                   n_inverted=int((ratio <= 0).sum()), n_squeezed=int((rb < 0.2).sum()))
        bad = np.nonzero((ratio < 0.2) & big)[0]
        if len(bad):
            cen = T[self.movable][bad].mean(1)
            tags = self.tag[self.movable][bad]
            out['bad_examples'] = [(str(t), np.round(c * 1e3, 1).tolist()) for t, c in zip(tags[:6], cen[:6])]
        return out

    # ---------------------------------------------------------------- remesh
    def remesh(self, a):
        a = np.asarray(a, float)
        sp = self.spec
        newQ = {}
        for nm in ('OUT', 'IN'):
            S = self.samples[nm]
            delta = S['B'] @ a
            Qd = S['xy'] + delta[:, None] * S['n']
            # clean the offset outline: drop fold-over loops at concave corners
            # (buffer(0) + 0.1 um opening, largest part), snap to the chip edge,
            # then put every chart sample back ON the cleaned boundary
            poly = Polygon(Qd).buffer(0)
            parts = _poly_parts(poly)
            poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
            poly = poly.buffer(-1e-4).buffer(1e-4).buffer(0)
            parts = _poly_parts(poly)
            poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
            poly = _snap_edge(poly)
            parts = _poly_parts(poly)
            poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
            ring = poly.exterior
            if not ring.is_ccw:
                ring = LineString(np.asarray(ring.coords)[::-1])
            Lr = ring.length
            # chart samples mapped onto the cleaned ring PROPORTIONALLY by arclength
            # between landmarks = the chart's fixed (chip-edge) vertices, which do
            # not move: keeps the samples distinct and ordered even where a
            # fold-over loop was removed
            o0 = self.out0 if nm == 'OUT' else self.inn0
            s0 = S['s']
            fixed_v = np.nonzero(np.abs(o0.P[:, 0] - HALF) < 1e-6)[0]
            if len(fixed_v) >= 2:
                lm_s = o0.cum[fixed_v]                           # chart arclength of the landmarks
                lm_t = np.array([ring.project(Point(o0.P[i])) for i in fixed_v])
            else:
                lm_s = np.array([0.0])
                lm_t = np.array([ring.project(Point(Qd[0]))])
            order = np.argsort(lm_s)
            lm_s, lm_t = lm_s[order], lm_t[order]
            # close the loop: landmark k -> landmark k+1 (wrapping)
            Qn = np.zeros_like(Qd)
            nl = len(lm_s)
            for k in range(nl):
                sa, sb = lm_s[k], (lm_s[(k + 1) % nl] if k + 1 < nl else lm_s[0] + o0.L)
                ta, tb = lm_t[k], lm_t[(k + 1) % nl]
                if tb <= ta:
                    tb += Lr
                sel = ((s0 >= sa) & (s0 < sb)) if k + 1 < nl else ((s0 >= sa) | (s0 < lm_s[0]))
                ss = np.where(s0 < sa, s0 + o0.L, s0)[sel]
                tt = ta + (ss - sa) / max(sb - sa, 1e-12) * (tb - ta)
                Qn[sel] = np.array([ring.interpolate(x % Lr).coords[0] for x in tt])
            # light smoothing along the outline (sigma = one sample, 2.5 um) damps the
            # sample-scale zigzags left by the re-mapping; fixed (chip-edge) samples untouched
            Qs = Qn.copy()
            Qs = 0.25 * np.roll(Qn, 1, axis=0) + 0.5 * Qn + 0.25 * np.roll(Qn, -1, axis=0)
            fx = S['fixed']
            Qs[fx] = Qn[fx]
            Qs[np.abs(Qs[:, 0] - HALF) < 1e-3, 0] = np.minimum(Qs[np.abs(Qs[:, 0] - HALF) < 1e-3, 0], HALF)
            newQ[nm] = Qs
        # centerbox face
        c = sp.c
        t = np.linspace(0, 1, len(sp.cb_top))
        d = self.cbf.basis(t) @ a[self.sl['CB']]
        dc = a[self.sl['CB'].start]
        cb_top = np.column_stack([sp.cb_top[:, 0] + d, sp.cb_top[:, 1] * (c + dc) / c])
        spec = PadSpec(newQ['OUT'], newQ['IN'], cb_top, sp.gpads, sp.floor_total0,
                       sp.generation + 1, sp.s_OUT, sp.s_IN)
        return PadWedge(spec=spec, **self.opts)

    def ledge_area(self):
        return float(sum(v['top'].area for v in self.ledges.values()))

    def outlines(self, a=None):
        """Current (or displaced) cap outlines, CB top and base for plotting."""
        a = np.zeros(self.n_par) if a is None else np.asarray(a, float)
        out = {}
        for nm in ('OUT', 'IN'):
            S = self.samples[nm]
            out[nm] = S['xy'] + (S['B'] @ a)[:, None] * S['n']
        out['CB_top'] = self.spec.cb_top
        out['CB_base'] = self.cb_base_pts
        return out


def snap_and_clean(Q):
    """Polygon from a dense outline: snap to the chip edge, fix self-touching."""
    return _snap_edge(Polygon(Q).buffer(0))


if __name__ == '__main__':
    t0 = time.time()
    W = PadWedge(verbose=True)
    print('N', W.N, 'n_par', W.n_par, 'movable', int(W.movable.sum()), 'time', round(time.time() - t0, 1))
    print({t: int((W.tag == t).sum()) for t in np.unique(W.tag)})
    G, h = W.constraints()
    print('constraints', G.shape, 'h min', h.min())
    lo, hi = W.bounds
    rng = np.random.default_rng(0)
    for nm, a in (('hi', W.project(hi)), ('lo', W.project(lo)),
                  ('rand', W.project(rng.uniform(-1, 1, W.n_par) * 8e-3))):
        t1 = time.time()
        hh = W.mesh_health(a)
        print(nm, {k: v for k, v in hh.items() if k != 'bad_examples'}, hh.get('bad_examples', [])[:3],
              '|a|max um', np.abs(a).max() * 1e3, f'({time.time()-t1:.1f}s)')
    a = W.project(rng.uniform(-1, 1, W.n_par) * 8e-3)
    Wx = W
    for g in range(1, 4):
        t1 = time.time()
        Wx = Wx.remesh(a)
        hh = Wx.mesh_health(np.zeros(Wx.n_par))
        a = Wx.project(rng.uniform(-1, 1, Wx.n_par) * 8e-3)
        h2 = Wx.mesh_health(a)
        print(f'gen{g}: N={Wx.N} ({time.time()-t1:.1f}s) health@0 inv {hh["n_inverted"]}; random step inv {h2["n_inverted"]} ratio {h2["min_ratio"]:.2f} |a|max {np.abs(a).max()*1e3:.1f} um; ribbons area {sum(v.area for v in Wx.spec.ribbons.values())*1e6:.0f} um2; floor {Wx.floor_poly.area*1e6:.0f}')
    Wx.spec.to_npz('/tmp/claude-1000/-home-openam-Desktop-Nate-ionTrapsDC/5ba47862-a55c-4303-9fb0-77b595639d6e/scratchpad/padspec_test.npz')
