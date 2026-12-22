"""co_geom.py -- joint RF/DC geometry for the co-design (2026-09-14).

Frames: DC LAYOUT frame (mm, pads on the +x axis, towers on the diagonals, DC wedge
W0 = {x > |y|}) and the RF DESIGN frame (blade on +x).  layout = rot(+45 deg)(design).

Fundamental domain of the shared C4 BEM: the DC bodies of W0 (PadWedge mesh with the
static COMSOL pillar panels dropped) UNION the whole (+,+) tower: blade lateral surface,
top cap, foot pad strip (RF spline, differentiable in phi) and the podium top + skirt
(CDT, static within an iteration).  Podium(phi) = (foot(phi) (+) 10 um) U trace strip.

CoPadWedge = PadWedge with the podium as the MOVING obstacle (gap rows, Shepard zero
sources), the podium neck removed from the ground plane, the ledges cut by the podium's
10-um exclusion, the CB corner kept >= 10 um from the podium ring; push_aside() carves
the podium's exclusion zone out of the DC caps (chart samples re-mapped as in remesh).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from shapely.affinity import rotate as _rot
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

RF = os.environ.get('CO_RF_REPO', '/home/openam/Desktop/Nate/ionTrapsClaude_06172026')
DC = os.environ.get('CO_DC_REPO', '/home/openam/Desktop/Nate/ionTrapsDC')
DCR = os.path.join(DC, 'invdes_rich')
for _p in (RF, DC, DCR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# RF forward-map conventions of the CAD campaign (read at import by invdes_tools)
os.environ.setdefault('IONTRAP_R_ION_CLEAR', '0.065')
os.environ.setdefault('IONTRAP_PLANE_MARGIN', '0')
os.environ.setdefault('IONTRAP_FREEZE_BOTTOM', '0')

from invdes_tools import forward_phi_map, _closed_curve_torch, _periodic_cubic_eval_matrix  # noqa: E402
import rich_mesher as RM                                                            # noqa: E402
from rich_mesher import (HALF, REACH, FAMILIES, _fill_thin_holes, graded_mesh, patch,   # noqa: E402
                         resample, neck_of)
import pad_wedge as PW                                                              # noqa: E402
from pad_wedge import PadWedge, PadSpec, ledge_geometry, _poly_parts, _polyline_normals  # noqa: E402
from pad_param import G_MIN, static_top_polygons                                    # noqa: E402

DT = torch.float64
Z_PAD = 0.030            # podium / pad top (mm) == RF Z_PLANE == foot z
Z_SK = 0.025             # skirt bottom (m3 metallization: top + 5 um skirt)
POD_R = 0.010            # podium margin around the foot (RF study 'ez')
POD_HALF_W = 0.035       # trace half-width (CAD)
POD_X_END = 0.6721       # trace end (design frame) before the corner taper
POD_CORNER = 0.7071      # chip corner on the diagonal
ROT_DEG = 45.0           # design -> layout
_R45 = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)], [np.sin(np.pi / 4), np.cos(np.pi / 4)]])

HERE = os.path.dirname(os.path.abspath(__file__))
CAD_PKG = os.path.join(RF, 'erNewXparam_invDes_results/cad_init_study/lr3e4_activeset/modal/pkg')


def load_rf_init():
    zs = np.loadtxt(os.path.join(CAD_PKG, 'zs_cad.txt'))[:, 0]
    phi = np.loadtxt(os.path.join(CAD_PKG, 'anchor_cad75.txt')).reshape(13, 30, 2)
    return zs, phi


def to_layout(xy):
    """(n,2) design-frame -> layout-frame (numpy)."""
    return np.asarray(xy, float) @ _R45.T


def to_design(xy):
    return np.asarray(xy, float) @ _R45


# =============================================================== RF blade (torch)
class BladeBuilder:
    """RF tower panels from raw phi: blade lateral surface (n_v x n_u full loop), top cap
    fan, foot pad strip (foot -> foot + 10 um at z = Z_PAD); all in the LAYOUT frame and
    differentiable in phi (torch).  Same spline construction as bem_engine.BEMEngine with
    the full closed loop of rf3d_engine.BEMEngine3D."""

    def __init__(self, zs, phi_anchor, n_u=80, n_v=40):
        from scipy.interpolate import CubicSpline
        self.zs = np.asarray(zs, float).ravel()
        self.Nz = len(self.zs)
        self.n_u, self.n_v = int(n_u), int(n_v)
        phi_anchor = np.asarray(phi_anchor, float).reshape(self.Nz, -1, 2)
        Nc = phi_anchor.shape[1]
        self.L = 2 * Nc - 2
        tk = np.arange(self.L) / self.L
        qu = np.linspace(0.0, 1.0, self.n_u + 1)
        self.Wu = _periodic_cubic_eval_matrix(tk, qu)                 # (n_u+1, L) full loop
        zv = np.linspace(self.zs[0], self.zs[-1], self.n_v + 1)
        B = np.zeros((self.n_v + 1, self.Nz))
        for k in range(self.Nz):
            e = np.zeros(self.Nz)
            e[k] = 1.0
            B[:, k] = CubicSpline(self.zs, e, bc_type='natural')(zv)
        self.Bz, self.zv = B, zv
        self._Wu_t = torch.as_tensor(self.Wu, dtype=DT)
        self._Bz_t = torch.as_tensor(B, dtype=DT)
        self._R_t = torch.as_tensor(_R45, dtype=DT)
        self.blade_tris = self._grid_tris(self.n_v + 1, self.n_u + 1)
        self._cap_r = [1.0, 0.7, 0.4]
        nr, nu1 = len(self._cap_r), self.n_u + 1
        ring_tris = self._grid_tris(nr, nu1)
        cid = nr * nu1
        last = np.arange((nr - 1) * nu1, nr * nu1)
        fan = np.stack([last[:-1], last[1:], np.full(nu1 - 1, cid)], axis=1)
        self.cap_tris_idx = np.concatenate([ring_tris, fan], axis=0)
        self._pad_s = np.array([0.0, 1 / 3, 2 / 3, 1.0]) * POD_R
        self.pad_tris_idx = self._grid_tris(len(self._pad_s), nu1)
        with torch.no_grad():
            loops = self.loops(torch.as_tensor(phi_anchor, dtype=DT))
        foot = self.Wu @ loops[0].numpy()
        cen = loops[0].numpy().mean(axis=0)
        tang = np.gradient(foot, axis=0)
        nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-30
        self._pad_nrm_flip = bool((((foot - cen[None]) * nrm).sum(1) < 0).mean() > 0.5)
        self.n_blade = len(self.blade_tris)
        self.n_cap = len(self.cap_tris_idx)
        self.n_pad = len(self.pad_tris_idx)

    @staticmethod
    def _grid_tris(nrow, ncol):
        idx = np.arange(nrow * ncol).reshape(nrow, ncol)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                               np.stack([a, c, d], -1).reshape(-1, 3)], axis=0)

    def loops(self, phi_t):
        cp, _ = forward_phi_map(phi_t, self.zs, freeze_bottom=False)
        return torch.stack([_closed_curve_torch(cp[k, :, :2]) for k in range(self.Nz)], dim=0)

    def foot_dense(self, phi, n=400):
        """Dense foot loop (design frame, numpy) from the periodic cubic spline."""
        with torch.no_grad():
            lp = self.loops(torch.as_tensor(np.asarray(phi, float), dtype=DT))[0].numpy()
        tk = np.arange(self.L) / self.L
        W = _periodic_cubic_eval_matrix(tk, np.linspace(0, 1, n, endpoint=False))
        return W @ lp

    def tris(self, phi_t):
        """(blade+cap+pad, 3, 3) torch tensor in the LAYOUT frame, graph-attached to phi_t."""
        loops = self.loops(phi_t)                                     # (Nz, L, 2) design frame
        ring = torch.einsum('ul,klx->kux', self._Wu_t, loops)          # (Nz, n_u+1, 2)
        xy = torch.einsum('vk,kux->vux', self._Bz_t, ring)             # (n_v+1, n_u+1, 2)
        z = torch.as_tensor(self.zv, dtype=DT)[:, None, None].expand(self.n_v + 1, self.n_u + 1, 1)
        bv = torch.cat([xy, z], dim=-1).reshape(-1, 3)
        blade = bv[self.blade_tris]
        top = ring[-1]
        cen = torch.stack([top[:, 0].mean(), torch.zeros((), dtype=DT)])
        rings = [cen[None, :] + r * (top - cen[None, :]) for r in self._cap_r]
        Vc = torch.cat(rings + [cen[None, :]], dim=0)
        Vc = torch.cat([Vc, torch.full((Vc.shape[0], 1), float(self.zs[-1]), dtype=DT)], dim=-1)
        cap = Vc[self.cap_tris_idx]
        foot = ring[0]
        t = torch.zeros_like(foot)
        t[1:-1] = foot[2:] - foot[:-2]
        t[0] = foot[1] - foot[0]
        t[-1] = foot[-1] - foot[-2]
        n = torch.stack([t[:, 1], -t[:, 0]], dim=1)
        n = n / (torch.linalg.norm(n, dim=1, keepdim=True) + 1e-30)
        if self._pad_nrm_flip:
            n = -n
        Vp = torch.cat([foot + s * n for s in self._pad_s], dim=0)
        Vp = torch.cat([Vp, torch.full((Vp.shape[0], 1), Z_PAD, dtype=DT)], dim=-1)
        pad = Vp[self.pad_tris_idx]
        T = torch.cat([blade, cap, pad], dim=0)
        xy_l = T[..., :2] @ self._R_t.T
        return torch.cat([xy_l, T[..., 2:]], dim=-1)

    def tris_np(self, phi):
        with torch.no_grad():
            return self.tris(torch.as_tensor(np.asarray(phi, float), dtype=DT)).numpy()

    def vjp(self, phi, dFdx):
        """dF/dphi (Nz,Nc,2) from dF/dx on the tower panels (n_tower,3,3, layout frame)."""
        phi_t = torch.as_tensor(np.asarray(phi, float), dtype=DT).requires_grad_(True)
        T = self.tris(phi_t)
        (g,) = torch.autograd.grad(T, phi_t, grad_outputs=torch.as_tensor(np.asarray(dFdx, float), dtype=DT))
        return g.numpy()


# =============================================================== podium polygons
def foot_polygon_layout(builder, phi):
    return Polygon(to_layout(builder.foot_dense(phi))).buffer(0)


def podium_polygon(builder, phi):
    """Podium top outline (LAYOUT frame, full (+,+) tower): (foot (+) 10 um) U trace strip."""
    fd = builder.foot_dense(phi)                       # design frame
    x_back = float(fd[:, 0].max())
    ring = Polygon(fd).buffer(POD_R, join_style=1, resolution=32)
    x0 = min(x_back + POD_R - 0.030, POD_X_END - 0.05)
    strip = Polygon([(x0, -POD_HALF_W), (POD_X_END, -POD_HALF_W), (POD_CORNER, 0.0),
                     (POD_X_END, POD_HALF_W), (x0, POD_HALF_W)])
    pod = unary_union([ring, strip]).buffer(0)
    pod = max(_poly_parts(pod), key=lambda g: g.area)
    return _rot(pod, ROT_DEG, origin=(0, 0)).buffer(0)


def cad_podium_full(comsol_npz='m2_mesh_L3.npz'):
    """CAD podium top polygon of the (+,+) tower (layout frame, hole = CAD foot)."""
    z = np.load(os.path.join(DCR, comsol_npz), allow_pickle=True)
    V, T, grp = z['V'], z['T'], z['group']
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
    m = (grp == 'PILLAR_pxpy') & (nz > 0.99) & (np.abs(tri[:, 0, 2] - Z_PAD) < 1e-6)
    return unary_union([Polygon(t[:, :2]) for t in tri[m]]).buffer(1e-8).buffer(-1e-8)


def podium_mesh(pod, foot_poly, h, h_top=None):
    """Podium top sheet (z = Z_PAD, minus the foot + strip annulus) + 5-um skirt along the
    podium outline (no skirt on the chip-edge segments).  Returns dict(top, skirt)."""
    top_poly = pod.difference(foot_poly.buffer(POD_R, join_style=1, resolution=32)).buffer(0)
    top_poly = top_poly.buffer(-1e-4).buffer(1e-4).buffer(0)          # 0.1-um opening: no slivers
    parts = [g for g in _poly_parts(top_poly) if g.area > 4e-6]       # drop pieces < 4 um2
    top = np.concatenate([graded_mesh(g, h_top or h, Z_PAD) for g in parts]) if parts else np.zeros((0, 3, 3))
    skirt = []
    ring = np.asarray(pod.exterior.coords)
    segs, cur = [], [ring[0]]
    for a, b in zip(ring[:-1], ring[1:]):
        on_edge = (abs(a[0] - HALF) < 1e-3 and abs(b[0] - HALF) < 1e-3) or \
                  (abs(a[1] - HALF) < 1e-3 and abs(b[1] - HALF) < 1e-3)
        if on_edge:
            if len(cur) > 1:
                segs.append(np.array(cur))
            cur = [b]
        else:
            cur.append(b)
    if len(cur) > 1:
        segs.append(np.array(cur))
    for sg in segs:
        r = np.linalg.norm(sg, axis=1).mean()
        fac = 1.0 if r < 0.15 else (1.6 if r < 0.3 else 2.5)
        P = resample(sg, h * fac)
        Lp = np.column_stack([P, np.full(len(P), Z_PAD)])
        Rp = np.column_stack([P, np.full(len(P), Z_SK)])
        skirt.append(patch(Lp, Rp, 1))
    skirt = np.concatenate(skirt) if skirt else np.zeros((0, 3, 3))
    return dict(top=top, skirt=skirt)


# =============================================================== DC wedge with a moving podium
def _remap_samples(poly, S, o0):
    """PadWedge.remesh's chart re-mapping: put the chart samples of S (dict with 's', 'xy',
    'fixed') back on the cleaned ring of `poly` proportionally by arclength between the
    fixed chip-edge landmarks, then the one-sample smoothing.  (Verbatim logic.)"""
    poly = PW._snap_edge(poly)
    parts = _poly_parts(poly)
    poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
    ring = poly.exterior
    if not ring.is_ccw:
        ring = LineString(np.asarray(ring.coords)[::-1])
    Lr = ring.length
    s0 = S['s']
    fixed_v = np.nonzero(np.abs(o0.P[:, 0] - HALF) < 1e-6)[0]
    if len(fixed_v) >= 2:
        lm_s = o0.cum[fixed_v]
        lm_t = np.array([ring.project(Point(o0.P[i])) for i in fixed_v])
    else:
        lm_s = np.array([0.0])
        lm_t = np.array([ring.project(Point(S['xy'][0]))])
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
        Qn[sel] = np.array([ring.interpolate(x % Lr).coords[0] for x in tt])
    Qs = 0.25 * np.roll(Qn, 1, axis=0) + 0.5 * Qn + 0.25 * np.roll(Qn, -1, axis=0)
    fx = S['fixed']
    Qs[fx] = Qn[fx]
    m = np.abs(Qs[:, 0] - HALF) < 1e-3
    Qs[m, 0] = np.minimum(Qs[m, 0], HALF)
    return Qs


class CoPadWedge(PadWedge):
    """PadWedge whose pillar obstacles are the CURRENT podium polygons (layout frame; the
    (+,-) tower is the -90 deg image) and whose mesh carries no static pillar panels."""

    def __init__(self, podium, spec, h_pad=0.006, comsol_npz='m2_mesh_L3.npz', verbose=False,
                 h_floor=None, h_cb=None):
        import time
        t0 = time.time()
        self.podium = podium
        self.podium_neck = podium.buffer(-REACH, join_style='mitre', mitre_limit=20.0).buffer(0)
        self.h = h_pad
        self.comsol_npz = comsol_npz
        self.opts = dict(h_pad=h_pad, comsol_npz=comsol_npz, h_floor=h_floor, h_cb=h_cb, verbose=verbose)
        self.cad = RM.extract_cad()
        self.spec = spec
        sp = self.spec
        from pad_param import Outline, CBFace
        from shapely import wkt as _wkt
        self.out0 = Outline('OUT', RM._clean_poly(_wkt.loads(self.cad['cap_OUT'])))
        self.inn0 = Outline('IN', RM._clean_poly(_wkt.loads(self.cad['cap_IN'])))
        self.cbf = CBFace(sp.cb_top)
        self.n_par = self.out0.n_knots + self.inn0.n_knots + self.cbf.n_par
        self.sl = {'OUT': slice(0, self.out0.n_knots),
                   'IN': slice(self.out0.n_knots, self.out0.n_knots + self.inn0.n_knots),
                   'CB': slice(self.out0.n_knots + self.inn0.n_knots, self.n_par)}
        self.static = static_top_polygons(comsol_npz)
        self.static['PILLAR_pxpy'] = podium
        self.static['PILLAR_pxmy'] = _rot(podium, -90.0, origin=(0, 0)).buffer(0)
        self.cap = {}
        for nm, Q in (('OUT', sp.Q_OUT), ('IN', sp.Q_IN)):
            parts = _poly_parts(Polygon(Q).buffer(0))
            self.cap[nm] = max(parts, key=lambda g: g.area)
        self.neck = {k: neck_of(v) for k, v in self.cap.items()}
        self.cb_top_poly = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
        self.cb_base_pts = sp.cb_base()
        self.cb_base_poly = Polygon(np.vstack([[0, 0], self.cb_base_pts])).buffer(0)
        pods = [self.static['PILLAR_pxpy'], self.static['PILLAR_pxmy']]
        excl = unary_union([self.cap['OUT'].buffer(G_MIN), self.cap['IN'].buffer(G_MIN)]
                           + [p.buffer(G_MIN, join_style=1) for p in pods]).buffer(0)
        self.ledges = {k: ledge_geometry(v['G0'], v['w'], excl) for k, v in sp.gpads.items()}
        self.rib_neck = {k: v['neck'] for k, v in self.ledges.items()}
        self.floor_poly = self._floor_polygon()
        self._build_mesh(verbose)
        self._build_sources()
        self._build_field()
        self.bounds = self._bounds()
        if verbose:
            RM._log(f'CoPadWedge gen {sp.generation}: N={self.N} n_par={self.n_par} ({time.time()-t0:.1f}s)')

    def _floor_polygon(self):
        sp = self.spec
        pods = [self.static['PILLAR_pxpy'], self.static['PILLAR_pxmy']]
        pod_necks = [p.buffer(-REACH, join_style='mitre', mitre_limit=20.0).buffer(0) for p in pods]
        occ = [self.neck['OUT'], self.neck['IN'], self.cb_base_poly] + list(self.rib_neck.values()) + pod_necks
        fl = sp.floor_total0.difference(unary_union(occ)).intersection(PW.W0_POLY).buffer(0)
        fl = fl.buffer(-1e-4).buffer(1e-4).buffer(0)
        return _fill_thin_holes(fl, 5e-4)

    def _build_mesh(self, verbose):
        super()._build_mesh(verbose)
        keep = ~np.char.startswith(self.tag.astype(str), 'S_')
        keep &= _nondegenerate(self.tris0)          # zero-area / zero-edge panels give NaN in the BEM matrix
        self.tris0, self.family, self.copy, self.tag = self.tris0[keep], self.family[keep], self.copy[keep], self.tag[keep]
        self.N = len(self.tris0)
        self.movable = np.ones(self.N, bool)

    def constraints(self):
        """PadWedge rows + the centerbox corner vs the podium ring (>= G_MIN)."""
        G, h = super().constraints()
        sp = self.spec
        c = sp.c
        corner = Point(c + 0.008, c + 0.008)
        d = self.podium.exterior.distance(corner)
        # corner moves by dc*(1,1): d' ~ d - sqrt(2) dc  (podium in front of the corner along the diagonal)
        row = np.zeros(self.n_par)
        row[self.sl['CB'].start] = np.sqrt(2.0)
        return np.vstack([G, row[None]]), np.concatenate([h, [max(d - G_MIN, 0.0)]])

    def remesh(self, a, podium=None):
        return CoPadWedge(podium if podium is not None else self.podium, self.new_spec(a), **self.opts)

    def new_spec(self, a):
        """Outlines displaced by a (no mesh): PadSpec of the next generation."""
        a = np.asarray(a, float)
        sp = self.spec
        newQ = {}
        for nm in ('OUT', 'IN'):
            S = self.samples[nm]
            delta = S['B'] @ a
            Qd = S['xy'] + delta[:, None] * S['n']
            poly = Polygon(Qd).buffer(0)
            parts = _poly_parts(poly)
            poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
            poly = poly.buffer(-1e-4).buffer(1e-4).buffer(0)
            parts = _poly_parts(poly)
            poly = max(parts, key=lambda g: g.area) if parts else Polygon(S['xy'])
            newQ[nm] = _remap_samples(poly, S, self.out0 if nm == 'OUT' else self.inn0)
        c = sp.c
        t = np.linspace(0, 1, len(sp.cb_top))
        d = self.cbf.basis(t) @ a[self.sl['CB']]
        dc = a[self.sl['CB'].start]
        cb_top = np.column_stack([sp.cb_top[:, 0] + d, sp.cb_top[:, 1] * (c + dc) / c])
        return PadSpec(newQ['OUT'], newQ['IN'], cb_top, sp.gpads, sp.floor_total0,
                       sp.generation + 1, sp.s_OUT, sp.s_IN)


def push_aside(W, spec, podium, podium_prev=None, margin=G_MIN):
    """New PadSpec with the podium's NEW intrusion carved out of the DC caps: the exclusion zone
    (podium (+) margin) minus the previous podium's zone (pre-existing sub-10-um CAD gaps are left
    alone, any growth pushes the pads), for both towers; the centerbox is shrunk if its base corner
    got closer than G_MIN to the podium ring.  W supplies the chart bookkeeping.  Returns (spec, info)."""
    rot90 = lambda p: _rot(p, -90.0, origin=(0, 0)).buffer(0)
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
        newQ[nm] = _remap_samples(poly, S, W.out0 if nm == 'OUT' else W.inn0)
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


def initial_spec(comsol_npz='m2_mesh_L3.npz'):
    """CAD spec with the CAD podium footprint added to the consumable ground (the podium neck
    region becomes ground plane wherever a smaller podium vacates it)."""
    cad = RM.extract_cad()
    spec = PadSpec.from_cad(cad, comsol_npz)
    podc = cad_podium_full(comsol_npz)
    podc_full = Polygon(podc.exterior)          # fill the tower hole
    pods = [podc_full, _rot(podc_full, -90.0, origin=(0, 0))]
    spec.floor_total0 = unary_union([spec.floor_total0] + [p.buffer(2e-4) for p in pods]).buffer(-2e-4).buffer(0)
    return spec


def _nondegenerate(T, area_min=1e-10, edge_min=1e-6):
    """mask of panels with area >= 1e-10 mm^2 (1e-4 um^2) and every edge >= 1 nm."""
    T = np.asarray(T, float)
    if len(T) == 0:
        return np.zeros(0, bool)
    e = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1)
    L = np.linalg.norm(e, axis=-1)
    A = 0.5 * np.linalg.norm(np.cross(e[:, 0], -e[:, 2]), axis=1)
    return np.isfinite(T).all(axis=(1, 2)) & (A >= area_min) & (L.min(1) >= edge_min)


# =============================================================== joint mesh
class JointMesh:
    """All panels of the fundamental domain + bookkeeping for the shared BEM."""

    def __init__(self, W, builder, phi, h_pod=None, pod_mesh=None):
        self.W = W
        self.builder = builder
        self.phi = np.array(phi, float)
        tow = builder.tris_np(phi)
        if pod_mesh is None:
            foot_poly = foot_polygon_layout(builder, phi)
            pod_mesh = podium_mesh(W.podium, foot_poly, W.h, h_top=h_pod)
        self.pod_mesh = pod_mesh
        pm = {k: v[_nondegenerate(v)] if len(v) else v for k, v in pod_mesh.items()}
        assert _nondegenerate(tow).all(), 'degenerate tower panel'
        n_dc, n_tow, n_top, n_sk = len(W.tris0), len(tow), len(pm['top']), len(pm['skirt'])
        self.tris = np.concatenate([W.tris0, tow, pm['top'], pm['skirt']], axis=0)
        pil = FAMILIES.index('PIL')
        self.family = np.concatenate([W.family, np.full(n_tow + n_top + n_sk, pil)])
        self.copy = np.concatenate([W.copy, np.zeros(n_tow + n_top + n_sk, int)])
        tags = ['BLADE'] * builder.n_blade + ['CAP'] * builder.n_cap + ['STRIP'] * builder.n_pad
        self.tag = np.concatenate([W.tag.astype(str), np.array(tags), np.array(['POD_top'] * n_top + ['POD_skirt'] * n_sk)])
        self.N = len(self.tris)
        self.dc_idx = np.arange(n_dc)
        self.tow_idx = np.arange(n_dc, n_dc + n_tow)
        self.counts = dict(dc=n_dc, tower=n_tow, pod_top=n_top, pod_skirt=n_sk)

    def drive(self):
        from foms import drive_matrix
        return drive_matrix(self.family, self.copy)

    def drive_rf(self):
        """(N,4,1) k=2 RF drive: PIL panels +1 on even copies, -1 on odd (PILA - PILB)."""
        d = np.zeros((self.N, 4, 1))
        pil = FAMILIES.index('PIL')
        m = self.family == pil
        for r in range(4):
            d[m, r, 0] = np.where((self.copy[m] + r) % 2 == 0, 1.0, -1.0)
        return d

    def g_phi(self, dFdx_tower):
        return self.builder.vjp(self.phi, dFdx_tower)
