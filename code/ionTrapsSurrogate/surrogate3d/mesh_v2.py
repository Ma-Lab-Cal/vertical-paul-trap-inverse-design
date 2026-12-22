"""mesh_v2.py -- BEM panels for the 2026-09-18 electrode conventions (geometry_v2/README.md).

Metal (= boundary panels of the single-layer BEM) in the DC fundamental wedge W0 = {x > |y|}:
  * OUT / IN pads: top sheet at Z_TOP = 30 um and the OUTER LIP WALL z 18-30 um along the top
    outline (not along chip-edge segments).  Stem walls (z 0-18, outline eroded 10.24 um) and
    the lip undersides are bare polymer -> no panels.
  * GROUND fill: everything on the chip not within TRENCH_GAP of a designable top (OUT, IN, CB,
    RF podium), slivers thinner than GND_MIN_W dropped; top sheet at 30 um and SHEER WALLS z 0-30
    along its outline (not along chip-edge segments and not along the wedge diagonals, which are
    interior cuts of the C4 tiling).
  * Trench FLOOR at z = 0: the chip minus stems, ground footprint and centerbox base (metal also
    under the overhangs).
  * Centerbox: truncated pyramid, top + walls (unchanged).
  * RF podium (whole (+,+) tower, family PIL): top sheet at 30 um minus the blade-foot ring (the
    BladeBuilder's foot strip covers it) and the lip wall z 18-30 along the podium outline; blade
    panels from BladeBuilder (unchanged).
The wedge's affine displacement field (CoPadWedge.phi_at: Shepard blend of the pad-outline
sources, explicit centerbox map, zero at the podiums / chip edge / diagonals) is evaluated on
EVERY DC panel vertex, so the DC adjoint gradient dF/da includes the ground and floor following
the pads at constant trench width.
"""
from __future__ import annotations

import numpy as np
from shapely.affinity import rotate as _rot
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from surrogate3d import paths as P
from surrogate3d.paths import G
from rich_mesher import HALF, FAMILIES, graded_mesh, patch, resample, centerbox_mesh_curved   # noqa: E402
from pad_wedge import W0_POLY                                                                # noqa: E402

Z_TOP = 0.030
STL = dict(top=380.0, lip_bot=180.0, floor=-120.0, gap=170.7, undercut=170.7)
_H = STL['top'] - STL['floor']
LIP = Z_TOP * (STL['top'] - STL['lip_bot']) / _H          # 0.012
UNDERCUT = Z_TOP * STL['undercut'] / _H                   # 0.01024
TRENCH_GAP = Z_TOP * STL['gap'] / _H                      # 0.01024
Z_LIP = Z_TOP - LIP                                       # 0.018
GND_MIN_W = 0.015
POD_R = G.POD_R
EDGE_TOL, DIAG_TOL = 2e-4, 2e-4


def parts(p):
    return [g for g in getattr(p, 'geoms', [p]) if not g.is_empty and g.area > 1e-12]


def rot4(geom):
    return unary_union([_rot(geom, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)


def _on_edge(a, b):
    return (abs(abs(a[0]) - HALF) < EDGE_TOL and abs(abs(b[0]) - HALF) < EDGE_TOL) or \
           (abs(abs(a[1]) - HALF) < EDGE_TOL and abs(abs(b[1]) - HALF) < EDGE_TOL)


def _on_diag(a, b):
    return (abs(a[0] - a[1]) < DIAG_TOL and abs(b[0] - b[1]) < DIAG_TOL) or \
           (abs(a[0] + a[1]) < DIAG_TOL and abs(b[0] + b[1]) < DIAG_TOL)


def erode_except_edge(cap, u):
    """cap eroded by u along its outline except the chip-edge segments (sheer stem at the boundary)."""
    out = []
    for g in parts(cap):
        rings = [np.asarray(g.exterior.coords)] + [np.asarray(r.coords) for r in g.interiors]
        segs = []
        for ring in rings:
            cur = [ring[0]]
            for a, b in zip(ring[:-1], ring[1:]):
                if _on_edge(a, b):
                    if len(cur) > 1:
                        segs.append(np.array(cur))
                    cur = [b]
                else:
                    cur.append(b)
            if len(cur) > 1:
                segs.append(np.array(cur))
        rim = unary_union([LineString(sg).buffer(u, cap_style=2, join_style=2, mitre_limit=20.0) for sg in segs]) if segs else Polygon()
        out += parts(g.difference(rim).buffer(0))
    return unary_union(out).buffer(0) if out else Polygon()


def wall_strips(poly, z0, z1, spacing, n_rows, skip_diag=True):
    """vertical strips along every outline segment of poly that is not on the chip edge (and,
    optionally, not on a wedge diagonal)."""
    out = []
    for g in parts(poly):
        rings = [np.asarray(g.exterior.coords)] + [np.asarray(r.coords) for r in g.interiors]
        for ring in rings:
            runs, cur = [], [ring[0]]
            for a, b in zip(ring[:-1], ring[1:]):
                if _on_edge(a, b) or (skip_diag and _on_diag(a, b)):
                    if len(cur) > 1:
                        runs.append(np.array(cur))
                    cur = [b]
                else:
                    cur.append(b)
            if len(cur) > 1:
                runs.append(np.array(cur))
            for sg in runs:
                Pp = resample(sg, spacing)
                if len(Pp) < 2:
                    continue
                L = np.column_stack([Pp, np.full(len(Pp), z0)])
                R = np.column_stack([Pp, np.full(len(Pp), z1)])
                out.append(patch(L, R, n_rows))
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def ground_fill(tops_full, chip):
    """full-chip ground: chip minus (tops (+) TRENCH_GAP), opened by GND_MIN_W/2."""
    excl = unary_union([t.buffer(TRENCH_GAP, join_style=1) for t in tops_full]).buffer(0)
    gnd = chip.difference(excl).buffer(0)
    gnd = gnd.buffer(-GND_MIN_W / 2, join_style=2).buffer(GND_MIN_W / 2, join_style=2).buffer(0)
    return gnd.intersection(chip).buffer(0)


class JointMeshV2:
    """Drop-in for co_geom.JointMesh (same attributes used by co_eval / label)."""

    def __init__(self, W, builder, phi, podium, h_pad=P.H_PAD):
        self.W, self.builder, self.phi, self.podium, self.h = W, builder, np.array(phi, float), podium, h_pad
        h = h_pad
        sp = W.spec
        chip = box(-HALF, -HALF, HALF, HALF)
        capO, capI = W.cap['OUT'], W.cap['IN']
        cb_top_q = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
        cb_base_q = Polygon(np.vstack([[0, 0], W.cb_base_pts])).buffer(0)
        pods = [podium] + [_rot(podium, 90 * q, origin=(0, 0)).buffer(0) for q in (1, 2, 3)]
        tops_full = [rot4(capO), rot4(capI), rot4(cb_top_q)] + [p.intersection(chip) for p in pods]
        gnd_full = ground_fill(tops_full, chip)
        gnd_w = gnd_full.intersection(W0_POLY).buffer(0)
        stems = [erode_except_edge(rot4(capO), UNDERCUT), erode_except_edge(rot4(capI), UNDERCUT)] + \
                [erode_except_edge(p.intersection(chip), UNDERCUT) for p in pods]
        floor = chip.intersection(W0_POLY).difference(unary_union(stems + [rot4(cb_base_q), gnd_full])).buffer(0)
        floor = floor.buffer(-1e-4).buffer(1e-4).buffer(0)
        self.polys = dict(gnd=gnd_w, floor=floor, gnd_full=gnd_full)
        parts_, fam, cpy, tag = [], [], [], []

        def add(T, f, t, c=0):
            T = np.asarray(T, float)
            if len(T):
                T = T[G._nondegenerate(T)]
            if len(T):
                parts_.append(T)
                fam.append(np.full(len(T), FAMILIES.index(f)))
                cpy.append(np.full(len(T), c))
                tag.append(np.full(len(T), t))
        for nm, cap in (('OUT', capO), ('IN', capI)):
            add(graded_mesh(cap, h, Z_TOP), nm, f'{nm}_top')
            add(wall_strips(cap, Z_LIP, Z_TOP, h, 2, skip_diag=False), nm, f'{nm}_lip')
        for g in parts(gnd_w):
            add(graded_mesh(g, 1.6 * h, Z_TOP), 'GND', 'GND_top')
            add(wall_strips(g, 0.0, Z_TOP, 1.6 * h, max(3, int(np.ceil(Z_TOP / (1.6 * h))))), 'GND', 'GND_wall')
        add(graded_mesh(floor, 1.2 * h, 0.0), 'GND', 'FLOOR')
        cb = centerbox_mesh_curved(sp.cb_top, W.cb_base_pts, 0.7 * h)
        add(cb['top'], 'GND', 'CB_top')
        add(cb['wall'], 'GND', 'CB_wall')
        n_dc = sum(len(t) for t in parts_)
        # tower: podium top (minus the foot ring) + podium lip wall + blade panels
        foot_poly = G.foot_polygon_layout(builder, phi)
        pod_top = podium.difference(foot_poly.buffer(POD_R, join_style=1, resolution=32)).buffer(0)
        pod_top = pod_top.buffer(-1e-4).buffer(1e-4).buffer(0)
        add(np.concatenate([graded_mesh(g, h, Z_TOP) for g in parts(pod_top) if g.area > 4e-6] or [np.zeros((0, 3, 3))]), 'PIL', 'POD_top')
        add(wall_strips(podium, Z_LIP, Z_TOP, h, 2, skip_diag=False), 'PIL', 'POD_lip')
        tow = builder.tris_np(phi)
        assert G._nondegenerate(tow).all(), 'degenerate tower panel'
        tags = ['BLADE'] * builder.n_blade + ['CAP'] * builder.n_cap + ['STRIP'] * builder.n_pad
        parts_.append(tow)
        fam.append(np.full(len(tow), FAMILIES.index('PIL')))
        cpy.append(np.zeros(len(tow), int))
        tag.append(np.array(tags))
        self.tris = np.concatenate(parts_)
        self.family = np.concatenate(fam)
        self.copy = np.concatenate(cpy)
        self.tag = np.concatenate(tag).astype(str)
        self.N = len(self.tris)
        self.dc_idx = np.arange(n_dc)
        self.tow_idx = np.arange(n_dc, self.N)
        self.counts = {t: int((self.tag == t).sum()) for t in np.unique(self.tag)}
        self.counts.update(dc=n_dc, tower=self.N - n_dc)
        # affine displacement field on every DC panel vertex (ground / floor follow the pads)
        Vm = self.tris[:n_dc].reshape(-1, 3)
        tagv = np.repeat(self.tag[:n_dc], 3)
        Phi2 = W.phi_at(Vm[:, :2], tagv)
        Phi = np.zeros((len(Vm), 3, W.n_par))
        Phi[:, :2, :] = Phi2
        W.Phi = Phi                       # co_eval reads jm.W.Phi (n_dc*3, 3, n_par) and jm.dc_idx
        W.movable = np.ones(n_dc, bool)
        W.tris0 = self.tris[:n_dc]
        W.N = n_dc

    def drive(self):
        from foms import drive_matrix
        return drive_matrix(self.family, self.copy)

    def drive_rf(self):
        d = np.zeros((self.N, 4, 1))
        pil = FAMILIES.index('PIL')
        m = self.family == pil
        for r in range(4):
            d[m, r, 0] = np.where((self.copy[m] + r) % 2 == 0, 1.0, -1.0)
        return d

    def g_phi(self, dFdx_tower):
        """dF/dphi from dF/dx on the tower panels: podium panels do not depend on phi through the
        spline in the BEM chain here (the podium follows the foot geometrically, handled by the
        geometry rebuild), so only the blade/cap/strip panels are chained."""
        n_pod = int((self.tag[self.tow_idx] == 'POD_top').sum() + (self.tag[self.tow_idx] == 'POD_lip').sum())
        return self.builder.vjp(self.phi, dFdx_tower[n_pod:])


RES = dict(prod=dict(h_pad=0.006, n_u=80, n_v=40), fine=dict(h_pad=0.0045, n_u=104, n_v=60),
           xfine=dict(h_pad=0.004, n_u=116, n_v=66),    # ~38k panels: the largest dense C4 solve that fits an 80 GB H100 (4 N^2 doubles + workspace; 45k OOMs)
           coarse=dict(h_pad=0.008, n_u=60, n_v=30))     # convergence study only
