"""dc_3d_model.py -- Dc3dModel: the full-3D in-loop DC model (DC3D_PLAN.md).

Replaces the two-plane charge-transparency surrogate with the
finalDesign3D conductor class: pad/pedestal TOPS at z = 0.030 and BOTTOMS
at z = 0 painted by coverage on fixed gapless sheets, the ground field as
a fixed sheet at z = 0.025 with buffered-coverage occupancy (10-um fab
trench), fixed chip-edge walls, the RF tower loft as a fixed conductor,
and -- the genuinely new part -- MOVING side-wall curtains extruded from
the pad splines' own polylines, whose kernel blocks are assembled
differentiably every call (centroid rule + Wilton near corrections with
the reciprocity symmetrization, exactly the C4BEM arithmetic).

Sector formalism, mixing scheme, painting conventions and the public
interface (set_moments / M_matrix / free_blocks) match TwoPlaneModel;
`bind(splines, tau)` must be called before M_matrix so the model can build
the wall geometry and buffered coverages from the current control points.
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

import numpy as np
import torch

import dc_harmonics as H
import dc_patch_model as P
from dc_bem_engine import (C4BEM, PanelMesh, mesh_polygon, rot_z,
                           subdivide, tri_potential, _near_lists)
from dc_mesh_builder import SLIVER_AREA, _clean, _rot2
from dc_twoplane_model import full_wedge_polygon

DT = torch.float64
CDT = torch.complex128
_IPOW = np.array([1, 1j, -1, -1j])
_TINY = 1e-30

HERE = os.path.dirname(os.path.abspath(__file__))

Z_TOP = 0.030          # pad / pedestal top (mm) -- overwritten by layout z
Z_MID = 0.025          # ground-field top
GAP = 0.010            # fab trench: field setback around every electrode
N_WALL_U = 64          # wall segments per curtain (256-pt polyline / 4)
WALL_ROWS = 2          # vertical subdivisions of each curtain


# ==========================================================================
# torch solid harmonics (differentiable port of dc_harmonics)
# ==========================================================================
def solid_harmonics_t(X: torch.Tensor, lmax: int) -> torch.Tensor:
    """Real regular solid harmonics B_lm at X (P,3) -> (P, ncoef), torch.

    1:1 transliteration of dc_harmonics.solid_harmonics (same recursion,
    same normalisation); differentiable in X.
    """
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    r2 = x * x + y * y + z * z
    nc = H.ncoef(lmax)
    cols: List[Optional[torch.Tensor]] = [None] * nc
    ux = torch.ones_like(x)
    uy = torch.zeros_like(x)
    dm = 1.0
    for m in range(lmax + 1):
        if m > 0:
            ux, uy = x * ux - y * uy, x * uy + y * ux
            dm = 1.0 if m == 1 else dm * float(np.sqrt((2.0 * m - 1.0)
                                                       / (2.0 * m)))
        Bc = dm * ux
        cols[H.index_of(m, m)] = Bc
        Bc_pp = torch.zeros_like(x)
        if m:
            Bs = dm * uy
            cols[H.index_of(m, -m)] = Bs
            Bs_pp = torch.zeros_like(x)
        for l in range(m + 1, lmax + 1):
            a = (2.0 * l - 1.0) / float(np.sqrt((l - m) * (l + m)))
            b = float(np.sqrt((l - m - 1.0) * (l + m - 1.0)
                              / float((l - m) * (l + m))))
            Bc_n = a * (z * Bc) - b * (r2 * Bc_pp)
            cols[H.index_of(l, m)] = Bc_n
            Bc_pp, Bc = Bc, Bc_n
            if m:
                Bs_n = a * (z * Bs) - b * (r2 * Bs_pp)
                cols[H.index_of(l, -m)] = Bs_n
                Bs_pp, Bs = Bs, Bs_n
    return torch.stack(cols, dim=1)


def irregular_solid_harmonics_t(Y: torch.Tensor, lmax: int) -> torch.Tensor:
    """I_lm(Y) = B_lm(Y)/|Y|^{2l+1}, (P, ncoef), torch, differentiable."""
    B = solid_harmonics_t(Y, lmax)
    r = torch.linalg.norm(Y, dim=1).clamp_min(_TINY)
    ell = torch.as_tensor(H.degrees(lmax), dtype=DT)          # (ncoef,)
    scale = r[:, None] ** (-(2.0 * ell + 1.0))[None, :]
    return B * scale


def moment_vectors_t(tris: torch.Tensor, x0, lmax: int, r0: float,
                     subdiv_lvl: int = 2) -> torch.Tensor:
    """Torch port of dc_harmonics.moment_vectors: F (ncoef, T),
    differentiable in the triangle vertices."""
    T = int(tris.shape[0])
    if T == 0:
        return torch.zeros(H.ncoef(lmax), 0, dtype=DT)
    x0t = torch.as_tensor(np.asarray(x0, float).reshape(3), dtype=DT)
    Ssub = subdivide(tris, subdiv_lvl)
    nsub = Ssub.shape[0] // T
    F = torch.zeros(H.ncoef(lmax), T, dtype=DT)
    for k in range(nsub):
        Sk = Ssub[k * T:(k + 1) * T]
        cen = Sk.mean(dim=1) - x0t
        cr = torch.linalg.cross(Sk[:, 1] - Sk[:, 0], Sk[:, 2] - Sk[:, 0],
                                dim=-1)
        area = 0.5 * torch.linalg.norm(cr, dim=1)
        I = irregular_solid_harmonics_t(cen, lmax)
        F = F + (I * area[:, None]).T
    return F * torch.as_tensor(H._r0_pow(lmax, r0), dtype=DT)[:, None]


# ==========================================================================
# fixed master mesh
# ==========================================================================
_MASTER_KEYS = ('h_up', 'h_mid', 'h_bot', 'blade_deg', 'z_top', 'z_mid')


def build_dc3d_master(h_up: float = 0.012, h_mid: float = 0.020,
                      h_bot: float = 0.028,
                      tower_npz: str = 'dc_geometry/pillar_it120.npz',
                      blade_deg: float = 45.0, cache: Optional[str] = None,
                      force: bool = False, verbose: int = 1) -> PanelMesh:
    """Names ['TOP30','MID25','BOT0','BLADE','EDGE'] + attr is_paintable.

    TOP30 = wedge minus tower-foot orbit at the electrode plane; MID25 and
    BOT0 = full wedge sheets; BLADE = one full tower (copy 0); EDGE = the
    chip-edge wall strip x = 0.5, z 0..Z_MID.
    """
    from shapely.affinity import rotate
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    want = dict(h_up=float(h_up), h_mid=float(h_mid), h_bot=float(h_bot),
                blade_deg=float(blade_deg), z_top=0.0, z_mid=float(Z_MID),
                tower=os.path.basename(tower_npz))
    tz = np.load(os.path.join(HERE, tower_npz) if not os.path.isabs(tower_npz)
                 else tower_npz, allow_pickle=True)
    btris = np.array(tz['tris'], dtype=float)
    foot_xy = np.asarray(tz['foot_xy'], float)
    btris[:, :, :2] = _rot2(btris[:, :, :2].reshape(-1, 2),
                            blade_deg).reshape(-1, 3, 2)
    foot0 = _clean(Polygon(_rot2(foot_xy, blade_deg)))
    foot_orbit = unary_union([rotate(foot0, 90 * q, origin=(0, 0))
                              for q in range(4)])
    wedge_up, z_plane = P.plane_wedge_polygon(foot_orbit)
    want['z_top'] = float(z_plane)

    if cache and (not force) and os.path.exists(cache):
        try:
            z = np.load(cache, allow_pickle=True)
            meta = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
            if (all(np.isclose(meta[k], want[k]) for k in _MASTER_KEYS)
                    and meta.get('tower') == want.get('tower')):
                mesh = PanelMesh(z['tris'], z['electrode'],
                                 [str(s) for s in z['names']])
                mesh.is_paintable = np.asarray(z['is_paintable'], bool)
                mesh.meta = meta
                if verbose:
                    print(f'[3d-master] cache hit: {cache}  N={mesh.N}',
                          flush=True)
                return mesh
        except Exception:                                  # pragma: no cover
            pass

    tiling = P.check_orbit_tiling(wedge_up, foot_orbit)
    wedge = full_wedge_polygon()
    top = mesh_polygon(wedge_up, float(h_up), z=z_plane, h_bnd=float(h_up),
                       min_area=SLIVER_AREA)
    mid = mesh_polygon(wedge, float(h_mid), z=Z_MID, h_bnd=float(h_mid),
                       min_area=SLIVER_AREA)
    bot = mesh_polygon(wedge, float(h_bot), z=0.0, h_bnd=float(h_bot),
                       min_area=SLIVER_AREA)

    # chip-edge wall of the field slab: x = 0.5, y in [-0.5, 0.5], z 0..Z_MID
    ny = max(2, int(np.ceil(1.0 / h_mid)))
    ys = np.linspace(-0.5, 0.5, ny + 1)
    zsw = np.linspace(0.0, Z_MID, WALL_ROWS + 1)
    ew = []
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for r0_, r1_ in zip(zsw[:-1], zsw[1:]):
            v00, v10 = [0.5, y0, r0_], [0.5, y1, r0_]
            v01, v11 = [0.5, y0, r1_], [0.5, y1, r1_]
            ew.append([v00, v10, v11])
            ew.append([v00, v11, v01])
    ew = np.asarray(ew, float)

    parts = [top, mid, bot, btris, ew]
    labs = [np.full(len(t), i) for i, t in enumerate(parts)]
    mesh = PanelMesh(np.concatenate(parts, axis=0),
                     np.concatenate(labs).astype(np.int64),
                     ['TOP30', 'MID25', 'BOT0', 'BLADE', 'EDGE'])
    lab = mesh.electrode
    mesh.is_paintable = (lab == 0) | (lab == 2)
    mesh.meta = dict(kind='dc3d_master', **want,
                     n_top=int(len(top)), n_mid=int(len(mid)),
                     n_bot=int(len(bot)), n_blade=int(len(btris)),
                     n_edge=int(len(ew)), tiling=tiling,
                     tower_npz=os.path.abspath(tower_npz))
    if verbose:
        print(f'[3d-master] N={mesh.N} (top {len(top)}, mid {len(mid)}, '
              f'bot {len(bot)}, blade {len(btris)}, edge {len(ew)})',
              flush=True)
    if cache:
        np.savez(cache, tris=mesh.tris.numpy(), electrode=mesh.electrode,
                 names=np.array(mesh.names), is_paintable=mesh.is_paintable,
                 meta_json=json.dumps(mesh.meta))
    return mesh


# ==========================================================================
# the model
# ==========================================================================
class Dc3dModel:
    """Full-3D in-loop model; interface-compatible with TwoPlaneModel plus
    bind(splines, tau) for the geometry-dependent parts."""

    def __init__(self, mesh: PanelMesh, infinity: str = 'neutral',
                 near_kfac: float = 4.0, verbose: int = 1,
                 x0=None, lmax: int = 8, r0: float = None):
        if infinity not in ('zero', 'neutral'):
            raise ValueError("infinity must be 'zero' or 'neutral'")
        self.mesh = mesh
        self.Nf = int(mesh.N)
        self.infinity = infinity
        self.near_kfac = float(near_kfac)
        self.verbose = int(verbose)
        self.x0 = np.asarray(H.X0_DEFAULT if x0 is None else x0, float)
        self.lmax = int(lmax)
        self.r0 = float(H.R0_DEFAULT if r0 is None else r0)

        eng = C4BEM(mesh, near_kfac=near_kfac, verbose=verbose)
        self.K0f = eng.sector_matrix(0).clone()
        self.K2f = eng.sector_matrix(2).clone()
        self.K1f = eng.sector_matrix(1).clone()
        eng.G = None
        self.t_assemble = float(eng.t_assemble)
        del eng
        self.tris_f = mesh.tris
        self.cen_f = mesh.centroids
        self.area_f = mesh.areas
        self.diam_f = mesh.diameters
        self.s_f = torch.diagonal(self.K0f).clone()
        assert float(self.s_f.min()) > 0.0

        lab = mesh.electrode
        self.i_top = torch.as_tensor(lab == mesh.index('TOP30'))
        self.i_mid = torch.as_tensor(lab == mesh.index('MID25'))
        self.i_bot = torch.as_tensor(lab == mesh.index('BOT0'))
        self.i_blade = torch.as_tensor(lab == mesh.index('BLADE'))
        self.i_edge = torch.as_tensor(lab == mesh.index('EDGE'))
        self.z_top = float(mesh.meta['z_top']) if hasattr(mesh, 'meta') \
            else Z_TOP

        self.F = None
        self.ncoef = 0
        self.splines = None
        self.tau = None
        self.Rt = [torch.as_tensor(rot_z(q), dtype=DT) for q in range(4)]
        self.timings = {'assemble': self.t_assemble}
        # near-list freezing: the wall near sets are rebuilt per call by
        # default; freeze_near=True reuses the cached sets so consecutive
        # calls see one fixed differentiable model (FD gate; optional
        # within-run caching)
        self.freeze_near = False
        self._near_cache = None

    # ------------------------------------------------------------------
    def bind(self, splines, tau: float):
        """Attach the live spline list (OUT, IN[, PED]) and the coverage
        temperature; must be called before M_matrix."""
        self.splines = list(splines)
        self.tau = float(tau)
        return self

    def set_moments(self, F) -> 'Dc3dModel':
        F = np.ascontiguousarray(np.asarray(F, dtype=float))
        if F.ndim != 3 or F.shape[1] != 4 or F.shape[2] != self.Nf:
            raise ValueError(f'F must be (ncoef,4,{self.Nf}), got {F.shape}')
        self.F = F
        self.ncoef = int(F.shape[0])
        self.g0f = torch.as_tensor(F.sum(axis=1))
        self.g2f = torch.as_tensor(F[:, 0] - F[:, 1] + F[:, 2] - F[:, 3])
        self.g1f = torch.as_tensor(
            (F[:, 0] - F[:, 2]) + 1j * (F[:, 1] - F[:, 3]), dtype=CDT)
        return self

    def free_blocks(self):                     # API parity
        pass

    # ------------------------------------------------------------------
    # wall curtains (differentiable in the spline control points)
    # ------------------------------------------------------------------
    def _curtains(self):
        """-> (TW (W,3,3) torch, fam (W,) long, is_pad (W,) bool).

        Per family: a pad-wall curtain on the polyline itself (z 0..z_top)
        and a field trench-wall curtain on the +GAP normal offset
        (z 0..Z_MID). Whole copy-0 loops (the fundamental set may stick out
        of the wedge; the C4 images tile the rest exactly once)."""
        tris, fam, kind = [], [], []
        for p, sp in enumerate(self.splines):
            A = sp.polyline()[::256 // N_WALL_U]           # (n_u, 2)
            with torch.no_grad():
                Ad = A.detach()
                x, y = Ad[:, 0], Ad[:, 1]
                area2 = float((x * torch.roll(y, -1)
                               - torch.roll(x, -1) * y).sum())
                ccw = 1.0 if area2 > 0 else -1.0
            t = torch.roll(A, -1, dims=0) - torch.roll(A, 1, dims=0)
            n = torch.stack([t[:, 1], -t[:, 0]], dim=1) * ccw   # outward
            n = n / torch.linalg.norm(n, dim=1, keepdim=True).clamp_min(1e-12)
            for loop, z1, pad in ((A, self.z_top, True),
                                  (A + GAP * n, Z_MID, False)):
                zs = np.linspace(0.0, z1, WALL_ROWS + 1)
                Bv = torch.roll(loop, -1, dims=0)
                for r0_, r1_ in zip(zs[:-1], zs[1:]):
                    z0c = torch.full((loop.shape[0], 1), float(r0_), dtype=DT)
                    z1c = torch.full((loop.shape[0], 1), float(r1_), dtype=DT)
                    v00 = torch.cat([loop, z0c], dim=1)
                    v10 = torch.cat([Bv, z0c], dim=1)
                    v01 = torch.cat([loop, z1c], dim=1)
                    v11 = torch.cat([Bv, z1c], dim=1)
                    tris.append(torch.stack([v00, v10, v11], dim=1))
                    tris.append(torch.stack([v00, v11, v01], dim=1))
                nseg = 2 * WALL_ROWS * loop.shape[0]
                fam.append(torch.full((nseg,), p, dtype=torch.long))
                kind.append(torch.full((nseg,), bool(pad),
                                       dtype=torch.bool))
        return torch.cat(tris, dim=0), torch.cat(fam), torch.cat(kind)

    # ------------------------------------------------------------------
    # occupancies
    # ------------------------------------------------------------------
    def _chi_buf(self, pts_xy: torch.Tensor, skip: Optional[tuple] = None
                 ) -> torch.Tensor:
        """prod over (family, rotation) of (1 - chibuf) at pts (n,2);
        chibuf = sigmoid(-(sd - GAP)/tau). skip=(p, r) excludes one term."""
        keep = torch.ones(pts_xy.shape[0], dtype=DT)
        for p, sp in enumerate(self.splines):
            for r in range(4):
                if skip is not None and skip == (p, r):
                    continue
                R = self.Rt[r][:2, :2]
                sd = sp.signed_distance(pts_xy @ R.T)
                keep = keep * torch.sigmoid((sd - GAP) / self.tau)
        return keep                                   # = m_field (1 = field)

    # ------------------------------------------------------------------
    def _build_wall_near(self, cen_w: torch.Tensor, diam_w: torch.Tensor):
        """Wall-involving near lists per rotation (global indices, walls
        offset by Nf), with C4BEM's reciprocity symmetrization."""
        Nf, W = self.Nf, int(cen_w.shape[0])
        with torch.no_grad():
            ca = np.concatenate([self.cen_f.numpy(),
                                 cen_w.detach().numpy()], axis=0)
            cw = cen_w.detach().numpy()
            cf = self.cen_f.numpy()
            dw = diam_w.detach().numpy()
            df = self.diam_f.numpy()
            raw = []
            for q in range(4):
                Rq = rot_z(q)
                t1, s1 = _near_lists(ca, cw @ Rq.T, dw, self.near_kfac)
                s1 = s1 + Nf
                t2, s2 = _near_lists(cw, cf @ Rq.T, df, self.near_kfac)
                t2 = t2 + Nf
                ti = np.concatenate([t1, t2])
                si = np.concatenate([s1, s2])
                if q == 0:                       # wall self pairs
                    d = np.arange(Nf, Nf + W)
                    ti = np.concatenate([ti, d])
                    si = np.concatenate([si, d])
                raw.append((ti, si))
            raw = [(np.concatenate([raw[q][0], raw[-q % 4][1]]),
                    np.concatenate([raw[q][1], raw[-q % 4][0]]))
                   for q in range(4)]
            near = []
            for q in range(4):
                ti, si = raw[q]
                _, u = np.unique(ti * (Nf + W) + si, return_index=True)
                near.append((torch.as_tensor(ti[u]),
                             torch.as_tensor(si[u])))
        return near

    # ------------------------------------------------------------------
    # per-call kernel blocks for the moving walls
    # ------------------------------------------------------------------
    def _wall_blocks(self, TW: torch.Tensor):
        """Assemble the wall-involving kernel blocks for the 4 rotations.

        Returns dict with per-sector (k = 0, 2 real / 1 complex) blocks
        (Gfw (Nf,W), Gwf (W,Nf), Gww (W,W)) and wall areas/centroids."""
        W = int(TW.shape[0])
        cen_w = TW.mean(dim=1)
        cr = torch.linalg.cross(TW[:, 1] - TW[:, 0], TW[:, 2] - TW[:, 0],
                                dim=-1)
        area_w = 0.5 * torch.linalg.norm(cr, dim=1)
        e = torch.stack([TW[:, 1] - TW[:, 0], TW[:, 2] - TW[:, 1],
                         TW[:, 0] - TW[:, 2]], dim=1)
        diam_w = torch.linalg.norm(e, dim=-1).max(dim=1).values

        Nf = self.Nf
        cen_all = torch.cat([self.cen_f, cen_w], dim=0)
        area_all = torch.cat([self.area_f, area_w])
        tris_all = torch.cat([self.tris_f, TW], dim=0)

        # ---- near lists (no_grad; wall-involving pairs only) ----------
        if self.freeze_near and self._near_cache is not None:
            near = self._near_cache
        else:
            near = self._build_wall_near(cen_w, diam_w)
            self._near_cache = near

        # ---- centroid-rule blocks + corrections, per rotation ----------
        Bfw, Bwf, Bww = [], [], []
        eyeW = torch.eye(W, dtype=DT)
        for q in range(4):
            R = self.Rt[q]
            rc_w = cen_w @ R.T
            rc_f = self.cen_f @ R.T
            bfw = area_w[None, :] / torch.cdist(self.cen_f, rc_w
                                                ).clamp_min(_TINY)
            bwf = self.area_f[None, :] / torch.cdist(cen_w, rc_f
                                                     ).clamp_min(_TINY)
            bww = area_w[None, :] / torch.cdist(cen_w, rc_w
                                                ).clamp_min(_TINY)
            if q == 0:
                bww = bww * (1.0 - eyeW)
            ti, si = near[q]
            if len(ti):
                v = tris_all[si] @ R.T
                xt = cen_all[ti]
                exact = tri_potential(xt, v[:, 0], v[:, 1], v[:, 2])
                w = tris_all[ti]
                ex2 = tri_potential(cen_all[si] @ R.T,
                                    w[:, 0], w[:, 1], w[:, 2])
                exact = 0.5 * (exact + (area_all[si] / area_all[ti]) * ex2)
                rr = torch.linalg.norm(xt - (cen_all @ R.T)[si], dim=-1)
                base = area_all[si] / rr.clamp_min(_TINY)
                if q == 0:
                    base = torch.where(ti == si, torch.zeros_like(base),
                                       base)
                corr = exact - base
                tf = ti < Nf
                sf = si < Nf
                m1 = tf & ~sf                               # fixed x wall
                if m1.any():
                    c = torch.zeros(Nf, W, dtype=DT)
                    c = c.index_put((ti[m1], si[m1] - Nf), corr[m1],
                                    accumulate=True)
                    bfw = bfw + c
                m2 = ~tf & sf                               # wall x fixed
                if m2.any():
                    c = torch.zeros(W, Nf, dtype=DT)
                    c = c.index_put((ti[m2] - Nf, si[m2]), corr[m2],
                                    accumulate=True)
                    bwf = bwf + c
                m3 = ~tf & ~sf                              # wall x wall
                if m3.any():
                    c = torch.zeros(W, W, dtype=DT)
                    c = c.index_put((ti[m3] - Nf, si[m3] - Nf), corr[m3],
                                    accumulate=True)
                    bww = bww + c
            Bfw.append(bfw)
            Bwf.append(bwf)
            Bww.append(bww)

        def sec(Bl, k):
            if k == 0:
                return Bl[0] + Bl[1] + Bl[2] + Bl[3]
            if k == 2:
                return Bl[0] - Bl[1] + Bl[2] - Bl[3]
            return torch.complex(Bl[0] - Bl[2], Bl[1] - Bl[3])   # k = 1

        return dict(cen_w=cen_w, area_w=area_w,
                    fw0=sec(Bfw, 0), wf0=sec(Bwf, 0), ww0=sec(Bww, 0),
                    fw2=sec(Bfw, 2), wf2=sec(Bwf, 2), ww2=sec(Bww, 2),
                    fw1=sec(Bfw, 1), wf1=sec(Bwf, 1), ww1=sec(Bww, 1))

    # ------------------------------------------------------------------
    def M_matrix(self, X) -> torch.Tensor:
        """(ncoef, n_fam*4), differentiable in X and the bound splines."""
        if self.F is None:
            raise RuntimeError('call set_moments(F) first')
        if self.splines is None:
            raise RuntimeError('call bind(splines, tau) first')
        Xt = X if torch.is_tensor(X) else torch.as_tensor(X, dtype=DT)
        n_fam = Xt.shape[0]
        assert Xt.shape[1] == 4 and Xt.shape[2] == self.Nf

        t0 = time.time()
        TW, fam_w, pad_w = self._curtains()
        Wn = int(TW.shape[0])
        blk = self._wall_blocks(TW)
        cen_w, area_w = blk['cen_w'], blk['area_w']

        # ---- occupancies -------------------------------------------------
        Xc = Xt.clamp(0.0, 1.0)
        chi_tot = 1.0 - torch.prod(1.0 - Xc.reshape(-1, self.Nf), dim=0)
        need_field = (self.i_mid | self.i_bot | self.i_edge)
        m_field = torch.ones(self.Nf, dtype=DT)
        idx_f = torch.nonzero(need_field, as_tuple=True)[0]
        m_field[idx_f] = self._chi_buf(self.cen_f[idx_f, :2])
        m_f = torch.where(self.i_top, chi_tot,
              torch.where(self.i_mid | self.i_edge, m_field,
              torch.where(self.i_bot,
                          1.0 - (1.0 - chi_tot) * (1.0 - m_field),
                          torch.ones(self.Nf, dtype=DT))))

        m_w = torch.ones(Wn, dtype=DT)
        for p in range(n_fam):
            sel = (~pad_w) & (fam_w == p)
            if sel.any():
                m_w[sel.nonzero(as_tuple=True)[0]] = self._chi_buf(
                    cen_w[sel, :2], skip=(p, 0))
        m = torch.cat([m_f, m_w])

        # ---- painted drives ---------------------------------------------
        Xw = torch.zeros(n_fam, 4, Wn, dtype=DT)
        for p in range(n_fam):
            Xw[p, 0, (pad_w & (fam_w == p)).nonzero(as_tuple=True)[0]] = 1.0
        Xf = torch.cat([Xc, Xw], dim=2)                    # (n_fam, 4, N)
        X0 = 0.25 * (Xf[:, 0] + Xf[:, 1] + Xf[:, 2] + Xf[:, 3])
        X2 = 0.25 * (Xf[:, 0] - Xf[:, 1] + Xf[:, 2] - Xf[:, 3])
        X1 = 0.25 * ((Xf[:, 0] - Xf[:, 2])
                     - 1j * (Xf[:, 1] - Xf[:, 3])).to(CDT)
        B0 = (m[None, :] * X0).T
        B2 = (m[None, :] * X2).T
        B1 = (m[None, :].to(CDT) * X1).T

        # ---- sector systems -----------------------------------------------
        N = self.Nf + Wn
        area_all = torch.cat([self.area_f, area_w])
        s_all = torch.cat([self.s_f, torch.diagonal(blk['ww0'])])
        one_m = 1.0 - m

        def full(kf, fw, wf, ww):
            return torch.cat([torch.cat([kf, fw], dim=1),
                              torch.cat([wf, ww], dim=1)], dim=0)

        t1 = time.time()
        K0 = full(self.K0f, blk['fw0'], blk['wf0'], blk['ww0'])
        A0 = m[:, None] * K0 + torch.diag(one_m * s_all)
        del K0
        if self.infinity == 'neutral':
            Ab = torch.cat([
                torch.cat([A0, m[:, None]], dim=1),
                torch.cat([area_all, torch.zeros(1, dtype=DT)])[None, :]],
                dim=0)
            rhs = torch.cat([B0, torch.zeros(1, n_fam, dtype=DT)], dim=0)
            S0 = torch.linalg.solve(Ab, rhs)[:N]
            del Ab
        else:
            S0 = torch.linalg.solve(A0, B0)
        del A0
        K2 = full(self.K2f, blk['fw2'], blk['wf2'], blk['ww2'])
        A2 = m[:, None] * K2 + torch.diag(one_m * s_all)
        del K2
        S2 = torch.linalg.solve(A2, B2)
        del A2
        mc = m.to(CDT)
        K1 = full(self.K1f, blk['fw1'], blk['wf1'], blk['ww1'])
        A1 = mc[:, None] * K1 + torch.diag((one_m * s_all).to(CDT))
        del K1
        S1 = torch.linalg.solve(A1, B1)
        del A1
        self.timings['last_solve'] = time.time() - t1

        # ---- moments -------------------------------------------------------
        Fw = [moment_vectors_t(TW @ self.Rt[q].T, self.x0, self.lmax,
                               self.r0) for q in range(4)]
        g0 = torch.cat([self.g0f, Fw[0] + Fw[1] + Fw[2] + Fw[3]], dim=1)
        g2 = torch.cat([self.g2f, Fw[0] - Fw[1] + Fw[2] - Fw[3]], dim=1)
        g1 = torch.cat([self.g1f,
                        torch.complex(Fw[0] - Fw[2], Fw[1] - Fw[3])], dim=1)
        Y0 = g0 @ S0
        Y2 = g2 @ S2
        Y1 = g1 @ S1
        cols = []
        for p in range(n_fam):
            for qp in range(4):
                z = _IPOW[(-qp) % 4]
                s2 = float(_IPOW[(-2 * qp) % 4].real)
                cols.append(Y0[:, p] + s2 * Y2[:, p]
                            + 2.0 * (float(z.real) * Y1[:, p].real
                                     - float(z.imag) * Y1[:, p].imag))
        self.timings['last_call'] = time.time() - t0
        self.last_W = Wn
        return torch.stack(cols, dim=1)
