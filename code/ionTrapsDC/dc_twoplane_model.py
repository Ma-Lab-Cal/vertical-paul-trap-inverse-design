"""dc_twoplane_model.py -- the TWO-PLANE DC trap model (DC_TWOPLANE_PLAN.md).

Geometry (from the 2026-08 flat-vs-full study; see the plan):
  UPPER plane z = 0.030 mm : electrode metal ONLY (reshapeable pads +
                             blade feet/tower); gaps are OPEN vacuum.
  LOWER plane z = 0        : full 1 x 1 mm carrier sheet, one fixed island.
  BLADE                    : the usual tower, z = 0.030..0.300.

Two representations:

1. `build_twoplane_conforming(...)` -- exact conforming fundamental cell
   (pads meshed as islands at the top, full carrier wedge below, blade),
   solved with the ordinary C4BEM engine.  GROUND TRUTH.

2. `TwoPlaneModel` -- the differentiable in-loop model on a FIXED master
   mesh (`build_twoplane_master`).  Reshaping cannot repaint Dirichlet data
   alone here (pad shape changes WHICH top panels are metal), so uncovered
   upper panels are made TRANSPARENT by constraining their charge to zero.
   Per C4 sector k (the pad-union coverage m is identical on all four C4
   copies of a fundamental panel, so the sector reduction survives):

       A_k(m) = D_m K_k + (I - D_m) D_s        (s = diag(K0) row scale)
       b_k    = m * vhat(k)
       row i upper:  m_i (K_k sigma)_i + (1-m_i) s_i sigma_i = m_i vhat_i
       row i fixed:  (K_k sigma)_i = vhat_i     (m_i = 1)

   with m_j = 1 - prod_{p,r} (1 - X[p,r,j]).  m = 1 recovers the all-metal
   two-plane Dirichlet problem exactly; m = 0 removes the panel exactly
   (sigma = 0).  'neutral' infinity = the same bordered k = 0 system as
   PatchModel, border column m.  K_k are assembled ONCE; A_k(m) is
   factorised EVERY call (torch.linalg.solve, differentiable through m and
   the painted drive).

Run the anchor + self checks:
    /home/openam/anaconda3/envs/comsolEnv/bin/python dc_twoplane_model.py
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

import numpy as np
import torch

import dc_patch_model as P
import dc_shapes as S
from dc_bem_engine import C4BEM, PanelMesh, mesh_polygon, solve_symmetric
from dc_mesh_builder import SLIVER_AREA, _clean, _rot2

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, 'dc_geometry')
DT = torch.float64
CDT = torch.complex128
_IPOW = np.array([1, 1j, -1, -1j])
Z_LOW = 0.0                             # carrier plane height (mm)
torch.set_default_dtype(DT)


def _tri_areas(t: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]),
                                axis=1)


def full_wedge_polygon():
    """The raw -45..+45 deg wedge of [-0.5, 0.5]^2 (NO foot exclusion)."""
    from shapely import wkt as _wkt
    pz = np.load(os.path.join(GEO, 'layout_polygons.npz'), allow_pickle=True)
    return _wkt.loads(str(np.asarray(pz['sector_wkt']).ravel()[0]))


# ==========================================================================
# 1. conforming two-plane fundamental cell (ground truth)
# ==========================================================================
def build_twoplane_conforming(poly: Dict, blade: Dict, h_up: float,
                              h_bnd: float, h_low: float,
                              verbose: int = 1):
    """Conforming two-plane fundamental cell.

    Without 'PED' in `poly`: PanelMesh ['SUB','OUT','IN','BLADE'] -- pads as
    whole representative islands at the electrode plane, full carrier wedge
    at Z_LOW, blade tower held at its own (grounded) island.

    With 'PED' in `poly` (pillar generation): PanelMesh
    ['SUB','OUT','IN','PIL'] where PIL = the pedestal ANNULUS at the
    electrode plane (the caller must already have cut the tower-foot hole
    out of it) PLUS the tower panels -- one conductor, as fabricated.

    `poly` = {'OUT': polygon, 'IN': polygon[, 'PED': polygon-with-hole]};
    `blade` from validate_design.blade_geometry (any tower npz).
    """
    _, z_plane = P.plane_wedge_polygon()
    wedge = full_wedge_polygon()
    pillar = 'PED' in poly

    tris, lab, parts = [], [], []
    sub = mesh_polygon(wedge, float(h_low), z=Z_LOW, h_bnd=float(h_low),
                       min_area=SLIVER_AREA)
    pieces = [('SUB', sub, wedge.area, 0)]
    for nm in ('OUT', 'IN'):
        t = mesh_polygon(poly[nm], float(h_up), z=z_plane,
                         h_bnd=float(h_bnd), min_area=SLIVER_AREA)
        pieces.append((nm, t, poly[nm].area, len(pieces)))
    if pillar:
        t = mesh_polygon(poly['PED'], float(h_up), z=z_plane,
                         h_bnd=float(h_bnd), min_area=SLIVER_AREA)
        pieces.append(('PED', t, poly['PED'].area, 3))
    for nm, t, target_area, i in pieces:
        if len(t) == 0:
            raise RuntimeError(f'{nm} produced no panels')
        a = _tri_areas(t)
        t = t[a >= SLIVER_AREA]
        tris.append(t)
        lab.append(np.full(len(t), i, dtype=np.int64))
        parts.append(dict(part=nm, n_panels=int(len(t)),
                          mesh_area_mm2=float(_tri_areas(t).sum()),
                          polygon_area_mm2=float(target_area)))
        if verbose:
            print(f'  [2pl-conf] {nm:<5s} -> {len(t):6d} panels, '
                  f'{_tri_areas(t).sum():.6f} mm^2 '
                  f'(polygon {target_area:.6f})', flush=True)
    bt = np.asarray(blade['tris'], dtype=float)
    bt = bt[_tri_areas(bt) >= SLIVER_AREA]
    tris.append(bt)
    lab.append(np.full(len(bt), 3, dtype=np.int64))
    parts.append(dict(part='TOWER', n_panels=int(len(bt)),
                      mesh_area_mm2=float(_tri_areas(bt).sum())))
    if verbose:
        print(f'  [2pl-conf] TOWER -> {len(bt):6d} panels'
              + (' (island PIL, with the pedestal)' if pillar else ''),
              flush=True)

    names = ['SUB', 'OUT', 'IN', 'PIL' if pillar else 'BLADE']
    mesh = PanelMesh(np.concatenate(tris, axis=0), np.concatenate(lab),
                     names)
    meta = dict(kind='dc_twoplane_conforming_cell', h_up=float(h_up),
                h_bnd=float(h_bnd), h_low=float(h_low), pillar=pillar,
                z_upper_mm=float(z_plane), z_lower_mm=Z_LOW,
                n_panels=int(mesh.N), parts=parts)
    if verbose:
        print(f'  [2pl-conf] TOTAL N={mesh.N} fundamental panels', flush=True)
    return mesh, meta


# ==========================================================================
# 2. fixed two-plane master mesh (for the in-loop model)
# ==========================================================================
_MASTER_KEYS = ('h_up', 'h_low', 'blade_nu', 'blade_nv', 'blade_deg',
                'z_low')


def build_twoplane_master(h_up: float = 0.012, h_low: float = 0.020,
                          blade_nu: int = 72, blade_nv: int = 30,
                          cache: Optional[str] = None,
                          blade_cache: str = 'dc_geometry/blade_mesh_lowres.npz',
                          blade_deg: float = 45.0, verbose: int = 1,
                          force: bool = False,
                          tower_npz: Optional[str] = None) -> PanelMesh:
    """Names ['UPPER','LOWER','BLADE'] + attrs is_upper (bool N).

    UPPER = wedge minus blade-foot orbit at the electrode plane (the same
    orbit-cell as the flat master, so the existing coverage machinery and
    fab penalties transfer unchanged); LOWER = full wedge at Z_LOW.
    """
    from shapely.affinity import rotate
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    want = dict(h_up=float(h_up), h_low=float(h_low), blade_nu=int(blade_nu),
                blade_nv=int(blade_nv), blade_deg=float(blade_deg),
                z_low=float(Z_LOW))
    if tower_npz:
        want['tower'] = os.path.basename(tower_npz)
    if cache and (not force) and os.path.exists(cache):
        try:
            z = np.load(cache, allow_pickle=True)
            meta = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
            if (all(np.isclose(meta[k], want[k]) for k in _MASTER_KEYS)
                    and meta.get('tower') == want.get('tower')):
                mesh = PanelMesh(z['tris'], z['electrode'],
                                 [str(s) for s in z['names']])
                mesh.is_upper = np.asarray(z['is_upper'], bool)
                mesh.meta = meta
                if verbose:
                    print(f'[2pl-master] cache hit: {cache}  N={mesh.N}',
                          flush=True)
                return mesh
        except Exception:                                     # pragma: no cover
            pass

    if tower_npz:
        tz = np.load(tower_npz, allow_pickle=True)
        btris = np.array(tz['tris'], dtype=float)
        foot_xy = np.asarray(tz['foot_xy'], float)
        bpath = os.path.abspath(tower_npz)
    else:
        bz, bpath = P.build_blade_lowres(blade_nu, blade_nv, blade_cache,
                                         verbose=verbose)
        btris = np.array(bz['tris'], dtype=float)
        foot_xy = np.asarray(bz['foot_xy'], float)
    btris[:, :, :2] = _rot2(btris[:, :, :2].reshape(-1, 2),
                            blade_deg).reshape(-1, 3, 2)
    foot0 = _clean(Polygon(_rot2(foot_xy, blade_deg)))
    foot_orbit = unary_union([rotate(foot0, 90 * q, origin=(0, 0))
                              for q in range(4)])
    wedge_up, z_plane = P.plane_wedge_polygon(foot_orbit)
    tiling = P.check_orbit_tiling(wedge_up, foot_orbit)

    up = mesh_polygon(wedge_up, float(h_up), z=z_plane, h_bnd=float(h_up),
                      min_area=SLIVER_AREA)
    lo = mesh_polygon(full_wedge_polygon(), float(h_low), z=Z_LOW,
                      h_bnd=float(h_low), min_area=SLIVER_AREA)
    au, al, ab = _tri_areas(up), _tri_areas(lo), _tri_areas(btris)
    up, lo, bt = up[au >= SLIVER_AREA], lo[al >= SLIVER_AREA], \
        btris[ab >= SLIVER_AREA]
    tris = np.concatenate([up, lo, bt], axis=0)
    lab = np.concatenate([np.zeros(len(up)), np.ones(len(lo)),
                          np.full(len(bt), 2)]).astype(np.int64)
    mesh = PanelMesh(tris, lab, ['UPPER', 'LOWER', 'BLADE'])
    mesh.is_upper = (lab == 0)
    mesh.meta = dict(kind='dc_twoplane_master', **want,
                     z_upper_mm=float(z_plane), z_lower_mm=Z_LOW,
                     n_upper=int(len(up)), n_lower=int(len(lo)),
                     n_blade=int(len(bt)), tiling=tiling,
                     blade_npz=os.path.abspath(bpath))
    if verbose:
        print(f'[2pl-master] N={mesh.N} (upper {len(up)}, lower {len(lo)}, '
              f'blade {len(bt)})', flush=True)
    if cache:
        np.savez(cache, tris=tris, electrode=lab,
                 names=np.array(['UPPER', 'LOWER', 'BLADE']),
                 is_upper=mesh.is_upper,
                 meta_json=json.dumps(mesh.meta))
    return mesh


# ==========================================================================
# 3. the differentiable in-loop model
# ==========================================================================
class TwoPlaneModel:
    """Fixed-mesh two-plane model with charge-transparency row mixing.

    Interface mirrors dc_patch_model.PatchModel where it matters:
        set_moments(F)      F (ncoef, 4, N)
        M_matrix(X)         (ncoef, 8) torch, differentiable in X
    but every M_matrix call factorises the three sector systems (the mix
    depends on X), so it costs seconds, not milliseconds.
    """

    def __init__(self, mesh: PanelMesh, infinity: str = 'neutral',
                 near_kfac: float = 4.0, verbose: int = 1):
        if infinity not in ('zero', 'neutral'):
            raise ValueError("infinity must be 'zero' or 'neutral'")
        eng = C4BEM(mesh, near_kfac=near_kfac, verbose=verbose)
        self.mesh = mesh
        self.N = int(eng.N)
        self.infinity = infinity
        self.verbose = int(verbose)
        self.area = eng.area.clone()
        self.is_upper = torch.as_tensor(np.asarray(mesh.is_upper, bool))
        t0 = time.time()
        self.K0 = eng.sector_matrix(0).clone()
        self.K2 = eng.sector_matrix(2).clone()
        self.K1 = eng.sector_matrix(1).clone()
        eng.G = None                                   # free rotation blocks
        self.s = torch.diagonal(self.K0).clone()
        assert float(self.s.min()) > 0.0, 'K0 diagonal must be positive'
        self.t_sectors = time.time() - t0
        self.F = None
        self.ncoef = 0
        self.timings: Dict[str, float] = {'assemble': float(eng.t_assemble),
                                          'sectors': self.t_sectors}
        del eng

    # ---- moments -------------------------------------------------------
    def set_moments(self, F) -> 'TwoPlaneModel':
        F = np.ascontiguousarray(np.asarray(F, dtype=float))
        if F.ndim != 3 or F.shape[1] != 4 or F.shape[2] != self.N:
            raise ValueError(f'F must be (ncoef,4,{self.N}), got {F.shape}')
        self.F = F
        self.ncoef = int(F.shape[0])
        self.g0 = torch.as_tensor(F.sum(axis=1))
        self.g2 = torch.as_tensor(F[:, 0] - F[:, 1] + F[:, 2] - F[:, 3])
        self.g1 = torch.as_tensor(
            (F[:, 0] - F[:, 2]) + 1j * (F[:, 1] - F[:, 3]), dtype=CDT)
        return self

    def free_blocks(self):                     # API parity with PatchModel
        pass

    # ---- coverage -> metal mask -----------------------------------------
    def metal_mask(self, X: torch.Tensor) -> torch.Tensor:
        """m_j = 1 - prod_{p,r}(1 - X[p,r,j]) on upper panels; 1 elsewhere."""
        Xf = X.reshape(-1, self.N).clamp(0.0, 1.0)
        m = 1.0 - torch.prod(1.0 - Xf, dim=0)
        return torch.where(self.is_upper, m, torch.ones_like(m))

    # ---- the differentiable forward map ---------------------------------
    def M_matrix(self, X) -> torch.Tensor:
        """(ncoef, n_pads*4), columns [(p0,q'=0..3), (p1,q'=0..3), ...]."""
        if self.F is None:
            raise RuntimeError('call set_moments(F) first')
        Xt = X if torch.is_tensor(X) else torch.as_tensor(X, dtype=DT)
        if Xt.ndim != 3 or Xt.shape[1] != 4 or Xt.shape[2] != self.N:
            raise ValueError(f'X must be (n_pads,4,{self.N})')
        n_pads = Xt.shape[0]
        m = self.metal_mask(Xt)
        one_m = 1.0 - m

        # sector drives of each pad at unit voltage (copy 0)
        X0 = 0.25 * (Xt[:, 0] + Xt[:, 1] + Xt[:, 2] + Xt[:, 3])
        X2 = 0.25 * (Xt[:, 0] - Xt[:, 1] + Xt[:, 2] - Xt[:, 3])
        X1 = 0.25 * ((Xt[:, 0] - Xt[:, 2])
                     - 1j * (Xt[:, 1] - Xt[:, 3])).to(CDT)
        B0 = (m[None, :] * X0).T                       # (N, n_pads)
        B2 = (m[None, :] * X2).T
        B1 = (m[None, :].to(CDT) * X1).T

        t0 = time.time()
        # ---- k = 0 (bordered when 'neutral') ----
        A0 = m[:, None] * self.K0 + torch.diag(one_m * self.s)
        if self.infinity == 'neutral':
            Nb = self.N + 1
            Ab = torch.zeros(Nb, Nb, dtype=DT)
            Ab[:self.N, :self.N] = A0
            Ab[:self.N, self.N] = m
            Ab[self.N, :self.N] = self.area
            rhs = torch.zeros(Nb, n_pads, dtype=DT)
            rhs[:self.N] = B0
            S0 = torch.linalg.solve(Ab, rhs)[:self.N]
        else:
            S0 = torch.linalg.solve(A0, B0)
        del A0
        # ---- k = 2 ----
        A2 = m[:, None] * self.K2 + torch.diag(one_m * self.s)
        S2 = torch.linalg.solve(A2, B2)
        del A2
        # ---- k = 1 (complex) ----
        mc = m.to(CDT)
        A1 = mc[:, None] * self.K1 + torch.diag((one_m * self.s).to(CDT))
        S1 = torch.linalg.solve(A1, B1)
        del A1
        self.timings['last_solve'] = time.time() - t0

        Y0 = self.g0 @ S0                              # (ncoef, n_pads)
        Y2 = self.g2 @ S2
        Y1 = self.g1 @ S1                              # complex, plain dot
        cols = []
        for p in range(n_pads):
            for qp in range(4):
                z = _IPOW[(-qp) % 4]
                s2 = float(_IPOW[(-2 * qp) % 4].real)
                cols.append(Y0[:, p] + s2 * Y2[:, p]
                            + 2.0 * (float(z.real) * Y1[:, p].real
                                     - float(z.imag) * Y1[:, p].imag))
        return torch.stack(cols, dim=1)


# ==========================================================================
# 4. anchor + self checks
# ==========================================================================
def anchor_test(h_up=0.008, h_bnd=0.004, h_low=0.016, verbose=1):
    """Substrate-at-1V drive of the AS-DRAWN sharp layout on the two-plane
    conforming cell; compare V on axis with the flat-BEM curve and the
    COMSOL full/twoLevel anchors."""
    from validate_design import blade_geometry
    bl = blade_geometry('master', 72, 30, verbose=verbose)
    pp = S.load_pad_polygons()
    poly = {'OUT': _clean(pp['E01']), 'IN': _clean(pp['E02'])}
    mesh, meta = build_twoplane_conforming(poly, bl, h_up, h_bnd, h_low,
                                           verbose=verbose)
    eng = C4BEM(mesh, verbose=verbose)
    sol = solve_symmetric(eng, {'SUB': 1.0}, infinity='neutral')
    zax = np.linspace(0.035, 0.42, 78)
    pts = np.zeros((len(zax), 3))
    pts[:, 2] = zax
    Vax = sol.V(pts)
    flat = np.load(os.path.join(HERE, 'validation_data',
                                'production_substrate_axis.npz'))
    out = dict(z_mm=zax.tolist(), V_twoplane=Vax.tolist(),
               V_ion_z150=float(np.interp(0.150, zax, Vax)),
               V_ion_z180=float(np.interp(0.180, zax, Vax)),
               c_infinity=float(sol.c), mesh=meta,
               flat_keys=list(flat.files))
    return out, flat


def main():
    out, flat = anchor_test()
    print('\n===== TWO-PLANE ANCHOR (substrate at 1 V, sharp layout) =====')
    print(f"V(0,0,0.150) two-plane BEM : {out['V_ion_z150']:+.6f} V")
    print(f"V(0,0,0.180) two-plane BEM : {out['V_ion_z180']:+.6f} V")
    print(f"V(inf) floating constant   : {out['c_infinity']:+.6f} V")
    print(f"flat npz keys: {out['flat_keys']}")
    with open(os.path.join(HERE, 'inverse_results',
                           'twoplane_anchor.json'), 'w') as f:
        json.dump({k: v for k, v in out.items() if k != 'flat_keys'}, f,
                  indent=1)
    print('saved inverse_results/twoplane_anchor.json')


if __name__ == '__main__':
    main()
