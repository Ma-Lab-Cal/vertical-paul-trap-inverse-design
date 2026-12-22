"""
dc_patch_model.py -- fixed-master-mesh "voltage patch" model for the DC pad
inverse design (work package A5).  Units: mm, volts.

WHY THIS WORKS.  The chip plane is GAPLESS: neighbouring islands share their
boundary and the whole plane is metal.  Changing a pad SHAPE therefore never
changes the conducting surface, only the Dirichlet DATA printed on it.  So we
mesh the geometry ONCE (`build_master_mesh`), assemble the four C4 rotation
blocks G_r ONCE and factorise the three sector matrices K^(0), K^(1), K^(2)
ONCE.  Every harmonic coefficient then becomes a differentiable tensor
contraction of the voltage-coverage pattern -- no BEM solve inside the
optimisation loop.


-------------------------------------------------------------------------
1.  CONVENTIONS (all verified against dc_bem_engine.py, do not change)
-------------------------------------------------------------------------
Fundamental cell Gamma_0 with N panels; copy q is R^q Gamma_0, R = +90 deg
about z, q = 0..3.  The engine's per-panel C4 DFT (`C4BEM.drive_dft`) is

    vhat(k)_j = (1/4) sum_q v_{j,q} i^{-kq}          (k = 0..3)

and the reconstruction (`C4BEM.solve`) is

    sigma_q = sigma^(0) + (-1)^q sigma^(2) + 2 Re( i^q sigma^(1) )
            = sum_k i^{kq} sigma^(k)   with  sigma^(3) = conj(sigma^(1)).

Sector matrices (`C4BEM.sector_matrix`):  K^(k) = sum_r i^{kr} G_r, i.e.
K^(0) = G0+G1+G2+G3, K^(2) = G0-G1+G2-G3 (real), K^(1) = (G0-G2)+i(G1-G3).

infinity='zero'     :  K^(k) sigma^(k) = vhat(k)  for every k.
infinity='neutral'  :  the metal is isolated and charge free, floating at an
                       unknown constant c.  Only the k=0 sector changes; it
                       becomes the (N+1) bordered system

                           [ K^(0)  1 ] [ sigma^(0) ]   [ vhat(0) ]
                           [  A^T   0 ] [     c     ] = [    0    ]

                       with A_j the panel areas (total charge over ALL copies
                       is 4 A.sigma^(0), so A.sigma^(0) = 0 <=> neutrality).
                       k = 1, 2 are untouched (they carry zero net charge).


-------------------------------------------------------------------------
2.  VOLTAGE PATCHES
-------------------------------------------------------------------------
Pad family p has a representative shape S_p inside the fundamental wedge; its
physical copies are R^{q'} S_p, biased at a_{p,q'} volts (n_pads x 4 free
biases -- the GEOMETRY is C4 but the DRIVE is not).  Panel j of copy q sits at
R^q y_j (y_j = fundamental centroid) and is covered by pad (p,q') iff
R^q y_j in R^{q'} S_p iff R^{q-q'} y_j in S_p.  Hence with the coverage array

    X_p[r][j] = chi_p(R^r y_j)      (r = 0..3; identically 0 on blade panels)

the Dirichlet data is the cyclic convolution

    v_{j,q} = sum_p sum_{q'} a_{p,q'} X_p[(q - q') mod 4][j].              (1)


-------------------------------------------------------------------------
3.  THE ADJOINT REDUCTION  (the exact formulas this module implements)
-------------------------------------------------------------------------
A coefficient is a linear functional of the charge density,

    c_n = sum_q F_n^{(q)} . sigma_q ,                                      (2)

with F (ncoef, 4, N) REAL supplied by the caller (work package A2 computes the
solid-harmonic moment rows; this module never needs to know what they mean).

Insert the reconstruction into (2).  Because F is real,
sum_q F^{(q)} . 2 Re(i^q sigma^(1)) = 2 Re( (sum_q i^q F^{(q)}) . sigma^(1) ),
so with the *moment-side* sector combinations

    g_n^(0) = sum_q F_n^{(q)}                     = F0 + F1 + F2 + F3   (real)
    g_n^(2) = sum_q (-1)^q F_n^{(q)}              = F0 - F1 + F2 - F3   (real)
    g_n^(1) = sum_q i^{+q} F_n^{(q)}              = (F0-F2) + i(F1-F3)  (cplx)

                        ^^^^ NOTE the sign of the exponent: the DATA transform
                        carries i^{-kq}, the MOMENT transform carries i^{+kq}
                        (it comes from the reconstruction, not from the DFT),

we get exactly

    c_n = g_n^(0) . sigma^(0) + g_n^(2) . sigma^(2)
                              + 2 Re( g_n^(1) . sigma^(1) ).               (3)

All dot products here are the plain BILINEAR sum_j g_j s_j -- there is no
conjugation of g anywhere.  Now push K^{-1} onto the moment side:

    g^(k) . sigma^(k) = g^(k)T K^(k)^{-1} vhat(k) = w^(k)T vhat(k),
    with     K^(k)T w_n^(k) = g_n^(k)          (TRANSPOSE, not adjoint)      (4)

for k = 2 (real) and k = 1 (complex: scipy `trans=1`, NOT `trans=2`).  For
k = 0 in 'neutral' mode the bordered matrix B = [[K0, 1], [A^T, 0]] replaces
K^(0); with sigma^(0) = (B^{-1} [vhat(0); 0])[:N] and the padded moment
[g^(0); 0],

    g^(0) . sigma^(0) = [g^(0); 0]^T B^{-1} [vhat(0); 0]
                      = ( B^{-T} [g^(0); 0] )^T [vhat(0); 0]
                      = w^(0)T vhat(0),      w^(0) = ( B^{-T} [g^(0);0] )[:N]

i.e. the k=0 adjoint solves the TRANSPOSED bordered system

    [ K0^T   A ] [ w^(0) ]   [ g^(0) ]
    [  1^T   0 ] [  mu   ] = [   0   ]                                     (5)

(the Lagrange component mu multiplies the zero border entry of the RHS and is
discarded).  In 'zero' mode simply K0^T w^(0) = g^(0).

FINAL CONTRACTION (this is `PatchModel.coeffs`, zero BEM solves):

    c_n = w_n^(0) . vhat(0) + w_n^(2) . vhat(2) + 2 Re( w_n^(1) . vhat(1) )  (6)

which is real for real F and real drives because vhat(0), vhat(2) are real.
Written with daggers (the plan's notation) the k=1 term is
2 Re( conj(w^(1))^dagger vhat(1) ) -- again: NO conjugation of w^(1).

Substituting (1) into the engine DFT gives the fully factorised form used for
`M_matrix` (ahat_p(k) = sum_{q'} a_{p,q'} i^{-kq'}, Xhat_p(k) = (1/4) sum_r
X_p[r] i^{-kr}):

    vhat(k) = sum_p ahat_p(k) Xhat_p(k)                                    (7)

so the unit-voltage response of pad (p,q') is
M[n, p*4+q'] = w^(0).Xhat_p(0) + (-1)^{q'} w^(2).Xhat_p(2)
               + 2 Re( i^{-q'} w^(1).Xhat_p(1) ).

Everything after `set_moments` is a contraction of constants with (a, X), so
torch autograd differentiates c_n w.r.t. the coverage (hence the pad splines)
and the biases for free.

The floating constant of the 'neutral' problem is NOT part of (2) -- c_n is a
pure moment of sigma.  It is available separately as `floating_constant()`
(adjoint (5) with RHS [0; 1]); only the l=0 monopole term of a potential
expansion needs it.


-------------------------------------------------------------------------
4.  THE MASTER MESH
-------------------------------------------------------------------------
`build_master_mesh` builds the orbit-cell of dc_mesh_builder.build_production
with the pad/substrate island split REMOVED (the plane is one gapless sheet):

    PLANE : the -45..+45 deg wedge (0,0),(0.5,0.5),(0.5,-0.5) minus the C4
            orbit of the rotated blade foot (only the q=0 and q=3 feet
            actually bite into the wedge), uniform Delaunay at h_plane;
    BLADE : the WHOLE blade tower rotated +45 deg -- it straddles the +45 deg
            seam, exactly like build_production, so its four rotations are the
            four physical blades and nothing is double covered.

Tiling is asserted with shapely: the 4 rotated wedge pieces plus the foot
orbit reproduce [-0.5,0.5]^2 to < 1e-9 mm^2.

Run as a script for a self-test at a coarse resolution:
    python dc_patch_model.py [h_plane] [blade_nu] [blade_nv]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from dc_bem_engine import (CDT, DT, C4BEM, PanelMesh, _CDIST_MODE, _IPOW,
                           _TINY, _near_lists, mesh_polygon, tri_potential)
from dc_mesh_builder import SLIVER_AREA, _clean, _rot2

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, 'dc_geometry')
BLADE_SCRIPT = os.path.join(HERE, 'build_blade_mesh.py')

PLANE, BLADE = 'PLANE', 'BLADE'
MASTER_NAMES = [PLANE, BLADE]


# ==========================================================================
# small helpers
# ==========================================================================
def _abspath(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def _numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _t(x, dtype=DT) -> torch.Tensor:
    """torch view that PRESERVES autograd if x is already a tensor."""
    if isinstance(x, torch.Tensor):
        return x if x.dtype == dtype else x.to(dtype)
    return torch.as_tensor(np.asarray(x, dtype=float), dtype=dtype)


# ==========================================================================
# A. master mesh
# ==========================================================================
def build_blade_lowres(blade_nu: int = 72, blade_nv: int = 30,
                       cache: str = 'dc_geometry/blade_mesh_lowres.npz',
                       verbose: int = 1, force: bool = False) -> Tuple[Dict, str]:
    """Run build_blade_mesh.py in a subprocess with BLADE_NU/BLADE_NV/BLADE_OUT.

    Returns (npz-as-dict, path).  A cached file whose meta already carries the
    requested (n_u, n_v) is reused.
    """
    path = _abspath(cache)
    if (not force) and os.path.exists(path):
        try:
            z = np.load(path, allow_pickle=True)
            m = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
            if int(m['n_u']) == int(blade_nu) and int(m['n_v']) == int(blade_nv):
                if verbose:
                    print(f'[master] blade cache hit: {path} '
                          f'({m["n_panels"]} panels)', flush=True)
                return dict(tris=np.asarray(z['tris'], float),
                            foot_xy=np.asarray(z['foot_xy'], float),
                            meta=m), path
        except Exception:                                     # pragma: no cover
            pass
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    env = dict(os.environ, BLADE_NU=str(int(blade_nu)),
               BLADE_NV=str(int(blade_nv)), BLADE_OUT=path)
    t0 = time.time()
    r = subprocess.run([sys.executable, BLADE_SCRIPT], env=env, cwd=HERE,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('build_blade_mesh.py failed '
                           f'(nu={blade_nu}, nv={blade_nv}):\n{r.stdout}\n{r.stderr}')
    z = np.load(path, allow_pickle=True)
    m = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
    if verbose:
        print(f'[master] built blade nu={blade_nu} nv={blade_nv} -> '
              f'{m["n_panels"]} panels in {time.time() - t0:.1f} s -> {path}',
              flush=True)
    return dict(tris=np.asarray(z['tris'], float),
                foot_xy=np.asarray(z['foot_xy'], float), meta=m), path


def plane_wedge_polygon(foot_orbit=None):
    """The -45..+45 deg wedge of [-0.5,0.5]^2 minus the blade-foot orbit."""
    from shapely import wkt as _wkt
    pz = np.load(os.path.join(GEO, 'layout_polygons.npz'), allow_pickle=True)
    wedge = _wkt.loads(str(np.asarray(pz['sector_wkt']).ravel()[0]))
    z_plane = float(np.asarray(pz['z_plane_mm']).ravel()[0])
    if foot_orbit is None:
        return wedge, z_plane
    return _clean(wedge.difference(foot_orbit)), z_plane


def check_orbit_tiling(wedge_clipped, foot_orbit, tol: float = 1e-9) -> Dict:
    """4 rotated wedge pieces + the 4 foot holes must tile [-0.5,0.5]^2."""
    from shapely.affinity import rotate
    from shapely.geometry import box
    from shapely.ops import unary_union
    cop = [rotate(wedge_clipped, 90 * q, origin=(0, 0)) for q in range(4)]
    ov = max([cop[i].intersection(cop[j]).area
              for i in range(4) for j in range(i + 1, 4)] + [0.0])
    ov = max(ov, max([c.intersection(foot_orbit).area for c in cop] + [0.0]))
    tiled = unary_union(cop + [foot_orbit])
    sq = box(-0.5, -0.5, 0.5, 0.5)
    rep = dict(cell_area_mm2=float(wedge_clipped.area),
               foot_orbit_area_mm2=float(foot_orbit.area),
               overlap_mm2=float(ov),
               tiled_area_mm2=float(tiled.area),
               tiled_symdiff_mm2=float(tiled.symmetric_difference(sq).area))
    rep['tiling_error_mm2'] = float(max(rep['overlap_mm2'],
                                        rep['tiled_symdiff_mm2']))
    if rep['tiling_error_mm2'] > tol:
        raise AssertionError(f'master cell does not tile the plane: {rep}')
    return rep


def coverage_points(mesh: PanelMesh) -> torch.Tensor:
    """(4, N, 3): the points R^r y_j at which a pad's coverage must be
    sampled to fill X_p[r][j] = chi_p(R^r y_j)  (y_j = panel centroid).

    This is THE convention hinge between the shape package and this module:
    with X built from these points, `PatchModel.drive(e_{p,q'}, X)` puts 1 V
    exactly on the panels whose *physical* position R^q y_j lies inside the
    *physical* pad R^{q'} S_p.  Blade rows are returned as well (their
    coverage must be forced to zero: X[:, :, ~mesh.is_plane] = 0).
    """
    from dc_bem_engine import rot_z
    cen = mesh.centroids
    return torch.stack([cen @ torch.as_tensor(rot_z(r), dtype=DT).T
                        for r in range(4)], dim=0)


_MASTER_KEYS = ('h_plane', 'h_bnd', 'blade_nu', 'blade_nv', 'blade_deg')


def build_master_mesh(h_plane: float = 0.008, blade_nu: int = 72,
                      blade_nv: int = 30,
                      cache: Optional[str] = 'dc_geometry/master_mesh_h008.npz',
                      blade_cache: str = 'dc_geometry/blade_mesh_lowres.npz',
                      h_bnd: Optional[float] = None, blade_deg: float = 45.0,
                      verbose: int = 1, force: bool = False) -> PanelMesh:
    """The FIXED master mesh of the patch model.

    Returns a `PanelMesh` with names ['PLANE', 'BLADE'] and two extra
    attributes:
        mesh.is_plane  (N,) bool  -- True on the gapless chip-plane panels
        mesh.meta      dict       -- provenance, areas, tiling report

    h_plane   target in-plane edge length (uniform: h_bnd defaults to h_plane)
    blade_nu/blade_nv  resolution of the low-res blade tower, built by
              running build_blade_mesh.py in a subprocess with env overrides
    cache     npz path (None disables caching); rebuilt if the stored
              parameters differ or `force`
    """
    from shapely.affinity import rotate
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    h_bnd = float(h_plane if h_bnd is None else h_bnd)
    want = dict(h_plane=float(h_plane), h_bnd=float(h_bnd),
                blade_nu=int(blade_nu), blade_nv=int(blade_nv),
                blade_deg=float(blade_deg))
    cpath = _abspath(cache) if cache else None

    if cpath and (not force) and os.path.exists(cpath):
        try:
            z = np.load(cpath, allow_pickle=True)
            meta = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
            if all(np.isclose(meta[k], want[k]) for k in _MASTER_KEYS):
                mesh = PanelMesh(z['tris'], z['electrode'],
                                 [str(s) for s in z['names']])
                mesh.is_plane = np.asarray(z['is_plane'], bool)
                mesh.meta = meta
                if verbose:
                    print(f'[master] cache hit: {cpath}  N={mesh.N} '
                          f'(plane {meta["n_plane"]}, blade {meta["n_blade"]})',
                          flush=True)
                return mesh
        except Exception:                                     # pragma: no cover
            pass

    t0 = time.time()
    bz, bpath = build_blade_lowres(blade_nu, blade_nv, blade_cache,
                                   verbose=verbose, force=force)
    btris = np.array(bz['tris'], dtype=float)
    btris[:, :, :2] = _rot2(btris[:, :, :2].reshape(-1, 2),
                            blade_deg).reshape(-1, 3, 2)
    foot0 = _clean(Polygon(_rot2(np.asarray(bz['foot_xy'], float), blade_deg)))
    foot_orbit = unary_union([rotate(foot0, 90 * q, origin=(0, 0))
                              for q in range(4)])

    wedge, z_plane = plane_wedge_polygon(foot_orbit)
    tiling = check_orbit_tiling(wedge, foot_orbit)

    ptris = mesh_polygon(wedge, float(h_plane), z=z_plane, h_bnd=h_bnd,
                         min_area=SLIVER_AREA)
    if len(ptris) == 0:
        raise RuntimeError(f'plane wedge produced no panels at h={h_plane}')

    def _area(t):
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0],
                                             t[:, 2] - t[:, 0]), axis=1)

    ab = _area(btris)
    n_sliver = int((ab < SLIVER_AREA).sum())
    btris, ab = btris[ab >= SLIVER_AREA], ab[ab >= SLIVER_AREA]
    ap = _area(ptris)

    tris = np.concatenate([ptris, btris], axis=0)
    electrode = np.concatenate([np.zeros(len(ptris), np.int64),
                                np.ones(len(btris), np.int64)])
    is_plane = electrode == 0
    mesh = PanelMesh(tris, electrode, MASTER_NAMES)

    meta = dict(want)
    meta.update(
        kind='dc_patch_master_mesh', z_plane_mm=z_plane,
        n_panels=int(mesh.N), n_plane=int(len(ptris)), n_blade=int(len(btris)),
        n_panels_all_copies=int(4 * mesh.N),
        plane_area_mm2=float(ap.sum()), blade_area_mm2=float(ab.sum()),
        plane_polygon_area_mm2=float(wedge.area),
        blade_foot_area_mm2=float(foot0.area),
        blade_foot_orbit_area_mm2=float(foot_orbit.area),
        blade_npz=os.path.abspath(bpath), blade_meta=bz['meta'],
        blade_slivers_dropped=n_sliver,
        min_panel_area_mm2=float(min(ap.min(), ab.min())),
        max_panel_area_mm2=float(max(ap.max(), ab.max())),
        median_panel_edge_mm=float(np.median(mesh.diameters.numpy())),
        tiling=tiling, build_seconds=float(time.time() - t0),
        source=dict(wedge='dc_geometry/layout_polygons.npz:sector_wkt',
                    blade_script='build_blade_mesh.py'))
    mesh.is_plane = is_plane
    mesh.meta = meta

    if cpath:
        os.makedirs(os.path.dirname(cpath) or '.', exist_ok=True)
        np.savez_compressed(cpath, tris=mesh.tris.numpy(),
                            electrode=mesh.electrode,
                            names=np.array(MASTER_NAMES),
                            is_plane=is_plane, meta_json=json.dumps(meta))
    if verbose:
        print(f'[master] N={mesh.N}  (N_plane={meta["n_plane"]}, '
              f'N_blade={meta["n_blade"]}), plane {meta["plane_area_mm2"]:.6f} '
              f'+ blade {meta["blade_area_mm2"]:.6f} mm^2, tiling error '
              f'{tiling["tiling_error_mm2"]:.2e} mm^2, '
              f'{meta["build_seconds"]:.1f} s', flush=True)
    return mesh


# ==========================================================================
# B. the patch model
# ==========================================================================
class PatchModel:
    """Factorised C4 sector operator + adjoint moment vectors.

    Build once (assembly + 3 factorisations), call `set_moments(F)` once per
    moment set, then `coeffs(a, X)` / `M_matrix(X)` are pure differentiable
    contractions -- no linear algebra at all.

    `mesh` may be a PanelMesh (a C4BEM is built with near_kfac / near_sym) or
    an ALREADY ASSEMBLED C4BEM, in which case near_kfac / near_sym are taken
    from that engine and the arguments are ignored -- that is how the two
    infinity conventions share one assembly.
    """

    def __init__(self, mesh, infinity: str = 'neutral', near_kfac: float = 4.0,
                 near_sym: bool = True, verbose: int = 1):
        if infinity not in ('zero', 'neutral'):
            raise ValueError("infinity must be 'zero' or 'neutral'")
        if isinstance(mesh, C4BEM):                 # reuse an assembled engine
            eng = mesh
        else:
            eng = C4BEM(mesh, near_kfac=near_kfac, verbose=verbose,
                        near_sym=near_sym)
        self.eng = eng
        self.mesh = eng.mesh
        self.N = int(eng.N)
        self.infinity = str(infinity)
        self.verbose = int(verbose)
        self.area = eng.area.clone()                       # (N,) torch float64
        self.timings: Dict[str, float] = {'assemble': float(eng.t_assemble)}
        self.F: Optional[np.ndarray] = None
        self.ncoef = 0
        self._full: Dict[str, object] = {}
        self._factorize()

    # ---- factorisation -------------------------------------------------
    def _factorize(self):
        from scipy.linalg import lu_factor
        N = self.N
        t0 = time.time()
        K0 = self.eng.sector_matrix(0).numpy()
        if self.infinity == 'neutral':
            B = np.zeros((N + 1, N + 1))
            B[:N, :N] = K0
            B[:N, N] = 1.0
            B[N, :N] = self.area.numpy()
            del K0
            self.lu0 = lu_factor(B, overwrite_a=True)
        else:
            self.lu0 = lu_factor(K0, overwrite_a=True)
        self.timings['factor_k0'] = time.time() - t0

        t0 = time.time()
        self.lu2 = lu_factor(self.eng.sector_matrix(2).numpy(), overwrite_a=True)
        self.timings['factor_k2'] = time.time() - t0

        t0 = time.time()
        self.lu1 = lu_factor(self.eng.sector_matrix(1).numpy(), overwrite_a=True)
        self.timings['factor_k1'] = time.time() - t0

        # V(infinity) adjoint: c = e_{N+1}^T B^{-1} [vhat(0); 0]
        if self.infinity == 'neutral':
            from scipy.linalg import lu_solve
            rhs = np.zeros(N + 1)
            rhs[N] = 1.0
            self.w_c = torch.as_tensor(
                lu_solve(self.lu0, rhs, trans=1)[:N].copy(), dtype=DT)
        else:
            self.w_c = torch.zeros(N, dtype=DT)
        if self.verbose:
            print('[patch] factorised K0{}, K1(complex), K2 in '
                  '{:.2f}/{:.2f}/{:.2f} s'.format(
                      '+border' if self.infinity == 'neutral' else '',
                      self.timings['factor_k0'], self.timings['factor_k1'],
                      self.timings['factor_k2']), flush=True)

    def free_blocks(self):
        """Drop the four G_r rotation blocks and any cached brute-force 4N
        operator; the LU factors (all that `coeffs` needs) are kept.  Frees
        4*N^2*8 bytes -- 6.1 GiB at the production mesh.  NOTE: this mutates
        the shared C4BEM, so do it only after every PatchModel that uses that
        engine has been factorised, and it disables solve_full_reference."""
        self.eng.G = None
        self._full.clear()

    # ---- moments -> adjoint vectors ------------------------------------
    def set_moments(self, F) -> 'PatchModel':
        """F: (ncoef, 4, N) real moment rows, c_n = sum_q F_n^(q) . sigma_q.

        Computes the adjoint vectors of eqs. (3)-(5) of the module docstring:
            g^(0) = sum_q F^(q),  g^(2) = sum_q (-1)^q F^(q),
            g^(1) = sum_q i^{+q} F^(q) = (F0-F2) + i (F1-F3)
            K^(k)T w^(k) = g^(k)   [k=0 bordered-transposed in 'neutral' mode]
        """
        from scipy.linalg import lu_solve
        F = np.ascontiguousarray(_numpy(F), dtype=float)
        if F.ndim != 3 or F.shape[1] != 4 or F.shape[2] != self.N:
            raise ValueError(f'F must be (ncoef,4,{self.N}), got {F.shape}')
        t0 = time.time()
        nc, N = F.shape[0], self.N
        g0 = F.sum(axis=1)                                   # (nc,N) real
        g2 = F[:, 0] - F[:, 1] + F[:, 2] - F[:, 3]           # (nc,N) real
        g1 = (F[:, 0] - F[:, 2]) + 1j * (F[:, 1] - F[:, 3])  # (nc,N) complex

        if self.infinity == 'neutral':
            rhs = np.zeros((N + 1, nc))
            rhs[:N] = g0.T
            w0 = lu_solve(self.lu0, rhs, trans=1)[:N].T      # drop mu
        else:
            w0 = lu_solve(self.lu0, g0.T, trans=1).T
        w2 = lu_solve(self.lu2, g2.T, trans=1).T
        w1 = lu_solve(self.lu1, g1.T, trans=1).T             # trans=1: K^T (!)

        self.F = F
        self.ncoef = int(nc)
        self.w0 = torch.as_tensor(np.ascontiguousarray(w0), dtype=DT)
        self.w2 = torch.as_tensor(np.ascontiguousarray(w2), dtype=DT)
        self.w1 = torch.as_tensor(np.ascontiguousarray(w1), dtype=CDT)
        self._w1r = self.w1.real.contiguous()
        self._w1i = self.w1.imag.contiguous()
        self.timings['adjoint'] = time.time() - t0
        if self.verbose:
            print(f'[patch] {nc} adjoint triples in '
                  f'{self.timings["adjoint"]:.2f} s', flush=True)
        return self

    def _require_moments(self):
        if self.F is None:
            raise RuntimeError('call set_moments(F) before coeffs()/M_matrix()')

    # ---- the differentiable forward map --------------------------------
    def drive(self, a, X) -> torch.Tensor:
        """(N,4) Dirichlet data of eq. (1); differentiable in a and X."""
        at, Xt = _t(a), _t(X)
        if at.ndim != 2 or at.shape[1] != 4:
            raise ValueError(f'a must be (n_pads,4), got {tuple(at.shape)}')
        if Xt.ndim != 3 or Xt.shape[1] != 4 or Xt.shape[2] != self.N:
            raise ValueError(f'X must be (n_pads,4,{self.N}), got '
                             f'{tuple(Xt.shape)}')
        if Xt.shape[0] != at.shape[0]:
            raise ValueError('a and X disagree on n_pads')
        cols = []
        for q in range(4):
            s = at[:, 0] @ Xt[:, q % 4, :]
            for qp in range(1, 4):
                s = s + at[:, qp] @ Xt[:, (q - qp) % 4, :]
            cols.append(s)
        return torch.stack(cols, dim=1)                       # (N,4)

    @staticmethod
    def _dft(v: torch.Tensor):
        """(N,4) real drive -> (vhat0, vhat2, Re vhat1, Im vhat1), eq. of
        C4BEM.drive_dft: vhat(k) = (1/4) sum_q v_q i^{-kq}."""
        v0 = 0.25 * (v[:, 0] + v[:, 1] + v[:, 2] + v[:, 3])
        v2 = 0.25 * (v[:, 0] - v[:, 1] + v[:, 2] - v[:, 3])
        v1r = 0.25 * (v[:, 0] - v[:, 2])
        v1i = -0.25 * (v[:, 1] - v[:, 3])
        return v0, v2, v1r, v1i

    def coeffs(self, a, X) -> torch.Tensor:
        """(ncoef,) torch float64, differentiable w.r.t. a and X.  Eq. (6).

        a  (n_pads, 4)   physical pad voltages a_{p,q'}
        X  (n_pads, 4, N) coverage X_p[r][j] = chi_p(R^r y_j)
        """
        self._require_moments()
        v0, v2, v1r, v1i = self._dft(self.drive(a, X))
        return (self.w0 @ v0 + self.w2 @ v2
                + 2.0 * (self._w1r @ v1r - self._w1i @ v1i))

    def floating_constant(self, a, X) -> torch.Tensor:
        """V(infinity) of the isolated metal ('neutral' mode); 0 otherwise."""
        v0, _, _, _ = self._dft(self.drive(a, X))
        return self.w_c @ v0

    # ---- unit-voltage response ------------------------------------------
    def M_matrix(self, X) -> torch.Tensor:
        """(ncoef, n_pads*4) with column p*4+q' = coeffs for a = e_{p,q'}.

        Columns ordered [(p0,q'=0..3), (p1,q'=0..3), ...].
        """
        self._require_moments()
        Xt = _t(X)
        if Xt.ndim != 3 or Xt.shape[1] != 4 or Xt.shape[2] != self.N:
            raise ValueError(f'X must be (n_pads,4,{self.N}), got '
                             f'{tuple(Xt.shape)}')
        # Xhat_p(k) = (1/4) sum_r X_p[r] i^{-kr}
        X0 = 0.25 * (Xt[:, 0] + Xt[:, 1] + Xt[:, 2] + Xt[:, 3])
        X2 = 0.25 * (Xt[:, 0] - Xt[:, 1] + Xt[:, 2] - Xt[:, 3])
        X1r = 0.25 * (Xt[:, 0] - Xt[:, 2])
        X1i = -0.25 * (Xt[:, 1] - Xt[:, 3])
        Y0 = self.w0 @ X0.T                                   # (ncoef, n_pads)
        Y2 = self.w2 @ X2.T
        Y1r = self._w1r @ X1r.T - self._w1i @ X1i.T           # Re(w1 . Xhat1)
        Y1i = self._w1r @ X1i.T + self._w1i @ X1r.T           # Im(w1 . Xhat1)
        cols = []
        for p in range(Xt.shape[0]):
            for qp in range(4):
                z = _IPOW[(-qp) % 4]                          # i^{-q'}
                s2 = float(_IPOW[(-2 * qp) % 4].real)         # (-1)^{q'}
                cols.append(Y0[:, p] + s2 * Y2[:, p]
                            + 2.0 * (float(z.real) * Y1r[:, p]
                                     - float(z.imag) * Y1i[:, p]))
        return torch.stack(cols, dim=1)

    # ---- SLOW brute-force reference (tests only) -------------------------
    def _full_matrix(self, unfold: bool = False) -> torch.Tensor:
        """The dense 4N x 4N operator over all explicitly rotated panels,
        q-major (row/col index q*N + j).

        unfold=False  independent re-assembly on the concatenated 4N mesh
                      (same kernel/near criterion/analytic correction, but
                      ZERO symmetry machinery) -- the decisive check.
        unfold=True   A[(q,m),(q',j)] = G_{(q'-q) mod 4}[m,j] from the engine's
                      own blocks (the block-circulant identity).
        """
        key = 'A_unfold' if unfold else 'A'
        if key in self._full:
            return self._full[key]
        N = self.N
        if unfold:
            if self.eng.G is None:
                raise RuntimeError('rotation blocks were freed')
            A = torch.empty(4 * N, 4 * N, dtype=DT)
            for q in range(4):
                for qp in range(4):
                    A[q * N:(q + 1) * N, qp * N:(qp + 1) * N] = \
                        self.eng.G[(qp - q) % 4]
            self._full[key] = A
            return A
        mesh = self.mesh
        tris = torch.cat([mesh.rotated(q) for q in range(4)], 0)
        M = PanelMesh(tris, np.tile(mesh.electrode, 4), mesh.names)
        cen, area, diam = M.centroids, M.areas, M.diameters
        n = M.N
        A = area[None, :] / torch.cdist(
            cen, cen, compute_mode=_CDIST_MODE).clamp_min(_TINY)
        A.fill_diagonal_(0.0)
        ti, si = _near_lists(cen.numpy(), cen.numpy(), diam.numpy(),
                             self.eng.near_kfac)
        d = np.arange(n)
        ti, si = np.concatenate([ti, d]), np.concatenate([si, d])
        if self.eng.near_sym:
            ti, si = np.concatenate([ti, si]), np.concatenate([si, ti])
        _, u = np.unique(ti * n + si, return_index=True)
        ti, si = torch.as_tensor(ti[u]), torch.as_tensor(si[u])
        v = tris[si]
        ex = tri_potential(cen[ti], v[:, 0], v[:, 1], v[:, 2])
        if self.eng.near_sym:
            w = tris[ti]
            ex = 0.5 * (ex + (area[si] / area[ti])
                        * tri_potential(cen[si], w[:, 0], w[:, 1], w[:, 2]))
        rr = torch.linalg.norm(cen[ti] - cen[si], dim=-1)
        base = torch.where(ti == si, torch.zeros_like(rr),
                           area[si] / rr.clamp_min(_TINY))
        A.index_put_((ti, si), ex - base, accumulate=True)
        self._full[key] = A
        self._full['mesh4N'] = M
        return A

    def solve_full_reference(self, a, X, unfold: bool = False,
                             return_details: bool = False):
        """Brute-force verification path: build the explicit 4N dense system
        (with the SAME neutral bordering [[K_full,1],[A_full^T,0]] over all 4N
        panels), solve directly, and evaluate c_n = sum_q F_n^(q) . sigma_q.

        Slow (O((4N)^3)) -- tests / small meshes only.
        """
        self._require_moments()
        from scipy.linalg import lu_factor, lu_solve
        N = self.N
        d = _numpy(self.drive(_numpy(a), _numpy(X)))           # (N,4)
        b = d.T.reshape(-1).copy()                             # q-major
        key = ('lu_unfold' if unfold else 'lu') + '_' + self.infinity
        if key not in self._full:
            A = _numpy(self._full_matrix(unfold))
            n = 4 * N
            if self.infinity == 'neutral':
                Ab = np.zeros((n + 1, n + 1))
                Ab[:n, :n] = A
                Ab[:n, n] = 1.0
                Ab[n, :n] = np.tile(self.area.numpy(), 4)
                self._full[key] = lu_factor(Ab, overwrite_a=True)
            else:
                self._full[key] = lu_factor(A.copy(), overwrite_a=True)
        n = 4 * N
        if self.infinity == 'neutral':
            bb = np.zeros(n + 1)
            bb[:n] = b
            x = lu_solve(self._full[key], bb)
            sig, cinf = x[:n], float(x[n])
        else:
            sig, cinf = lu_solve(self._full[key], b), 0.0
        sig4 = sig.reshape(4, N)                               # [q, j]
        cn = np.einsum('nqj,qj->n', self.F, sig4)
        if return_details:
            q_tot = float((sig4 * self.area.numpy()[None, :]).sum())
            return cn, dict(sigma=sig4, drive=d, c_infinity=cinf,
                            total_charge=q_tot)
        return cn


# ==========================================================================
# self-test / demo
# ==========================================================================
def main(argv=None):
    import tempfile
    a = list(sys.argv[1:] if argv is None else argv)
    h = float(a[0]) if a else 0.06
    nu = int(a[1]) if len(a) > 1 else 16
    nv = int(a[2]) if len(a) > 2 else 6
    tmp = tempfile.mkdtemp(prefix='dc_patch_demo_')     # never clobber the
    mesh = build_master_mesh(h, nu, nv, cache=None,     # production caches
                             blade_cache=os.path.join(tmp, 'blade.npz'))
    print(json.dumps({k: v for k, v in mesh.meta.items()
                      if k not in ('blade_meta', 'source')}, indent=1))
    rng = np.random.default_rng(0)
    pm = PatchModel(mesh, infinity='neutral')
    F = rng.normal(size=(6, 4, mesh.N))
    pm.set_moments(F)
    aa = rng.normal(size=(2, 4))
    X = (rng.random((2, 4, mesh.N)) < 0.4).astype(float)
    X[:, :, ~mesh.is_plane] = 0.0
    c = pm.coeffs(aa, X).numpy()
    cref = pm.solve_full_reference(aa, X)
    err = np.abs(c - cref).max() / max(np.abs(cref).max(), 1e-300)
    print('coeffs      ', np.array2string(c, precision=6))
    print('full ref    ', np.array2string(cref, precision=6))
    print(f'max rel dev  {err:.3e}')
    print('timings     ', {k: round(v, 3) for k, v in pm.timings.items()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
