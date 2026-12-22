"""validate_design.py -- conforming-remesh ground truth for a DC pad
inverse-design checkpoint (DC_INVERSE_PLAN.md sec.6).

The optimisation runs on the FIXED-MASTER-MESH PATCH MODEL: the chip plane is
gapless, so a pad shape change only repaints the Dirichlet data and the BEM
system is assembled/factorised once.  The price is that a pad edge is smeared
over ~2*tau (tau = h_plane/2 = 4 um) by the soft coverage
chi = sigmoid(-sd/tau) instead of being an exact conforming boundary.

This script measures that bias.  Given `inverse_results/<tag>_ckpt.npz` it

  1. rebuilds the two PadSplines, polygonises them (256-pt polyline), clips to
     the chip square, subtracts the blade-foot orbit and any pad/pad or
     pad/rotated-self overlap (all removed areas are recorded);
  2. builds a CONFORMING fundamental-cell mesh in the orbit-cell style of
     `dc_mesh_builder.build_production`, generalised to arbitrary pad
     polygons:
         SUB   = wedge - C4 orbit(OUT) - C4 orbit(IN) - foot orbit
         OUT   = the WHOLE representative outer pad  (may straddle +-45 deg)
         IN    = the WHOLE representative inner pad
         BLADE = the whole +45 deg rotated RF blade tower
     and asserts that the four rotations of the cell tile [-0.5,0.5]^2;
  3. assembles ONE C4BEM ('neutral'), solves the two representative pad drives
     exactly (`solve_electrode`, 1 V, copy_q = 0) and forms the conforming
     coefficient matrix M_conf (ncoef x 8) from c_n = sum_q F^(q).sigma_q.
     The six copy columns follow from the exact coefficient rotation
     c^(p,q') = D(q') c^(p,0); ONE extra direct solve (OUT, copy_q = 1)
     certifies that route;
  4. rebuilds the patch model on the cached master mesh at the same splines /
     tau and reports the patch-vs-conforming error (per-column, per-row on the
     dominant k = 2 harmonics, and on the c22 target row specifically);
  5. re-runs the inner bias QP on the conforming D and compares a*, the C4
     pattern, d22 and the anharmonicity fraction;
  6. superposes the exact basis solutions with a*_conf, evaluates the
     potential on the 1 um cylinder with the engine's own evaluator, fits
     harmonics back out and reports the residual of V - c00 - c22*B22 -- the
     final "how pure is the quadrupole" number.

Everything lands in `inverse_results/<tag>_validation.json`.

Run:
    /home/openam/anaconda3/envs/comsolEnv/bin/python validate_design.py \
        inverse_results/scalecheck_ckpt.npz [--h H] [--h-bnd HB]

Cost at the production resolution (h = 0.008): N ~ 19k fundamental panels,
~2 min assembly, ~2-3 min per drive (three drives), ~25 GB peak RSS.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import dc_harmonics as H
import dc_shapes as S
import dc_bias_opt as BQ
import dc_patch_model as P
import dc_inverse_design as ID
from dc_bem_engine import C4BEM, C4Solution, PanelMesh, mesh_polygon, solve_electrode
from dc_mesh_builder import SLIVER_AREA, _clean, _rot2

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, 'dc_geometry')
DT = torch.float64
torch.set_default_dtype(DT)

PADS = ('OUT', 'IN')                 # representative pad families (E01, E02)
CELL_NAMES = ['SUB', 'OUT', 'IN', 'BLADE']
LMAX = ID.LMAX_REPORT                # 8
LMAX_PUNISH = ID.LMAX_PUNISH         # 6
TARGET_LM = ID.TARGET_LM             # (2, 2)
VMAX = ID.VMAX                       # 10 V
AREA_WARN = 1.0e-4                   # mm^2, "large" boolean removal
K2_ROWS = [(2, 2), (2, -2), (3, 2), (3, -2), (4, 2), (4, -2), (6, 6), (6, -6)]


# ==========================================================================
# small helpers
# ==========================================================================
def _orbit(g):
    """Union of the four C4 images of a shapely geometry."""
    from shapely.affinity import rotate
    from shapely.ops import unary_union
    return unary_union([rotate(g, 90 * q, origin=(0, 0)) for q in range(4)])


def _rot(g, q):
    from shapely.affinity import rotate
    return rotate(g, 90 * int(q), origin=(0, 0))


def _rel_l2(a, b) -> float:
    """||a - b|| / ||b|| (inf if b == 0)."""
    n = float(np.linalg.norm(b))
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / n) if n > 0 \
        else float('inf')


def _tri_areas(t: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]),
                                axis=1)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    return x


# ==========================================================================
# 1. checkpoint + pad polygons
# ==========================================================================
def load_checkpoint(path: str) -> Dict:
    z = np.load(path, allow_pickle=True)
    ck = {k: np.asarray(z[k]) for k in z.files}
    ck['lm_pairs'] = [(int(l), int(m)) for l, m in ck['lm']]
    ck['path'] = os.path.abspath(path)
    ck['tag'] = os.path.basename(path)[:-len('_ckpt.npz')] \
        if path.endswith('_ckpt.npz') else os.path.splitext(
            os.path.basename(path))[0]
    return ck


def master_mesh_spec(h_plane: float, blade_nu: Optional[int] = None,
                     blade_nv: Optional[int] = None) -> Dict:
    """Locate the cached master mesh of `dc_inverse_design` and read back the
    blade resolution it was built with.

    The cache is only ever passed back to `build_master_mesh` when its stored
    parameters match exactly, so this script can never trigger a rebuild that
    would OVERWRITE a file in dc_geometry/.  If no usable cache exists the
    mesh is rebuilt in memory (cache=None) with the blade staged in a temp
    directory.
    """
    cache = os.path.join(GEO,
                         f'master_mesh_h{int(round(h_plane * 1000)):03d}.npz')
    spec = dict(cache=None, cache_path=cache, cache_hit=False,
                blade_nu=int(blade_nu or 72), blade_nv=int(blade_nv or 30),
                h_bnd=None)
    if os.path.exists(cache):
        try:
            z = np.load(cache, allow_pickle=True)
            m = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
            ok = np.isclose(m['h_plane'], h_plane)
            if blade_nu is not None:
                ok = ok and int(m['blade_nu']) == int(blade_nu)
            if blade_nv is not None:
                ok = ok and int(m['blade_nv']) == int(blade_nv)
            if ok:
                spec.update(cache=cache, cache_hit=True,
                            blade_nu=int(m['blade_nu']),
                            blade_nv=int(m['blade_nv']),
                            h_bnd=float(m['h_bnd']))
        except Exception:                                     # pragma: no cover
            pass
    return spec


def blade_geometry(source: str = 'master', blade_nu: int = 72,
                   blade_nv: int = 30, blade_deg: float = 45.0,
                   verbose: int = 1) -> Dict:
    """The +45 deg rotated RF blade tower and its foot-ring C4 orbit.

    source='master'      the SAME low-res tower the patch model's master mesh
                         uses (blade_nu x blade_nv); rebuilt into a temp cache
                         outside the repo (bit-identical to the cached master
                         mesh blade -- asserted by the caller).
    source='production'  dc_geometry/blade_mesh.npz, i.e. exactly what
                         dc_mesh_builder.build_production ships (10192 panels).
    """
    from shapely.geometry import Polygon
    if source == 'production':
        path = os.path.join(GEO, 'blade_mesh.npz')
        z = np.load(path, allow_pickle=True)
        tris = np.array(z['tris'], dtype=float)
        foot_xy = np.asarray(z['foot_xy'], dtype=float)
        meta = json.loads(str(np.asarray(z['meta_json']).ravel()[0]))
    elif source == 'master':
        path = os.path.join(tempfile.gettempdir(),
                            f'dc_validate_blade_nu{blade_nu}_nv{blade_nv}.npz')
        bz, path = P.build_blade_lowres(blade_nu, blade_nv, cache=path,
                                        verbose=verbose)
        tris = np.array(bz['tris'], dtype=float)
        foot_xy = np.asarray(bz['foot_xy'], dtype=float)
        meta = bz['meta']
    else:
        raise ValueError("blade source must be 'master' or 'production'")
    tris[:, :, :2] = _rot2(tris[:, :, :2].reshape(-1, 2),
                           blade_deg).reshape(-1, 3, 2)
    foot0 = _clean(Polygon(_rot2(foot_xy, blade_deg)))
    return dict(tris=tris, foot=foot0, foot_orbit=_orbit(foot0),
                meta=meta, npz=os.path.abspath(path), rotation_deg=blade_deg,
                source=source)


def _blade_matches_master(btris: np.ndarray, spec: Dict):
    """Is the conforming blade tower bit-identical to the master mesh's?

    Returns None when there is no cached master mesh to compare against.
    """
    if not spec.get('cache_hit'):
        return None
    try:
        z = np.load(spec['cache'], allow_pickle=True)
        mb = np.asarray(z['tris'])[~np.asarray(z['is_plane'], bool)]
    except Exception:                                         # pragma: no cover
        return None
    if mb.shape != np.asarray(btris).shape:
        return False
    return bool(np.array_equal(mb, np.asarray(btris)))


def prepare_pads(cp_out, cp_in, foot_orbit, n_dense: int = S.N_DENSE
                 ) -> Tuple[Dict, Dict, Dict]:
    """Splines -> clean, mutually disjoint, chip-contained pad polygons.

    Removals, in order and each recorded:
      chip clip to [-0.5,0.5]^2, blade-foot orbit, self C4-orbit overlap
      (cut symmetrically out of the representative so all four copies stay
      disjoint), pad/pad overlap (the OUT family yields to the IN family).
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    chip = box(-0.5, -0.5, 0.5, 0.5)
    splines, poly, rec = {}, {}, {}
    for nm, cp in (('OUT', cp_out), ('IN', cp_in)):
        sp = S.PadSpline(np.asarray(cp, dtype=float), n_dense=n_dense, name=nm)
        splines[nm] = sp
        p0 = _clean(Polygon(sp.polyline_np()))
        p1 = _clean(p0.intersection(chip))
        p2 = _clean(p1.difference(foot_orbit))
        rec[nm] = dict(area_spline_mm2=float(p0.area),
                       removed_chip_clip_mm2=float(p0.area - p1.area),
                       removed_blade_foot_mm2=float(p1.area - p2.area))
        poly[nm] = p2
    for nm in PADS:                                   # self C4-orbit overlap
        p = poly[nm]
        img = unary_union([_rot(p, q) for q in (1, 2, 3)])
        p3 = _clean(p.difference(img))
        rec[nm]['removed_self_orbit_mm2'] = float(p.area - p3.area)
        poly[nm] = p3
    out = _clean(poly['OUT'].difference(_orbit(poly['IN'])))   # pad/pad
    rec['OUT']['removed_pad_pad_mm2'] = float(poly['OUT'].area - out.area)
    rec['IN']['removed_pad_pad_mm2'] = 0.0
    poly['OUT'] = out
    for nm in PADS:
        rec[nm]['area_final_mm2'] = float(poly[nm].area)
        rec[nm]['geom_type'] = poly[nm].geom_type
        rec[nm]['removed_total_mm2'] = float(
            rec[nm]['area_spline_mm2'] - rec[nm]['area_final_mm2'])
        rec[nm]['warn'] = bool(rec[nm]['removed_total_mm2'] > AREA_WARN)
        if poly[nm].is_empty or poly[nm].area <= 0:
            raise RuntimeError(f'pad {nm} vanished after the boolean cleanup')
    return splines, poly, rec


# ==========================================================================
# 2. conforming fundamental-cell mesh
# ==========================================================================
def check_cell_tiling(pieces: List, foot_orbit, tol: float = 1e-9) -> Dict:
    """The in-plane pieces must be disjoint under the WHOLE C4 action and
    their four rotations plus the foot orbit must tile [-0.5,0.5]^2."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    ov = 0.0
    for i, a in enumerate(pieces):
        for j, b in enumerate(pieces):
            for q in range(4):
                if i == j and q == 0:
                    continue
                ov = max(ov, a.intersection(_rot(b, q)).area)
        ov = max(ov, a.intersection(foot_orbit).area)
    cell = unary_union(pieces)
    tiled = unary_union([_rot(cell, q) for q in range(4)] + [foot_orbit])
    sq = box(-0.5, -0.5, 0.5, 0.5)
    rep = dict(overlap_mm2=float(ov), cell_area_mm2=float(cell.area),
               foot_orbit_area_mm2=float(foot_orbit.area),
               tiled_area_mm2=float(tiled.area),
               tiled_symdiff_mm2=float(tiled.symmetric_difference(sq).area))
    rep['tiling_error_mm2'] = float(max(rep['overlap_mm2'],
                                        rep['tiled_symdiff_mm2']))
    rep['ok'] = bool(rep['tiling_error_mm2'] <= tol)
    if not rep['ok']:
        raise AssertionError(f'conforming cell does not tile: {rep}')
    return rep


def build_conforming_mesh(poly: Dict, blade: Dict, h: float, h_bnd: float,
                          verbose: int = 1) -> Tuple[PanelMesh, Dict]:
    """Orbit-cell conforming mesh for arbitrary pad polygons.

    Generalises dc_mesh_builder.build_production: the substrate is the only
    C4-invariant orbit and is therefore the only piece clipped to the wedge;
    the two representative pads and the blade tower are shipped WHOLE and may
    straddle the +-45 deg seams.
    """
    wedge, z_plane = P.plane_wedge_polygon()          # raw -45..+45 deg wedge
    sub = _clean(wedge.difference(_orbit(poly['OUT']))
                      .difference(_orbit(poly['IN']))
                      .difference(blade['foot_orbit']))
    pieces = [('SUB', sub), ('OUT', poly['OUT']), ('IN', poly['IN'])]
    tiling = check_cell_tiling([p for _, p in pieces], blade['foot_orbit'])

    tris, lab, parts = [], [], []
    for i, (nm, pg) in enumerate(pieces):
        t = mesh_polygon(pg, h, z=z_plane, h_bnd=h_bnd, min_area=SLIVER_AREA)
        if len(t) == 0:
            raise RuntimeError(f'polygon {nm} produced no panels at h={h}')
        a = _tri_areas(t)
        n_sliver = int((a < SLIVER_AREA).sum())
        if n_sliver:
            t, a = t[a >= SLIVER_AREA], a[a >= SLIVER_AREA]
        tris.append(t)
        lab.append(np.full(len(t), i, dtype=np.int64))
        parts.append(dict(part=nm, n_panels=int(len(t)),
                          mesh_area_mm2=float(a.sum()),
                          polygon_area_mm2=float(pg.area),
                          area_defect_mm2=float(a.sum() - pg.area),
                          slivers_dropped=n_sliver))
        if verbose:
            print(f'  [conf] {nm:<5s} -> {len(t):6d} panels, '
                  f'{a.sum():.6f} mm^2 (polygon {pg.area:.6f})', flush=True)
    bt = np.asarray(blade['tris'], dtype=float)
    ab = _tri_areas(bt)
    bt = bt[ab >= SLIVER_AREA]
    tris.append(bt)
    lab.append(np.full(len(bt), 3, dtype=np.int64))
    parts.append(dict(part='BLADE', n_panels=int(len(bt)),
                      mesh_area_mm2=float(_tri_areas(bt).sum()),
                      polygon_area_mm2=None, area_defect_mm2=None,
                      slivers_dropped=int((ab < SLIVER_AREA).sum())))
    if verbose:
        print(f'  [conf] BLADE -> {len(bt):6d} panels, '
              f'{_tri_areas(bt).sum():.6f} mm^2', flush=True)

    mesh = PanelMesh(np.concatenate(tris, axis=0), np.concatenate(lab),
                     CELL_NAMES)
    ar = mesh.areas.numpy()
    meta = dict(kind='dc_conforming_validation_cell', h=float(h),
                h_bnd=float(h_bnd), z_plane_mm=float(z_plane),
                n_panels=int(mesh.N), n_panels_all_copies=int(4 * mesh.N),
                n_plane=int(sum(p['n_panels'] for p in parts[:3])),
                n_blade=int(len(bt)), area_mm2=float(ar.sum()),
                min_panel_area_mm2=float(ar.min()),
                max_panel_area_mm2=float(ar.max()),
                median_panel_edge_mm=float(np.median(mesh.diameters.numpy())),
                sub_area_mm2=float(sub.area), sub_geom_type=sub.geom_type,
                parts=parts, tiling=tiling,
                blade=dict(source=blade['source'], npz=blade['npz'],
                           rotation_deg=blade['rotation_deg'],
                           n_panels=int(len(bt)),
                           foot_area_mm2=float(blade['foot'].area),
                           foot_orbit_area_mm2=float(
                               blade['foot_orbit'].area),
                           meta=blade['meta']))
    if verbose:
        print(f'  [conf] TOTAL N={mesh.N} fundamental panels '
              f'({4 * mesh.N} over all copies), tiling error '
              f'{tiling["tiling_error_mm2"]:.2e} mm^2', flush=True)
    return mesh, meta


# ==========================================================================
# 3. conforming coefficient matrix (ground truth)
# ==========================================================================
def conforming_matrix(eng: C4BEM, mesh: PanelMesh, x0, r0: float,
                      lmax: int = LMAX, infinity: str = 'neutral',
                      verbose: int = 1) -> Dict:
    """M_conf (ncoef, 8) from exact conforming solves.

    Columns are ordered [(OUT, q'=0..3), (IN, q'=0..3)] -- the patch model's
    convention (dc_patch_model.PatchModel.M_matrix), i.e. column p*4+q' is the
    response to 1 V on the PHYSICAL pad R^q' S_p with everything else at 0 V.
    Only q' = 0 is solved; the copies follow from the exact coefficient
    rotation c^(p,q') = D(q') c^(p,0), which one extra direct solve certifies.
    """
    t0 = time.time()
    F = np.stack([H.moment_vectors_rotated(mesh.tris, x0, lmax, r0, q)
                  for q in range(4)], axis=1)              # (ncoef, 4, N)
    t_mom = time.time() - t0
    if verbose:
        print(f'[conf] moment vectors {F.shape} in {t_mom:.1f} s', flush=True)

    sols, c0, cinf, t_solve = {}, {}, {}, {}
    for nm in PADS:
        t0 = time.time()
        sol = solve_electrode(eng, nm, copy_q=0, V=1.0, infinity=infinity)
        t_solve[nm] = time.time() - t0
        sols[nm] = sol
        c0[nm] = np.einsum('nqj,jq->n', F, sol.sigma.numpy())
        cinf[nm] = float(sol.c)
        if verbose:
            print(f'[conf] drive {nm} q=0 solved in {t_solve[nm]:.1f} s  '
                  f'V(inf)={sol.c:+.6e} V  c22={c0[nm][H.index_of(2, 2)]:+.6e}',
                  flush=True)

    M = np.zeros((F.shape[0], 8))
    for p, nm in enumerate(PADS):
        for qp in range(4):
            M[:, p * 4 + qp] = H.rotation_matrix(lmax, qp) @ c0[nm]

    # ---- certification: one extra DIRECT solve of (OUT, copy_q = 1) -------
    t0 = time.time()
    sol1 = solve_electrode(eng, 'OUT', copy_q=1, V=1.0, infinity=infinity)
    t_solve['OUT_q1_direct'] = time.time() - t0
    c_dir = np.einsum('nqj,jq->n', F, sol1.sigma.numpy())
    c_rot = M[:, 1]
    scale = float(np.abs(c_dir).max())
    chk = dict(
        max_abs_diff=float(np.abs(c_rot - c_dir).max()),
        rel_linf=float(np.abs(c_rot - c_dir).max() / max(scale, 1e-300)),
        rel_l2=_rel_l2(c_rot, c_dir),
        sigma_rel_linf=float(
            np.abs(sol1.sigma.numpy()
                   - sol0_roll(sols['OUT'].sigma.numpy(), 1)).max()
            / max(float(np.abs(sol1.sigma.numpy()).max()), 1e-300)),
        c_infinity_direct=float(sol1.c), c_infinity_rep=cinf['OUT'],
        tol=1e-10)
    chk['passed'] = bool(chk['rel_linf'] <= chk['tol'])
    if verbose:
        flag = 'OK' if chk['passed'] else 'FAILED'
        print(f'[conf] rotation route vs direct (OUT,q=1): rel_linf='
              f'{chk["rel_linf"]:.3e}  sigma rel={chk["sigma_rel_linf"]:.3e}'
              f'  [{flag}]', flush=True)
    if not chk['passed']:
        print('[conf] *** WARNING: the exact coefficient rotation does not '
              'reproduce the direct solve to 1e-10 ***', flush=True)
    del F
    return dict(M=M, c0=c0, c_infinity=cinf, sols=sols,
                t_moments=t_mom, t_solve=t_solve, rotation_check=chk)


def sol0_roll(sigma: np.ndarray, qp: int) -> np.ndarray:
    """sigma of the drive rotated by q': sigma^(q')_q(j) = sigma^(0)_{q-q'}(j).

    (Copy q of the rotated problem is the image of copy q-q' of the original;
    the geometry is C4 invariant so the density simply travels with it.)"""
    return np.stack([sigma[:, (q - int(qp)) % 4] for q in range(4)], axis=1)


def superpose(sols: Dict, cinf: Dict, a: np.ndarray, mesh: PanelMesh
              ) -> Tuple[torch.Tensor, np.ndarray, float]:
    """sigma / drive / V(inf) of the 8-column superposition sum_i a_i x_i."""
    N = mesh.N
    sig = np.zeros((N, 4))
    drv = np.zeros((N, 4))
    c = 0.0
    for p, nm in enumerate(PADS):
        s = sols[nm].sigma.numpy()
        m = mesh.mask(nm)
        for qp in range(4):
            w = float(a[p * 4 + qp])
            if w == 0.0:
                continue
            sig += w * sol0_roll(s, qp)
            drv[m, qp] += w
            c += w * cinf[nm]
    return torch.as_tensor(sig, dtype=DT), drv, float(c)


# ==========================================================================
# 4. patch model at the same splines
# ==========================================================================
def patch_matrix(splines: Dict, ck: Dict, spec: Dict,
                 verbose: int = 1) -> Dict:
    """M_patch (ncoef, 8) on the FIXED master mesh, same tau as the run."""
    h_plane = float(ck['h_plane'])
    t0 = time.time()
    kw = dict(h_plane=h_plane, blade_nu=spec['blade_nu'],
              blade_nv=spec['blade_nv'], cache=spec['cache'], verbose=verbose)
    if spec['cache_hit']:
        kw['h_bnd'] = spec['h_bnd']
    else:                       # rebuild in memory; never write into the repo
        kw['blade_cache'] = os.path.join(
            tempfile.gettempdir(),
            f'dc_validate_blade_nu{spec["blade_nu"]}_nv{spec["blade_nv"]}.npz')
    mesh = P.build_master_mesh(**kw)
    is_plane = np.asarray(mesh.is_plane, dtype=bool)
    t_mesh = time.time() - t0

    t0 = time.time()
    model = P.PatchModel(mesh, infinity='neutral', verbose=verbose)
    F = np.stack([H.moment_vectors_rotated(mesh.tris, ck['x0'], LMAX,
                                           float(ck['r0']), q)
                  for q in range(4)], axis=1)
    model.set_moments(F)
    model.free_blocks()
    del F
    t_model = time.time() - t0

    t0 = time.time()
    with torch.no_grad():
        cover = P.coverage_points(mesh)
        X = ID.coverage_tensors([splines[nm] for nm in PADS], cover,
                                is_plane, float(ck['tau']))
        M = model.M_matrix(X).numpy().copy()
        cov_frac = {nm: float(X[p, 0][torch.as_tensor(is_plane)].mean())
                    for p, nm in enumerate(PADS)}
    t_M = time.time() - t0
    meta = dict(master_mesh=spec['cache_path'], cache_hit=spec['cache_hit'],
                blade_nu=spec['blade_nu'], blade_nv=spec['blade_nv'],
                n_panels=int(mesh.N),
                n_plane=int(is_plane.sum()), n_blade=int((~is_plane).sum()),
                tau_mm=float(ck['tau']), h_plane_mm=h_plane,
                mean_coverage_fundamental=cov_frac,
                t_mesh_s=t_mesh, t_model_s=t_model, t_M_s=t_M,
                patch_timings={k: float(v) for k, v in model.timings.items()})
    del model, mesh, X
    return dict(M=M, meta=meta)


# ==========================================================================
# 5. comparisons
# ==========================================================================
def compare_matrices(D_patch: np.ndarray, D_conf: np.ndarray,
                     lm: List[Tuple[int, int]]) -> Dict:
    cols = ['{}_q{}'.format(nm, q) for nm in PADS for q in range(4)]
    per_col = {cols[i]: _rel_l2(D_patch[:, i], D_conf[:, i])
               for i in range(8)}
    rows = {}
    for (l, m) in K2_ROWS:
        n = H.index_of(l, m)
        lab = ('c' if m >= 0 else 's') + f'{l}{abs(m)}'
        pv, cv = D_patch[n], D_conf[n]
        rows[lab] = dict(index=int(n),
                         rel_l2=_rel_l2(pv, cv),
                         max_abs_diff=float(np.abs(pv - cv).max()),
                         conf_max_abs=float(np.abs(cv).max()),
                         patch=pv.tolist(), conf=cv.tolist())
    t = lm.index(TARGET_LM)
    return dict(columns=cols, per_column_rel_l2=per_col,
                per_column_rel_l2_max=float(max(per_col.values())),
                k2_rows=rows,
                target_row=dict(lm=list(TARGET_LM), index=int(t),
                                rel_l2=_rel_l2(D_patch[t], D_conf[t]),
                                patch=D_patch[t].tolist(),
                                conf=D_conf[t].tolist()),
                frobenius_rel=_rel_l2(D_patch, D_conf))


def _pattern(a) -> Dict:
    """C4 character purity of an 8-vector of biases (pure k=2 is the optimum
    predicted by DC_INVERSE_PLAN.md sec.2)."""
    amp = np.abs(BQ.c4_pattern_projection(np.asarray(a, dtype=float)))
    return dict(abs=amp.tolist(),
                k2_fraction=float(amp[:, 2].sum() / max(amp.sum(), 1e-300)),
                non_k2_over_k2=float((amp.sum() - amp[:, 2].sum())
                                     / max(amp[:, 2].sum(), 1e-300)))


def qp_report(D: np.ndarray, t: int, punish: List[int], lam: float,
              a: np.ndarray) -> Dict:
    d = D @ np.asarray(a, dtype=float)
    dt = float(d[t])
    anh = float(np.sqrt((d[punish] ** 2).sum()) / (abs(dt) + 1e-300))
    return dict(a=np.asarray(a, dtype=float).tolist(), d_target=dt,
                anharmonicity=anh,
                leakage_l2=float(np.sqrt((d[punish] ** 2).sum())),
                J=float(dt - lam * (d[punish] ** 2).sum()),
                d=d.tolist())


# ==========================================================================
# 6. driver
# ==========================================================================
def validate(ckpt_path: str, h: Optional[float] = None,
             h_bnd: Optional[float] = None, blade: str = 'master',
             blade_nu: Optional[int] = None, blade_nv: Optional[int] = None,
             out_dir: str = None, verbose: int = 1) -> Dict:
    T0 = time.time()
    times: Dict[str, float] = {}
    ck = load_checkpoint(ckpt_path)
    lm = ck['lm_pairs']
    x0 = np.asarray(ck['x0'], dtype=float).reshape(3)
    r0 = float(ck['r0'])
    wrms = np.asarray(ck['wrms'], dtype=float)
    lam = float(ck['lam'])
    t_idx = lm.index(TARGET_LM)
    punish = [i for i, (l, m) in enumerate(lm)
              if 1 <= l <= LMAX_PUNISH and (l, m) != TARGET_LM]
    h = float(ck['h_plane']) if h is None else float(h)
    h_bnd = 0.5 * h if h_bnd is None else float(h_bnd)
    spec = master_mesh_spec(float(ck['h_plane']), blade_nu, blade_nv)
    blade_nu, blade_nv = spec['blade_nu'], spec['blade_nv']
    print(f'[validate] {ck["tag"]}  iter={int(ck["iter"])}  '
          f'kappa={float(ck["kappa"]):.3g}  lam={lam:.6e}  '
          f'tau={float(ck["tau"])*1e3:.2f} um  h={h} mm  h_bnd={h_bnd} mm',
          flush=True)

    # ---- geometry ------------------------------------------------------
    t0 = time.time()
    bl = blade_geometry(blade, blade_nu, blade_nv, verbose=verbose)
    splines, poly, removed = prepare_pads(ck['cp_out'], ck['cp_in'],
                                          bl['foot_orbit'])
    times['geometry'] = time.time() - t0
    for nm in PADS:
        r = removed[nm]
        print(f'[geom] pad {nm}: spline {r["area_spline_mm2"]:.6f} -> final '
              f'{r["area_final_mm2"]:.6f} mm^2  (chip '
              f'{r["removed_chip_clip_mm2"]:.2e}, foot '
              f'{r["removed_blade_foot_mm2"]:.2e}, self-orbit '
              f'{r["removed_self_orbit_mm2"]:.2e}, pad-pad '
              f'{r["removed_pad_pad_mm2"]:.2e})'
              + ('   *** > 1e-4 mm^2 ***' if r['warn'] else ''), flush=True)

    # ---- conforming mesh ------------------------------------------------
    t0 = time.time()
    mesh, mmeta = build_conforming_mesh(poly, bl, h, h_bnd, verbose=verbose)
    times['conforming_mesh'] = time.time() - t0
    mmeta['blade']['matches_master_mesh_blade'] = _blade_matches_master(
        bl['tris'], spec)

    # ---- one engine, three exact solves ---------------------------------
    t0 = time.time()
    eng = C4BEM(mesh, verbose=verbose)
    times['assemble'] = time.time() - t0
    conf = conforming_matrix(eng, mesh, x0, r0, LMAX, 'neutral', verbose)
    M_conf = conf['M']
    D_conf = wrms[:, None] * M_conf
    eng.G = None                       # free the four N x N rotation blocks
    times['conforming_solves'] = sum(conf['t_solve'].values())
    times['conforming_moments'] = conf['t_moments']

    # ---- QP on the ground-truth matrix -----------------------------------
    t0 = time.time()
    a_ck = np.asarray(ck['a'], dtype=float)
    a_conf, qinfo = BQ.solve_bias_qp(D_conf, t_idx, punish, lam, vmax=VMAX)
    rep_ck_on_conf = qp_report(D_conf, t_idx, punish, lam, a_ck)
    rep_opt_on_conf = qp_report(D_conf, t_idx, punish, lam, a_conf)
    qp = dict(lam=lam, target_index=int(t_idx), n_punish=len(punish),
              vmax=VMAX,
              a_checkpoint=a_ck.tolist(), a_conf=a_conf.tolist(),
              max_abs_diff_a=float(np.abs(a_conf - a_ck).max()),
              rel_l2_a=_rel_l2(a_conf, a_ck),
              kkt_residual=float(qinfo['kkt_residual']),
              certified=bool(qinfo['certified']),
              active_set=qinfo['active_set'],
              pattern_checkpoint=_pattern(a_ck), pattern_conf=_pattern(a_conf),
              checkpoint_a_on_conf=rep_ck_on_conf,
              conf_a_on_conf=rep_opt_on_conf)
    times['qp'] = time.time() - t0
    print(f'[qp]   conforming a* = '
          + ' '.join(f'{v:+.4f}' for v in a_conf)
          + f'   (max|da| = {qp["max_abs_diff_a"]:.3e} V)', flush=True)
    print(f'[qp]   d22: ckpt-a {rep_ck_on_conf["d_target"]:+.6e}  '
          f'a*_conf {rep_opt_on_conf["d_target"]:+.6e}   anh: '
          f'{rep_ck_on_conf["anharmonicity"]:.4e} -> '
          f'{rep_opt_on_conf["anharmonicity"]:.4e}', flush=True)

    # ---- direct potential check on the 1 um cylinder ---------------------
    t0 = time.time()
    sig, drv, c_inf_tot = superpose(conf['sols'], conf['c_infinity'],
                                    a_conf, mesh)
    sol = C4Solution(eng, sig, drv, sectors=[0, 1, 2], c=c_inf_tot,
                     infinity='neutral')
    pts = H.cylinder_points(x0, r0)
    Vc = sol.V(pts)                                  # subdiv = 1 (the default)
    # the moment route integrates with subdiv = 2; evaluating V at the same
    # subdivision removes the only quadrature mismatch between the two paths
    V2 = sol.V(pts, subdiv=2)
    c_fit, fit_info = H.fit_coefficients(pts, Vc, x0, LMAX, r0,
                                         return_info=True)
    c_fit2, fit_info2 = H.fit_coefficients(pts, V2, x0, LMAX, r0,
                                           return_info=True)
    c_pred = M_conf @ a_conf
    c_pred_eff = c_pred.copy()
    c_pred_eff[0] += c_inf_tot                 # V(inf) rides on the monopole
    Bu = H.solid_harmonics((pts - x0[None, :]) / r0, LMAX)
    i22 = H.index_of(2, 2)

    def _resid(c, V):
        q22 = c[i22] * Bu[:, i22]
        rr = V - c[0] * Bu[:, 0] - q22
        return dict(rms_V=float(np.sqrt((rr ** 2).mean())),
                    max_abs_V=float(np.abs(rr).max()),
                    rms_c22_term_V=float(np.sqrt((q22 ** 2).mean())),
                    rel_rms=float(np.sqrt((rr ** 2).mean())
                                  / max(np.sqrt((q22 ** 2).mean()), 1e-300)))

    def _mvf(cf):
        return dict(max_abs_diff=float(np.abs(cf - c_pred_eff).max()),
                    rel_l2=_rel_l2(cf, c_pred_eff),
                    c22_moment=float(c_pred_eff[i22]), c22_fit=float(cf[i22]),
                    c22_rel_diff=float(abs(cf[i22] - c_pred_eff[i22])
                                       / max(abs(c_pred_eff[i22]), 1e-300)),
                    c00_moment=float(c_pred_eff[0]), c00_fit=float(cf[0]))
    cyl = dict(
        n_points=int(len(pts)),
        radius_um=1.0, half_height_um=1.0, subdiv=1, subdiv_matched=2,
        V_rms=float(np.sqrt((Vc ** 2).mean())),
        V_min=float(Vc.min()), V_max=float(Vc.max()),
        V_subdiv_shift_rms=float(np.sqrt(((V2 - Vc) ** 2).mean())),
        c_infinity_total=c_inf_tot,
        fit=dict(residual=fit_info['residual'],
                 max_abs_residual=fit_info['max_abs_residual'],
                 cond=fit_info['cond']),
        fit_subdiv2=dict(residual=fit_info2['residual'],
                         max_abs_residual=fit_info2['max_abs_residual'],
                         cond=fit_info2['cond']),
        c_moment=c_pred_eff.tolist(), c_fit=c_fit.tolist(),
        c_fit_subdiv2=c_fit2.tolist(),
        moment_vs_fit=_mvf(c_fit), moment_vs_fit_subdiv2=_mvf(c_fit2),
        residual_moment_route=_resid(c_pred_eff, Vc),
        residual_fit_route=_resid(c_fit, Vc),
        residual_moment_route_subdiv2=_resid(c_pred_eff, V2))
    times['cylinder'] = time.time() - t0
    print(f'[cyl]  V rms {cyl["V_rms"]:.6e} V, c22 {c_pred_eff[i22]:+.6e} V, '
          f'fit-vs-moment rel {cyl["moment_vs_fit"]["rel_l2"]:.3e}', flush=True)
    print(f'[cyl]  residual V-c00-c22*B22: '
          f'{cyl["residual_moment_route"]["rms_V"]:.6e} V rms  = '
          f'{cyl["residual_moment_route"]["rel_rms"]:.4e} x the c22 term',
          flush=True)
    del eng, sol, sig, conf['sols'], Bu
    del mesh

    # ---- patch model on the fixed master mesh ----------------------------
    t0 = time.time()
    pm = patch_matrix(splines, ck, spec, verbose=verbose)
    M_patch = pm['M']
    D_patch = wrms[:, None] * M_patch
    times['patch_model'] = time.time() - t0
    cmp_ = compare_matrices(D_patch, D_conf, lm)
    rep_ck_on_patch = qp_report(D_patch, t_idx, punish, lam, a_ck)
    a_patch, pinfo = BQ.solve_bias_qp(D_patch, t_idx, punish, lam, vmax=VMAX)
    qp['a_patch'] = np.asarray(a_patch).tolist()
    qp['pattern_patch'] = _pattern(a_patch)
    qp['patch_kkt_residual'] = float(pinfo['kkt_residual'])
    qp['patch_certified'] = bool(pinfo['certified'])
    qp['checkpoint_a_on_patch'] = rep_ck_on_patch
    qp['patch_a_on_patch'] = qp_report(D_patch, t_idx, punish, lam, a_patch)
    qp['patch_a_on_conf'] = qp_report(D_conf, t_idx, punish, lam, a_patch)
    qp['max_abs_diff_a_patch_vs_conf'] = float(np.abs(a_patch - a_conf).max())
    qp['max_abs_diff_a_patch_vs_checkpoint'] = float(
        np.abs(a_patch - a_ck).max())
    # the stored a/d belong to the geometry ONE Adam step before the stored
    # control points (dc_inverse_design.run saves cp after opt.step() but a/d
    # from before it), so this is a consistency indicator, not an identity.
    d_ck = np.asarray(ck['d'], dtype=float)
    d_rep = np.asarray(rep_ck_on_patch['d'], dtype=float)
    qp['reproduce_checkpoint_d'] = dict(
        max_abs_diff=float(np.abs(d_rep - d_ck).max()),
        rel_l2=_rel_l2(d_rep, d_ck),
        d22_checkpoint=float(d_ck[t_idx]), d22_reproduced=float(d_rep[t_idx]),
        note='checkpoint a/d predate the stored control points by one Adam '
             'step (dc_inverse_design.run saves cp after opt.step())')

    times['total'] = time.time() - T0
    res = dict(
        script='validate_design.py', tag=ck['tag'],
        checkpoint=dict(
            path=ck['path'], iter=int(ck['iter']),
            kappa=float(ck['kappa']), lam=lam, d_ref=float(ck['d_ref']),
            tau_mm=float(ck['tau']), h_plane_mm=float(ck['h_plane']),
            x0_mm=x0.tolist(), r0_mm=r0, lmax=LMAX, lmax_punish=LMAX_PUNISH,
            target_lm=list(TARGET_LM), target_index=int(t_idx),
            vmax=VMAX, n_punish=len(punish),
            a=a_ck.tolist(), d=np.asarray(ck['d'], float).tolist(),
            cp_out=np.asarray(ck['cp_out'], float).tolist(),
            cp_in=np.asarray(ck['cp_in'], float).tolist()),
        settings=dict(h=h, h_bnd=h_bnd, blade_source=blade,
                      blade_nu=blade_nu, blade_nv=blade_nv,
                      infinity='neutral', n_dense=S.N_DENSE),
        pad_geometry=removed,
        conforming_mesh=mmeta,
        patch_model=pm['meta'],
        rotation_check=conf['rotation_check'],
        c_infinity_per_volt=conf['c_infinity'],
        M_conf=M_conf.tolist(), M_patch=M_patch.tolist(),
        D_conf=D_conf.tolist(), D_patch=D_patch.tolist(),
        comparison=cmp_, qp=qp, cylinder=cyl,
        coefficient_labels=H.coeff_labels(LMAX),
        timings_s=times)

    out_dir = out_dir or os.path.join(HERE, 'inverse_results')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{ck["tag"]}_validation.json')
    with open(path, 'w') as f:
        json.dump(_jsonable(res), f)
    res['output_path'] = path
    print_summary(res)
    print(f'[validate] wrote {path}  ({times["total"]:.1f} s total)',
          flush=True)
    return res


# ==========================================================================
# 7. summary table
# ==========================================================================
def print_summary(res: Dict) -> None:
    c = res['comparison']
    q = res['qp']
    cy = res['cylinder']
    L = []
    L.append('')
    L.append('=' * 78)
    L.append(f'  VALIDATION SUMMARY -- {res["tag"]}  '
             f'(checkpoint iter {res["checkpoint"]["iter"]}, '
             f'tau = {res["checkpoint"]["tau_mm"]*1e3:.1f} um)')
    L.append('=' * 78)
    m, p = res['conforming_mesh'], res['patch_model']
    L.append(f'  mesh   conforming N={m["n_panels"]:6d} '
             f'(plane {m["n_plane"]}, blade {m["n_blade"]}), h={m["h"]}, '
             f'h_bnd={m["h_bnd"]}')
    L.append(f'         master     N={p["n_panels"]:6d} '
             f'(plane {p["n_plane"]}, blade {p["n_blade"]}), '
             f'tau={p["tau_mm"]*1e3:.1f} um')
    L.append(f'         tiling error {m["tiling"]["tiling_error_mm2"]:.2e} '
             f'mm^2, rotation check rel {res["rotation_check"]["rel_linf"]:.2e}'
             f' [{"OK" if res["rotation_check"]["passed"] else "FAILED"}]')
    L.append('-' * 78)
    L.append('  PATCH vs CONFORMING  (normalized D = diag(wrms) M)')
    L.append(f'    target row c22          rel L2 = '
             f'{c["target_row"]["rel_l2"]*100:8.3f} %')
    L.append('    k=2 rows: ' + '  '.join(
        f'{k}={v["rel_l2"]*100:.2f}%' for k, v in c['k2_rows'].items()))
    L.append('    columns : ' + '  '.join(
        f'{k}={v*100:.2f}%' for k, v in c['per_column_rel_l2'].items()))
    L.append(f'    Frobenius rel L2 = {c["frobenius_rel"]*100:.3f} %')
    L.append('-' * 78)
    L.append('  BIAS QP  (lam = {:.4e}, |a| <= {} V)'.format(q['lam'],
                                                             q['vmax']))
    L.append('    a stored in ckpt : ' + ' '.join(
        f'{v:+7.4f}' for v in q['a_checkpoint']))
    L.append('    a*_patch         : ' + ' '.join(
        f'{v:+7.4f}' for v in q['a_patch']))
    L.append('    a*_conf          : ' + ' '.join(
        f'{v:+7.4f}' for v in q['a_conf']))
    L.append(f'    max|da| conf-vs-patch {q["max_abs_diff_a_patch_vs_conf"]:.4e} V'
             f'   conf-vs-ckpt {q["max_abs_diff_a"]:.4e} V'
             f'   KKT {q["kkt_residual"]:.2e} certified={q["certified"]}')
    L.append(f'    C4 pattern non-k2/k2: patch '
             f'{q["pattern_patch"]["non_k2_over_k2"]:.3e}   conf '
             f'{q["pattern_conf"]["non_k2_over_k2"]:.3e}   (pure k=2 => 0)')
    rc = q['reproduce_checkpoint_d']
    L.append(f'    patch model reproduces the stored d to rel L2 '
             f'{rc["rel_l2"]:.3e} (a/d predate cp by 1 Adam step)')
    L.append(f'    {"":26s}{"d22":>15s}{"anharmonicity":>17s}')
    for lab, key in (('ckpt a  on D_patch', 'checkpoint_a_on_patch'),
                     ('a*_patch on D_patch', 'patch_a_on_patch'),
                     ('ckpt a  on D_conf', 'checkpoint_a_on_conf'),
                     ('a*_patch on D_conf', 'patch_a_on_conf'),
                     ('a*_conf  on D_conf', 'conf_a_on_conf')):
        r = q[key]
        L.append(f'    {lab:<26s}{r["d_target"]:+15.6e}'
                 f'{r["anharmonicity"]:17.4e}')
    L.append('-' * 78)
    L.append(f'  CYLINDER (1 um, {cy["n_points"]} pts, exact conforming '
             f'solution at a*_conf)')
    L.append(f'    c22 = {cy["moment_vs_fit"]["c22_moment"]:+.6e} V   '
             f'fit {cy["moment_vs_fit"]["c22_fit"]:+.6e} V   '
             f'rel {cy["moment_vs_fit"]["c22_rel_diff"]:.2e}')
    L.append(f'    moment vs fit (all l<=8): rel L2 '
             f'{cy["moment_vs_fit"]["rel_l2"]:.3e} (subdiv 1), '
             f'{cy["moment_vs_fit_subdiv2"]["rel_l2"]:.3e} (subdiv 2, matches '
             f'the moment quadrature)')
    L.append(f'    fit residual {cy["fit"]["residual"]:.3e} V, '
             f'V rms {cy["V_rms"]:.3e} V, subdiv1->2 shift '
             f'{cy["V_subdiv_shift_rms"]:.3e} V rms')
    r = cy['residual_moment_route']
    L.append(f'    residual V - c00 - c22*B22: {r["rms_V"]:.6e} V rms, '
             f'{r["max_abs_V"]:.6e} V max')
    L.append(f'    relative to the c22 term  : {r["rel_rms"]:.4e}')
    L.append('-' * 78)
    L.append('  timings (s): ' + '  '.join(
        f'{k}={v:.1f}' for k, v in res['timings_s'].items()))
    L.append('=' * 78)
    print('\n'.join(L), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('ckpt', help='inverse_results/<tag>_ckpt.npz')
    ap.add_argument('--h', type=float, default=None,
                    help='conforming in-plane edge length (default: the '
                         "checkpoint's h_plane)")
    ap.add_argument('--h-bnd', type=float, default=None,
                    help='boundary sampling length (default h/2)')
    ap.add_argument('--blade', default='master',
                    choices=('master', 'production'),
                    help="'master' = the same low-res tower the patch model's "
                         "master mesh uses (isolates the tau-blur bias); "
                         "'production' = dc_geometry/blade_mesh.npz")
    ap.add_argument('--blade-nu', type=int, default=None,
                    help='override the blade resolution (default: whatever '
                         'the cached master mesh was built with)')
    ap.add_argument('--blade-nv', type=int, default=None)
    ap.add_argument('--out', default=None, help='output directory')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args(argv)
    validate(a.ckpt, h=a.h, h_bnd=a.h_bnd, blade=a.blade,
             blade_nu=a.blade_nu, blade_nv=a.blade_nv, out_dir=a.out,
             verbose=0 if a.quiet else 1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
