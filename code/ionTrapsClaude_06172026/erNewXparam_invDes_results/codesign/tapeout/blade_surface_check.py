"""blade_surface_check.py (2026-11-08) -- are the RF blades of a tape-out STEP smooth and on the model blade?
User 11/08: "The pillars on some STEPs look too faceted, with possible divots."  For every RF blade solid of the STEP (the four solids above
z = 100 um):
  - side faces: number and surface types;
  - creases: the angle between the surface normals of two side faces (or of one face's two sides of its seam) where they meet, at 9 heights
    (a polygon prism shows its facet angles here; a smooth closed surface reads ~0);
  - deviation from the model blade: signed distance of a dense grid of points on the side faces (4000 per face around, every 0.25 um up;
    planar faces 12 around) to the model blade surface, i.e. the run's 13 spline sections (periodic cubic loops, phi_it<N>) joined in z by a
    natural cubic spline, exactly as co_geom.BladeBuilder meshes it for the BEM, sampled 24 times per span around and every 0.25 um up
    (chord error < 0.01 um); blade q is compared after rotating it back by -90 q degrees.  Positive = outside the model blade.
Verdict PASS when every blade has max |deviation| < DEV_UM and max crease < CREASE_DEG.
usage: python3 blade_surface_check.py <state dir> <label> <run dir> <it> <out.json>"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pkg'))
DEV_UM, CREASE_DEG = 0.1, 1.0


def model_surface(run_dir, it):
    import co_geom as G
    import torch
    from scipy.interpolate import CubicSpline
    from invdes_tools import _periodic_cubic_eval_matrix
    zs, phi0 = G.load_rf_init()
    bld = G.BladeBuilder(zs, phi0, n_u=80, n_v=40)
    phi = np.loadtxt(os.path.join(run_dir, f'phi_it{it}.txt')).reshape(13, 30, 2)
    with torch.no_grad():
        lp = bld.loops(torch.as_tensor(phi, dtype=torch.float64)).numpy()
    L = lp.shape[1]
    nu = 24 * L
    dense = np.einsum('ul,klx->kux', _periodic_cubic_eval_matrix(np.arange(L) / L, np.linspace(0, 1, nu, endpoint=False)), lp)
    zr = np.arange(bld.zs[0], bld.zs[-1] + 1e-9, 0.25e-3)
    S = np.stack([G.to_layout(s) for s in CubicSpline(bld.zs, dense, axis=0, bc_type='natural')(zr)])
    nz = len(zr)
    P = np.concatenate([S, np.broadcast_to(zr[:, None, None], (nz, nu, 1))], axis=2).reshape(-1, 3)
    idx = np.arange(nz * nu).reshape(nz, nu)
    a, b, c, d = idx[:-1], np.roll(idx[:-1], -1, 1), idx[1:], np.roll(idx[1:], -1, 1)
    tri = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    import vtk
    from vtk.util import numpy_support as ns
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(P, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetCells(len(tri), ns.numpy_to_vtkIdTypeArray(np.hstack([np.full((len(tri), 1), 3, np.int64), tri]).ravel().astype(np.int64), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    f = vtk.vtkImplicitPolyDataDistance()
    f.SetInput(pd)

    def dist(Q):
        out = vtk.vtkDoubleArray()
        f.FunctionValue(ns.numpy_to_vtk(np.ascontiguousarray(Q), deep=True), out)
        return ns.vtk_to_numpy(out)
    return dist, (float(zr[0]), float(zr[-1])), L


def main(sd, label, run_dir, it, out):
    import gmsh
    dist, (zlo, zhi), L = model_surface(run_dir, it)
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    occ = gmsh.model.occ
    occ.importShapes(os.path.join(sd, f'full_{label}.step'))
    occ.synchronize()
    blades = []
    for _, t in gmsh.model.getEntities(3):
        bb = occ.getBoundingBox(3, t)
        if bb[5] < 0.1:
            continue
        cx, cy = (bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2
        q = int(round((np.degrees(np.arctan2(cy, cx)) - 45) / 90)) % 4
        th = -np.pi / 2 * q
        Rb = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        side = [abs(s) for _, s in gmsh.model.getBoundary([(3, t)], oriented=False)
                if gmsh.model.getBoundingBox(2, abs(s))[5] - gmsh.model.getBoundingBox(2, abs(s))[2] > 1e-4]
        types = {}
        Q, BP, BN, BL = [], [], [], []
        for s in side:
            ty = gmsh.model.getType(2, s)
            types[ty] = types.get(ty, 0) + 1
            lo, hi = gmsh.model.getParametrizationBounds(2, s)
            nU = 12 if ty == 'Plane' else 4000
            us, vs = np.linspace(lo[0], hi[0], nU), np.linspace(lo[1], hi[1], int(round((zhi - zlo) / 0.25e-3)) + 1)
            UV = np.stack(np.meshgrid(us, vs, indexing='ij'), -1).reshape(-1, 2)
            Q.append(np.array(gmsh.model.getValue(2, s, UV.ravel())).reshape(-1, 3))
            # the four parameter boundaries of the face (whatever way its u and v run): points + normals, for the crease measurement
            w = np.linspace(0, 1, 400)
            for uv in (np.c_[np.full(400, lo[0]), lo[1] + w * (hi[1] - lo[1])], np.c_[np.full(400, hi[0]), lo[1] + w * (hi[1] - lo[1])],
                       np.c_[lo[0] + w * (hi[0] - lo[0]), np.full(400, lo[1])], np.c_[lo[0] + w * (hi[0] - lo[0]), np.full(400, hi[1])]):
                BP.append(np.array(gmsh.model.getValue(2, s, uv.ravel())).reshape(-1, 3))
                BN.append(np.array(gmsh.model.getNormal(s, uv.ravel())).reshape(-1, 3))
                BL.append(np.full(400, len(BL)))
        Q = np.vstack(Q)
        m = (Q[:, 2] > zlo + 1e-4) & (Q[:, 2] < zhi - 1e-4)
        Qr = np.c_[Q[m][:, :2] @ Rb.T, Q[m][:, 2]]
        d = dist(Qr) * 1e3
        from scipy.spatial import cKDTree
        BP, BN, BL = np.vstack(BP), np.vstack(BN), np.concatenate(BL)
        ij = cKDTree(BP).query_pairs(1e-6, output_type='ndarray')            # points of two boundary lines within 1 nm: an edge or a seam
        ij = ij[BL[ij[:, 0]] != BL[ij[:, 1]]]
        ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum('ij,ij->i', BN[ij[:, 0]], BN[ij[:, 1]])), 0, 1))) if len(ij) else np.zeros(1)
        crease, pairs = float(ang.max()), int(len(ij))
        fp = np.sort(BL[ij] // 4, axis=1) if len(ij) else np.zeros((0, 2), int)          # face pairs meeting there (f, f = a seam)
        creases_gt1 = int(len(np.unique(fp[ang > 1.0], axis=0))) if len(ij) else 0
        k = int(np.argmax(np.abs(d)))
        blades.append(dict(solid=t, quadrant=q, side_faces=len(side), surface_types=types, edge_point_pairs=pairs, max_crease_deg=round(crease, 4), face_joins=int(len(np.unique(fp, axis=0))), face_joins_with_crease_gt_1deg=creases_gt1,
                           dev_um=dict(max_abs=round(float(np.abs(d).max()), 4), p99=round(float(np.percentile(np.abs(d), 99)), 4),
                                       min=round(float(d.min()), 4), max=round(float(d.max()), 4)),
                           worst_at_um=[round(float(x) * 1e3, 2) for x in Q[m][k]], samples=int(m.sum())))
    gmsh.finalize()
    ok = len(blades) == 4 and all(b['dev_um']['max_abs'] < DEV_UM and b['max_crease_deg'] < CREASE_DEG for b in blades)
    res = dict(label=label, run_dir=run_dir, it=it, loop_control_points=L, z_range_um=[zlo * 1e3, zhi * 1e3], dev_limit_um=DEV_UM,
               crease_limit_deg=CREASE_DEG, verdict='PASS' if ok else 'FAIL', blades=blades,
               max_abs_dev_um=max(b['dev_um']['max_abs'] for b in blades), max_crease_deg=max(b['max_crease_deg'] for b in blades),
               side_faces=sorted({b['side_faces'] for b in blades}))
    json.dump(res, open(out, 'w'), indent=1)
    print(f'{label}: blade surface {res["verdict"]}: {len(blades)} blades, side faces {res["side_faces"]}, max deviation from the model '
          f'{res["max_abs_dev_um"]:.3f} um, max crease {res["max_crease_deg"]:.2f} deg', flush=True)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
