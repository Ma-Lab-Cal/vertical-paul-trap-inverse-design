"""step_cover_check.py (2026-11-07) -- is the STEP the same geometry as the STL, independent of OpenCASCADE's mass properties?
verify_print_1107.py checks the STEP surface against the STL (every STEP node on or inside the STL skin) and the OCC volume against the STL
volume.  OCC volumes can be wrong for valid-looking smooth lofts (11-06 it0 RF blade: OCC 810,635 um3, its own surface mesh 1,529,260 um3),
so here, from the STEP's gmsh surface mesh only:
  - reverse cover: distance from every STL vertex to the STEP surface mesh (max, p999): the STL skin has no part the STEP lacks;
  - mesh volume of every solid: sum over its faces of the divergence-theorem volume of the face mesh, each face signed so that its normal
    points out of the solid (decided at a probe point on the face's largest triangle: the side outside the STL skin is outside; for faces
    inside the skin (bottoms on the substrate, blade feet) the solid's own bounding box decides: a horizontal face at its lowest z points
    down, at its highest z up); total against the STL volume, and against the OCC volume solid by solid.
STEP surface mesh: at most the given size, 96 elements per curvature radius, at least 0.125 um (build_full_stl.py's recipe at FULL_RES = 4,
with which the package STLs were meshed; a fixed 3-um mesh cut across the sharp RF blade tips and read STL vertices there 4.6 um from
the STEP surface, 24 per radius / 0.5 um still 1.8 um).
usage: python3 step_cover_check.py <state dir> <label> <out.json> [mesh size um, default 3]"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CHILD = r'''
import gmsh, sys, numpy as np, json
step, out, h = sys.argv[1], sys.argv[2], float(sys.argv[3])
gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
occ = gmsh.model.occ
vs = occ.importShapes(step); occ.synchronize()
gmsh.option.setNumber('Mesh.MeshSizeMax', h); gmsh.option.setNumber('Mesh.MeshSizeMin', min(h / 20, 0.000125))
gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 96)            # as build_full_stl.py at FULL_RES = 4: sharp blade tips resolved
gmsh.model.mesh.generate(2)
faces = {}
for d, t in gmsh.model.getEntities(2):
    nt, xyz, _ = gmsh.model.mesh.getNodes(2, t, includeBoundary=True)
    m = {int(a): i for i, a in enumerate(nt)}
    X = np.array(xyz).reshape(-1, 3)
    tri = []
    for et, tags, nn in zip(*gmsh.model.mesh.getElements(2, t)):
        if et == 2:
            tri.append(np.array([m[int(a)] for a in nn]).reshape(-1, 3))
    faces[t] = (X, np.vstack(tri) if tri else np.zeros((0, 3), int))
sol = []
for d, t in vs:
    if d != 3: continue
    bnd = gmsh.model.getBoundary([(3, t)], oriented=True)
    sol.append(dict(tag=t, occ_volume=occ.getMass(3, t), bbox=occ.getBoundingBox(3, t), faces=[int(s) for _, s in bnd]))
np.savez(out, **{f'X{t}': v[0] for t, v in faces.items()}, **{f'T{t}': v[1] for t, v in faces.items()})
json.dump(sol, open(out + '.json', 'w'))
gmsh.finalize()
'''


def read_stl(p):
    with open(p, 'rb') as fh:
        fh.read(80)
        n = int(np.frombuffer(fh.read(4), np.uint32)[0])
        rec = np.frombuffer(fh.read(n * 50), dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return rec['v'].astype(float)                                       # mm


def vtk_poly(tri):
    import vtk
    from vtk.util import numpy_support as ns
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(tri.reshape(-1, 3), deep=True))
    cells = vtk.vtkCellArray()
    ids = np.arange(len(tri) * 3, dtype=np.int64).reshape(-1, 3)
    cells.SetCells(len(tri), ns.numpy_to_vtkIdTypeArray(np.hstack([np.full((len(tri), 1), 3, np.int64), ids]).ravel(), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    return pd


def implicit(tri):
    import vtk
    f = vtk.vtkImplicitPolyDataDistance()
    f.SetInput(vtk_poly(tri))
    return f


def evaluate(f, P):
    import vtk
    from vtk.util import numpy_support as ns
    out = vtk.vtkDoubleArray()
    f.FunctionValue(ns.numpy_to_vtk(np.ascontiguousarray(P), deep=True), out)
    return ns.vtk_to_numpy(out)


def main(sd, label, out, h_um=3.0):
    stl = read_stl(os.path.join(sd, f'full_{label}.stl'))
    step = os.path.join(sd, f'full_{label}.step')
    with tempfile.TemporaryDirectory() as td:
        ch = os.path.join(td, 'child.py')
        open(ch, 'w').write(CHILD)
        base = os.path.join(td, 'mesh')
        subprocess.run([sys.executable, ch, step, base, str(h_um * 1e-3)], check=True, timeout=7200)
        Z = np.load(base + '.npz')
        sol = json.load(open(base + '.json'))
        faces = {int(k[1:]): (Z[k], Z['T' + k[1:]]) for k in Z.files if k.startswith('X')}
    allt = np.vstack([X[T] for X, T in faces.values() if len(T)])
    fs = implicit(allt)
    V = np.unique(stl.reshape(-1, 3), axis=0)
    d = np.abs(evaluate(fs, V)) * 1e3
    res = dict(label=label, mesh_um=h_um, stl_vertices=len(V), step_triangles=len(allt),
               reverse_cover_um=dict(max=float(d.max()), p999=float(np.percentile(d, 99.9)), p99=float(np.percentile(d, 99)),
                                     n_gt_1um=int((d > 1.0).sum())))
    if (d > 1.0).any():
        k = np.argsort(d)[-5:]
        res['reverse_cover_worst_um'] = [[round(float(x), 2) for x in V[i] * 1e3] + [round(float(d[i]), 2)] for i in k]
    fstl = implicit(stl)
    EPS = (2e-4, 6e-4, 1.5e-3)
    vstl = float(np.einsum('ij,ij->i', stl[:, 0], np.cross(stl[:, 1], stl[:, 2])).sum() / 6.0)
    rows, tot, agree, unres, fs_rec, ufaces, nzero = [], 0.0, [], [], [], [], 0
    for s in sol:
        zlo, zhi = s['bbox'][2], s['bbox'][5]
        v = 0.0
        for f in s['faces']:
            X, T = faces[abs(f)]
            if not len(T):
                continue
            A, B, C = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
            vf = float(np.einsum('ij,ij->i', A, np.cross(B, C)).sum() / 6.0)
            nrm = np.cross(B - A, C - A)
            sg, how, probes = np.nan, None, []
            for k in np.argsort(-np.linalg.norm(nrm, axis=1))[:8]:     # largest triangles first; probe 0.2, 0.6, 1.5 um off the face
                n = nrm[k] / np.linalg.norm(nrm[k])
                c = (A[k] + B[k] + C[k]) / 3
                for e in EPS:
                    sp, sm = evaluate(fstl, np.array([c + e * n, c - e * n]))
                    probes.append([round(float(e) * 1e3, 2), round(float(sp) * 1e3, 3), round(float(sm) * 1e3, 3)])
                    if sp > 0 > sm:
                        sg, how = 1.0, 'probe'
                    elif sm > 0 > sp:
                        sg, how = -1.0, 'probe'
                    elif abs(n[2]) > 0.999 and abs(c[2] - zlo) < 1e-6:
                        sg, how = (1.0 if n[2] < 0 else -1.0), 'bbox'
                    elif abs(n[2]) > 0.999 and abs(c[2] - zhi) < 1e-6:
                        sg, how = (1.0 if n[2] > 0 else -1.0), 'bbox'
                    if how:
                        break
                if how:
                    break
            if how is None and abs(vf) < 1e-15:                          # a face in the plane z = 0 (bottom on the substrate): its volume
                sg, how = 0.0, 'zero'                                      # term is 0, so its sign does not matter
                nzero += 1
            elif how:
                agree.append(sg * np.sign(f))
            else:
                unres.append((s['tag'], f))
                ar = 0.5 * np.linalg.norm(nrm, axis=1)
                ufaces.append(dict(solid=s['tag'], face=int(f), area_um2=float(ar.sum() * 1e6), triangles=int(len(T)),
                                   centroid_um=[round(float(x) * 1e3, 3) for x in (A + B + C).mean(0) / 3],
                                   bbox_um=[round(float(x) * 1e3, 3) for x in np.r_[X[T].reshape(-1, 3).min(0), X[T].reshape(-1, 3).max(0)]],
                                   volume_term_um3=float(vf * 1e9), probes_eps_sp_sm_um=probes[:6]))
            fs_rec.append((s['tag'], f, vf, sg))
            v += 0.0 if np.isnan(sg) else sg * vf
        rows.append(dict(tag=s['tag'], n_faces=len(s['faces']), occ_um3=s['occ_volume'] * 1e9, mesh_um3=v * 1e9, rel=(s['occ_volume'] - v) / v if v else None,
                         bbox_um=[round(x * 1e3, 1) for x in s['bbox']]))
        tot += v
    agree = np.array(agree)
    res['faces'] = dict(resolved=int(len(agree)), zero_volume_in_z0_plane=nzero, unresolved=len(unres), resolved_vs_gmsh_oriented=dict(same=int((agree > 0).sum()), opposite=int((agree < 0).sum())))
    res['unresolved_faces'] = ufaces
    if unres and len(agree) and (np.all(agree > 0) or np.all(agree < 0)):
        o = 1.0 if np.all(agree > 0) else -1.0                          # every resolved face: probe sign = o x gmsh's oriented-boundary sign
        res['faces']['unresolved_from_gmsh_orientation'] = True
        add = {}
        for tag, f, vf, sg in fs_rec:
            if np.isnan(sg):
                add[tag] = add.get(tag, 0.0) + o * np.sign(f) * vf
        for r in rows:
            if r['tag'] in add:
                r['mesh_um3'] += add[r['tag']] * 1e9
                r['rel'] = (r['occ_um3'] - r['mesh_um3']) / r['mesh_um3']
                r['faces_from_orientation'] = sum(1 for t, f in unres if t == r['tag'])
        tot += sum(add.values())
    elif unres:
        for r in rows:
            if any(t == r['tag'] for t, f in unres):
                r['mesh_um3'], r['rel'] = float('nan'), None
        tot = float('nan')
    res['solids'] = rows
    res['mesh_volume_um3'], res['stl_volume_um3'], res['occ_volume_um3'] = tot * 1e9, vstl * 1e9, sum(r['occ_um3'] for r in rows)
    res['mesh_vs_stl_rel'] = (tot - vstl) / vstl
    res['occ_vs_stl_rel'] = (res['occ_volume_um3'] - res['stl_volume_um3']) / res['stl_volume_um3']
    res['occ_mass_off_solids'] = [r['tag'] for r in rows if r['rel'] is not None and abs(r['rel']) > 0.01]
    json.dump(res, open(out, 'w'), indent=1)
    print(f"{label}: reverse cover max {res['reverse_cover_um']['max']:.3f} um (p999 {res['reverse_cover_um']['p999']:.3f}); "
          f"STEP mesh volume vs STL {res['mesh_vs_stl_rel'] * 100:+.3f} %, OCC volume vs STL {res['occ_vs_stl_rel'] * 100:+.3f} %; "
          f"solids whose OCC volume is off their mesh volume by > 1 %: {res['occ_mass_off_solids']}", flush=True)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 3.0)
