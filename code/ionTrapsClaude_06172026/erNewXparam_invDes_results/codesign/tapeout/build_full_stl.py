"""build_full_stl.py -- one fused outer-skin STL of the whole 1350 um chip from the full-cell STEP (the same
recipe as the per-box STLs in build_fov.cut_boxes: import, fragment, keep faces with a single adjacent volume,
mesh sizes 0.5..20 um / 24 per curvature radius, binary), then the clean_stl treatment (weld at 10 nm, drop
degenerate triangles) and a validation record: watertightness, volume vs the sum of the nine box STLs and vs
the CAD masses, bounding box.  Usage: python3 build_full_stl.py <label> <out_dir> [src_root]  (writes full_<label>.stl
and full_<label>_stl.json into out_dir; src_root = parent of the <label>/ work folder, default this folder)."""
import json
import os
import struct
import sys
import time

import numpy as np
import gmsh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_boxes import read_stl, stats  # noqa: E402


def write_stl(path, T, header):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-300
    rec = np.zeros(len(T), dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    rec['n'] = n
    rec['v'] = T
    with open(path, 'wb') as f:
        f.write(header.encode().ljust(80, b'\0'))
        f.write(struct.pack('<I', len(T)))
        f.write(rec.tobytes())


def clean(T):
    T = np.round(T, 5)                                    # weld at 10 nm (mm * 1e-5)
    nrem = 0
    for _ in range(4):
        A = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        L = np.linalg.norm(np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1), axis=-1).min(1)
        keep = (A > 1e-13) & (L > 5e-6)
        nrem += int((~keep).sum())
        T = T[keep]
        if keep.all():
            break
    return T, nrem


def main(label, outdir, src_root=HERE):
    t0 = time.time()
    src = os.path.join(src_root, label)
    step = os.path.join(src, f'cell_{label}.step')
    os.makedirs(outdir, exist_ok=True)
    stl = os.path.join(outdir, f'full_{label}.stl')
    log = lambda *a: print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)
    if os.environ.get('FULL_STATS_ONLY') and os.path.exists(stl) and os.path.getmtime(stl) > os.path.getmtime(step):
        return stats_only(label, outdir, src, stl, log, t0)    # 10/13: the STL is already there; only the validation record
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.option.setNumber('Geometry.OCCParallel', 1)
    gmsh.option.setNumber('General.NumThreads', 8)
    imp = gmsh.model.occ.importShapes(step)
    gmsh.model.occ.synchronize()
    vols = [t for d, t in imp if d == 3]
    log(f'{label}: imported {len(vols)} solids from {os.path.basename(step)}')
    skin = 'outer-skin'
    if os.environ.get('FULL_DEDUP'):                      # variant: heal coincident entities first (remesh_box recipe)
        gmsh.model.occ.removeAllDuplicates()
        gmsh.model.occ.synchronize()
        vols = [t for d, t in gmsh.model.getEntities(3)]
        log(f'removeAllDuplicates -> {len(vols)} volumes')
    try:
        if os.environ.get('FULL_FUSE'):                   # variant: boolean-fuse all solids into one body first
            out, _ = gmsh.model.occ.fuse([(3, vols[0])], [(3, t) for t in vols[1:]], removeObject=True, removeTool=True)
            gmsh.model.occ.synchronize()
            log(f'fuse -> {[t for d, t in out if d == 3]} volume(s)')
            skin = 'fused-body'
        else:
            gmsh.model.occ.fragment([(3, t) for t in vols], [])
            gmsh.model.occ.synchronize()
        ext = [f for d, f in gmsh.model.getEntities(2) if len(gmsh.model.getAdjacencies(2, f)[0]) == 1]
        n_all = len(gmsh.model.getEntities(2))
        gmsh.model.addPhysicalGroup(2, ext, 1)
        gmsh.option.setNumber('Mesh.SaveAll', 0)
        log(f'fragment ok: {len(gmsh.model.getEntities(3))} volumes, {len(ext)}/{n_all} outer faces')
    except Exception as ex:
        log(f'fragment failed ({str(ex)[:60]}) -> all-faces STL')
        skin = 'all-faces'
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber('Mesh.SaveAll', 1)
    res = float(os.environ.get('FULL_RES', '1'))          # 2026-09-28 rev c: FULL_RES = 4 -> mesh sizes / 4, curvature sampling x 4
    gmsh.option.setNumber('Mesh.MeshSizeMax', 0.020 / res)
    gmsh.option.setNumber('Mesh.MeshSizeMin', 0.0005 / res)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', int(round(24 * res)))
    log(f'mesh sizes {0.5/res:.3f}..{20/res:.2f} um, {int(round(24*res))} elements per curvature radius (FULL_RES {res:g})')
    gmsh.option.setNumber('Mesh.Binary', 1)
    if os.environ.get('FULL_ALGO'):
        gmsh.option.setNumber('Mesh.Algorithm', int(os.environ['FULL_ALGO']))
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.removeDuplicateNodes()
    raw = os.path.join(outdir, f'full_{label}_raw.stl')
    gmsh.write(raw)
    ntri = len(gmsh.model.mesh.getElementsByType(2)[0])
    gmsh.finalize()
    log(f'meshed: {ntri} triangles, raw STL {os.path.getsize(raw)/1e6:.1f} MB')
    T0 = read_stl(raw)
    T, nrem = clean(T0)
    write_stl(stl, T, f'codesign {label} full chip, mm, fused outer skin, welded 10 nm')
    os.remove(raw)
    st = stats(T, [-9, -9, 9, 9])
    # reference volumes: sum of the nine box STLs (each a closed skin) and the CAD masses of the solids
    bpath = os.path.join(src, f'boxes_{label}.json')      # 10/13: the box (FoV tile) STLs are optional (rebuilds with --skip-boxes)
    boxes = json.load(open(bpath)) if os.path.exists(bpath) else {}
    vbox = 0.0 if len(boxes) == 9 else None
    for name in sorted(boxes) if vbox is not None else []:
        Tb = read_stl(os.path.join(src, f'{name}.stl'))
        vbox += float(np.einsum('ij,ij->i', Tb[:, 0], np.cross(Tb[:, 1], Tb[:, 2])).sum() / 6.0) * 1e9
    summ = json.load(open(os.path.join(src, f'summary_{label}.json')))
    vcad = sum(v['mass_mm3'] for v in summ['solids'].values() if v.get('mass_mm3')) * 1e9
    rec = dict(label=label, stl=os.path.basename(stl), skin=skin, tris=int(len(T)), removed_degenerate=nrem,
               open_or_nonmanifold_edges=st['open_edges'], volume_um3=st['volume_um3'], volume_boxes_um3=vbox,
               volume_cad_um3=vcad, bbox_mm=st['bbox_mm'], stl_MB=os.path.getsize(stl) / 1e6,
               n_solids_step=len(vols), t_s=time.time() - t0, mesh_size_um=[0.5 / res, 20 / res], curvature_elements=int(round(24 * res)), full_res=res)
    json.dump(rec, open(os.path.join(outdir, f'full_{label}_stl.json'), 'w'), indent=1)
    log(f'{label}: {len(T)} tris ({nrem} degenerate removed), open/non-manifold edges {st["open_edges"]}, '
        f'volume {st["volume_um3"]:.0f} um3 (boxes {vbox if vbox is None else round(vbox)}, CAD {vcad:.0f}), z [{st["zmin_um"]:.1f}, {st["zmax_um"]:.1f}] um, '
        f'{rec["stl_MB"]:.1f} MB')


def stats_only(label, outdir, src, stl, log, t0):
    T = read_stl(stl)
    st = stats(T, [-9, -9, 9, 9])
    summ = json.load(open(os.path.join(src, f'summary_{label}.json')))
    vcad = sum(v['mass_mm3'] for v in summ['solids'].values() if v.get('mass_mm3')) * 1e9
    res = float(os.environ.get('FULL_RES', '1'))
    rec = dict(label=label, stl=os.path.basename(stl), skin='outer-skin', tris=int(len(T)), removed_degenerate=None,
               open_or_nonmanifold_edges=st['open_edges'], volume_um3=st['volume_um3'], volume_boxes_um3=None,
               volume_cad_um3=vcad, bbox_mm=st['bbox_mm'], stl_MB=os.path.getsize(stl) / 1e6,
               n_solids_step=len(summ['solids']), t_s=None, mesh_size_um=[0.5 / res, 20 / res], curvature_elements=int(round(24 * res)),
               full_res=res, note='validation record recomputed from the existing STL (FULL_STATS_ONLY)')
    json.dump(rec, open(os.path.join(outdir, f'full_{label}_stl.json'), 'w'), indent=1)
    log(f'{label} (stats only): {len(T)} tris, open/non-manifold edges {st["open_edges"]}, volume {st["volume_um3"]:.0f} um3 '
        f'(CAD {vcad:.0f}), z [{st["zmin_um"]:.1f}, {st["zmax_um"]:.1f}] um, {rec["stl_MB"]:.1f} MB')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *sys.argv[3:4])      # optional 3rd arg: root of the <label>/ work folders
