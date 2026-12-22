"""stl_mesh_gate.py (2026-11-06) -- volume-meshability gate for a tape-out STL (LLNL 11/06: the it0 STL "is taking a ridiculously long
time to mesh").  The package's own STL check (make_package_e2e22.py fix stage) only counts open / non-manifold edges and re-winds
triangles: an STL can pass it and still hold folded facet pairs (two triangles on one edge, folded onto each other) that a volume
mesher rejects or fights.  This gate fails the STL unless
  1. folds: every edge shared by two triangles has an interior dihedral angle >= FOLD_DEG (1 deg; gmsh refuses < 0.1 deg as
     "overlapping facets"; the E2E design STLs have >= 16.9 deg), no open / non-manifold edge, one closed outward-oriented skin;
  2. volume mesh: gmsh 3-D Delaunay with the STL triangles as the boundary mesh finishes within TIMEOUT_S (--no-volume skips it);
     boundary recovery + a coarse interior (sizes up to 50 um, not extended from the boundary, no optimisation).  11/06: with the sizes
     extended from the ~1 um boundary features the fill of the rev-2 it0 STL ran > 40 min; the coarse fill takes 378 s on it (2.3 M
     tetrahedra), 597 s on the E2E23 it 140 STL (3.1 M) and fails the 09-29 / 11-04 it0 STLs in 78 s (overlapping facets).
Writes <stl dir>/mesh_gate_<label>.json; exit code 1 if any STL fails.
usage: python3 stl_mesh_gate.py <stl> [<stl> ...] [--no-volume] [--timeout 1800] [--threads 4]"""
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

FOLD_DEG = 1.0
TIMEOUT_S = 1800
VOL = r'''
import sys, time, gmsh
t0 = time.time(); gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0); gmsh.option.setNumber('General.NumThreads', int(sys.argv[2]))
gmsh.option.setNumber('Mesh.Algorithm3D', 1); gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
gmsh.option.setNumber('Mesh.MeshSizeMax', 0.05); gmsh.option.setNumber('Mesh.Optimize', 0)
gmsh.merge(sys.argv[1]); s = [t for d, t in gmsh.model.getEntities(2)]
gmsh.model.geo.addVolume([gmsh.model.geo.addSurfaceLoop(s)]); gmsh.model.geo.synchronize()
try:
    gmsh.model.mesh.generate(3); n = len(gmsh.model.mesh.getElementsByType(4)[0]); print('VOLUME_OK %d %.1f' % (n, time.time() - t0), flush=True)
except Exception as e:
    print('VOLUME_FAIL %.1f %s' % (time.time() - t0, str(e)[:300]), flush=True)
'''


def read(p):
    b = open(p, 'rb').read()
    n = struct.unpack('<I', b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return a['v'].astype(np.float64)


def folds(V):
    """(record, worst list): dihedral statistics, open / non-manifold / same-direction edges, volume (STL in mm)."""
    P, inv = np.unique(V.reshape(-1, 3), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    N = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    Nu = N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    T = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, axis=1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    ks, ts, es = key[o], T[o], E[o]
    uk, cnt = np.unique(ks, axis=0, return_counts=True)
    i = np.where(np.all(ks[1:] == ks[:-1], axis=1))[0]
    i = i[np.isin(i, np.where(np.r_[True, np.any(ks[1:] != ks[:-1], axis=1)])[0])]   # first of each shared pair
    same_dir = int(np.all(es[i] == es[i + 1], axis=1).sum())
    dih = 180 - np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', Nu[ts[i]], Nu[ts[i + 1]]), -1, 1)))
    worst = []
    for j in np.argsort(dih)[:20]:
        if dih[j] >= FOLD_DEG:
            break
        c = (P[ks[i[j]][0]] + P[ks[i[j]][1]]) / 2 * 1e3
        worst.append(dict(dihedral_deg=round(float(dih[j]), 4), at_um=[round(float(x), 2) for x in c]))
    vol = float(np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 1], V[:, 2])).sum() / 6.0) * 1e9
    rec = dict(tris=int(len(V)), verts=int(len(P)), open_edges=int((cnt == 1).sum()), nonmanifold_edges=int((cnt > 2).sum()),
               same_direction_edges=same_dir, euler=int(len(P) - len(uk) + len(F)), volume_um3=vol, min_dihedral_deg=float(dih.min()),
               folds_lt_1deg=int((dih < FOLD_DEG).sum()), folds_lt_0p1deg=int((dih < 0.1).sum()))
    return rec, worst


def main():
    argv = sys.argv[1:]
    novol = '--no-volume' in argv
    tmo = int(argv[argv.index('--timeout') + 1]) if '--timeout' in argv else TIMEOUT_S
    thr = argv[argv.index('--threads') + 1] if '--threads' in argv else '4'
    stls = [a for k, a in enumerate(argv) if a.endswith('.stl') and (k == 0 or argv[k - 1] not in ('--timeout', '--threads'))]
    bad = 0
    for p in stls:
        t0 = time.time()
        rec, worst = folds(read(p))
        ok = (rec['folds_lt_1deg'] == 0 and rec['open_edges'] == 0 and rec['nonmanifold_edges'] == 0 and rec['same_direction_edges'] == 0
              and rec['volume_um3'] > 0)
        rec.update(stl=os.path.basename(p), fold_deg=FOLD_DEG, worst_folds=worst, t_fold_s=round(time.time() - t0, 1))
        if not novol:
            try:
                r = subprocess.run([sys.executable, '-c', VOL, p, thr], capture_output=True, text=True, timeout=tmo)
                line = [ln for ln in r.stdout.splitlines() if ln.startswith('VOLUME_')]
                rec['volume_mesh'] = line[-1] if line else f'no result (exit {r.returncode}: {r.stderr[-200:]})'
            except subprocess.TimeoutExpired:
                rec['volume_mesh'] = f'VOLUME_TIMEOUT {tmo} s'
            ok = ok and rec['volume_mesh'].startswith('VOLUME_OK')
        rec['verdict'] = 'PASS' if ok else 'FAIL'
        bad += not ok
        label = os.path.basename(p)[:-4].replace('full_', '')
        json.dump(rec, open(os.path.join(os.path.dirname(os.path.abspath(p)), f'mesh_gate_{label}.json'), 'w'), indent=1)
        print(f"[mesh_gate] {os.path.basename(p)}: {rec['verdict']} | min dihedral {rec['min_dihedral_deg']:.3f} deg, folds < 1 deg "
              f"{rec['folds_lt_1deg']}, open {rec['open_edges']}, non-manifold {rec['nonmanifold_edges']}, same-direction {rec['same_direction_edges']}, "
              f"Euler {rec['euler']} | volume mesh: {rec.get('volume_mesh', 'skipped')}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
