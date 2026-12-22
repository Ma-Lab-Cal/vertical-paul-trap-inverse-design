"""Edges of a closed STL that pierce a non-adjacent triangle (TetGen 'a segment and a facet intersect'). Coordinates in um."""
import sys, struct, time, numpy as np, vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
p = sys.argv[1]
box = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else None
b = open(p, 'rb').read(); n = struct.unpack('<I', b[80:84])[0]
a = np.frombuffer(b, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('x', '<u2')]), count=n, offset=84)
V32 = np.ascontiguousarray(a['v'].reshape(-1, 3))
u, inv = np.unique(V32.view(np.dtype((np.void, 12))), return_inverse=True)
P = u.view('<f4').reshape(-1, 3).astype(float) * 1e3
F = inv.reshape(-1, 3).astype(np.int64)
print('tris', n, 'verts', len(P), flush=True)
pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(P, deep=True))
cells = vtk.vtkCellArray()
conn = np.hstack([np.full((len(F), 1), 3, np.int64), F]).ravel()
cells.SetCells(len(F), numpy_to_vtkIdTypeArray(conn, deep=True))
pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
loc = vtk.vtkCellLocator(); loc.SetDataSet(pd); loc.SetNumberOfCellsPerBucket(8); loc.BuildLocator()
E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
E = np.unique(E, axis=0)
if box:
    m = np.all((P[E[:, 0]] >= box[:3]) & (P[E[:, 0]] <= box[3:]), axis=1)
    E = E[m]
print('edges', len(E), flush=True)
ip, ids = vtk.vtkPoints(), vtk.vtkIdList()
hits = []
t0 = time.time()
for k, (i, j) in enumerate(E):
    p1, p2 = P[i], P[j]
    ip.Reset(); ids.Reset()
    loc.IntersectWithLine(p1, p2, 0.0, ip, ids)
    for q in range(ids.GetNumberOfIds()):
        c = ids.GetId(q)
        f = F[c]
        if i in f or j in f:
            continue
        x = np.array(ip.GetPoint(q))
        hits.append((int(i), int(j), int(c), x))
    if k % 500000 == 0:
        print(f'  {k} edges {time.time()-t0:.0f}s hits {len(hits)}', flush=True)
print('HITS', len(hits))
for i, j, c, x in hits[:40]:
    print('edge', np.round(P[i], 3).tolist(), np.round(P[j], 3).tolist(), 'pierces tri', c, np.round(P[F[c]], 3).tolist(), 'at', np.round(x, 3).tolist())
if hits:
    X = np.array([h[3] for h in hits])
    print('hit bbox', np.round(X.min(0), 2), np.round(X.max(0), 2))
