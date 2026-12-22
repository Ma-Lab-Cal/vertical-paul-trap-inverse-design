"""orient_stl.py -- make the triangle winding of a closed STL skin consistent and outward: propagate the
orientation across shared edges (BFS over the face graph, flipping a face when it traverses a shared edge in the
same direction as its neighbour), then flip everything if the signed volume is negative.  Reports the number of
flipped triangles and the volume before/after.  Usage: python3 orient_stl.py in.stl out.stl"""
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_boxes import read_stl, stats
from build_full_stl import write_stl


def orient(T, dec=7):
    V = T.reshape(-1, 3)
    key = np.round(V, dec)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    n = len(F)
    # directed edges of every face: (a, b) for a->b in winding order
    A = F[:, [0, 1, 2]].ravel()
    B = F[:, [1, 2, 0]].ravel()
    owner = np.repeat(np.arange(n), 3)
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    fwd = (A < B)                                   # this face traverses the undirected edge low->high
    ue, inv_e = np.unique(np.stack([lo, hi], 1), axis=0, return_inverse=True)
    order = np.argsort(inv_e, kind='stable')
    inv_s, owner_s, fwd_s = inv_e[order], owner[order], fwd[order]
    starts = np.searchsorted(inv_s, np.arange(len(ue)))
    ends = np.searchsorted(inv_s, np.arange(len(ue)), side='right')
    # neighbour lists: for each face, (neighbour face, same_direction)
    nbr = [[] for _ in range(n)]
    for s, e in zip(starts, ends):
        if e - s != 2:
            continue                                # open / non-manifold edge: no constraint
        f1, f2 = owner_s[s], owner_s[s + 1]
        same = fwd_s[s] == fwd_s[s + 1]
        nbr[f1].append((f2, same))
        nbr[f2].append((f1, same))
    flip = np.zeros(n, bool)
    seen = np.zeros(n, bool)
    n_comp = 0
    for root in range(n):
        if seen[root]:
            continue
        n_comp += 1
        seen[root] = True
        dq = deque([root])
        while dq:
            f = dq.popleft()
            for g, same in nbr[f]:
                if not seen[g]:
                    seen[g] = True
                    flip[g] = flip[f] ^ bool(same)
                    dq.append(g)
    F2 = F.copy()
    F2[flip] = F2[flip][:, [0, 2, 1]]
    T2 = U[F2]
    vol = float(np.einsum('ij,ij->i', T2[:, 0], np.cross(T2[:, 1], T2[:, 2])).sum() / 6.0)
    if vol < 0:
        T2 = T2[:, [0, 2, 1]]
        flip = ~flip
    return T2, int(flip.sum()), n_comp


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    T = read_stl(src)
    st0 = stats(T, [-9, -9, 9, 9])
    T2, nflip, ncomp = orient(T)
    write_stl(dst, T2, 'codesign full chip, mm, fused outer skin, outward-oriented')
    st = stats(read_stl(dst), [-9, -9, 9, 9])
    print(f'{os.path.basename(src)}: {st0["tris"]} tris, {ncomp} component(s), flipped {nflip} tris; '
          f'volume {st0["volume_um3"]:.0f} -> {st["volume_um3"]:.0f} um3; bad edges {st0["open_edges"]} -> {st["open_edges"]}')
