"""repair_stl.py -- mesh-level repair of the few defects the CAD kernel leaves in a fused skin: (1) local welding of
the vertices that belong to open / non-manifold edges (tolerance `weld`, applied ONLY to those vertices, so the
rest of the mesh is untouched), (2) T-junction stitching: a vertex of an open edge that lies on another open edge
(within `tol`) splits the triangle owning that edge, (3) removal of degenerate triangles.  Iterates until stable.
Usage: python3 repair_stl.py in.stl out.stl [weld_nm=30] [tol_nm=30]"""
import sys
import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from check_boxes import read_stl, stats
from build_full_stl import write_stl


def edges_of(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    owner = np.concatenate([np.arange(len(F))] * 3)
    return e, owner


def bad_edges(V, F):
    e, owner = edges_of(F)
    ue, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    bad = np.nonzero(cnt != 2)[0]
    return ue, inv, cnt, bad, owner


def index_mesh(T, dec=7):
    V = T.reshape(-1, 3)
    key = np.round(V, dec)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    return U, inv.reshape(-1, 3)


def drop_duplicate_pairs(V, F):
    """remove triangles that share their vertex set with another triangle (a zero-thickness sheet, e.g. a
    hairline fin whose two walls were welded onto each other); removed in complete groups so the surface stays
    closed around them."""
    key = np.sort(F, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep = cnt[inv] == 1
    return F[keep], int((~keep).sum())


def drop_degenerate(V, F, edge_min=5e-6):
    T = V[F]
    A = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    L = np.linalg.norm(np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1), axis=-1).min(1)
    keep = (A > 1e-13) & (L > edge_min) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return F[keep], int((~keep).sum())


def repair(T, weld=3e-5, tol=3e-5, max_iter=8, verbose=True):
    V, F = index_mesh(T)
    F, _ = drop_degenerate(V, F)
    for it in range(max_iter):
        ue, inv, cnt, bad, owner = bad_edges(V, F)
        if verbose:
            print(f'  iter {it}: {len(bad)} bad edges, {len(F)} tris')
        if len(bad) == 0:
            break
        bv = np.unique(ue[bad].ravel())
        # (1) local welding among the bad-edge vertices
        P = V[bv]
        merged = 0
        for i in range(len(bv)):
            d = np.linalg.norm(P - P[i], axis=1)
            close = np.nonzero((d < weld) & (np.arange(len(bv)) > i))[0]
            for j in close:
                if bv[j] != bv[i]:
                    F[F == bv[j]] = bv[i]
                    merged += 1
        F, nd = drop_degenerate(V, F)
        F, ndup = drop_duplicate_pairs(V, F)
        nd += ndup
        ue, inv, cnt, bad, owner = bad_edges(V, F)
        # (2) T-junction stitching: split triangles whose bad edge contains another bad-edge vertex
        bv = np.unique(ue[bad].ravel())
        P = V[bv]
        new_tris, drop = [], []
        for k in bad:
            a, b = ue[k]
            A, B = V[a], V[b]
            ab = B - A
            L2 = float(ab @ ab)
            if L2 < 1e-20:
                continue
            t = ((P - A) @ ab) / L2
            perp = np.linalg.norm((P - A) - t[:, None] * ab, axis=1)
            on = np.nonzero((t > 1e-6) & (t < 1 - 1e-6) & (perp < tol) & (bv != a) & (bv != b))[0]
            if len(on) == 0:
                continue
            # the triangle(s) owning this edge
            tri_ids = owner[np.nonzero(inv == k)[0]]
            vs = bv[on[np.argsort(t[on])]]                  # ordered along the edge
            for ti in tri_ids:
                if ti in drop:
                    continue
                tri = list(F[ti])
                c = [v for v in tri if v != a and v != b][0]
                # keep the winding of the original triangle
                pos_a, pos_b = tri.index(a), tri.index(b)
                forward = (pos_b - pos_a) % 3 == 1        # a -> b in winding order
                chain = [a] + list(vs) + [b]
                for p, q in zip(chain[:-1], chain[1:]):
                    new_tris.append([p, q, c] if forward else [q, p, c])
                drop.append(ti)
        if drop:
            keep = np.ones(len(F), bool)
            keep[drop] = False
            F = np.concatenate([F[keep], np.array(new_tris, dtype=F.dtype)], axis=0)
        F, nd2 = drop_degenerate(V, F)
        if verbose:
            print(f'    welded {merged}, split {len(drop)} tris into {len(new_tris)}, dropped {nd + nd2} degenerate/duplicate')
        if merged == 0 and not drop and nd + nd2 == 0:
            break
    return V[F]


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    weld = float(sys.argv[3]) * 1e-6 if len(sys.argv) > 3 else 3e-5
    tol = float(sys.argv[4]) * 1e-6 if len(sys.argv) > 4 else 3e-5
    T = read_stl(src)
    st0 = stats(T, [-9, -9, 9, 9])
    print(f'{src}: {st0["tris"]} tris, bad edges {st0["open_edges"]}, volume {st0["volume_um3"]:.0f} um3')
    T2 = repair(T, weld, tol)
    write_stl(dst, T2, 'codesign full chip, mm, fused outer skin, repaired')
    st = stats(read_stl(dst), [-9, -9, 9, 9])
    print(f'{dst}: {st["tris"]} tris, bad edges {st["open_edges"]}, volume {st["volume_um3"]:.0f} um3 (delta {st["volume_um3"]-st0["volume_um3"]:+.0f})')
