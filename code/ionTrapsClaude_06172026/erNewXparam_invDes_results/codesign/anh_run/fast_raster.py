"""fast_raster.py -- exact, vectorised scanline replacement for matplotlib Path.contains_points on the KR3 separation-rule raster
(2026-10-02, E2E5 timing: 504 contains_points calls x 4 M pixel centres = 64 s per raster, twice per iteration).

Semantics reproduced exactly: a pixel centre (tx, ty) is inside a ring iff the number of ring edges with (y0 >= ty) != (y1 >= ty)
whose crossing satisfies matplotlib's point_in_path_impl test is odd.  Derivation of that test (_path.h):
    yflag1 = y1 >= ty;  toggle iff ((y1 - ty) (x0 - x1) >= (x1 - tx) (y0 - y1)) == yflag1
    <=>  tx <= x*  (yflag1 True)   or   tx < x*  (yflag1 False),   x* = x1 + (ty - y1) (x0 - x1) / (y0 - y1).
Rows are scanned once per edge (only the rows the edge spans), columns are found with searchsorted on the same pixel-centre array,
the parity per pixel is a reverse cumulative count.  Polygon semantics as the KR3 code: exterior AND NOT any interior, OR over polygons.
"""
from __future__ import annotations

import numpy as np


def _ring_mask(ring, xs, ys):
    """even-odd mask of one closed ring on the window (ys rows x xs columns)."""
    ring = np.asarray(ring, float)
    x0, y0, x1, y1 = ring[:-1, 0], ring[:-1, 1], ring[1:, 0], ring[1:, 1]
    ylo, yhi = np.minimum(y0, y1), np.maximum(y0, y1)
    nr, nc = len(ys), len(xs)
    # rows with ylo < ty <= yhi (exact comparisons on the same ys array)
    j0 = np.searchsorted(ys, ylo, side='right')           # first row with ty > ylo
    j1 = np.searchsorted(ys, yhi, side='right')           # first row with ty > yhi
    cnt = np.maximum(j1 - j0, 0)
    out = np.zeros((nr, nc), bool)
    if cnt.sum() == 0:
        return out
    e = np.repeat(np.arange(len(x0)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    j = j0[e] + off
    ty = ys[j]
    xa, ya, xb, yb = x0[e], y0[e], x1[e], y1[e]
    xs_star = xb + (ty - yb) * (xa - xb) / (ya - yb)
    yflag1 = yb >= ty
    # number of columns with tx < x* (strict) or tx <= x* (inclusive)
    c = np.where(yflag1, np.searchsorted(xs, xs_star, side='right'), np.searchsorted(xs, xs_star, side='left'))
    H = np.zeros((nr, nc + 1), np.int64)
    np.add.at(H, (j, np.clip(c, 0, nc)), 1)
    S = np.cumsum(H[:, ::-1], axis=1)[:, ::-1]             # S[:, i] = crossings with c >= i
    parity = S[:, 1:] % 2                                  # pixel i toggled by crossings with c > i
    return parity.astype(bool)


def raster_polys(polys, n, half, pix):
    """bool mask (n x n, [row = y, col = x]) of the union of polygons, pixel centres (k + 0.5) pix - half -- exactly the KR3
    contains_points construction (M |= ext & ~holes per polygon)."""
    xs_all = (np.arange(n) + 0.5) * pix - half
    M = np.zeros((n, n), bool)
    for p in polys:
        for g in (p.geoms if hasattr(p, 'geoms') else [p]):
            if g.is_empty or g.geom_type != 'Polygon':
                continue
            ext = np.asarray(g.exterior.coords)
            bx0, by0, bx1, by1 = ext[:, 0].min(), ext[:, 1].min(), ext[:, 0].max(), ext[:, 1].max()
            i0 = max(int(np.searchsorted(xs_all, bx0, side='left')) - 1, 0)
            i1 = min(int(np.searchsorted(xs_all, bx1, side='right')) + 1, n)
            k0 = max(int(np.searchsorted(xs_all, by0, side='left')) - 1, 0)
            k1 = min(int(np.searchsorted(xs_all, by1, side='right')) + 1, n)
            if i1 <= i0 or k1 <= k0:
                continue
            xs, ys = xs_all[i0:i1], xs_all[k0:k1]
            m = _ring_mask(ext, xs, ys)
            for h in g.interiors:
                m &= ~_ring_mask(np.asarray(h.coords), xs, ys)
            M[k0:k1, i0:i1] |= m
    return M
