"""stl_sections.py (2026-11-04) -- horizontal sections of a package STL that do not depend on loop assembly.  stl_gaps/t01_slice_stl.py
assembles trimesh.section paths into loops and nests them; on the it0 STL (09-30 and 11-04 files alike) its z = 10 um section loses
24.5e3 um2 of pad / ground neck in three places (loops closed by straight chords), which seam_check read as slots under the lip.
Here the section segments of every triangle crossing z are noded (shapely unary_union), the faces of that planar arrangement
(polygonize) are classified by ray parity against all segments, and the metal faces merged.
usage: python3 stl_sections.py <stl> <out.json> [z_um ...]   (default 29.99 28.0 10.0; 28 = lip wall, seam_check's ripple check) -> {info, slices: {z_um str: WKT, mm}} (the format of
       t01_slice_stl.py, read by seam_check.py --slices)"""
import json
import sys
import time

import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union
from shapely.affinity import scale


def read_stl(path):
    with open(path, 'rb') as fh:
        fh.read(80)
        n = int(np.frombuffer(fh.read(4), np.uint32)[0])
        rec = np.frombuffer(fh.read(n * 50), dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return rec['v'].astype(float) * 1e3                       # um


def segments(tri, z):
    d = tri[:, :, 2] - z
    m = (d.min(1) < 0) & (d.max(1) > 0)
    t, dd = tri[m], d[m]
    P = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        pa, pb, da, db = t[:, a], t[:, b], dd[:, a], dd[:, b]
        cr = da * db < 0
        s = np.where(cr, da / np.where(cr, da - db, 1), np.nan)
        P.append(pa + s[:, None] * (pb - pa))
    X = np.stack(P, 1)[:, :, :2]
    ok = np.isfinite(X[:, :, 0])
    two = ok.sum(1) == 2
    return np.array([r[o] for r, o in zip(X[two], ok[two])])  # (n, 2, 2) um


def parity(pts, seg):
    """number of segments crossed by the ray +x from each point, mod 2 (half-open rule in y)."""
    (ax, ay), (bx, by) = seg[:, 0].T, seg[:, 1].T
    out = np.zeros(len(pts), bool)
    for k, (x, y) in enumerate(pts):
        c = (ay > y) != (by > y)
        xi = ax[c] + (y - ay[c]) * (bx[c] - ax[c]) / (by[c] - ay[c])
        out[k] = int((xi > x).sum()) % 2 == 1
    return out


def section(tri, z):
    seg = segments(tri, z)
    lines = unary_union([LineString(np.round(s, 4)) for s in seg if np.hypot(*(s[1] - s[0])) > 1e-6])
    faces = [p for p in polygonize(lines) if p.area > 1e-4]
    inside = parity([p.representative_point().coords[0] for p in faces], seg)
    return unary_union([p for p, i in zip(faces, inside) if i]), len(seg), len(faces)


def main(stl, out, zs):
    t0 = time.time()
    tri = read_stl(stl)
    sl, info = {}, dict(stl=stl, triangles=len(tri), method='ray-parity classification of the noded section arrangement', z={})
    for z in zs:
        g, nseg, nf = section(tri, z)
        sl[f'{z:g}' if z != int(z) else f'{z:.1f}'] = scale(g, 1e-3, 1e-3, origin=(0, 0)).wkt
        info['z'][str(z)] = dict(segments=nseg, faces=nf, polygons=len(getattr(g, 'geoms', [g])), area_um2=g.area)
        print(f'z {z:6.2f} um: {nseg} segments, {nf} faces, {info["z"][str(z)]["polygons"]} metal polygons, area {g.area:.0f} um2 '
              f'({time.time() - t0:.0f}s)', flush=True)
    json.dump(dict(info=info, slices=sl), open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3:]] or [29.99, 28.0, 10.0])
