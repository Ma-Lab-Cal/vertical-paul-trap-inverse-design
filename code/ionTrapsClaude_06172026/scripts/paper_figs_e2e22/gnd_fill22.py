"""gnd_fill22.py -- raised ground fill for the Fig. 1a render of the rational design (2026-11-17, user request: extend the raised
ground planes all the way to the chip edge everywhere).
The tape-out ground tiles (paper_figs_kr3/out/nets_seed) leave the floor exposed in the eight corner wedges between the RF feed bars
and the chip edges. This fills every exposed floor region that touches the chip edge with raised ground, keeping the tape-out trench
(10 um) to the other nets and the tape-out tile profile (top 30 um, base inset 10 um below 22.5 um). Render geometry only; the print
files are unchanged.
-> out/cad/gnd_fill_seed.vtp (read by render_cad22.py concept)"""
import os

import numpy as np
import pyvista as pv
from contourpy import contour_generator
from scipy import ndimage as ndi
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/scripts/paper_figs_kr3/out/nets_seed'
L, PX = 0.675, 0.5e-3                                                   # half chip (mm), raster pitch (mm)
N = int(round(2 * L / PX))
GAP, INSET, Z_TOP, Z_LIP = 10e-3, 10e-3, 0.030, 0.0225                  # trench, undercut inset, tile top, lip bottom (mm)


def top_mask(net):
    """pixels covered by the top faces (z = 30 um) of one net"""
    from matplotlib.path import Path
    m = pv.read(f'{NETS}/{net}.vtp').triangulate().compute_normals(cell_normals=True, point_normals=False)
    c, n = m.cell_centers().points, m['Normals']
    tri = m.faces.reshape(-1, 4)[:, 1:][(np.abs(c[:, 2] - Z_TOP) < 5e-4) & (n[:, 2] > 0.9)]
    P = m.points[:, :2]
    xc = -L + (np.arange(N) + 0.5) * PX
    mask = np.zeros((N, N), bool)
    for t in tri:
        v = P[t]
        i0, i1 = np.clip(((v[:, 0].min() + L) / PX).astype(int) - 1, 0, N), np.clip(int((v[:, 0].max() + L) / PX) + 2, 0, N)
        j0, j1 = np.clip(((v[:, 1].min() + L) / PX).astype(int) - 1, 0, N), np.clip(int((v[:, 1].max() + L) / PX) + 2, 0, N)
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = np.meshgrid(xc[i0:i1], xc[j0:j1], indexing='ij')
        mask[i0:i1, j0:j1] |= Path(v).contains_points(np.c_[X.ravel(), Y.ravel()], radius=1e-9).reshape(X.shape)
    return mask                                                           # index [i, j] = (x, y)


def polygons(mask):
    """mask -> shapely polygons (mm), marching squares at the half level"""
    xc = -L + (np.arange(N) + 0.5) * PX
    pad = np.pad(mask.astype(float), 1)
    xp = np.r_[xc[0] - PX, xc, xc[-1] + PX]
    gen = contour_generator(xp, xp, pad.T, line_type='Separate')
    out = []
    for ln in gen.lines(0.5):
        if len(ln) >= 4:
            p = Polygon(np.clip(ln, -L, L)).buffer(0)
            if p.area > 1e-6:
                out.append(p.simplify(0.2e-3))
    return out


def prism(poly, z0, z1):
    """extrude a shapely polygon (no holes expected) between z0 and z1"""
    xy = np.asarray(poly.exterior.coords)[:-1]
    pts = np.c_[xy, np.full(len(xy), z0)]
    face = pv.PolyData(pts, np.r_[len(xy), np.arange(len(xy))]).triangulate()
    return face.extrude((0, 0, z1 - z0), capping=True).triangulate().clean()


if __name__ == '__main__':
    M = {net: top_mask(net) for net in ('GND', 'OUT', 'IN', 'RFA', 'RFB')}
    other = M['OUT'] | M['IN'] | M['RFA'] | M['RFB']
    exposed = ~(other | M['GND'])
    cand = exposed & (ndi.distance_transform_edt(~other) * PX >= GAP)       # keep the tape-out trench to every other net
    lab, nl = ndi.label(cand)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    sizes = ndi.sum(np.ones_like(lab), lab, range(nl + 1)) * PX ** 2
    keep = [k for k in border if k and sizes[k] > 1e-3]                    # edge-touching regions > 1000 um^2 (the corner wedges)
    fill = np.isin(lab, keep)
    print(f'{len(keep)} regions, {fill.sum() * PX ** 2 * 1e6:.0f} um^2 filled; trench to other nets >= {GAP * 1e3:.0f} um')
    # base below the lip: union with the ground tiles, eroded by the undercut inset (chip edge counts as outside)
    solid = np.pad(fill | M['GND'], 1)
    # (the base also reaches INSET under the neighbouring tile lips, closing the void left by their undercut at the junction)
    base = (ndi.distance_transform_edt(solid)[1:-1, 1:-1] * PX > INSET) & (ndi.distance_transform_edt(~fill) * PX <= INSET + PX)
    # the lip overlaps the neighbouring tiles by 1.5 um so that no hairline opens at the junction (same net and height)
    top = fill | ((ndi.distance_transform_edt(~fill) * PX <= 1.5e-3) & M['GND'])
    parts = [prism(p, Z_LIP, Z_TOP) for p in polygons(top)] + [prism(p, 0.0, Z_LIP) for p in polygons(base)]
    mesh = parts[0].merge(parts[1:]) if len(parts) > 1 else parts[0]
    os.makedirs(f'{HERE}/out/cad', exist_ok=True)
    mesh.save(f'{HERE}/out/cad/gnd_fill_seed.vtp')
    np.savez_compressed(f'{HERE}/out/cad/gnd_fill_seed_mask.npz', fill=fill, base=base, px_mm=PX, half_mm=L)
    print('wrote', f'{HERE}/out/cad/gnd_fill_seed.vtp', mesh.n_cells, 'cells, bounds', np.round(mesh.bounds, 4))
