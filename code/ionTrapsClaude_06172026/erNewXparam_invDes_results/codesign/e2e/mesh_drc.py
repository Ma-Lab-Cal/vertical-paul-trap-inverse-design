"""mesh_drc.py -- trench DRC on the SOLVED geometry (2026-10-05, after the E2E7 it 90 audit: the closure raster said 12.5 um while the
BEM mesh had a 37.5 um trench -- the mesher had modelled a closure ground island as floor).  Rasterises the BEM mesh footprint (every
top face + the blade towers' xy projection, 0.25 um) and the exported closed polygons, and reports
  * the largest inscribed trench disk on the MESH (max width + where), trench area wider than 12 um / narrower than 8 um;
  * exported metal missing from the mesh (B - C) -- must be raster-edge dust only;
  * verdict: FAIL if a missing-metal patch >= MISS_MAX_UM2 exists or the widest trench exceeds WIDTH_MAX_UM.  Where 10.24 um trenches
    meet, the inscribed disk is wider than the trench: 5/4 x 10.24 = 12.8 um at a T-junction, 10.24 x sqrt 2 = 14.5 um at a four-way
    crossing -- the geometric ceiling of a fully closed layout; anything wider is an open gap."""
import numpy as np
from scipy import ndimage

MISS_MAX_UM2 = 10.0
WIDTH_MAX_UM = 14.5
PIX = 0.25e-3


def mesh_drc(jm, cl, W):
    import e2e6_geometry_summary as GS
    import make_report_anh as MR
    from PIL import Image, ImageDraw
    from shapely.geometry import Polygon, box
    from shapely.affinity import rotate as _rot
    from surrogate3d.mesh_v2 import rot4
    HALF = GS.HALF
    n = int(round(2 * HALF / PIX))
    T, tags = MR.full_chip(jm)
    tags = np.array([str(t) for t in tags])
    sel = np.array([t.endswith('_top') or t in ('CAP', 'STRIP', 'BLADE') for t in tags])
    im = Image.new('1', (n, n), 0)
    dr = ImageDraw.Draw(im)
    for tri in T[sel]:
        dr.polygon([((p[0] + HALF) / PIX, (p[1] + HALF) / PIX) for p in tri], fill=1)
    C = np.array(im, bool)
    chip = box(-HALF, -HALF, HALF, HALF)
    cb = Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0)
    exported = [rot4(cl['cap_OUT']), rot4(cl['cap_IN']), rot4(cb), cl['gnd_full']] + [_rot(cl['pod'], 90 * q, origin=(0, 0)).intersection(chip) for q in range(4)]
    B = GS.FR.raster_polys(exported, n, HALF, PIX)
    a = (PIX * 1e3) ** 2
    miss_all = B & ~C
    miss = miss_all & (ndimage.distance_transform_edt(~(ndimage.distance_transform_edt(miss_all) > 1.0)) <= 1.0)   # opening: thicker than ~0.5 um
    lab, k = ndimage.label(miss)
    big = []
    if k:
        sz = ndimage.sum(miss, lab, range(1, k + 1)) * a
        cm = ndimage.center_of_mass(miss, lab, range(1, k + 1))
        for i in np.argsort(sz)[::-1][:6]:
            cy, cx = cm[i]
            big.append((round(float(sz[i]), 1), round(((cx + 0.5) * PIX - HALF) * 1e3, 1), round(((cy + 0.5) * PIX - HALF) * 1e3, 1)))
    st = GS.width_stats(C, PIX)
    ok = (not big or big[0][0] < MISS_MAX_UM2) and st['max_width_um'] <= WIDTH_MAX_UM
    return dict(mesh_max_width_um=float(st['max_width_um']), mesh_max_at_um=[float(x) for x in st['max_at_um']],
                mesh_wide_gt12_um2=float(st['wide_gt12_um2']), mesh_narrow_lt8_um2=float(st['narrow_lt8_um2']),
                missing_metal_um2=float(miss_all.sum() * a), missing_largest=big, verdict='PASS' if ok else 'FAIL',
                rule=f'missing-metal patch < {MISS_MAX_UM2} um2, widest trench <= {WIDTH_MAX_UM} um on the BEM mesh')
