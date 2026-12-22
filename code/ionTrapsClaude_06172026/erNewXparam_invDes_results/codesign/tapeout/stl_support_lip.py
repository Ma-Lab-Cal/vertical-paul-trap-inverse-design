"""stl_support_lip.py (2026-11-07) -- the LLNL support rule read as stated, on the printed STL: every OVERHANG must hang off a support at least
20 um wide that reaches the substrate (LLNL 11/05: "at least 20micro wide support that connects to the bottom substrate to support 10micron
overhangs on each side").  stl_support40.py applies the stronger E2E23 form (every top part >= 40 um wide, so that the full 10-um lip fits on a
20-um neck everywhere), which no part narrower than 40 um can meet, overhang or not.  Here, from the same stl_sections.py sections (top
z = 29.99 um, neck z = 10 um):
  - lip = the top farther than LIP_FREE (1.5 um) from the neck: the part of the top that actually overhangs (a part whose wall runs straight
    down to the substrate, with at most a 1.5-um lip, is not an overhang);
  - good neck = the neck minus its pieces narrower than 19.5 um (as stl_support40.py);
  - finding 'unsupported_overhang' = lip outside the 10.2-um reach of the good neck, pieces > 30 um2 (a 90-degree corner of an exact 10-um
    lip leaves ~21 um2);
  - recorded, not a finding: the neck narrower than 19.5 um (area, and how far the top of the same body overhangs it beyond the good reach:
    the solid tips), and the largest overhang of the whole top over the neck (distance on a 0.25-um raster);
  - the centre box (frustum) is split off as in stl_support40.py: its top must lie inside its z = 10 um section ('cb_overhang' otherwise).
usage: python3 stl_support_lip.py <sections.json> <label> <outdir>  -> <outdir>/support_lip_<label>.json (+ .png)"""
import json
import os
import sys

import numpy as np
from shapely import wkt
from shapely.affinity import scale
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e2e', 'kerr', 'drc40'))
import drc40 as D4                                          # noqa: E402
import stl_support40 as S40                                 # noqa: E402

Z_TOP, Z_NECK = '29.99', '10.0'
LIP_FREE = float(os.environ.get('SUPPORT_LIP_FREE_UM', '1.5')) * 1e-3


PX = float(os.environ.get('SUPPORT_LIP_PX_UM', '0.25')) * 1e-3


class Raster:
    """PIL raster of the chip at PX (mm per pixel); dist(B) = Euclidean distance (mm) of every pixel to B."""
    def __init__(self, bounds):
        self.x0, self.y0 = bounds[0] - 0.005, bounds[1] - 0.005
        self.nx, self.ny = int((bounds[2] + 0.005 - self.x0) / PX) + 1, int((bounds[3] + 0.005 - self.y0) / PX) + 1

    def mask(self, g):
        from PIL import Image, ImageDraw
        im = Image.new('1', (self.nx, self.ny), 0)
        dr = ImageDraw.Draw(im)
        xy = lambda r: [((x - self.x0) / PX, (y - self.y0) / PX) for x, y in r.coords]
        for p in D4.pieces(g):
            dr.polygon(xy(p.exterior), fill=1)
            for h in p.interiors:
                dr.polygon(xy(h), fill=0)
        return np.array(im, dtype=bool)

    def dist(self, B):
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~self.mask(B)) * PX


def max_over(A, B, h=2e-4):
    """largest distance (mm) from A to B (A small: its boundary sampled every h)."""
    best = 0.0
    for p in D4.pieces(A):
        for ring in [p.exterior] + list(p.interiors):
            for t in np.arange(0.0, ring.length, h):
                best = max(best, B.distance(ring.interpolate(t)))
    return best


def main(sections, label, outdir):
    sl = json.load(open(sections))['slices']
    top_all, neck_all = wkt.loads(sl[Z_TOP]).buffer(0), wkt.loads(sl[Z_NECK]).buffer(0)
    top, neck, cbrec, fcb = S40.split_cb(top_all, neck_all)          # centre box (frustum) on its own, as stl_support40.py
    lip = top.difference(neck.buffer(LIP_FREE, quad_segs=D4.QS))
    thin = [p for p in D4.pieces(neck.difference(D4._open(neck, (D4.W_NECK - D4.W_TOL) / 2).buffer(1e-4))) if p.area * 1e6 > D4.CORNER_UM2]
    good = neck.difference(unary_union(thin).buffer(1e-5)) if thin else neck
    reach = good.buffer(D4.R_NECK + D4.TOL, quad_segs=D4.QS)
    uns = [p for p in D4.pieces(lip.difference(reach)) if p.area * 1e6 > D4.CORNER_UM2]
    rec = lambda kind, p: dict(check=kind, x_um=round(p.centroid.x * 1e3, 1), y_um=round(p.centroid.y * 1e3, 1), area_um2=round(p.area * 1e6, 1),
                               extent_um=round(max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) * 1e3, 1))
    f = [rec('unsupported_overhang', p) for p in uns] + fcb
    R = Raster(top_all.union(neck_all).bounds)
    dn = R.dist(neck_all)
    mx = lambda A: float(dn[R.mask(A)].max()) if not A.is_empty and R.mask(A).any() else 0.0
    tips = []
    tops = D4.pieces(top)
    for p in thin:                                                    # the top of the same body over the thin neck, beyond the good reach
        Ti = max(tops, key=lambda t: t.intersection(p).area)
        Ni = neck.intersection(Ti.buffer(1e-4))
        above = Ti.intersection(p.buffer(D4.R_NECK + D4.TOL, quad_segs=D4.QS)).difference(good.buffer(D4.R_NECK + D4.TOL, quad_segs=D4.QS))
        tips.append(dict(x_um=round(p.centroid.x * 1e3, 1), y_um=round(p.centroid.y * 1e3, 1), thin_neck_um2=round(p.area * 1e6, 1),
                         top_beyond_good_reach_um2=round(above.area * 1e6, 1),
                         overhang_over_neck_um=round(max_over(above, Ni) * 1e3, 2)))
    st = dict(top_um2=top.area * 1e6, neck_um2=neck.area * 1e6, lip_um2=lip.area * 1e6, unsupported_overhang_um2=sum(p.area for p in uns) * 1e6,
              thin_neck_um2=sum(p.area for p in thin) * 1e6, thin_neck_pieces=len(thin),
              max_tip_overhang_um=max([t['overhang_over_neck_um'] for t in tips], default=0.0),
              max_overhang_um=round(mx(top_all) * 1e3, 2), cb=cbrec)
    res = dict(label=label, sections=sections, rule=dict(lip_free_um=LIP_FREE * 1e3, w_neck_um=D4.W_NECK * 1e3, w_tol_um=D4.W_TOL * 1e3,
                                                          reach_um=(D4.R_NECK + D4.TOL) * 1e3, piece_um2=D4.CORNER_UM2),
               stats=st, solid_tips=tips, findings=f, verdict='PASS' if not f else f'FAIL ({len(f)} findings)')
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f'support_lip_{label}.json'), 'w'), indent=1)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        for g, c in ((scale(top, 1e3, 1e3, origin=(0, 0)), '0.78'), (scale(neck, 1e3, 1e3, origin=(0, 0)), '0.45'),
                     (scale(unary_union(thin), 1e3, 1e3, origin=(0, 0)) if thin else None, 'tab:blue')):
            if g is None:
                continue
            for p in D4.pieces(g):
                ax.fill(*p.exterior.xy, color=c, lw=0)
                for h in p.interiors:
                    ax.fill(*h.xy, color='w', lw=0)
        for x in f:
            ax.plot(x['x_um'], x['y_um'], 'o', mfc='none', mec='r', ms=12, mew=1.5)
        ax.set_aspect('equal')
        ax.set_title(f'{label}: overhang support on the STL, {res["verdict"]}; largest overhang {st["max_overhang_um"]:.1f} um\n'
                     f'light = top z 29.99 um, dark = neck z 10 um, blue = neck < 19.5 um wide (top over it overhangs '
                     f'<= {st["max_tip_overhang_um"]:.1f} um); red = overhang > 10.2 um from a >= 19.5-um neck', fontsize=8)
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f'support_lip_{label}.png'), dpi=110)
    except Exception as ex:
        print('figure not written:', ex)
    print(f"{label}: overhang support check {res['verdict']}: overhanging lip {st['lip_um2']:.0f} um2, unsupported {st['unsupported_overhang_um2']:.1f} um2; "
          f"largest overhang {st['max_overhang_um']:.2f} um; neck narrower than 19.5 um: {len(thin)} pieces, {st['thin_neck_um2']:.0f} um2, top over "
          f"them overhangs <= {st['max_tip_overhang_um']:.2f} um" + ''.join(f'\n   {x}' for x in f[:30]), flush=True)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
