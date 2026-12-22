"""dr_check.py -- 8-12 um separation rule on the tape-out layout (top outlines, z = 30 um): every metal-to-metal gap at the top
surface must be at least 8 um and at most 12 um wide.  For each state the layout of build_fov.make_layout (pads, raised ground
parts, RF podiums, centre box base) is rasterised at 0.25 um; the trench (everything that is not metal) is classified by the
largest disk that fits: width < 8 um where no 8-um disk covers the point, width > 12 um where a 12-um disk fits.  Output: an
image per state with the violations highlighted (red = too narrow, orange = too wide, green = within 8..12 um), the pad
outlines, and a table of the violating trench area next to every DC pad; JSON with the numbers.
usage: python3 dr_check.py <outdir> <label>=<run>:<it> ...    e.g. dr_check.py revc_checks it0=KR2:-1 FP2_it79=FP2:79 KR2_it79=KR2:79
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CO, 'pkg'))
sys.argv.append('--ground-fill')                       # build_fov reads its flags from argv at import
import build_fov as BF, co_geom as G
from shapely import wkt as _wkt
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

PIX = 0.25e-3        # mm
LIM = 0.700          # half-size of the rasterised window (the whole 1350 um chip + margin)
W_MIN, W_MAX = 8.0, 12.0


def disk(r_px):
    y, x = np.ogrid[-r_px:r_px + 1, -r_px:r_px + 1]
    return (x * x + y * y) <= r_px * r_px


def raster(polys, n):
    """boolean mask of the union of shapely polygons on the n x n grid (pixel centres)."""
    from matplotlib.path import Path
    M = np.zeros((n, n), bool)
    xs = (np.arange(n) + 0.5) * PIX - LIM
    for p in polys:
        for g in BF.parts(p):
            b = g.bounds
            i0, i1 = max(int((b[0] + LIM) / PIX) - 1, 0), min(int((b[2] + LIM) / PIX) + 2, n)
            j0, j1 = max(int((b[1] + LIM) / PIX) - 1, 0), min(int((b[3] + LIM) / PIX) + 2, n)
            if i1 <= i0 or j1 <= j0:
                continue
            X, Y = np.meshgrid(xs[i0:i1], xs[j0:j1])
            pts = np.column_stack([X.ravel(), Y.ravel()])
            m = Path(np.asarray(g.exterior.coords)).contains_points(pts)
            for h in g.interiors:
                m &= ~Path(np.asarray(h.coords)).contains_points(pts)
            M[j0:j1, i0:i1] |= m.reshape(X.shape)
    return M


def check(label, run, it, outdir):
    zs, phi0 = G.load_rf_init(); bld = G.BladeBuilder(zs, phi0, n_u=80, n_v=40)
    d = os.path.join(CO, 'runs_anh', run)
    spec = G.PadSpec.from_npz(os.path.join(d, f'spec_gen{it}.npz')); pod = _wkt.loads(open(os.path.join(d, f'podium_it{it}.wkt')).read())
    phi = np.loadtxt(os.path.join(d, f'phi_it{it}.txt')).reshape(13, 30, 2)
    W = G.CoPadWedge(pod, spec, h_pad=0.006)
    lay, gaps, trims, gmin = BF.make_layout(bld, spec, pod, phi, W)
    n = int(round(2 * LIM / PIX))
    pads = dict(lay['pads']); grounds = {nm: t for nm, t, _ in lay['ledges']}; pods = dict(lay['pods'])
    metal = raster(list(pads.values()) + list(grounds.values()) + list(pods.values()) + [lay['cb_top']], n)
    chip = raster([box(-BF.HALF1, -BF.HALF1, BF.HALF1, BF.HALF1)], n)
    trench = chip & ~metal
    r8, r12 = int(round(W_MIN / 2 / (PIX * 1e3))), int(round(W_MAX / 2 / (PIX * 1e3)))
    def opening(mask, r):                           # disk opening via two distance transforms (exact for Euclidean disks)
        er = ndimage.distance_transform_edt(mask) > r
        return ndimage.distance_transform_edt(~er) <= r
    open8 = opening(trench, W_MIN / 2 / (PIX * 1e3))
    open12 = opening(trench, W_MAX / 2 / (PIX * 1e3))
    narrow = trench & ~open8                        # no 8-um disk covers the point
    wide = open12                                   # a 12-um disk fits
    ok = trench & ~narrow & ~wide
    # per-pad accounting: trench pixels within 15 um of the pad outline
    pad_masks = {nm: raster([p], n) for nm, p in pads.items()}
    rows = []
    for nm, pm in pad_masks.items():
        near = (ndimage.distance_transform_edt(~pm) <= 15 / (PIX * 1e3)) & trench
        rows.append(dict(pad=nm, trench_um2=float(near.sum() * (PIX * 1e3) ** 2), narrow_um2=float((near & narrow).sum() * (PIX * 1e3) ** 2),
                         wide_um2=float((near & wide).sum() * (PIX * 1e3) ** 2)))
    # pad outlines coloured by the local gap: distance from each boundary sample to the nearest OTHER metal (top outlines)
    others_all = list(pads.items()) + list(pods.items()) + [('CENTER', lay['cb_top'])] + list(grounds.items())
    segs = {}
    for nm, p in pads.items():
        other = unary_union([g for k, g in others_all if k != nm])
        ring = p.exterior; L = ring.length; ns = max(int(L / 0.5e-3), 200)
        pts = [ring.interpolate(L * k / ns) for k in range(ns + 1)]
        dist = np.array([other.distance(q) for q in pts]) * 1e3
        xy = np.array([(q.x, q.y) for q in pts]) * 1e3
        segs[nm] = (xy, dist)
    frac = {nm: dict(perimeter_um=float(pads[nm].exterior.length * 1e3), narrow_pct=float(100 * (d < W_MIN).mean()), wide_pct=float(100 * (d > W_MAX).mean()),
                     wide_12_20_pct=float(100 * ((d > W_MAX) & (d <= 20)).mean()), gap_min_um=float(d.min()), gap_max_um=float(d.max())) for nm, (xy, d) in segs.items()}
    padzone = (ndimage.distance_transform_edt(~raster(list(pads.values()), n)) <= 20 / (PIX * 1e3)) & trench
    zone = dict(trench_um2=float(padzone.sum() * (PIX * 1e3) ** 2), narrow_um2=float((padzone & narrow).sum() * (PIX * 1e3) ** 2), wide_um2=float((padzone & wide).sum() * (PIX * 1e3) ** 2))
    # pair gaps (top outlines) among pads / podiums / centre / ground
    allp = list(pads.items()) + list(pods.items()) + [('CENTER', lay['cb_top'])] + list(grounds.items())
    pair = []
    for i in range(len(allp)):
        for j in range(i + 1, len(allp)):
            g_ = allp[i][1].distance(allp[j][1]) * 1e3
            if g_ < 40:
                pair.append((allp[i][0], allp[j][0], g_))
    pair.sort(key=lambda t: t[2])
    # figure: whole chip + the central 500 um
    cmap = ListedColormap(['white', '#d9d9d9', '#2ca02c', '#d62728', '#ff7f0e'])   # off-chip, metal, ok, narrow, wide
    img = np.zeros((n, n), int); img[metal] = 1; img[ok] = 2; img[narrow] = 3; img[wide] = 4
    fig, ax = plt.subplots(1, 3, figsize=(30, 10))
    for a, lim in ((ax[0], BF.HALF1 * 1e3), (ax[1], 260)):
        a.imshow(img, origin='lower', extent=[-LIM * 1e3, LIM * 1e3, -LIM * 1e3, LIM * 1e3], cmap=cmap, vmin=0, vmax=4, interpolation='nearest')
        for nm, p in pads.items():
            a.plot(*p.exterior.xy, color='k', lw=0.6); a.plot(np.array(p.exterior.xy[0]) * 1e3, np.array(p.exterior.xy[1]) * 1e3, color='k', lw=0.6)
            c = p.representative_point(); a.text(c.x * 1e3, c.y * 1e3, nm, ha='center', va='center', fontsize=8)
        for nm, p in pods.items():
            a.plot(np.array(p.exterior.xy[0]) * 1e3, np.array(p.exterior.xy[1]) * 1e3, color='k', lw=0.4)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect('equal'); a.set_xlabel('x (um)'); a.set_ylabel('y (um)')
    ax[0].set_title(f'{label}: metal-to-metal gaps at the top surface (z = 30 um).  green = 8..12 um, RED = narrower than 8 um, ORANGE = wider than 12 um')
    ax[1].set_title('central 520 um')
    from matplotlib.collections import LineCollection
    a = ax[2]
    a.imshow(np.where(img == 1, 1, 0), origin='lower', extent=[-LIM * 1e3, LIM * 1e3, -LIM * 1e3, LIM * 1e3], cmap=ListedColormap(['white', '#e6e6e6']), vmin=0, vmax=1, interpolation='nearest')
    for nm, (xy, d) in segs.items():
        col = np.where(d < W_MIN, '#d62728', np.where(d > W_MAX, '#ff7f0e', '#2ca02c'))
        a.add_collection(LineCollection(np.stack([xy[:-1], xy[1:]], 1), colors=col[:-1], linewidths=3.5))
        c = pads[nm].representative_point(); a.text(c.x * 1e3, c.y * 1e3, f"{nm}\nnarrow {frac[nm]['narrow_pct']:.0f} %\nwide {frac[nm]['wide_pct']:.0f} %", ha='center', va='center', fontsize=9)
    a.set_xlim(-BF.HALF1 * 1e3, BF.HALF1 * 1e3); a.set_ylim(-BF.HALF1 * 1e3, BF.HALF1 * 1e3); a.set_aspect('equal'); a.set_xlabel('x (um)')
    a.set_title('DC pad outlines coloured by the gap to the nearest other metal: RED < 8 um, green 8..12 um, ORANGE > 12 um (% of the perimeter)')
    tot = dict(trench_um2=float(trench.sum() * (PIX * 1e3) ** 2), narrow_um2=float(narrow.sum() * (PIX * 1e3) ** 2), wide_um2=float(wide.sum() * (PIX * 1e3) ** 2))
    fig.suptitle(f'{label}: trench {tot["trench_um2"]/1e3:.0f}e3 um2, too narrow {tot["narrow_um2"]/1e3:.1f}e3 um2 ({100*tot["narrow_um2"]/tot["trench_um2"]:.1f} %), '
                 f'too wide {tot["wide_um2"]/1e3:.0f}e3 um2 ({100*tot["wide_um2"]/tot["trench_um2"]:.1f} %); min pair gap {gmin*1e3:.2f} um', fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f'design_rule_8_12um_{label}.png'), dpi=130); plt.close(fig)
    rec = dict(label=label, run=run, it=it, pixel_um=PIX * 1e3, rule_um=[W_MIN, W_MAX], total=tot, pad_zone_20um=zone, per_pad=rows, per_pad_perimeter=frac, pair_gaps_um=pair[:60], min_gap_um=gmin * 1e3)
    json.dump(rec, open(os.path.join(outdir, f'design_rule_8_12um_{label}.json'), 'w'), indent=1)
    print(f'{label}: trench {tot["trench_um2"]:.0f} um2, narrow {tot["narrow_um2"]:.0f} ({100*tot["narrow_um2"]/tot["trench_um2"]:.1f} %), wide {tot["wide_um2"]:.0f} ({100*tot["wide_um2"]/tot["trench_um2"]:.1f} %)')
    for r in rows:
        print(f"   {r['pad']}: trench within 15 um {r['trench_um2']:7.0f} um2, narrow {r['narrow_um2']:6.0f}, wide {r['wide_um2']:7.0f}")
    for nm, fr in frac.items():
        print(f"   {nm}: perimeter {fr['perimeter_um']:.0f} um, gap {fr['gap_min_um']:.2f}..{fr['gap_max_um']:.1f} um; narrow {fr['narrow_pct']:.1f} %, wide {fr['wide_pct']:.1f} % (12..20 um: {fr['wide_12_20_pct']:.1f} %)")
    print(f"   pad zone (trench within 20 um of a DC pad): {zone['trench_um2']:.0f} um2, narrow {zone['narrow_um2']:.0f}, wide {zone['wide_um2']:.0f}")
    print('   closest pairs:', ', '.join(f'{a}-{b} {g:.2f}' for a, b, g in pair[:8]))
    return rec


if __name__ == '__main__':
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    for arg in sys.argv[2:]:
        if arg.startswith('--'):
            continue
        label, rest = arg.split('='); run, it = rest.split(':')
        check(label, run, int(it), outdir)
