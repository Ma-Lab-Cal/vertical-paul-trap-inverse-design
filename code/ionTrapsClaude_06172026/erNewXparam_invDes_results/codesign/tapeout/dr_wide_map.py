"""dr_wide_map.py -- where a tape-out layout breaks the 12-um maximum-gap rule (2026-10-14). Same layout and raster as dr_check.py (top
outlines at z = 30 um, 0.25-um pixels, a trench point is 'too wide' where a 12-um disk that fits inside the trench covers it). The raster
flags are split into connected spots; for each spot the largest inscribed disk is found on the EXACT polygons (raster seed + Nelder-Mead),
the metal parts it touches are named, and the spots are grouped into C4 orbits. A spot violates the rule if its exact width exceeds 12 um
(the raster distance map overstates widths by up to ~0.25 um, so dr_check.py also flags junctions of 11.9 um). Output (<outdir>): an
overview of the chip (+ centre) with the orbits lettered and one zoomed panel per orbit (trench coloured by the exact local width),
wide_gaps_<label>.png / .json.
Usage (cwd = codesign): TAPEOUT_CLOSED_WKT=<closed wkt json> [TAPEOUT_CB_LIP_TRIM_UM=8.6] python3 tapeout/dr_wide_map.py <outdir> <label> <run> <it>"""
import json
import os
import string
import sys
import time

outdir, label, run, it = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.argv = [sys.argv[0], '--ground-fill', '--ground-profile']        # build_fov reads its flags from argv at import
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_fov_e2e                                                 # noqa: E402,F401  (patches build_fov.make_layout)
import dr_check as DC                                                # noqa: E402
import numpy as np                                                   # noqa: E402
from scipy import ndimage, optimize                                  # noqa: E402
import shapely                                                       # noqa: E402
from shapely.geometry import Point, box                              # noqa: E402
from shapely.ops import unary_union                                  # noqa: E402
import matplotlib                                                    # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.colors import ListedColormap, BoundaryNorm           # noqa: E402

BF, G = DC.BF, DC.G
PX = DC.PIX * 1e3                                                    # pixel (um)
LIM = DC.LIM * 1e3
W_MAX = DC.W_MAX
WIN = 24.0                                                           # half-size of a zoom panel (um)
PXF = 0.05                                                           # pixel of the exact local width maps (um)


def net_name(nm):
    if nm.startswith('GROUND'):
        return 'BASE'
    if nm == 'CENTER':
        return 'BASE (centre box)'
    return nm


def main():
    T0 = time.time()
    os.makedirs(outdir, exist_ok=True)
    zs, phi0 = G.load_rf_init()
    bld = G.BladeBuilder(zs, phi0, n_u=80, n_v=40)
    d = os.path.join(DC.CO, 'runs_anh', run)
    spec = G.PadSpec.from_npz(os.path.join(d, f'spec_gen{it}.npz'))
    pod = DC._wkt.loads(open(os.path.join(d, f'podium_it{it}.wkt')).read())
    phi = np.loadtxt(os.path.join(d, f'phi_it{it}.txt')).reshape(13, 30, 2)
    W = G.CoPadWedge(pod, spec, h_pad=0.006)
    lay, _, _, _ = BF.make_layout(bld, spec, pod, phi, W)
    pieces = list(lay['pads']) + [(nm, t) for nm, t, _ in lay['ledges']] + list(lay['pods']) + [('CENTER', lay['cb_top'])]
    n = int(round(2 * DC.LIM / DC.PIX))
    metal = DC.raster([p for _, p in pieces], n)
    chip_poly = box(-BF.HALF1, -BF.HALF1, BF.HALF1, BF.HALF1)
    trench = DC.raster([chip_poly], n) & ~metal
    D = ndimage.distance_transform_edt(trench) * PX                  # um to the nearest non-trench pixel centre

    def opening(r):                                                  # as dr_check.check: union of the r-disks that fit in the trench
        return ndimage.distance_transform_edt(~(D > r)) * PX <= r
    wide = opening(W_MAX / 2)
    print(f'[{time.time() - T0:5.0f}s] raster, distance map and 12-um opening done', flush=True)

    # exact-geometry walls: every metal part plus the chip edge
    walls = [(nm, p.buffer(0)) for nm, p in pieces]
    edge = box(-BF.HALF1 - 0.05, -BF.HALF1 - 0.05, BF.HALF1 + 0.05, BF.HALF1 + 0.05).difference(chip_poly)
    walls.append(('chip edge', edge))

    lab, nreg = ndimage.label(wide, structure=np.ones((3, 3)))
    xs = (np.arange(n) + 0.5) * PX - LIM
    regs = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == k
        Dm = np.where(m, D[sl], -1)
        j, i = np.unravel_index(np.argmax(Dm), Dm.shape)
        x0 = np.array([xs[sl[1].start + i], xs[sl[0].start + j]])
        loc = box(*(x0 - 30) * 1e-3, *(x0 + 30) * 1e-3)                    # the walls near this spot only (exact distance, fast)
        lw = [(nm, p.intersection(loc)) for nm, p in walls]
        lw = [(nm, p) for nm, p in lw if not p.is_empty]
        allw = unary_union([p for _, p in lw])

        def rad(v):
            q = Point(v[0] * 1e-3, v[1] * 1e-3)
            return 0.0 if allw.contains(q) else allw.distance(q) * 1e3
        res = optimize.minimize(lambda v: -rad(v), x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-4, initial_simplex=x0 + np.array([[0, 0], [0.4, 0], [0, 0.4]])))
        c = res.x if -res.fun >= rad(x0) else x0
        rr = rad(c)
        raw = [nm for nm, p in lw if p.distance(Point(c[0] * 1e-3, c[1] * 1e-3)) * 1e3 <= rr + 0.35]
        regs.append(dict(center_um=[float(c[0]), float(c[1])], max_width_um=float(2 * rr), area_gt12_um2=float(m.sum() * PX ** 2),
                         touches=sorted({net_name(nm) if nm != 'chip edge' else nm for nm in raw}), raw=raw))
    print(f'[{time.time() - T0:5.0f}s] {nreg} spots measured', flush=True)

    # C4 orbits: rotate every centre into the first quadrant sector (angle in [0, 90) deg) and group by position
    def canon(c):
        z = complex(*c)
        q = int(np.floor((np.angle(z) % (2 * np.pi)) / (np.pi / 2) + 1e-9)) % 4
        z = z * np.exp(-1j * np.pi / 2 * q)
        return np.array([z.real, z.imag])
    orbits = []
    for rg in regs:
        cc = canon(rg['center_um'])
        for o in orbits:
            if np.hypot(*(o['canon'] - cc)) < 3.0:
                o['members'].append(rg)
                break
        else:
            orbits.append(dict(canon=cc, members=[rg]))
    for o in orbits:
        o['max_width_um'] = max(m['max_width_um'] for m in o['members'])
        o['rep'] = min(o['members'], key=lambda m: np.angle(complex(*m['center_um'])) % (2 * np.pi))      # the copy in the first quadrant

    def exact_local(cx, cy):
        """trench and local width (diameter of the largest fitting disk covering the point, 0.25-um steps above 12 um) in a window
        around (cx, cy), from the EXACT distance to the polygons at the pixel centres (the raster distance map overstates widths by up
        to ~0.25 um), on a 0.05-um grid; crop margin 10 um > the largest disk radius, so the window itself is exact. Also the > 12 um
        area of the spot."""
        h = WIN + 10.0
        g = cx - h + (np.arange(int(2 * h / PXF)) + 0.5) * PXF
        X, Y = np.meshgrid(g, cy - cx + g)
        loc = box((cx - h - 15) * 1e-3, (cy - h - 15) * 1e-3, (cx + h + 15) * 1e-3, (cy + h + 15) * 1e-3)
        lw = unary_union([p.intersection(loc) for _, p in walls])
        shapely.prepare(lw)
        inside = shapely.contains_xy(lw, X * 1e-3, Y * 1e-3)
        Dx = np.zeros(X.shape)
        Dx[~inside] = shapely.distance(lw, shapely.points(X[~inside] * 1e-3, Y[~inside] * 1e-3)) * 1e3
        tc = ~inside
        wd = np.where(tc, W_MAX - 0.01, np.nan)
        open12 = None
        r = W_MAX / 2
        while True:
            er = Dx > r
            if not er.any():
                break
            cov = (ndimage.distance_transform_edt(~er) * PXF <= r) & tc
            if open12 is None:
                open12 = cov
            wd[cov] = 2 * r
            r += 0.125
        area = 0.0
        if open12 is not None and open12.any():
            lb, _ = ndimage.label(open12, structure=np.ones((3, 3)))
            jc, ic = int((cy - Y[0, 0]) / PXF + 0.5), int((cx - X[0, 0]) / PXF + 0.5)
            pick = lb[jc, ic]
            if pick == 0:                                            # centre pixel just outside: nearest labelled pixel
                jj, ii = np.nonzero(lb)
                q = np.argmin((jj - jc) ** 2 + (ii - ic) ** 2)
                pick = lb[jj[q], ii[q]]
            area = float((lb == pick).sum() * PXF ** 2)
        return wd, tc, [X[0, 0] - PXF / 2, X[0, -1] + PXF / 2, Y[0, 0] - PXF / 2, Y[-1, 0] + PXF / 2], area

    for o in orbits:
        o['violation'] = o['max_width_um'] > W_MAX
        o['wd'], o['tc'], o['ext'], o['area_gt12_um2'] = exact_local(*o['rep']['center_um'])
    orbits.sort(key=lambda o: (not o['violation'], -o['max_width_um']))
    for L, o in zip(string.ascii_uppercase, orbits):
        o['letter'] = L
    viol = [o for o in orbits if o['violation']]
    tot = sum(o['area_gt12_um2'] * len(o['members']) for o in viol)
    print(f'[{time.time() - T0:5.0f}s] exact local widths done', flush=True)

    def walls_txt(o):
        return ' / '.join(net_name(nm) if nm != 'chip edge' else 'chip edge' for nm in o['rep']['raw'])

    # ---------------- figure ----------------
    RED, GREY, GREEN = '#c0141c', '#7f7f7f', '#a8d8a8'
    img = np.zeros((n, n), np.uint8)
    img[metal] = 1
    img[trench] = 2
    cmap_ov = ListedColormap(['white', '#d9d9d9', GREEN])
    nz = len(orbits)
    ncol = min(3, max(nz, 1))
    nrow_z = max(int(np.ceil(nz / ncol)), 2)
    fig = plt.figure(figsize=(6.8 + 3.7 * ncol, 3.9 * nrow_z + 0.9))
    gs = fig.add_gridspec(nrow_z, 1 + ncol, width_ratios=[1.75] + [1] * ncol, wspace=0.3, hspace=0.45)
    gl = gs[:, 0].subgridspec(2, 1, height_ratios=[1.7, 1], hspace=0.18)
    ext = [-LIM, LIM, -LIM, LIM]
    CEN = 90.0
    for a, half, rmark, off in ((fig.add_subplot(gl[0]), BF.HALF1 * 1e3, 17, 34), (fig.add_subplot(gl[1]), CEN, 6.5, 13)):
        a.imshow(img, origin='lower', extent=ext, cmap=cmap_ov, vmin=0, vmax=2, interpolation='nearest')
        for nm, p in lay['pads']:
            c = p.intersection(box(-0.5, -0.5, 0.5, 0.5)).representative_point()
            if abs(c.x * 1e3) < half and abs(c.y * 1e3) < half:
                a.text(c.x * 1e3, c.y * 1e3, nm, ha='center', va='center', fontsize=7, color='0.35')
        for o in orbits:
            col = RED if o['violation'] else GREY
            for m in o['members']:
                x, y = m['center_um']
                if (half > CEN and np.hypot(x, y) < CEN) or max(abs(x), abs(y)) > half:
                    continue
                a.add_patch(plt.Circle((x, y), rmark, fill=False, color=col, lw=1.4 if o['violation'] else 0.9, ls='-' if o['violation'] else '--'))
                u = np.array([x, y]) / max(np.hypot(x, y), 1e-9)
                a.text(x + off * u[0], y + off * u[1], o['letter'], fontsize=9.5, fontweight='bold', color=col, ha='center', va='center')
        a.set_xlim(-half, half)
        a.set_ylim(-half, half)
        a.set_aspect('equal')
        a.tick_params(labelsize=7)
        a.set_ylabel('y (µm)', fontsize=8)
        if half > CEN:
            a.add_patch(plt.Rectangle((-CEN, -CEN), 2 * CEN, 2 * CEN, fill=False, ls=':', lw=0.8, color='k'))
            a.set_title(f'{label}: gaps at the top surface (z = 30 µm)\nsolid red = wider than 12 µm, dashed grey = passes (flagged '
                        'only by the raster check)', fontsize=8.5)
        else:
            a.set_title(f'centre (dotted box above)', fontsize=8.5)
            a.set_xlabel('x (µm)', fontsize=8)

    top = max(o['max_width_um'] for o in orbits) if orbits else W_MAX
    bounds = [W_MAX - 4, W_MAX] + list(np.arange(W_MAX + 0.5, top + 0.5001, 0.5))
    cols = [GREEN] + list(plt.get_cmap('YlOrRd')(np.linspace(0.3, 1.0, max(len(bounds) - 2, 1))))
    cm_w = ListedColormap(cols)
    nm_w = BoundaryNorm(bounds, cm_w.N)
    im = None
    for k, o in enumerate(orbits):
        a = fig.add_subplot(gs[k // ncol, 1 + k % ncol])
        cx, cy = o['rep']['center_um']
        a.imshow(np.where(o['tc'], 0, 1), origin='lower', extent=o['ext'], cmap=ListedColormap(['white', '#d6d6d6']), vmin=0, vmax=1,
                 interpolation='nearest')
        im = a.imshow(np.ma.masked_invalid(np.clip(o['wd'], bounds[0], bounds[-1] - 1e-6)), origin='lower', extent=o['ext'], cmap=cm_w, norm=nm_w,
                      interpolation='nearest')
        wb = box((cx - WIN) * 1e-3, (cy - WIN) * 1e-3, (cx + WIN) * 1e-3, (cy + WIN) * 1e-3)
        for nm, p in walls:
            q = p.intersection(wb)
            if q.is_empty or not BF.parts(q):            # 11/06 (E2E23 it 140): a wall that only touches the window clips to a line
                continue
            for g in BF.parts(q):
                a.plot(np.array(g.exterior.xy[0]) * 1e3, np.array(g.exterior.xy[1]) * 1e3, color='k', lw=0.6)
            big = max(BF.parts(q), key=lambda g: g.area)
            if big.area * 1e6 > 25:
                c = big.representative_point()
                a.text(c.x * 1e3, c.y * 1e3, net_name(nm) if nm != 'chip edge' else 'off chip', ha='center', va='center', fontsize=7.5,
                       bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))
        a.add_patch(plt.Circle((cx, cy), o['max_width_um'] / 2, fill=False, ls='--', lw=1.1, color='k'))
        a.set_xlim(cx - WIN, cx + WIN)
        a.set_ylim(cy - WIN, cy + WIN)
        a.set_aspect('equal')
        a.tick_params(labelsize=7)
        nm4 = len(o['members'])
        if o['violation']:
            t = (f"{o['letter']} (×{nm4}): widest {o['max_width_um']:.2f} µm, {o['area_gt12_um2']:.0f} µm² over 12 µm\n"
                 f"{walls_txt(o)} at ({cx:.0f}, {cy:.0f}) µm")
        else:
            t = (f"{o['letter']} (×{nm4}): widest {o['max_width_um']:.2f} µm, PASSES\n"
                 f"{walls_txt(o)} at ({cx:.0f}, {cy:.0f}) µm")
        a.set_title(t, fontsize=8, color=RED if o['violation'] else '0.35')
    if im is not None:
        cax = fig.add_axes([0.925, 0.3, 0.011, 0.4])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('local trench width (µm)', fontsize=8)
        cb.ax.tick_params(labelsize=7)
    nv = sum(len(o['members']) for o in viol)
    fig.suptitle(f'{label}: 12-µm maximum-gap rule. {nv} spots exceed 12 µm '
                 f"(widest {max([o['max_width_um'] for o in viol], default=0):.2f} µm, {tot:.0f} µm² in total)", fontsize=11, y=0.995)
    fig.text(0.5, 0.005, 'Widths from the exact top outlines (largest disk that fits in the trench; dashed circle in the zoom panels). Every spot is '
             'a junction where three trenches meet.', ha='center', fontsize=8)
    print(f'[{time.time() - T0:5.0f}s] zoom panels done', flush=True)
    p = os.path.join(outdir, f'wide_gaps_{label}.png')
    fig.savefig(p, dpi=170, bbox_inches='tight')
    plt.close(fig)
    rec = dict(label=label, run=run, it=it, pixel_um=PX, rule_max_um=W_MAX, closed_wkt=os.environ.get('TAPEOUT_CLOSED_WKT'),
               cb_lip_trim_um=os.environ.get('TAPEOUT_CB_LIP_TRIM_UM'), raster_wide_um2=float(wide.sum() * PX ** 2), raster_spots=nreg,
               violating_spots=nv, violating_um2=tot, max_width_um=max([o['max_width_um'] for o in orbits], default=0.0),
               orbits=[dict(letter=o['letter'], copies=len(o['members']), violation=bool(o['violation']), max_width_um=o['max_width_um'],
                            area_gt12_um2_each=o['area_gt12_um2'], rep_center_um=o['rep']['center_um'], walls=o['rep']['raw'],
                            members=o['members']) for o in orbits])
    json.dump(rec, open(os.path.join(outdir, f'wide_gaps_{label}.json'), 'w'), indent=1)
    print(f'{label}: {nv} spots wider than {W_MAX:.0f} um ({tot:.0f} um2); raster flagged {nreg} spots ({rec["raster_wide_um2"]:.0f} um2) -> {p}')
    for o in rec['orbits']:
        print(f"  {o['letter']} x{o['copies']}: {'VIOLATES' if o['violation'] else 'passes  '} widest {o['max_width_um']:.2f} um, {o['area_gt12_um2_each']:.0f} um2 "
              f"over 12 um each, at ({o['rep_center_um'][0]:.1f}, {o['rep_center_um'][1]:.1f}) um, walls {', '.join(o['walls'])}")


if __name__ == '__main__':
    main()
