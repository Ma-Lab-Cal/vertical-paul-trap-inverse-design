"""render_e2e16.py (2026-10-17) -- renders of the CERTIFIED E2E16 / E2E16R geometry (narrowed, gap-closed) + a gap-width map.

1. 3-D: the certification surface model rebuilt from closed_it<it>.wkt.json (narrowed pads / pedestal / ground, 'overhang' variant,
   certification resolution, the iterate's ion height) under the E2E16 certification conventions (pitfix, flush pedestal, junction16
   ground override), asserted triangle-identical to the certified closed_it<it>.npz; C4 copies, coloured by net (RF +U gold, RF -U purple,
   OUT orange, IN cyan, BASE = ground + centre box grey); dark floor so trenches show.  Views: oblique whole cell, oblique centre, top centre.
2. 2-D gap map from the same polygons (full precision WKT): every metal body (4 x OUT, IN, RF pedestal, centre box, ground pieces) and the
   bare floor between them.  Colour = local gap between the two nearest DISTINCT bodies (d1 + d2 from per-body distance transforms, 0.25 um
   pixels; exact on the segment joining nearest points).  Exact minimum gaps from shapely distances for every pair of bodies within 20 um.
   Centre-box neighbours: 3-D clearance to the box's frustum flank ~ top-outline gap - 1.33 um (handoff rule).
usage (cwd ionTrapsSurrogate): DISPLAY=:1 python3 render_e2e16.py E2E16:139 E2E16R:134  -> renders/<run>_it<it>_*.png, renders/gaps_<run>.json"""
import json
import os
import sys

import numpy as np

CO = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign'
for p in (CO + '/e2e/kerr/trench16', CO + '/e2e/kerr/drc15', CO + '/e2e/kerr/drc14', CO + '/e2e/kerr', CO + '/e2e', CO + '/anh_run',
          CO + '/pkg', '/home/openam/Desktop/Nate/ionTrapsSurrogate'):
    sys.path.insert(0, p)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'renders')
os.makedirs(OUT, exist_ok=True)
NETCOL = dict(RFA='#d9a521', RFB='#8e6bbf', OUT='#f28e2b', IN='#3fbfcf', BASE='#c4c4c4')
FLOOR = '#3c3c3c'
LABEL = {'E2E16': 'E2E16 (12 K design)', 'E2E16R': 'E2E16R (room-temperature design)'}
CB_FLANK = 1.33e-3                     # 3-D clearance to the centre-box frustum flank = top-outline gap - 1.33 um


def rot(g, q):
    from shapely.affinity import rotate
    return rotate(g, 90 * q, origin=(0, 0))


def load_closed(run, it):
    from shapely import wkt
    d = json.load(open(f'{CO}/runs_anh/{run}/closed_it{it}.wkt.json'))
    return {k: wkt.loads(d[k]) for k in ('cap_OUT', 'cap_IN', 'pod', 'gnd_full')}, d


# ------------------------------------------------------------------------------------------------ 1. certified surface model
def cert_mesh(run, it):
    import pitfix
    import e2e7_certify as C7
    import fabclose as FC
    import junction16 as JN
    pitfix.install()
    FC.use_flush_convention()
    JN.use_narrow_convention(log=lambda *a, **k: None)
    zf = np.load(f'{CO}/runs_anh/{run}/closed_it{it}.npz')
    C7.AD.set_ion_height(float(zf['z_ion']))
    geo, _ = load_closed(run, it)
    phi, spec, pod = C7.EB.load_state(os.path.join(CO, 'runs_anh', run), it)
    W = C7.G.CoPadWedge(pod, spec, h_pad=C7.GV.H)                # exactly the e2e7_certify front end (meshing the stored WKT alone
    cl = C7.GC.close_gaps(W, pod)                               # gave 42613 vs 42590 tris: close_gaps also prepares W)
    for k in ('cap_OUT', 'cap_IN', 'pod', 'gnd_full'):
        dA = cl[k].symmetric_difference(geo[k]).area * 1e6
        print(f'   closure {k}: differs from the stored closed_it{it}.wkt.json by {dA:.2e} um2', flush=True)
        assert dA < 1e-3, f'closure {k} differs from the stored certified geometry'
    W.cap['OUT'], W.cap['IN'] = cl['cap_OUT'], cl['cap_IN']
    jm, _ = C7.GV.build_variant(W, C7.SD.builder_res(104, 60), phi, cl['pod'], 'overhang')
    t, t_ref = np.asarray(jm.tris), np.asarray(zf['tris'])
    same = t.shape == t_ref.shape and float(np.abs(t - t_ref).max()) < 1e-9
    print(f'{run} it {it}: rebuilt certification mesh {len(t)} tris, certified npz {len(t_ref)} tris, identical: {same}', flush=True)
    assert same, 'rebuilt mesh differs from the certified closed_it npz'
    return jm, W


def nets_of(jm):
    T, tags = np.asarray(jm.tris, float), np.asarray(jm.tag).astype(str)
    nets = {k: [] for k in NETCOL}
    for q in range(4):
        c, s = np.cos(np.pi / 2 * q), np.sin(np.pi / 2 * q)
        Tq = T @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        for tg in np.unique(tags):
            sel = Tq[tags == tg]
            if tg.startswith(('BLADE', 'CAP', 'STRIP', 'POD')):
                nets['RFA' if q % 2 == 0 else 'RFB'].append(sel)
            elif tg.startswith('OUT'):
                nets['OUT'].append(sel)
            elif tg.startswith('IN'):
                nets['IN'].append(sel)
            else:
                nets['BASE'].append(sel)
    return {k: np.concatenate(v) for k, v in nets.items() if v}, sorted(set(tags))


def render3d(nets, path, pos, foc, zoom=1.0, size=(1400, 1200), parallel=False, scale=None, zclip=None):
    import pyvista as pv
    pl = pv.Plotter(off_screen=True, window_size=size, lighting='none')
    pl.set_background('white')
    for L in (pv.Light(position=(-1.5, -2.0, 2.5), focal_point=(0, 0, 0.1), color='white', intensity=0.70, light_type='scene light'),
              pv.Light(position=(2.5, -1.0, 1.2), focal_point=(0, 0, 0.1), color=(0.95, 0.96, 1.0), intensity=0.42, light_type='scene light'),
              pv.Light(position=(0.5, 2.5, 1.5), focal_point=(0, 0, 0.1), color='white', intensity=0.30, light_type='scene light'),
              pv.Light(light_type='headlight', intensity=0.30)):
        pl.add_light(L)
    for net, T in nets.items():
        pts = T.reshape(-1, 3)
        faces = np.hstack([np.full((len(T), 1), 3), np.arange(3 * len(T)).reshape(-1, 3)]).ravel()
        m = pv.PolyData(pts, faces).clean(tolerance=1e-7)
        if zclip is not None:                                   # cutaway: blades cut at z = zclip (open shells)
            m = m.clip(normal='z', origin=(0, 0, zclip), invert=True)
        m = m.compute_normals(feature_angle=35, split_vertices=True, auto_orient_normals=False, consistent_normals=False)
        pl.add_mesh(m, color=NETCOL[net], smooth_shading=True, specular=0.10, specular_power=25, diffuse=0.88, ambient=0.20)
    pl.add_mesh(pv.Plane(center=(0, 0, -2e-4), direction=(0, 0, 1), i_size=0.999, j_size=0.999), color=FLOOR, diffuse=0.85, ambient=0.25,
                specular=0.0)
    pl.camera_position = [pos, foc, (0, 1, 0) if parallel else (0, 0, 1)]
    if parallel:
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = scale
    else:
        pl.camera.view_angle = 30
        pl.camera.zoom(zoom)
    pl.render()
    pl.screenshot(path)
    pl.close()
    print('wrote', path, flush=True)


# ------------------------------------------------------------------------------------------------ 2. gap map (2-D, exact polygons)
def bodies(run, it, spec):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    geo, _ = load_closed(run, it)
    B = []
    for q in range(4):
        B += [(f'OUT{q}', 'OUT', rot(geo['cap_OUT'], q)), (f'IN{q}', 'IN', rot(geo['cap_IN'], q)),
              (f'RF{q}', 'RFA' if q % 2 == 0 else 'RFB', rot(geo['pod'], q))]
    g = geo['gnd_full']
    cb_q = Polygon(np.vstack([[0, 0], spec.cb_top])).buffer(0)
    cb = unary_union([rot(cb_q, q) for q in range(4)]).buffer(0)
    B.append(('CB', 'BASE', cb))                     # the centre box is not part of gnd_full (checked: no ground piece touches it)
    for k, p in enumerate(sorted(getattr(g, 'geoms', [g]), key=lambda p: -p.area)):
        B.append((f'GND{k}', 'BASE', p))
    return B, cb


def exact_gaps(B, cb):
    from shapely.ops import nearest_points
    rows = []
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            a, b = B[i][2], B[j][2]
            ax0, ay0, ax1, ay1 = a.bounds
            bx0, by0, bx1, by1 = b.bounds
            if max(bx0 - ax1, ax0 - bx1, by0 - ay1, ay0 - by1) > 20e-3:
                continue
            d = a.distance(b)
            if d > 20e-3:
                continue
            pa, pb = nearest_points(a, b)
            rows.append(dict(a=B[i][0], b=B[j][0], gap_um=d * 1e3, at_um=[round((pa.x + pb.x) / 2 * 1e3, 2), round((pa.y + pb.y) / 2 * 1e3, 2)],
                             cb=('CB' in (B[i][0], B[j][0]))))
    for r in rows:
        if r['cb']:
            r['gap3d_cb_flank_um'] = r['gap_um'] - CB_FLANK * 1e3
    return sorted(rows, key=lambda r: r['gap_um'])


def gap_raster(B, half=0.5, pix=0.25e-3, win=None):
    """per-pixel d1 + d2 (distances to the two nearest distinct bodies) on the bare floor; NaN on metal."""
    from scipy import ndimage
    from shapely import contains_xy
    x0, x1, y0, y1 = win if win else (-half, half, -half, half)
    xs = np.arange(x0 + pix / 2, x1, pix)
    ys = np.arange(y0 + pix / 2, y1, pix)
    X, Y = np.meshgrid(xs, ys)
    lab = np.zeros(X.shape, np.int16)
    for k, (_, _, g) in enumerate(B):
        bx0, by0, bx1, by1 = g.bounds
        if bx1 < x0 - 0.03 or bx0 > x1 + 0.03 or by1 < y0 - 0.03 or by0 > y1 + 0.03:
            continue
        ix = (xs > bx0 - pix) & (xs < bx1 + pix)
        iy = (ys > by0 - pix) & (ys < by1 + pix)
        sub = contains_xy(g, X[np.ix_(iy, ix)], Y[np.ix_(iy, ix)])
        blk = lab[np.ix_(iy, ix)]
        blk[sub] = k + 1
        lab[np.ix_(iy, ix)] = blk
    d1 = np.full(X.shape, np.inf)
    d2 = np.full(X.shape, np.inf)
    for k in np.unique(lab[lab > 0]):
        dk = ndimage.distance_transform_edt(lab != k) * pix
        m = dk < d1
        d2 = np.where(m, d1, np.minimum(d2, dk))
        d1 = np.where(m, dk, d1)
    gap = np.where(lab == 0, d1 + d2 + pix, np.nan)       # + pix: pixel-centre distances measure floor-to-floor, add one pixel
    return xs, ys, lab, gap


def gap_figure(run, it, B, rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    fine = list(np.round(np.arange(8.0, 13.001, 0.1), 2))     # 8-13 um: near-continuous viridis (8 yellow -> 13 dark blue)
    bins = [0, 5] + fine + [1e9]
    cols = ['#d7191c', '#ff00ff'] + [matplotlib.colors.to_hex(c) for c in plt.cm.viridis_r(np.linspace(0, 1, len(fine) - 1))] + ['#000000']
    cmap, norm = ListedColormap(cols), BoundaryNorm(bins, len(cols))
    metalcol = dict(OUT='#f6c08f', IN='#9fdbe2', RFA='#ead08a', RFB='#c3b2dc', BASE='#dcdcdc')
    fig, axs = plt.subplots(1, 2, figsize=(19, 9.6), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, win, pix in ((axs[0], None, 0.25e-3), (axs[1], (-0.16, 0.16, -0.16, 0.16), 0.1e-3)):
        xs, ys, lab, gap = gap_raster(B, pix=pix, win=win and (win[0] - 0.025, win[1] + 0.025, win[2] - 0.025, win[3] + 0.025))
        rgb = np.ones(lab.shape + (3,))
        for k, (_, net, _) in enumerate(B):
            c = matplotlib.colors.to_rgb(metalcol[net])
            rgb[lab == k + 1] = c
        ext = [xs[0] * 1e3, xs[-1] * 1e3, ys[0] * 1e3, ys[-1] * 1e3]
        ax.imshow(rgb, origin='lower', extent=ext, interpolation='nearest')
        g = np.ma.masked_invalid(np.minimum(gap * 1e3, 1e8))
        im = ax.imshow(g, origin='lower', extent=ext, cmap=cmap, norm=norm, interpolation='nearest')
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        lim = 0.16 if win else 0.5
        ax.set_xlim(-lim * 1e3, lim * 1e3)
        ax.set_ylim(-lim * 1e3, lim * 1e3)
        shown = [r for r in rows if abs(r['at_um'][0]) < lim * 1e3 and abs(r['at_um'][1]) < lim * 1e3]
        top = shown[:8] if win else shown[:4]
        for r in top:
            ax.plot(*r['at_um'], 'o', mfc='none', mec='k', ms=14 if win else 10, mew=1.6)
            ax.annotate(f"{r['gap_um']:.2f}", r['at_um'], xytext=(8, 8), textcoords='offset points', fontsize=10, weight='bold',
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
        ax.set_title(('whole 1-mm cell' if not win else 'centre (320 um)') + ' : colour = local gap between the two nearest conductors',
                     fontsize=11)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01, ticks=[0, 5, 8, 9, 10, 11, 12, 13])
    cb.set_label('gap (um): red < 5 (fab limit), magenta 5-8, black > 13')
    mn = rows[0]
    fig.suptitle(f"{LABEL.get(run, run)} it {it}, certified (narrowed) geometry : minimum gap {mn['gap_um']:.2f} um ({mn['a']} / {mn['b']}), "
                 f"circles = closest pairs (exact, um)", fontsize=13)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path, flush=True)


def main():
    import matplotlib
    matplotlib.use('Agg')
    from PIL import Image, ImageDraw, ImageFont
    todo = [a.split(':') for a in sys.argv[1:] if ':' in a]
    for run, it in todo:
        it = int(it)
        base = os.path.join(OUT, f'{run}_it{it}')
        cache = base + '_nets_verified.npz'                    # nets of the mesh that passed the identity check
        if os.path.exists(cache) and not os.environ.get('RENDER_REBUILD'):
            import e2e7_certify as C7
            z = np.load(cache)
            nets = {k: z[k] for k in z.files}
            W = C7.G.CoPadWedge(*C7.EB.load_state(os.path.join(CO, 'runs_anh', run), it)[2:0:-1], h_pad=C7.GV.H)
            print(f'{run}: verified nets from {cache}', flush=True)
        else:
            jm, W = cert_mesh(run, it)
            nets, tags = nets_of(jm)
            np.savez_compressed(cache, **nets)
            print(f'{run}: tags {tags}', flush=True)
        render3d(nets, base + '_3d_cell.png', (0.95, -1.28, 0.95), (0.0, 0.0, 0.03), zoom=0.82)
        render3d(nets, base + '_3d_blades.png', (0.62, -0.84, 0.56), (0.0, 0.0, 0.10), zoom=1.05)
        render3d(nets, base + '_3d_centre_cut.png', (0.20, -0.27, 0.32), (0.0, 0.0, 0.0), zclip=0.06)
        render3d(nets, base + '_top_centre.png', (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), size=(1200, 1200), parallel=True, scale=0.16)
        B, cb = bodies(run, it, W.spec)
        rows = exact_gaps(B, cb)
        gap_figure(run, it, B, rows, base + '_gapmap.png')
        mn = rows[0]
        cbr = [r for r in rows if r['cb']]
        rep = dict(run=run, it=it, n_bodies=len(B), min_gap_um=mn['gap_um'], min_pair=[mn['a'], mn['b']], min_at_um=mn['at_um'],
                   n_pairs_lt5=sum(r['gap_um'] < 5 for r in rows), n_pairs_lt8=sum(r['gap_um'] < 8 for r in rows),
                   cb_min_top_um=min((r['gap_um'] for r in cbr), default=None),
                   cb_min_3d_flank_um=min((r['gap3d_cb_flank_um'] for r in cbr), default=None), pairs=rows[:40])
        json.dump(rep, open(os.path.join(OUT, f'gaps_{run}.json'), 'w'), indent=1)
        print(f"{run}: min gap {mn['gap_um']:.3f} um ({mn['a']}/{mn['b']} at {mn['at_um']}); pairs < 5 um {rep['n_pairs_lt5']}, < 8 um "
              f"{rep['n_pairs_lt8']}; centre box: top {rep['cb_min_top_um']:.2f} um -> flank ~{rep['cb_min_3d_flank_um']:.2f} um", flush=True)
        for r in rows[:12]:
            print(f"   {r['a']:>6s} / {r['b']:<6s} {r['gap_um']:6.2f} um at {r['at_um']}", flush=True)
        # composite: whole-cell oblique + centre oblique + top centre
        ims = [Image.open(base + s) for s in ('_3d_cell.png', '_3d_blades.png', '_3d_centre_cut.png', '_top_centre.png')]
        h = 900
        ims = [im.convert('RGB').resize((int(im.width * h / im.height), h)) for im in ims]
        canvas = Image.new('RGB', (sum(im.width for im in ims) + 20 * (len(ims) - 1), h + 70), 'white')
        x = 0
        for im in ims:
            canvas.paste(im, (x, 70))
            x += im.width + 20
        d = ImageDraw.Draw(canvas)
        fb = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
        fn = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
        d.text((20, 12), f'{LABEL.get(run, run)}  it {it}: certified geometry (narrowed junctions, gaps closed)', fill=(0, 0, 0), font=fb)
        x = 0
        for im, lab in zip(ims, ('whole 1-mm cell', 'centre', 'centre, blades cut at 60 um', 'top view, central 320 um')):
            d.text((x + 14, 78), lab, fill=(0, 0, 0), font=fn)
            x += im.width + 20
        canvas.save(base + '_renders.png')
        print('wrote', base + '_renders.png', flush=True)


if __name__ == '__main__':
    main()
