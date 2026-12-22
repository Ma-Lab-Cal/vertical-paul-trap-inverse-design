"""render_e2e18.py (2026-10-24) -- slide renders of E2E18 / E2E18R iterates (and the common seed) with the project's existing 3-D renderer.

Renderer: scripts/paper_figs_e2e/render_snapshots.render (pyvista, the manuscript Fig. 3 loop snapshots; same lights / materials / net
colours as E2E16_doc/render_e2e16.py), reused unchanged by setting its module globals (OUT, VIEW, FLOOR, NETCOL, full_mesh) -- no project
file is edited.
Geometry: the loop's OWN BEM surface model of the iterate, built exactly as slides/make_e2e16_assets.mesh (the E2E16 GIF frames) does:
e2e16_driver.build_jm_jn (which e2e18_driver inherits unchanged) = flush RF pedestal with ground islands merged (kr3_driver.MERGE_ISLANDS
= True, as in every E2E8+ loop), junction16 narrowing with the module the loop ran, FastWedge, loop resolution builder_res(80, 40),
h_pad 0.006, the iterate's ion height from metrics.csv; N is checked against the N logged in metrics.csv.  No BEM solve / server.
The C4 fundamental domain is rotated to the full 1-mm cell and coloured by electrical net:
  RF +U (blades + pedestals of copies 0, 2; the RF tower also carries the TOW DC bias) gold, RF -U (copies 1, 3) purple,
  DC OUT orange, DC IN cyan, ground / centre box (BASE) light grey, trench floor (tag FLOOR, ground) dark grey so trenches show.

usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate, DISPLAY=:1):
  python3 render_e2e18.py check                      sanity check on E2E16 it 199 (reproduce snap_E2E16_it199.png + loop-mesh N check)
  python3 render_e2e18.py render <run>:<it>[:<name>] ...   -> slides/renders/<name or run_it<it>>.png (+ centre view under renders/centre/)
  python3 render_e2e18.py top <run>:<it> x0 x1 y0 y1  -> slides/renders/check/<run>_it<it>_top_<window>.png (orthographic top view, um)
  python3 render_e2e18.py sheet                      -> slides/renders/contact_sheet_2x5.png, contact_sheet_3x4.png
  python3 render_e2e18.py cert <run>:<it> [x0 x1 y0 y1 ...]  diagnostic: the CERTIFIED surface model (closure + narrowing, rebuilt by
        E2E16_doc/render_e2e16.cert_mesh, asserted triangle-identical to closed_it<it>.npz; E2E18 certifier's tiny-piece mesher patch on)
        -> check/<run>_it<it>_certified.png (slide camera) + top views of the given windows (um)"""
import csv
import json
import os
import sys
import time

import numpy as np

RES = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results'
CO = RES + '/codesign'
PF = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/scripts/paper_figs_e2e'
for p in (CO + '/e2e/kerr/trench16', CO + '/e2e/kerr', CO + '/e2e', CO + '/anh_run', CO + '/pkg', '/home/openam/Desktop/Nate/ionTrapsSurrogate',
          PF):
    if p not in sys.path:
        sys.path.insert(0, p)
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(X, 'slides', 'renders')
CHECK = os.path.join(OUT, 'check')
CENTRE = os.path.join(OUT, 'centre')
for d in (OUT, CHECK, CENTRE):
    os.makedirs(d, exist_ok=True)

import render_snapshots as RS                                             # noqa: E402  (the existing renderer)

SNAP_VIEW = dict(RS.VIEW)                                                 # Fig. 3 snapshot view (sanity check only)
SNAP_FLOOR = RS.FLOOR
NETCOL = dict(RS.NETCOL, FLOOR='#4a4a4a')                                 # RS colours + dark trench floor
# slide views (fixed for every image): whole 1-mm cell, oblique from (+x, -y), perspective, 30 deg view angle; 1600 x 1200
VIEW_CELL = dict(pos=(0.95, -1.28, 0.95), foc=(0.0, 0.0, -0.05), zoom=0.90, size=(1600, 1200))
VIEW_CENTRE = dict(pos=(0.62, -0.84, 0.56), foc=(0.0, 0.0, 0.10), zoom=0.90, size=(1600, 1200))
FLOOR_PLANE = '#4a4a4a'
LABEL = {'A': 'A: bare MS, shared frame', 'B': 'B: wrapped MS, designable wrappers', 'C': 'C: objective v4 + laser-offset patch',
         'D': 'D: bare MS, MDDH', 'E': 'E: wrapped MS, MDDH'}


def metrics_rows(run):
    return {r['it']: r for r in csv.DictReader(open(os.path.join(CO, 'runs_anh', run, 'metrics.csv')))}


def loop_mesh(run, it):
    """the loop's own BEM surface model of iterate it (= make_e2e16_assets.mesh, generalised to any E2E16+ run)."""
    import kr3_driver as K3
    import e2e16_driver as D16
    import e2e7_certify as C7
    from surrogate3d.invdes_api import FastWedge
    K3.MERGE_ISLANDS = True
    D16.JN = RS._junction_module(run, it)          # E2E16 it <= 139: the pre-shave junction16 backup the loop ran; otherwise the current one
    rows = metrics_rows(run)
    r = rows[str(it)]
    C7.AD.set_ion_height(float(r['z_ion_um']) * 1e-3)
    phi, spec, pod = C7.EB.load_state(os.path.join(CO, 'runs_anh', run), it)
    W = FastWedge(pod, spec, h_pad=0.006)
    t0 = time.time()
    jm = D16.build_jm_jn(W, C7.SD.builder_res(80, 40), phi, pod, 0.006)
    n0 = int(float(r['N']))
    info = dict(run=run, it=it, z_ion_um=float(r['z_ion_um']), N=int(jm.N), N_logged=n0, dN_pct=100 * (jm.N - n0) / n0,
                fill_um2=float(jm.podium_fill_um2), fill_logged_um2=float(r.get('podium_fill_um2') or 'nan'),
                junction=dict((k, v) for k, v in getattr(jm, 'junction', {}).items() if k in ('n_sector', 'max_disk_um', 'all_ok')),
                t_build_s=round(time.time() - t0, 1), tags=sorted(set(map(str, jm.tag))))
    print(f"  {run} it {it}: loop mesh N {jm.N} (logged {n0}, {info['dN_pct']:+.2f} %), pedestal fill {info['fill_um2']:.1f} um2 "
          f"(logged {info['fill_logged_um2']:.1f}), ion height {info['z_ion_um']:.1f} um, {info['t_build_s']} s", flush=True)
    return jm, info


def nets_of(jm, floor_sep=True):
    """C4 copies coloured by net (render_snapshots.full_mesh classification; trench floor split off when floor_sep)."""
    T, fam, tag = np.asarray(jm.tris, float), np.asarray(jm.family), np.asarray(jm.tag).astype(str)
    nets = {k: [] for k in NETCOL}
    for q in range(4):
        c, s = np.cos(np.pi / 2 * q), np.sin(np.pi / 2 * q)
        Tq = T @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        for f, nm in enumerate(('OUT', 'IN', 'PIL', 'GND')):
            sel = fam == f
            if nm == 'PIL':
                nets['RFA' if q % 2 == 0 else 'RFB'].append(Tq[sel])
            elif nm == 'GND':
                fl = sel & (tag == 'FLOOR') if floor_sep else np.zeros_like(sel)
                nets['BASE'].append(Tq[sel & ~fl])
                nets['FLOOR'].append(Tq[fl])
            else:
                nets[nm].append(Tq[sel])
    return {k: np.concatenate(v) for k, v in nets.items() if v and sum(len(x) for x in v)}


def rs_render(nets, path, view, floor):
    """render_snapshots.render, unchanged, on the given nets / view (its globals set for the call)."""
    saved = (RS.OUT, RS.VIEW, RS.FLOOR, RS.NETCOL, RS.full_mesh, os.environ.get('SNAP_TAG'))
    RS.OUT, RS.VIEW, RS.FLOOR, RS.NETCOL = os.path.dirname(path), view, floor, NETCOL
    RS.full_mesh = lambda run, it: nets
    os.environ['SNAP_TAG'] = '_tmp_render_e2e18'
    try:
        RS.render('X', 0)
        os.replace(os.path.join(os.path.dirname(path), 'snap_X_it0_tmp_render_e2e18.png'), path)
    finally:
        RS.OUT, RS.VIEW, RS.FLOOR, RS.NETCOL, RS.full_mesh = saved[:5]
        if saved[5] is None:
            os.environ.pop('SNAP_TAG', None)
        else:
            os.environ['SNAP_TAG'] = saved[5]
    print('  ->', path, flush=True)


def top_render(nets, path, win_um, px=1400):
    """orthographic top view of a window (um), same lights / colours (render_snapshots material), for locating features."""
    import pyvista as pv
    x0, x1, y0, y1 = [v * 1e-3 for v in win_um]
    w, h = x1 - x0, y1 - y0
    size = (px, int(round(px * h / w)))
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
        m = m.compute_normals(feature_angle=35, split_vertices=True, auto_orient_normals=False, consistent_normals=False)
        pl.add_mesh(m, color=NETCOL[net], smooth_shading=True, specular=0.10, specular_power=25, diffuse=0.88, ambient=0.20)
    pl.add_mesh(pv.Plane(center=(0, 0, -2e-4), direction=(0, 0, 1), i_size=0.999, j_size=0.999), color=FLOOR_PLANE, diffuse=0.85,
                ambient=0.25, specular=0.0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pl.camera_position = [(cx, cy, 1.0), (cx, cy, 0.0), (0, 1, 0)]
    pl.enable_parallel_projection()
    pl.camera.parallel_scale = h / 2
    pl.render()
    pl.screenshot(path)
    pl.close()
    print('  ->', path, flush=True)


def parse(a):
    p = a.split(':')
    run, it = p[0], int(p[1])
    return run, it, (p[2] if len(p) > 2 else f'{run}_it{it}')


def cmd_check():
    """1. render_snapshots.render on its own geometry (render_snapshots.full_mesh) for E2E16 it 199, compared with the stored
    snap_E2E16_it199.png;  2. the loop mesh (build_jm_jn) of E2E16 it 199: N vs metrics.csv, rendered in the slide style."""
    from PIL import Image
    ref = os.path.join(PF, 'out', 'snap_E2E16_it199.png')
    rep = os.path.join(CHECK, 'snap_E2E16_it199_repro.png')
    saved = RS.NETCOL
    try:                                              # exactly the Fig. 3 settings (BASE incl. floor in light grey, light floor plane)
        RS.OUT = CHECK
        os.environ['SNAP_TAG'] = '_repro'
        RS.render('E2E16', 199)
    finally:
        RS.OUT = os.path.join(PF, 'out')
        os.environ.pop('SNAP_TAG', None)
        RS.NETCOL = saved
    a = np.asarray(Image.open(ref).convert('RGB'), float)
    b = np.asarray(Image.open(rep).convert('RGB'), float)
    res = dict(ref=ref, repro=rep, same_shape=a.shape == b.shape)
    if a.shape == b.shape:
        d = np.abs(a - b).max(axis=2)
        res.update(max_abs_diff=float(d.max()), frac_px_diff_gt8=float((d > 8).mean()), mean_abs_diff=float(d.mean()))
    print('  check 1 (renderer reproduces stored Fig. 3 snapshot):', res, flush=True)
    jm, info = loop_mesh('E2E16', 199)
    res['loop_mesh'] = info
    nets_l = nets_of(jm)
    rs_render(nets_l, os.path.join(CHECK, 'E2E16_it199_slideview.png'), VIEW_CELL, FLOOR_PLANE)
    rs_render(nets_l, os.path.join(CHECK, 'E2E16_it199_snapview_loopmesh.png'), SNAP_VIEW, SNAP_FLOOR)
    json.dump(res, open(os.path.join(CHECK, 'check_E2E16_it199.json'), 'w'), indent=1, default=str)


def cmd_render(args):
    log = []
    for a in args:
        run, it, name = parse(a)
        jm, info = loop_mesh(run, it)
        nets = nets_of(jm)
        np.savez_compressed(os.path.join(CHECK, f'nets_{name}.npz'), **nets)
        rs_render(nets, os.path.join(OUT, f'{name}.png'), VIEW_CELL, FLOOR_PLANE)
        rs_render(nets, os.path.join(CENTRE, f'{name}_centre.png'), VIEW_CENTRE, FLOOR_PLANE)
        info.update(name=name, png=os.path.join(OUT, f'{name}.png'))
        log.append(info)
        json.dump(info, open(os.path.join(CHECK, f'mesh_{name}.json'), 'w'), indent=1, default=str)


def cmd_top(args):
    run, it, name = parse(args[0])
    win = [float(v) for v in args[1:5]]
    npz = os.path.join(CHECK, f'nets_{name}.npz')
    if os.path.exists(npz):
        z = np.load(npz)
        nets = {k: z[k] for k in z.files}
    else:
        nets = nets_of(loop_mesh(run, it)[0])
    tag = '_'.join(f'{v:g}' for v in win)
    top_render(nets, os.path.join(CHECK, f'{name}_top_{tag}.png'), win)


def nets_by_tag(jm):
    """render_e2e16.nets_of classification (tags; works for the certification 'overhang' variant) with the trench floor split off."""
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
            elif tg == 'FLOOR':
                nets['FLOOR'].append(sel)
            else:
                nets['BASE'].append(sel)
    return {k: np.concatenate(v) for k, v in nets.items() if v}


def cmd_cert(args):
    run, it, name = parse(args[0])
    import mesher_tiny_accept                         # the E2E18 certifier runs with --accept-tiny-overrefined
    mesher_tiny_accept.install()
    sys.path.insert(0, RES + '/e2e_fidelity/E2E16_doc')
    import render_e2e16 as R16
    jm, _ = R16.cert_mesh(run, it)                    # asserts: closure == stored closed_it<it>.wkt.json, mesh == closed_it<it>.npz
    nets = nets_by_tag(jm)
    np.savez_compressed(os.path.join(CHECK, f'nets_{name}_certified.npz'), **nets)
    rs_render(nets, os.path.join(CHECK, f'{name}_certified.png'), VIEW_CELL, FLOOR_PLANE)
    w = [float(v) for v in args[1:]]
    for k in range(0, len(w) - 3, 4):
        tag = '_'.join(f'{v:g}' for v in w[k:k + 4])
        top_render(nets, os.path.join(CHECK, f'{name}_certified_top_{tag}.png'), w[k:k + 4])


def cmd_sheet():
    from PIL import Image, ImageDraw, ImageFont
    fb = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', s)
    fn = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
    z = {}
    for f in os.listdir(CHECK):
        if f.startswith('mesh_') and f.endswith('.json'):
            j = json.load(open(os.path.join(CHECK, f)))
            z[j['name']] = j['z_ion_um']
    W, H, HD = 800, 600, 92                                   # tile (half-size render) + label band

    def tile(name, title, sub):
        im = Image.open(os.path.join(OUT, name + '.png')).convert('RGB').resize((W, H), Image.LANCZOS)
        t = Image.new('RGB', (W, H + HD), 'white')
        t.paste(im, (0, HD))
        d = ImageDraw.Draw(t)
        d.text((16, 8), title, fill=(0, 0, 0), font=fb(34))
        d.text((16, 52), sub + (f'   ion height {z[name]:.0f} um' if name in z else ''), fill=(60, 60, 60), font=fn(24))
        return t

    def legend():
        t = Image.new('RGB', (W, H + HD), 'white')
        d = ImageDraw.Draw(t)
        d.text((30, 40), 'Electrode nets', fill=(0, 0, 0), font=fb(34))
        items = [('RFA', 'RF +U blades / pedestals (+ tower DC)'), ('RFB', 'RF -U blades / pedestals (+ tower DC)'), ('OUT', 'DC OUT pads'),
                 ('IN', 'DC IN pads'), ('BASE', 'ground + centre box'), ('FLOOR', 'trench floor (ground)')]
        for k, (net, lab) in enumerate(items):
            y = 120 + 62 * k
            d.rectangle([30, y, 80, y + 40], fill=NETCOL[net], outline=(0, 0, 0))
            d.text((100, y + 4), lab, fill=(0, 0, 0), font=fn(28))
        d.text((30, 520), 'loop BEM surface model (build_jm_jn), full', fill=(70, 70, 70), font=fn(22))
        d.text((30, 552), '1-mm cell; same camera for every tile', fill=(70, 70, 70), font=fn(22))
        return t

    tiles12 = [tile(f'E2E18-{c}_it199', f'E2E18-{c}  it 199', LABEL[c].split(': ')[1] + ', 12 K') for c in 'ABCDE']
    tilesRT = [tile(f'E2E18R-{c}_it199', f'E2E18R-{c}  it 199', LABEL[c].split(': ')[1] + ', RT') for c in 'ABCDE']
    seed = tile('seed_it-1', 'Seed  (it -1, all runs)', 'common CAD seed')
    g = 12

    def grid(rows, path, title):
        nr, nc = len(rows), max(len(r) for r in rows)
        top = 80
        cv = Image.new('RGB', (nc * W + (nc + 1) * g, top + nr * (H + HD) + (nr + 1) * g), 'white')
        d = ImageDraw.Draw(cv)
        d.text((g + 8, 18), title, fill=(0, 0, 0), font=fb(40))
        for i, r in enumerate(rows):
            for j, t in enumerate(r):
                if t is not None:
                    cv.paste(t, (g + j * (W + g), top + g + i * (H + HD + g)))
        cv.save(path)
        print('  ->', path, cv.size, flush=True)

    grid([tiles12, tilesRT], os.path.join(OUT, 'contact_sheet_2x5.png'),
         'E2E18 campaigns A-E, final designs (it 199): top row 12 K, bottom row room temperature')
    grid([[seed, tiles12[0], tilesRT[0], legend()], [tiles12[1], tilesRT[1], tiles12[2], tilesRT[2]],
          [tiles12[3], tilesRT[3], tiles12[4], tilesRT[4]]], os.path.join(OUT, 'contact_sheet_3x4.png'),
         'E2E18 campaigns A-E: seed and final designs (it 199), 12 K and room temperature')


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'check':
        cmd_check()
    elif c == 'render':
        cmd_render(sys.argv[2:])
    elif c == 'top':
        cmd_top(sys.argv[2:])
    elif c == 'sheet':
        cmd_sheet()
    elif c == 'cert':
        cmd_cert(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
