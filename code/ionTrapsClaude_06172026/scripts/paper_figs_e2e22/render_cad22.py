"""render_cad22.py -- CAD renders with one cardinal axis horizontal on the page (2026-11-13, user request).

  concept   starting trap, whole chip, coloured by net, camera in the y-z plane (x horizontal) -> out/cad/seed_concept.png + .json
            (label anchors projected to pixels); geometry = paper_figs_kr3 nets_seed (tape-out STEP), renderer as render_nets.py
  snaps     loop iterates (it -1 seed, E2E22 / E2E22R it 199): orthographic top-down view of the whole 1-mm cell and a 3-D view of the
            trap region from -y (x horizontal) -> out/snap2/<run>_it<it>_{top,zoom}.png  (render_e2e18 renderer, unchanged)
  sem       SEM-style placeholders (render_sem.py) at azimuth -90 deg (viewed from -y, x horizontal) -> out/sem/<design>_<view>.png
usage: DISPLAY=:1 python3 render_cad22.py concept|snaps|sem   (snaps: cwd /home/openam/Desktop/Nate/ionTrapsSurrogate)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026'


def concept():
    sys.path.insert(0, R + '/scripts/paper_figs_kr3')
    import pyvista as pv
    import render_nets as RN
    v = dict(pos=(0.0, -2.55, 1.90), foc=(0.0, 0.0, 0.03), zoom=1.0, size=(2800, 2100))
    M = RN.load('seed')
    pl = RN.plotter(v['size'])
    for net, m in M.items():
        pl.add_mesh(m, color=RN.NETCOL[net], smooth_shading=True, specular=0.10, specular_power=25, diffuse=0.88, ambient=0.18)
    # 11/17 (user): raised ground extended to the chip edge in the corner wedges (gnd_fill22.py; render only, print files unchanged)
    fill = pv.read(f'{HERE}/out/cad/gnd_fill_seed.vtp').compute_normals(feature_angle=RN.FA, split_vertices=True, consistent_normals=True,
                                                                         auto_orient_normals=True)
    pl.add_mesh(fill, color=RN.NETCOL['GND'], smooth_shading=True, specular=0.10, specular_power=25, diffuse=0.88, ambient=0.18)
    pl.add_mesh(pv.Sphere(radius=0.010, center=(0, 0, RN.Z_ION), theta_resolution=48, phi_resolution=48), color=(0.85, 0.10, 0.10),
                smooth_shading=True, specular=0.3, ambient=0.35)
    pl.camera_position = [v['pos'], v['foc'], (0, 0, 1)]
    pl.camera.view_angle = 30
    pl.camera.zoom(v['zoom'])
    try:
        pl.enable_ssao(radius=0.015, bias=0.002, kernel_size=64, blur=True)
    except Exception as ex:
        print('ssao unavailable', ex)
    out = f'{HERE}/out/cad/seed_concept.png'
    pl.render()
    pl.screenshot(out)
    ren, (W, H) = pl.renderer, v['size']
    A = RN.anchors('seed')
    cam = np.array(v['pos'])
    for net in ('RFA', 'RFB'):
        X = np.asarray(M[net].points)
        sel = X[(X[:, 2] > 0.16) & (X[:, 2] < 0.22)]
        A[net] = tuple(sel[np.argmin(np.linalg.norm(sel - cam, axis=1))])
    pts = {}
    for k, (x, y, z) in A.items():
        ren.SetWorldPoint(float(x), float(y), float(z), 1.0)
        ren.WorldToDisplay()
        dx, dy, dz = ren.GetDisplayPoint()
        pts[k] = dict(world=[float(x), float(y), float(z)], px=[dx, H - dy])
    json.dump(dict(size=[W, H], view=v, anchors=pts), open(out[:-4] + '.json', 'w'), indent=1)
    pl.close()
    print('wrote', out)


def snaps():
    sys.path.insert(0, R + '/erNewXparam_invDes_results/e2e_fidelity/E2E18_CAMPAIGNS_2026-10-23/scripts')
    import render_e2e18 as RE
    zoom = dict(RE.VIEW_CENTRE, pos=(0.0, -1.06, 0.58), size=(1600, 1200))
    todo = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[2:]] or [('E2E22', -1), ('E2E23B2', 199), ('E2E23R', 199)]
    for run, it in todo:                                                # 12/16: manuscript designs E2E23B2 / E2E23R (args run:it)
        jm, info = RE.loop_mesh(run, it)
        nets = RE.nets_of(jm)
        RE.top_render(nets, f'{HERE}/out/snap2/{run}_it{it}_top.png', (-500, 500, -500, 500), px=1400)
        RE.rs_render(nets, f'{HERE}/out/snap2/{run}_it{it}_zoom.png', zoom, RE.FLOOR_PLANE)


def sem():
    sys.path.insert(0, HERE)
    import render_sem as RS
    for k in ('overview', 'hero', 'centre'):
        RS.VIEWS[k]['az'] = -90.0
    for name in ('it0', 'E2E22', 'E2E22R'):
        for view in ('overview', 'centre'):
            RS.render(name, view)
    RS.render('E2E22', 'hero')


if __name__ == '__main__':
    dict(concept=concept, snaps=snaps, sem=sem)[sys.argv[1]]()
