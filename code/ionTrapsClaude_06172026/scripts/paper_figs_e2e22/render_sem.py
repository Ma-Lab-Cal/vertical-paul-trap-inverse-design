"""render_sem.py -- SEM-style renders of the tape-out print files (2026-11-04, NCS manuscript).

These are CAD renders that stand in for the scanning electron micrographs (SEMs) of the printed chips until the
real SEMs exist. The figure scripts put a "CAD render, to be replaced by SEM" tag in a corner. Nothing here is
an image of a fabricated device.

Shading imitates a secondary-electron (SE) image:
  - the SE yield grows with the local tilt of the surface against the beam, ~ 1/cos(theta), so steep walls and
    edges are bright and flat tops are dark;
  - an Everhart-Thornley detector placed to one side adds a small directional term;
  - screen-space ambient occlusion darkens the trenches;
  - mild Gaussian grain is added at the end.
Parallel projection is used, so the horizontal scale is uniform across the image. With the stage tilted by
t degrees the vertical direction is foreshortened by cos(t), as in a real tilted SEM.

usage: DISPLAY=:1 python3 render_sem.py <it0|E2E22|E2E22R> <view> [out.png]
       view = overview | hero | centre | top
writes out/sem/<design>_<view>.png and out/sem/<design>_<view>.json (pixel size in um along the horizontal)"""
import json
import os
import sys

import numpy as np
import pyvista as pv
from PIL import Image, ImageFilter

PKG = ('/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign/tapeout/'
       'tapeout_11042026_LLNL_E2E22_rev2')
STL = dict(it0=f'{PKG}/it0/full_it0.stl', E2E22=f'{PKG}/E2E22_it199/full_E2E22_it199.stl',
           E2E22R=f'{PKG}/E2E22R_it199/full_E2E22R_it199.stl')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'sem')
# tilt: stage tilt (deg from vertical beam); az: azimuth of the viewing direction (deg, from +x); half: half-width of
# the field of view (mm, horizontal); foc: focal point (mm); size: pixels
VIEWS = dict(overview=dict(tilt=45.0, az=-62.0, half=1.02, foc=(0.0, 0.0, 0.06), size=(2400, 1800)),
             hero=dict(tilt=48.0, az=-62.0, half=0.60, foc=(0.0, 0.0, 0.10), size=(2400, 1800)),
             centre=dict(tilt=40.0, az=-62.0, half=0.46, foc=(0.0, 0.0, 0.12), size=(2400, 1800)),
             top=dict(tilt=0.0, az=-90.0, half=0.36, foc=(0.0, 0.0, 0.0), size=(2000, 2000)))


def load(name):
    m = pv.read(STL[name])
    m = m.clean(tolerance=1e-7)
    return m.compute_normals(split_vertices=True, feature_angle=35.0, auto_orient_normals=False, consistent_normals=False)


def se_shade(m, beam, det):
    """per-vertex grey level of a secondary-electron image: tilt term + detector term"""
    n = m.point_data['Normals']
    c = np.clip(np.abs(n @ beam), 0.08, 1.0)
    tilt = 1.0 / c - 1.0                                   # 0 on surfaces facing the beam, grows on walls
    g = 0.12 + 0.62 * np.tanh(0.45 * tilt) + 0.16 * np.clip(n @ det, 0.0, 1.0)
    z = m.points[:, 2]
    low = (z < 0.004) & (n[:, 2] > 0.9)                    # trench bottoms (substrate between the 30-um pads): few SEs escape
    g[low] *= 0.45
    return np.clip(g, 0.0, 1.0)


def render(name, view, out=None):
    v = VIEWS[view]
    t, a = np.radians(v['tilt']), np.radians(v['az'])
    to_cam = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])   # from the focal point to the gun
    det = to_cam + np.array([-np.sin(a), np.cos(a), 0.0]) * 0.9 + np.array([0, 0, 0.4])   # detector off to one side
    det /= np.linalg.norm(det)
    m = load(name)
    m.point_data['se'] = se_shade(m, to_cam, det)
    pl = pv.Plotter(off_screen=True, window_size=list(v['size']))
    pl.set_background('black')
    pl.add_mesh(m, scalars='se', cmap='gray', clim=(0.0, 1.0), show_scalar_bar=False, smooth_shading=True,
                ambient=1.0, diffuse=0.0, specular=0.0)
    foc = np.array(v['foc'])
    pl.camera.focal_point = foc
    pl.camera.position = foc + to_cam * 2.0
    pl.camera.up = (0, 0, 1) if v['tilt'] > 1 else (0, 1, 0)
    pl.camera.parallel_projection = True
    w, h = v['size']
    pl.camera.parallel_scale = v['half'] * h / w           # VTK parallel scale = half the image height
    pl.reset_camera_clipping_range()
    if os.environ.get('SEM_SSAO', '0') == '1':             # off by default: SSAO draws scan-line moire on the flat floor
        pl.enable_ssao(radius=0.012 if view != 'overview' else 0.025, bias=0.002, kernel_size=128, blur=True)
    img = pl.screenshot(return_img=True)
    pl.close()
    g = img[..., :3].mean(axis=2)
    lo, hi = np.percentile(g[g > 2], [1.0, 99.7])           # auto levels, as the SEM's brightness / contrast
    g = np.clip((g - lo) / (hi - lo), 0, 1) ** 0.9 * 235.0 + 10.0
    rng = np.random.default_rng(7)
    g = g + rng.normal(0.0, 7.0, g.shape)                 # SE grain
    im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    os.makedirs(OUT, exist_ok=True)
    out = out or os.path.join(OUT, f'{name}_{view}.png')
    im.save(out)
    meta = dict(design=name, view=view, stl=STL[name], tilt_deg=v['tilt'], azimuth_deg=v['az'],
                um_per_px_horizontal=2 * v['half'] * 1e3 / w, size=v['size'],
                note='CAD render of the tape-out STL in SEM style; not an image of a device')
    json.dump(meta, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    print('wrote', out, meta['um_per_px_horizontal'], 'um/px')


if __name__ == '__main__':
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
