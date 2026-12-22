"""make_report_anh.py -- REPORT_ANH.pdf for an anharmonicity co-design campaign (runs_anh/<tag>): learning and FoM
curves, FoM table (campaign mesh + fine certification vs the SI reference and the targets), geometry (layout, blade
cross-sections, 3-D render of the BEM panel model), the axial DC potential and the radial pseudopotential along
the SI axes, the axial voltage solutions.  Usage: python3 make_report_anh.py --tag ANH1  (cwd anywhere)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
SUR = '/home/openam/Desktop/Nate/ionTrapsSurrogate'
for p in (os.path.join(CO, 'pkg'), SUR, '/home/openam/Desktop/Nate/ionTrapsDC'):
    if p not in sys.path:
        sys.path.insert(0, p)
import anh_objective as AO                                       # noqa: E402
import co_geom as G                                              # noqa: E402
import dc_harmonics as H                                         # noqa: E402
from surrogate3d import mesh_v2 as MV, seed as SD                # noqa: E402
from surrogate3d.invdes_api import FastWedge                     # noqa: E402
from shapely import wkt as _wkt                                  # noqa: E402
from shapely.affinity import rotate                              # noqa: E402
from shapely.geometry import Polygon                             # noqa: E402
from matplotlib.patches import Polygon as MplPoly                # noqa: E402

SI = dict(a2rf_A2=7e-9, a3rf_A3=1e-16, a2dc_A2=2e-7, a3dc_A3=1e-11, f_axial=4.3)
A_UM = AO.A_UM


def fl(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def text_page(pdf, title, body, fontsize=8.0, landscape=False):
    fig = plt.figure(figsize=(11, 8.5) if landscape else (8.5, 11))
    fig.text(0.05, 0.955, title, fontsize=14, weight='bold', va='top')
    fig.text(0.05, 0.915, body, fontsize=fontsize, va='top', family='monospace', linespacing=1.28)
    pdf.savefig(fig)
    plt.close(fig)


def image_page(pdf, path, title):
    img = plt.imread(path)
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.9])
    ax.imshow(img)
    ax.axis('off')
    fig.text(0.5, 0.955, title, ha='center', fontsize=12, weight='bold')
    pdf.savefig(fig)
    plt.close(fig)


def load(tag):
    d = os.path.join(CO, 'runs_anh', tag)
    def conv(k, v):
        if k == 'mode':
            return v
        if v in ('True', 'False'):
            return 1.0 if v == 'True' else 0.0
        return fl(v)
    rows = [{k: conv(k, v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(d, 'metrics.csv')))]
    hist = json.load(open(os.path.join(d, 'history.json')))
    fin = json.load(open(os.path.join(d, 'final.json'))) if os.path.exists(os.path.join(d, 'final.json')) else None
    fine = json.load(open(os.path.join(d, 'final_fine.json'))) if os.path.exists(os.path.join(d, 'final_fine.json')) else None
    return dict(dir=d, tag=tag, rows=rows, hist=hist, final=fin, fine=fine, log=open(os.path.join(d, 'log.txt')).read())


def state(run, it):
    d = run['dir']
    if it == 'final' and run.get('fine_from'):
        d = run['fine_from']['dir']
    if it == 'final' and os.path.exists(os.path.join(d, 'phi_final.txt')):
        return (np.loadtxt(os.path.join(d, 'phi_final.txt')).reshape(13, 30, 2), G.PadSpec.from_npz(os.path.join(d, 'spec_final.npz')),
                _wkt.loads(open(os.path.join(d, 'podium_final.wkt')).read()))
    if it == 'final':
        it = int(run['rows'][-1]['it'])
    return (np.loadtxt(os.path.join(d, f'phi_it{it}.txt')).reshape(13, 30, 2), G.PadSpec.from_npz(os.path.join(d, f'spec_gen{it}.npz')),
            _wkt.loads(open(os.path.join(d, f'podium_it{it}.wkt')).read()))


# ----------------------------------------------------------------------------- figures
def fig_curves(run, figs):
    R = run['rows']
    it = np.array([r['it'] for r in R])
    T = run['hist']['targets']
    n = run['hist']['norm']
    fig, axs = plt.subplots(3, 3, figsize=(15, 11))
    ax = axs[0, 0]
    ax.plot(it, [r['Fj'] for r in R], 'k.-', lw=1)
    ax.set_title('joint objective Fj = -(J_rf + J_dc)  (maximised)')
    ax.grid(alpha=0.3)
    ax = axs[0, 1]
    ax.plot(it, [r['J_rf'] for r in R], 'r.-', lw=1, label='J_rf = ln(1 + (a2rf/T)^2) + hinge')
    ax.plot(it, [r['J_dc'] for r in R], 'b.-', lw=1, label='J_dc = ln(1+(a2dc/T)^2) + ln(1+(a3dc/T)^2) + hinge')
    if any(np.isfinite(float(r.get('J_c', np.nan))) for r in R):
        ax.plot(it, [float(r.get('J_c', np.nan)) for r in R], 'g.-', lw=1, label='J_c = -ln(C2c / floor)  (cancellation objective)')
    ax.set_yscale('symlog', linthresh=1e-2)
    ax.set_title('learning curves of the two blocks')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axs[0, 2]
    ax.semilogy(it, np.abs([r['a2rf_A2'] for r in R]), 'r.-', lw=1, label='|a2 A^2| RF (pseudopotential, between pillars)')
    ax.axhline(T['a2rf'], color='r', ls='--', lw=0.8, label='target (SI / 10)')
    ax.axhline(SI['a2rf_A2'], color='r', ls=':', lw=0.8, label='SI 3D-75-Al-V')
    ax.set_title('RF anharmonicity (a3 RF = 0 identically)')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which='both')
    ax = axs[1, 0]
    ax.semilogy(it, np.abs([r['a2dc_A2'] for r in R]), 'b.-', lw=1, label='|a2 A^2| DC (axial, z)')
    ax.axhline(T['a2dc'], color='b', ls='--', lw=0.8, label='target (SI / 10)')
    ax.axhline(SI['a2dc_A2'], color='b', ls=':', lw=0.8, label='SI')
    ax.semilogy(it, np.abs([r['a3dc_A3'] for r in R]), 'g.-', lw=1, label='|a3 A^3| DC (axial, z)')
    ax.axhline(T['a3dc'], color='g', ls='--', lw=0.8, label='target (SI / 10)')
    ax.axhline(SI['a3dc_A3'], color='g', ls=':', lw=0.8, label='SI')
    ax.set_title('DC axial anharmonicity under the optimal axial bias')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which='both')
    ax = axs[1, 1]
    ax.plot(it, [r['C22'] for r in R], 'r.-', lw=1, label='C22 (RF)')
    ax.axhline(n['C22_0'], color='r', ls='--', lw=0.8, label='floor (99.5 % of init)')
    ax.set_ylabel('C22')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper left')
    ax2 = ax.twinx()
    ax2.plot(it, [r['C2dc_max'] * 1e5 for r in R], 'b.-', lw=1, label='max axial curvature C2 (x1e-5 V/um^2)')
    ax2.plot(it, [r['C2dc'] * 1e5 for r in R], 'c.-', lw=0.8, label='C2 at the anharmonicity-optimal bias')
    ax2.axhline(n['C2_ref'] * 1e5, color='b', ls='--', lw=0.8, label='floor')
    if any(np.isfinite(float(r.get('C2c', np.nan))) for r in R):
        ax2.plot(it, [float(r.get('C2c', np.nan)) * 1e5 for r in R], 'g.-', lw=1, label='C2c: curvature of the exact a2 = a3 = 0 branch')
    ax2.legend(fontsize=7, loc='lower right')
    ax.set_title('the depth floors: RF quadrupole and DC axial curvature')
    ax = axs[1, 2]
    ax.plot(it, [r['f_axial_MHz'] for r in R], 'b.-', lw=1, label='f_axial at the optimal bias (40Ca+, 10 V)')
    ax.axhline(SI['f_axial'], color='k', ls=':', lw=0.8, label='SI 4.3 MHz')
    ax.set_title('axial frequency')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axs[2, 0]
    ax.plot(it, [r['C32'] for r in R], 'm.-', lw=1, label='C32')
    ax.plot(it, [r['C42'] for r in R], 'c.-', lw=1, label='C42')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title('RF C32 / C42 (band controller; the C42 cap is the RF a2 target)')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axs[2, 1]
    ax.plot(it, [r['Ex'] for r in R], '.-', lw=1, label='Ex shim range (OUT/IN closed form)')
    ax.plot(it, [r['Ez'] for r in R], '.-', lw=1, label='Ez shim range (OUT/IN closed form)')
    ax.axhline(620, color='k', ls='--', lw=0.8, label='620 V/m')
    ax.set_title('shim ranges (monitored; lower bounds of the 11-electrode ranges)')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axs[2, 2]
    if any(r.get('z_ion_um') for r in R):
        axz = ax.twinx()
        axz.plot(it, [r.get('z_ion_um', np.nan) for r in R], 'm-', lw=1.5, label='ion height above the floor (um)')
        axz.set_ylabel('z_ion (um)')
        axz.legend(fontsize=7, loc='upper right')
    ax.plot(it, [r['rf_step_max_um'] for r in R], 'r.-', lw=1, label='RF step max (um)')
    ax.plot(it, [r['dc_step_max_um'] for r in R], 'b.-', lw=1, label='DC step max (um)')
    acc = np.array([r['accepted'] for r in R])
    ax.plot(it[acc < 0.5], np.zeros((acc < 0.5).sum()), 'kx', label='DC rejected')
    ax.plot(it, [r['dmin_um'] - 75 for r in R], 'g.-', lw=0.8, label='standoff - 75 um')
    ax.set_title('steps, rejections, standoff')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    for a in axs.ravel():
        a.set_xlabel('iteration')
    fig.suptitle(f"{run['tag']}: learning and figure-of-merit curves (campaign mesh, h_pad 6 um, blade 80 x 40)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(figs, 'curves.png')
    fig.savefig(p, dpi=105)
    plt.close(fig)
    return p


def draw_layout(ax, phi, spec, pod, title, bld, lim=0.45):
    def add(poly, fc, ec, alpha=0.8, lw=0.5):
        for q in range(4):
            g = rotate(poly, 90 * q, origin=(0, 0))
            for part in (g.geoms if hasattr(g, 'geoms') else [g]):
                if part.is_empty:
                    continue
                ax.add_patch(MplPoly(np.asarray(part.exterior.coords), closed=True, fc=fc, ec=ec, alpha=alpha, lw=lw))
    add(Polygon(spec.Q_OUT).buffer(0), 'tab:orange', 'k')
    add(Polygon(spec.Q_IN).buffer(0), 'tab:cyan', 'k')
    add(pod, 'tab:purple', 'k', alpha=0.6)
    cbf = Polygon([(spec.c, -spec.c), (spec.c, spec.c), (-spec.c, spec.c), (-spec.c, -spec.c)])
    ax.add_patch(MplPoly(np.asarray(cbf.exterior.coords), closed=True, fc='0.5', ec='k', alpha=0.8))
    foot = G.to_layout(bld.foot_dense(phi))
    for q in range(4):
        g = rotate(Polygon(foot), 90 * q, origin=(0, 0))
        ax.add_patch(MplPoly(np.asarray(g.exterior.coords), closed=True, fc='gold', ec='k', alpha=0.95, lw=0.6))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('x (mm, layout frame)')


def fig_geometry(run, figs):
    import torch
    bld = SD.builder()
    zs, phi0 = G.load_rf_init()
    states = [(f"{run['tag']} init",) + state(run, -1), (f"{run['tag']} final",) + state(run, 'final')]
    fig, axs = plt.subplots(2, 2, figsize=(11, 10.5))
    for k, (name, phi, spec, pod) in enumerate(states):
        draw_layout(axs[0, k], phi, spec, pod, name, bld)
        ax = axs[1, k]
        with torch.no_grad():
            loops = bld.loops(torch.as_tensor(phi, dtype=torch.float64)).numpy()
        cm = plt.cm.viridis
        for j in range(0, 13, 2):
            L = loops[j]
            L = np.vstack([L, L[:1]])
            ax.plot(L[:, 0] * 1e3, L[:, 1] * 1e3, '-', color=cm(j / 12), lw=1.2, label=f'z = {bld.zs[j]*1e3:.0f} um')
        th = np.linspace(-np.pi / 2, np.pi / 2, 200)
        ax.plot(75 * np.cos(th), 75 * np.sin(th), 'k--', lw=0.7)
        ax.set_aspect('equal')
        ax.set_xlim(40, 300)
        ax.set_ylim(-60, 60)
        ax.set_title(name + ': blade cross-sections', fontsize=9)
        ax.set_xlabel('x (um, design frame)')
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=7)
    fig.suptitle('Top: pad layout (layout frame; OUT orange, IN cyan, RF podiums purple, blade feet gold, centre box grey).  '
                 'Bottom: blade cross-sections at 7 heights, dashed = 75 um standoff circle.', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(figs, 'geometry.png')
    fig.savefig(p, dpi=105)
    plt.close(fig)
    return p


def zbuffer_render(T, rgb, elev, azim, xlim, ylim, zlim, px=900, light=(0.35, -0.45, 0.82), zscale=1.0):
    """Orthographic depth-buffered render of triangles T (N,3,3) with per-triangle colours rgb (N,3): no painter's
    sorting, no back-face culling (open BEM panel surfaces), two-sided Lambert shading.  Returns an RGB image."""
    e, a = np.radians(elev), np.radians(azim)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], cam)
    right /= np.linalg.norm(right)
    up = np.cross(cam, right)
    S = np.array([1.0, 1.0, zscale])
    c = T.mean(1)
    keep = (c[:, 0] >= xlim[0]) & (c[:, 0] <= xlim[1]) & (c[:, 1] >= ylim[0]) & (c[:, 1] <= ylim[1])
    Tk, ck = T[keep], rgb[keep]
    n = np.cross(Tk[:, 1] - Tk[:, 0], Tk[:, 2] - Tk[:, 0])
    nn = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)
    lt = np.asarray(light, float)
    lt /= np.linalg.norm(lt)
    shade = 0.45 + 0.55 * np.abs(nn @ lt)
    col = np.clip(ck * shade[:, None], 0, 1)
    M = np.stack([right, up, cam], 1)
    P = (Tk * S) @ M
    corners = np.array([[x, y, z] for x in xlim for y in ylim for z in zlim]) * S
    pc = corners @ M[:, :2]
    x0, x1, y0, y1 = pc[:, 0].min(), pc[:, 0].max(), pc[:, 1].min(), pc[:, 1].max()
    pix = max(x1 - x0, y1 - y0) / px
    W, H = int(np.ceil((x1 - x0) / pix)) + 1, int(np.ceil((y1 - y0) / pix)) + 1
    zbuf = np.full((H, W), -np.inf)
    img = np.ones((H, W, 3))
    sx, sy, dz = (P[:, :, 0] - x0) / pix, (y1 - P[:, :, 1]) / pix, P[:, :, 2]
    order = np.argsort(-(np.ptp(sx, axis=1) * np.ptp(sy, axis=1)))
    for i in order:
        xs, ys, ds = sx[i], sy[i], dz[i]
        ix0, ix1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), W - 1))
        iy0, iy1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), H - 1))
        if ix1 < ix0 or iy1 < iy0:
            continue
        gx, gy = np.meshgrid(np.arange(ix0, ix1 + 1) + 0.5, np.arange(iy0, iy1 + 1) + 0.5)
        d = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
        if abs(d) < 1e-12:
            continue
        l1 = ((xs[1] - gx) * (ys[2] - gy) - (xs[2] - gx) * (ys[1] - gy)) / d
        l2 = ((xs[2] - gx) * (ys[0] - gy) - (xs[0] - gx) * (ys[2] - gy)) / d
        l0 = 1.0 - l1 - l2
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        depth = l0 * ds[0] + l1 * ds[1] + l2 * ds[2]
        sub = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        upd = inside & (depth > sub)
        sub[upd] = depth[upd]
        img[iy0:iy1 + 1, ix0:ix1 + 1][upd] = col[i]
    return img


def full_chip(jm):
    """Replicate the fundamental domain (DC bodies of one wedge + one tower) by the C4 rotations -> (4N,3,3), tags."""
    T = np.asarray(jm.tris)
    tags = np.asarray(jm.tag)
    out, tg = [], []
    for q in range(4):
        th = np.pi / 2 * q
        Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        out.append(T @ Rm.T)
        tg.append(tags)
    return np.concatenate(out), np.concatenate(tg)


RENDER_COLORS = {'BLADE': (0.95, 0.78, 0.15), 'CAP': (0.85, 0.65, 0.10), 'STRIP': (0.90, 0.85, 0.55), 'POD_top': (0.72, 0.52, 0.85), 'POD_lip': (0.55, 0.35, 0.70),
                 'OUT_top': (0.98, 0.58, 0.12), 'OUT_lip': (0.85, 0.45, 0.08), 'IN_top': (0.25, 0.80, 0.85), 'IN_lip': (0.15, 0.60, 0.65),
                 'CB_top': (0.45, 0.45, 0.45), 'CB_wall': (0.35, 0.35, 0.35), 'GND_top': (0.78, 0.78, 0.78), 'GND_wall': (0.62, 0.62, 0.62), 'FLOOR': (0.90, 0.90, 0.90)}


def fig_render(run, figs):
    """Z-buffered orthographic renders of the full-chip BEM panel model (four C4 copies), init vs final."""
    bld = SD.builder()
    states = [(f"{run['tag']} init",) + state(run, -1), (f"{run['tag']} final",) + state(run, 'final')]
    views = [('oblique, 32 deg elevation', 32, -55, (-0.33, 0.33), (-0.33, 0.33), (0, 0.31)),
             ('low oblique, 14 deg elevation, central 260 um', 14, -110, (-0.26, 0.26), (-0.26, 0.26), (0, 0.31))]
    fig, axs = plt.subplots(2, 2, figsize=(16, 15))
    for k, (name, phi, spec, pod) in enumerate(states):
        W = FastWedge(pod, spec, h_pad=0.006)
        jm = MV.JointMeshV2(W, bld, phi, pod, 0.006)
        T, tags = full_chip(jm)
        rgb = np.array([RENDER_COLORS.get(str(t), (1, 1, 1)) for t in tags])
        for j, (vname, el, az, xl, yl, zl) in enumerate(views):
            img = zbuffer_render(T, rgb, el, az, xl, yl, zl, px=1100)
            ax = axs[k, j]
            ax.imshow(img, interpolation='bilinear')
            ax.set_axis_off()
            ax.set_title(f'{name}: {vname}', fontsize=11)
    fig.suptitle('BEM panel model, full chip by C4 replication (depth-buffered orthographic renders): blades gold, caps dark gold, podiums purple, '
                 'OUT pads orange, IN pads cyan, centre box dark grey, ground light grey, trench floor white-grey', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(figs, 'render.png')
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def fig_axes(run, figs):
    """The SI's one-axis expansions from the certified fine matrices: DC potential along z at the axial bias, pseudopotential along x."""
    d = run['dir']
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    z = np.linspace(-10, 10, 401)
    x = np.linspace(-10, 10, 401)
    info = {}
    for name, ls in (('init', '--'), ('final', '-')):
        f = os.path.join(run['fine_from']['dir'] if (name == 'final' and run.get('fine_from')) else d, f'C_fine_{name}.npy')
        if not os.path.exists(f):
            continue
        C = np.load(f)
        vals, _ = AO.build(C, dict(mode='anh', C22_0=run['hist']['norm']['C22_0'], C2_ref=run['hist']['norm']['C2_ref'], targets=run['hist']['targets'], want=[]))
        Ck = AO.groups(C)
        coef = Ck @ np.asarray(vals['v_axial'])
        Bz = H.solid_harmonics(np.column_stack([0 * z, 0 * z, z]), 8)
        Vz = Bz @ coef
        quad = coef[H.index_of(2, 0)] * z ** 2
        axs[0].plot(z, Vz - Vz[200], ls, label=f'{name}: full potential')
        axs[0].plot(z, quad, ls, lw=0.8, label=f'{name}: C2 z^2')
        axs[1].plot(z, (Vz - Vz[200] - quad) * 1e3, ls, label=name)
        col = C[:, 8] - C[:, 9]
        pts = np.column_stack([x, 0 * x, 0 * x])
        hh = 1e-3
        E2 = np.zeros_like(x)
        for e in np.eye(3):
            E2 += ((H.solid_harmonics(pts + hh * e, 8) @ col - H.solid_harmonics(pts - hh * e, 8) @ col) / (2 * hh)) ** 2
        c22 = col[H.index_of(2, -2)]
        xx = x[np.abs(x) > 0.3]
        E2x = E2[np.abs(x) > 0.3]
        axs[2].plot(xx, 100 * (E2x / (3 * c22 ** 2 * xx ** 2) - 1.0), ls, label=f'{name}: |E|^2 / (3 c22^2 x^2) - 1  (%)')
        info[name] = vals
    axs[0].set_title('DC potential along z, optimal axial bias (fine mesh)')
    axs[0].set_xlabel('z - z_ion (um)')
    axs[0].set_ylabel('V')
    axs[1].set_title('DC along z: remainder V - C2 z^2 (mV)')
    axs[1].set_xlabel('z - z_ion (um)')
    axs[2].set_title('RF pseudopotential along x: relative anharmonic deviation (%)')
    axs[2].set_xlabel('x (um)')
    for a in axs:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(figs, 'axes.png')
    fig.savefig(p, dpi=105)
    plt.close(fig)
    return p, info


# ----------------------------------------------------------------------------- tables
def seed_values(seed_run):
    """The CAD seed as simulated: loop-mesh row it = -1 and the fine certification of the run that started from it;
    the true Ez range (towers + ground) is recomputed from the stored coefficient matrices (key added later)."""
    from scipy.optimize import linprog
    out = {}
    for key, row, cfile in (('loop', seed_run['rows'][0], 'C_it-1.npy'), ('fine', (seed_run['fine'] or {}).get('init', {}).get('values'), 'C_fine_init.npy')):
        if row is None:
            continue
        v = dict(row)
        f = os.path.join(seed_run['dir'], cfile)
        if os.path.exists(f):
            Ck = AO.groups(np.load(f))
            rz = linprog(-Ck[AO.I10], A_eq=Ck[AO.I20][None, :], b_eq=[0.0], bounds=[(-10, 10)] * 4, method='highs')
            v['Ez11'] = abs(float(Ck[AO.I10] @ rz.x)) * 1e6
        out[key] = v
    return out


def proxy_si(C):
    """The campaign proxy (Eq. 3 on the RF sphere functionals) converted to SI units: dividing C_l2/C22 by R^(l-2)
    (and the sphere-overlap ratios) gives the Racah ratios c_l2/c22 of the RF potential in 1/um^(l-2);
    a2 = -15/16 (c32/c22)^2 + 3/4 (c42/c22), a3 = (c32/c22) a2, reported as a2 A^2, a3 A^3 (A = 110 nm)."""
    C = np.asarray(C, float)
    col = C[:, AO.PILA] - C[:, AO.PILB]
    c22, c32, c42 = (float(col[AO.IL2[l]]) for l in (2, 3, 4))
    r3, r4 = c32 / c22, c42 / c22
    a2 = -15.0 / 16.0 * r3 ** 2 + 0.75 * r4
    return dict(a2rfP_A2=a2 * A_UM ** 2, a3rfP_A3=r3 * a2 * A_UM ** 3, c32_c22=r3, c42_c22=r4)


def dc_proxy(C, norm, targets):
    """DC multipole proxy on the axial (z) target: the m = 0 harmonics (2,0), (3,0), (4,0) of the DC potential under the
    anharmonicity-optimal axial bias.  In the Racah normalisation B_l0(0, 0, z) = z^l exactly, so Eq. 3 on c30/c20 and
    c40/c20 (already in 1/um^(l-2), r0 = 1 um; no sphere radius enters) IS the SI one-axis expansion along z."""
    v, _ = AO.build(np.asarray(C, float), dict(mode='anh', C22_0=norm['C22_0'], C2_ref=norm['C2_ref'], targets=targets, want=[]))
    r3, r4 = v['C3dc'] / v['C2dc'], v['C4dc'] / v['C2dc']
    a2 = -15.0 / 16.0 * r3 ** 2 + 0.75 * r4
    return dict(c30_c20=r3, c40_c20=r4, a2dcP_A2=a2 * A_UM ** 2, a3dcP_A3=r3 * a2 * A_UM ** 3)


def add_proxy(vals, cfile, norm=None, targets=None):
    if vals is not None and cfile and os.path.exists(cfile):
        vals = dict(vals)
        C = np.load(cfile)
        vals.update(proxy_si(C))
        if norm is not None:
            vals.update(dc_proxy(C, norm, targets))
            try:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pkg'))
                import anh_objective as _AO
                cs = _AO.cancel_solution(_AO.groups(C))
                if cs['ok']:
                    vals.update(C2c=cs['C2c'], C2c_frac=cs['C2c'] / float(norm['C2_ref']))
            except Exception:
                pass
    return vals


def fom_table(run, seed=None):
    R = run['rows']
    T = run['hist']['targets']
    n = run['hist']['norm']
    r0, rf = R[0], R[-1]
    if run['final'] is not None:
        sel = [x for x in R if int(x['it']) == int(run['final']['it'])]
        rf = sel[0] if sel else rf
    fine = run['fine'] or {}
    fi, ff = (fine.get('init', {}).get('values'), fine.get('final', {}).get('values'))
    if run.get('fine_from'):
        ff = run['fine_from']['fine']['final']['values']
    sv = seed_values(seed) if seed is not None else {}
    d = run['dir']
    last = int(rf['it'])
    r0, rf = add_proxy(r0, os.path.join(d, 'C_it-1.npy'), n, T), add_proxy(rf, os.path.join(d, f'C_it{last}.npy'), n, T)
    ffile = os.path.join(run['fine_from']['dir'], 'C_fine_final.npy') if run.get('fine_from') else os.path.join(d, 'C_fine_final.npy')
    fi, ff = add_proxy(fi, os.path.join(d, 'C_fine_init.npy'), n, T), add_proxy(ff, ffile, n, T)
    if sv and seed is not None:
        ns, Ts = seed['hist']['norm'], seed['hist']['targets']
        sv['loop'] = add_proxy(sv.get('loop'), os.path.join(seed['dir'], 'C_it-1.npy'), ns, Ts)
        sv['fine'] = add_proxy(sv.get('fine'), os.path.join(seed['dir'], 'C_fine_init.npy'), ns, Ts)
    keys = [('C22', 'RF quadrupole C22', '{:.5f}', None), ('C42', 'RF C42', '{:+.2e}', None), ('a2rf_A2', 'RF a2 A^2 (SI conv.)', '{:+.2e}', T['a2rf']),
            ('a3rf_A3', 'RF a3 A^3 (SI axes: 0 exactly)', '{:+.1e}', T['a3rf']),
            ('a2rfP_A2', 'RF a2 A^2 (multipole proxy, /R^l)', '{:+.2e}', T['a2rf']), ('a3rfP_A3', 'RF a3 A^3 (multipole proxy, /R^l)', '{:+.2e}', T['a3rf']),
            ('c32_c22', 'RF c32/c22 (1/um, z-tilt)', '{:+.2e}', None), ('C2dc_max', 'max axial C2 (V/um^2)', '{:.4e}', None),
            ('C2dc', 'axial C2 at optimal bias', '{:.4e}', None), ('f_axial_MHz', 'f_axial (40Ca+, 10 V)', '{:.3f}', None),
            ('a2dc_A2', 'DC a2 A^2 (axial, SI conv.)', '{:+.2e}', T['a2dc']), ('a3dc_A3', 'DC a3 A^3 (axial)', '{:+.2e}', T['a3dc']),
            ('C2c', 'cancellation curvature C2c (a2=a3=0)', '{:.4e}', None), ('C2c_frac', 'C2c / floor', '{:.4f}', None),
            ('c30_c20', 'DC c30/c20 (1/um, axial bias)', '{:+.2e}', None), ('c40_c20', 'DC c40/c20 (1/um^2, axial bias)', '{:+.2e}', None),
            ('a2dcP_A2', 'DC a2 A^2 (multipole proxy, m=0)', '{:+.2e}', T['a2dc']), ('a3dcP_A3', 'DC a3 A^3 (multipole proxy, m=0)', '{:+.2e}', T['a3dc']),
            ('z_ion_um', 'ion height above the floor (um)', '{:.1f}', None), ('Ex', 'Ex = Ey shim range (V/m, pads)', '{:.0f}', None), ('Ez', 'Ez shim range, OUT/IN only (V/m)', '{:.0f}', None), ('Ez11', 'Ez shim range, towers+ground (V/m)', '{:.0f}', None), ('Fj', 'objective Fj', '{:+.3f}', None)]
    si = dict(a2rf_A2=7e-9, a3rf_A3=1e-16, a2dc_A2=2e-7, a3dc_A3=1e-11, f_axial_MHz=4.3)
    cols = ([('seed(loop)', sv.get('loop')), ('seed(fine)', sv.get('fine'))] if sv else []) + \
           [('init(loop)', r0), ('init(fine)', fi), ('final(loop)', rf), ('final(fine)', ff)]
    W = 11
    L = [f"{'quantity':34s} " + ' '.join(f'{c[0]:>{W}s}' for c in cols) + f" {'target':>8s} {'SI':>7s} met"]
    for k, lab, fmt, tgt in keys:
        def g(src):
            if src is None or k not in src or src[k] in (None, ''):
                return ' ' * W
            try:
                return fmt.format(float(src[k])).rjust(W)
            except Exception:
                return ' ' * W
        met = ''
        if tgt is not None and ff is not None:
            met = 'YES' if abs(float(ff[k])) <= tgt else 'no'
        L.append(f"{lab:34s} " + ' '.join(g(c[1]) for c in cols) + f" {('%.0e' % tgt) if tgt else '':>8s} {('%.0e' % si[k]) if k in si else '':>7s} {met}")
    if sv:
        L.append('seed = the CAD seed as simulated at the start of ANH1 (loop mesh it -1 / fine certification), init = the state this run started from.')
    L.append('multipole proxy = Eq. 3 applied to the RF POTENTIAL multipole ratios c32/c22, c42/c22 (sphere functionals divided by R^(l-2) and the')
    L.append('overlap ratios); the SI-convention rows use the PSEUDOPOTENTIAL along the between-pillar axes, where the cubic vanishes identically.')
    L.append('DC proxy = Eq. 3 on the m = 0 ratios c30/c20, c40/c20 of the DC potential at the axial bias (target axis z): in the Racah normalisation')
    L.append('B_l0(0,0,z) = z^l exactly and no sphere radius enters (r0 = 1 um), so the DC proxy coincides with the SI one-axis expansion along z.')
    L.append('')
    req = run['hist']['args'].get('c2_req', None) or -1.0
    fr = 100 * n['C22_0'] / abs(float(r0['C22'])) if r0 and r0.get('C22') else float('nan')
    L.append(f"working floors of the loop: C22 >= {n['C22_0']:.5f} ({fr:.1f} % of this run's init), axial C2 >= {n['C2_ref']:.4e} V/um^2;")
    L.append(f"   final (fine): C22 {'OK' if ff and abs(ff['C22']) >= n['C22_0'] else 'BELOW'}, C2 {'OK' if ff and ff['C2dc_max'] >= n['C2_ref'] * (1 - 1e-6) else 'below the working floor (see the requirement line)'}")
    if req > 0 and ff:
        L.append(f"REQUIREMENT axial C2 >= {req:.4e} V/um^2 (95 % of the seed's fine-mesh max {req / 0.95:.4e}):")
        L.append(f"   final (fine) {ff['C2dc_max']:.4e} = {100 * ff['C2dc_max'] / (req / 0.95):.2f} % of the seed -> {'OK' if ff['C2dc_max'] >= req else 'BELOW'}")
    if ff:
        L.append(f"all conditions met on the fine certification: {'YES' if ff.get('all_met') else 'NO'}  (loop mesh: {'YES' if rf['all_met'] else 'NO'})")
    return '\n'.join(L)


def volt_table(run):
    R = run['rows']
    L = [f"{'state':14s} {'OUT':>7s} {'IN':>7s} {'TOWER':>7s} {'GND':>7s}   {'C2 (V/um^2)':>12s} {'C3':>10s} {'C4':>10s}"]
    fine = run['fine'] or {}
    for name, src in (('init (loop)', R[0]), ('final (loop)', R[-1])):
        L.append(f"{name:14s} {src['v_OUT']:7.2f} {src['v_IN']:7.2f} {src['v_TOW']:7.2f} {src['v_GND']:7.2f}   {src['C2dc']:12.4e}")
    for name in ('init', 'final'):
        v = fine.get(name, {}).get('values')
        if name == 'final' and run.get('fine_from'):
            v = run['fine_from']['fine']['final']['values']
        if v:
            vo, vi, vt, vg = v['v_axial']
            L.append(f"{name+' (fine)':14s} {vo:7.2f} {vi:7.2f} {vt:7.2f} {vg:7.2f}   {v['C2dc']:12.4e} {v['C3dc']:10.2e} {v['C4dc']:10.2e}")
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='ANH1')
    ap.add_argument('--c2-req', type=float, default=-1.0, help='axial C2 requirement (V/um^2) to print against the fine certification')
    ap.add_argument('--stop-reason', default=None)
    ap.add_argument('--fine-from', default=None, help='take the fine-mesh FINAL certification and final geometry from this run (e.g. a fine settle)')
    ap.add_argument('--seed-run', default='ANH1', help='run whose it -1 state is the CAD seed (adds seed columns to the FoM table)')
    a = ap.parse_args()
    run = load(a.tag)
    run['hist']['args']['c2_req'] = a.c2_req
    seed = load(a.seed_run) if a.seed_run and a.seed_run != a.tag and os.path.exists(os.path.join(CO, 'runs_anh', a.seed_run, 'metrics.csv')) else None
    if a.fine_from and os.path.exists(os.path.join(CO, 'runs_anh', a.fine_from, 'final_fine.json')):
        run['fine_from'] = load(a.fine_from)
    figs = os.path.join(run['dir'], 'figs')
    os.makedirs(figs, exist_ok=True)
    R = run['rows']
    T = run['hist']['targets']
    n_it = int(R[-1]['it']) + 1
    p_curves = fig_curves(run, figs)
    p_geom = fig_geometry(run, figs)
    p_render = fig_render(run, figs)
    p_axes, info = fig_axes(run, figs)
    out = os.path.join(CO, f'REPORT_{a.tag}.pdf')
    with PdfPages(out) as pdf:
        stop = 'all conditions met' if R[-1]['all_met'] else (a.stop_reason or f'iteration budget ({n_it} iterations)')
        n_acc = int(sum(1 for r in R[1:] if r['accepted'] > 0.5))
        body = (
            f"Campaign {a.tag}: RF/DC coupled inverse design on the shared C4 BEM (Modal H100 app codesign-anh), {n_it} iterations,\n"
            f"{int(R[-1]['n_eval'])} BEM evaluations, {sum(r['t_iter'] for r in R[1:])/60:.0f} min wall.\nStopped by: {stop}.\n\n"
            "OBJECTIVE (user spec 2026-09-21)\n"
            "  principal goal (floors, hard): keep the RF quadrupole C22 at least as good as the CAD seed (99.5 % to absorb mesh chatter)\n"
            "  and the axial DC curvature C2 (the z^2 coefficient the SI targets, SI Eq. 4) within the allowed decline (ANH1: 99.5 %,\n"
            "  ANH2: 95 % of the seed, run with a 95.5 % working floor so the regeneration creep cannot breach 95 %);\n"
            "  subject to that, drive the SI anharmonicity parameters (SI Sec. II, Eq. 3, A = 110 nm) 10x below the SI's 3D-75-Al-V:\n"
            f"    RF a2 A^2 <= {T['a2rf']:.0e} (SI 7e-9), RF a3 A^3 <= {T['a3rf']:.0e} (SI 1e-16; identically 0 along the SI axes),\n"
            f"    DC a2 A^2 <= {T['a2dc']:.0e} (SI 2e-7), |DC a3 A^3| <= {T['a3dc']:.0e} (SI 1e-11).\n"
            "  Electrodes: OUT, IN, TOWER (+podium) and CENTER/GROUND each biasable in [-10, 10] V; shim ranges >= 600 V/m in x, y, z\n"
            "  (Ex = Ey over the 8 pads, Ez with towers and ground; enforced through the OUT/IN closed-form rows, a lower bound).\n"
            "  RF: pseudopotential |grad Phi_rf|^2 along the axes between adjacent pillars: |E|^2 = 3 c22^2 x^2 - sqrt(15) c22 c42 x^4\n"
            "      exactly, so a2 A^2 = -(sqrt15/4) A^2 c42/c22 and a3 = 0.  The RF a2 target is therefore a C42 cap (|C42| <= 6.3e-5 x C22/0.567),\n"
            "      enforced by the band controller of the RF step, on top of the objective's pull.\n"
            "  DC: potential along z under the optimal AXIAL bias v* over the C4-symmetric groups OUT, IN, TOWER, GROUND (only the\n"
            "      symmetric part of any bias pattern reaches the z axis): v* minimises ln(1+(a2/T)^2) + ln(1+(a3/T)^2) over the\n"
            "      directions in the dipole-free subspace, each scaled to the 10 V box, subject to C2(v*) >= the floor.\n"
            + ("  DC OBJECTIVE OF THIS RUN: the CANCELLATION CURVATURE C2c = the largest C2 (10 V box, dipole-free) among the bias directions\n"
               "      with a2 = a3 = 0 exactly (5 C3^2 = 4 C4 C2); J_c = -ln(C2c / floor).  Once C2c >= the floor, the floor-solution above\n"
               "      has a2 = a3 = 0 and all DC targets are met.  (The fixed-floor objective has no tangential leverage at the floor:\n"
               "      the ANH2/ANH6 stall.)\n" if run['hist']['args'].get('dc_obj') == 'cancel' else '') +
            "  Scalar objective (maximised): Fj = -[J_rf + J_dc], J = sum ln(1 + (a/T)^2) + kappa relu(1 - value/floor)^2 (kappa mild: the\n"
            "  floors are enforced by linearised constraint rows in both blocks, a floor check in the acceptance test and restoring steps).\n"
            "  Gradients: generalised C4 adjoint (dF/dC from the analytic RF terms and central FD of the inner axial problem over\n"
            "  the 16 coefficient entries it depends on); RF block = cad_protocol2 active-set Adam step with the linearised floor\n"
            "  rows (C22, C2max) and shim rows; DC block = Adam + OSQP projection with the same rows; simultaneous, with the\n"
            "  fresh-mesh acceptance test against the RF-only candidate (scales 1, 0.5, 0.25).\n\n"
            "FIGURES OF MERIT\n" + fom_table(run, seed) + "\n\n"
            "AXIAL BIAS SOLUTIONS (V; the anharmonicity-optimal axial solution, |V| <= 10)\n" + volt_table(run) + "\n\n"
            f"DC block: {n_acc} of {n_it} DC steps accepted; RF rejections {sum(1 for h in run['hist']['history'][1:] if not h.get('rf', {}).get('accepted', True))}.\n"
            "Files: runs_anh/" + a.tag + "/ (phi_it*.txt, spec_gen*.npz, podium_it*.wkt, C_it*.npy per iteration; metrics.csv, history.json,\n"
            "final.json, final_fine.json, C_fine_*.npy, figs/).  Report script: anh_run/make_report_anh.py."
        )
        text_page(pdf, f'Anharmonicity co-design {a.tag}: summary and figures of merit', body, fontsize=7.0)
        image_page(pdf, p_curves, 'Learning and figure-of-merit curves')
        image_page(pdf, p_geom, 'Geometry: pad layout and blade cross-sections, init vs final')
        image_page(pdf, p_render, 'Renders of the BEM panel model, init vs final')
        image_page(pdf, p_axes, 'The SI one-axis expansions on the fine-mesh certification: DC along z, RF pseudopotential along x')
        # findings page
        r0, rf = R[0], R[-1]
        ff = (run['fine'] or {}).get('final', {}).get('values')
        fi = (run['fine'] or {}).get('init', {}).get('values')
        fnd = [f"init -> final (loop mesh): C22 {r0['C22']:.5f} -> {rf['C22']:.5f} ({100*(rf['C22']/r0['C22']-1):+.2f} %); axial C2max {r0['C2dc_max']:.4e} -> {rf['C2dc_max']:.4e} "
               f"({100*(rf['C2dc_max']/r0['C2dc_max']-1):+.1f} %); f_axial {r0['f_axial_MHz']:.2f} -> {rf['f_axial_MHz']:.2f} MHz",
               f"RF a2 A^2 {r0['a2rf_A2']:+.2e} -> {rf['a2rf_A2']:+.2e} (target {T['a2rf']:.0e}); DC a2 A^2 {r0['a2dc_A2']:+.2e} -> {rf['a2dc_A2']:+.2e} (target {T['a2dc']:.0e}); "
               f"DC a3 A^3 {r0['a3dc_A3']:+.2e} -> {rf['a3dc_A3']:+.2e} (target {T['a3dc']:.0e})"]
        if ff and fi:
            fnd.append(f"fine certification: C22 {fi['C22']:.5f} -> {ff['C22']:.5f}; C2max {fi['C2dc_max']:.4e} -> {ff['C2dc_max']:.4e}; RF a2 A^2 {fi['a2rf_A2']:+.2e} -> {ff['a2rf_A2']:+.2e}; "
                       f"DC a2 A^2 {fi['a2dc_A2']:+.2e} -> {ff['a2dc_A2']:+.2e}; DC a3 A^3 {fi['a3dc_A3']:+.2e} -> {ff['a3dc_A3']:+.2e}; met {ff['met']}")
        fnd.append('')
        fnd.append('Notes: the DC a2/a3 are properties of the bias solution as much as of the geometry; the reported values are the best achievable')
        fnd.append('with the depth floor respected (the inner problem).  The loop-mesh and fine-mesh values differ by the known resolution offsets')
        fnd.append('(C42 2-3e-5 between h_pad 6 um / 80x40 and 4.5 um / 104x60; DC quantities < 0.5 %).  The shim ranges shown are the OUT/IN')
        fnd.append('closed forms of the earlier campaigns; with towers and ground biasable the true Ez range is 3-6x larger.')
        text_page(pdf, 'Findings', '\n'.join(fnd), fontsize=7.6)
    print('wrote', out)


if __name__ == '__main__':
    main()
