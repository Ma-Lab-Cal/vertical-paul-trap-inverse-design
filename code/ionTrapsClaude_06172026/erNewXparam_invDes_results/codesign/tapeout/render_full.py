"""render_full.py -- renders of the unified full-chip STLs (one fused skin per iteration): per iteration a
figure with the top view coloured by height, an oblique 3-D view of the whole 1350 um chip, an oblique zoom
on the central 450 um and a side elevation; plus one combined figure with the three iterations side by side.
Usage: python3 render_full.py <dir> it0 it39 it84   (reads <dir>/it<N>/full_it<N>.stl, writes
<dir>/it<N>/full_it<N>.png and <dir>/full_all.png)."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_boxes import read_stl  # noqa: E402

HALF = 0.675
ZR = (-0.020, 0.300)
CMAP = plt.cm.viridis


def zcolor(zc):
    return CMAP(np.clip((zc - 0.0) / 0.300, 0, 1))


def zbuffer(T, elev=32, azim=-55, lim=HALF, zscale=1.0, px=900, light=(0.3, -0.5, 0.8), zmin=ZR[0], zmax=0.32):
    """Orthographic depth-buffered render of the closed skin T (outward-wound triangles): returns an RGBA image
    (px x px), the pixel size (mm) and the 2-D projections of the axis triad, so the panel needs no painter's
    sorting.  View direction from (elev, azim) as in Axes3D.view_init; z stretched by zscale before projecting;
    faces coloured by height with Lambert shading; back faces culled."""
    e, a = np.radians(elev), np.radians(azim)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    up0 = np.array([0.0, 0.0, 1.0])
    right = np.cross(up0, cam)
    right /= np.linalg.norm(right)
    up = np.cross(cam, right)
    S = np.array([1.0, 1.0, zscale])
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nn = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)
    c = T.mean(1)
    keep = (nn @ cam > 0) & (np.abs(c[:, 0]) <= lim) & (np.abs(c[:, 1]) <= lim)
    Tk, nk = T[keep], nn[keep]
    P = (Tk * S) @ np.stack([right, up, cam], 1)         # (N,3,3): screen x, screen y, depth
    # screen window: project the corners of the viewing box
    cx, cy = np.array([-lim, lim]), np.array([-lim, lim])
    corners = np.array([[x, y, z] for x in cx for y in cy for z in (zmin, zmax)]) * S
    pc = corners @ np.stack([right, up], 1)
    x0, x1 = pc[:, 0].min(), pc[:, 0].max()
    y0, y1 = pc[:, 1].min(), pc[:, 1].max()
    span = max(x1 - x0, y1 - y0)
    pix = span / px
    W = int(np.ceil((x1 - x0) / pix)) + 1
    H = int(np.ceil((y1 - y0) / pix)) + 1
    zbuf = np.full((H, W), -np.inf)
    img = np.ones((H, W, 4))
    img[:, :, :3] = 1.0
    zc = Tk[:, :, 2].mean(1)
    lt = np.asarray(light, float)
    lt /= np.linalg.norm(lt)
    shade = 0.35 + 0.65 * np.clip(nk @ lt, 0, 1)
    col = zcolor(zc)
    col[:, :3] *= shade[:, None]
    sx = (P[:, :, 0] - x0) / pix
    sy = (y1 - P[:, :, 1]) / pix
    dz = P[:, :, 2]
    order = np.argsort(-(np.ptp(sx, axis=1) * np.ptp(sy, axis=1)))   # big triangles first (cheap early z-fill)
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
        # note: with the vertex order above, l1 pairs with vertex 0's opposite etc. -> use symmetric test
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        depth = l0 * ds[0] + l1 * ds[1] + l2 * ds[2]
        sub = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        upd = inside & (depth > sub)
        sub[upd] = depth[upd]
        img[iy0:iy1 + 1, ix0:ix1 + 1][upd] = col[i]
    # axis triad (projected unit vectors, for the caption)
    triad = {k: (np.array(v) * S) @ np.stack([right, up], 1) for k, v in dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1)).items()}
    return img, pix, triad, (x0, x1, y0, y1)


def upward(T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n[:, 2] > 1e-12 * (np.abs(n).max(1) + 1e-30)


def top_view(ax, T, title, lim=HALF, grid=True):
    up = upward(T)
    Tu = T[up]
    zc = Tu[:, :, 2].mean(1)
    order = np.argsort(zc)                                  # higher metal drawn last
    ax.add_collection(PolyCollection(Tu[order, :, :2], facecolors=zcolor(zc[order]), edgecolors='none'))
    if grid:
        for s in (-0.225, 0.225):
            ax.plot([-lim, lim], [s, s], 'r--', lw=0.5, alpha=0.6)
            ax.plot([s, s], [-lim, lim], 'r--', lw=0.5, alpha=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    ax.set_title(title, fontsize=10)


def oblique(ax, T, title, lim=HALF, zmax=0.32, elev=32, azim=-55, zscale=1.0, px=900, bar_um=100):
    img, pix, triad, ext = zbuffer(T, elev=elev, azim=azim, lim=lim, zscale=zscale, px=px, zmax=zmax)
    ax.imshow(img, extent=(ext[0], ext[1], ext[2], ext[3]), interpolation='none')
    # scale bar and axis triad in the lower-left corner
    bx, by = ext[0] + 0.06 * (ext[1] - ext[0]), ext[2] + 0.08 * (ext[3] - ext[2])
    ax.plot([bx, bx + bar_um * 1e-3], [by, by], 'k-', lw=3)
    ax.text(bx + bar_um * 1e-3 / 2, by + 0.015 * (ext[3] - ext[2]), f'{bar_um} um (in-plane)', ha='center', va='bottom', fontsize=8)
    tx, ty = ext[0] + 0.06 * (ext[1] - ext[0]), ext[2] + 0.18 * (ext[3] - ext[2])
    L = 0.09 * (ext[1] - ext[0])
    for k, v in triad.items():
        ax.annotate('', xy=(tx + L * v[0], ty + L * v[1]), xytext=(tx, ty), arrowprops=dict(arrowstyle='->', color='k', lw=1))
        ax.text(tx + 1.15 * L * v[0], ty + 1.15 * L * v[1], k, fontsize=9, ha='center', va='center')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def elevation(ax, T, title, lim=0.35, half_w=0.060):
    """side elevation along the chip diagonal: u = (x + y)/sqrt2 is horizontal, the viewer looks along
    w = (x - y)/sqrt2; only the strip |w| < half_w is drawn, which holds the two blades lying on that diagonal
    (seen in profile) and the trap centre.  Back faces are culled, far faces drawn first."""
    R = np.array([[1, 1], [1, -1]]) / np.sqrt(2.0)
    uw = T[:, :, :2] @ R.T                                  # (N,3,2): u, w
    c_u, c_w = uw[:, :, 0].mean(1), uw[:, :, 1].mean(1)
    m = (np.abs(c_w) < half_w) & (np.abs(c_u) <= lim)
    Tk, uwk = T[m], uw[m]
    n = np.cross(Tk[:, 1] - Tk[:, 0], Tk[:, 2] - Tk[:, 0])
    nw = (n[:, 0] - n[:, 1]) / np.sqrt(2.0)                 # normal component along w
    m2 = nw < 0                                             # faces looking toward the viewer (at w -> -inf)
    Tk, uwk = Tk[m2], uwk[m2]
    order = np.argsort(-uwk[:, :, 1].mean(1))               # far faces first
    poly = np.stack([uwk[order][:, :, 0], Tk[order][:, :, 2]], axis=-1)
    ax.add_collection(PolyCollection(poly, facecolors=zcolor(Tk[order][:, :, 2].mean(1)), edgecolors='none'))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.03, 0.32)
    ax.set_aspect('equal')
    ax.set_xlabel('u = (x + y)/sqrt2 (mm)')
    ax.set_ylabel('z (mm)')
    ax.set_title(title, fontsize=10)


def load(d, label):
    T = read_stl(os.path.join(d, label, f'full_{label}.stl'))
    rec = json.load(open(os.path.join(d, label, f'full_{label}_stl.json')))
    return T, rec


def figure_label(d, label, T, rec):
    fig = plt.figure(figsize=(22, 17))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0))
    ax = fig.add_subplot(gs[0, 0])
    top_view(ax, T, f'{label}: full chip, top view (colour = height; red dashes = the former FoV seams)')
    ax = fig.add_subplot(gs[0, 1])
    oblique(ax, T, f'{label}: oblique view of the whole 1350 um chip (z x 2 for visibility)', zscale=2.0, px=1100)
    ax = fig.add_subplot(gs[1, 0])
    oblique(ax, T, f'{label}: central 450 um, depth-buffered (blades to z = 300 um)', lim=0.225, elev=28, azim=-50, px=1100, bar_um=50)
    ax = fig.add_subplot(gs[1, 1])
    elevation(ax, T, f'{label}: side elevation along the chip diagonal (strip |w| < 60 um: two blades in profile)')
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 300))
    cb = fig.colorbar(sm, ax=fig.axes, orientation='horizontal', fraction=0.025, pad=0.03, aspect=60)
    cb.set_label('height z (um)')
    fig.suptitle(f'{label}: unified STL full_{label}.stl -- {rec["tris"]:,} triangles, fused outer skin, '
                 f'{"watertight" if rec["open_or_nonmanifold_edges"] == 0 else str(rec["open_or_nonmanifold_edges"]) + " non-manifold edges"}, '
                 f'volume {rec["volume_um3"]/1e6:.3f}e6 um3' + (f' (nine boxes: {rec["volume_boxes_um3"]/1e6:.3f}e6)' if rec.get("volume_boxes_um3") and abs(rec["volume_boxes_um3"] / rec["volume_um3"] - 1) < 0.05 else ''), fontsize=13)
    out = os.path.join(d, label, f'full_{label}.png')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print('wrote', out, flush=True)


def figure_all(d, data):
    labels = list(data)
    fig = plt.figure(figsize=(8 * len(labels), 17))
    for k, label in enumerate(labels):
        T, rec = data[label]
        ax = fig.add_subplot(2, len(labels), k + 1)
        top_view(ax, T, f'{label}: top view')
        ax = fig.add_subplot(2, len(labels), len(labels) + k + 1)
        oblique(ax, T, f'{label}: oblique, whole chip (z x 2)', zscale=2.0, px=900)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 300))
    cb = fig.colorbar(sm, ax=fig.axes, orientation='horizontal', fraction=0.02, pad=0.03, aspect=70)
    cb.set_label('height z (um)')
    nw = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}.get(len(labels), str(len(labels)))
    fig.suptitle(f'Unified full-chip STLs of the {nw} tape-out states (one fused skin each; 1350 um x 1350 um, mm units)', fontsize=14)
    out = os.path.join(d, 'full_all.png')
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print('wrote', out, flush=True)


def main(d, labels):
    data = {}
    for label in labels:
        T, rec = load(d, label)
        data[label] = (T, rec)
        figure_label(d, label, T, rec)
    figure_all(d, data)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
