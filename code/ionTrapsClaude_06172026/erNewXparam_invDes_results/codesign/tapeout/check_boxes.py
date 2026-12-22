"""check_boxes.py -- validation + renders of the FoV tape-out boxes: reads every <label>_fov_r*c*.stl (binary),
checks extents against the box, watertightness (edge manifoldness) and volume, and renders a 3-D overview
of the 9 boxes plus top views into tapeout/<label>/check_<label>.png and check_<label>.json."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
FOV, HALF1 = 0.450, 0.675


def read_stl(path):
    with open(path, 'rb') as f:
        f.read(80)
        n = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
        rec = np.frombuffer(f.read(n * 50), dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return rec['v'].astype(float)


def stats(T, box):
    V = T.reshape(-1, 3)
    key = np.round(V, 7)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    vol = float(np.einsum('ij,ij->i', T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0)
    bb = V.min(0).tolist() + V.max(0).tolist()
    x0, y0, x1, y1 = box
    inside = bb[0] >= x0 - 1e-6 and bb[3] <= x1 + 1e-6 and bb[1] >= y0 - 1e-6 and bb[4] <= y1 + 1e-6
    return dict(tris=int(len(T)), volume_um3=vol * 1e9, bbox_mm=bb, inside_box=bool(inside),
                open_edges=int((cnt != 2).sum()), zmax_um=bb[5] * 1e3, zmin_um=bb[2] * 1e3)


def main(label):
    d = os.path.join(HERE, label)
    boxes = json.load(open(os.path.join(d, f'boxes_{label}.json')))
    out = {}
    fig = plt.figure(figsize=(22, 14))
    axs3 = [fig.add_subplot(2, 3, k + 1, projection='3d') for k in range(3)]
    axt = fig.add_subplot(2, 1, 2)
    cols = plt.cm.tab20(np.linspace(0, 1, 20))
    for k, (name, b) in enumerate(sorted(boxes.items())):
        T = read_stl(os.path.join(d, f'{name}.stl'))
        st = stats(T, b['box'])
        st.update(n_solids=b['n_solids'], solids=b['solids'], step_MB=b['step_MB'], stl_MB=b['stl_MB'])
        out[name] = st
        c = T.mean(1)
        # top view of all 9 boxes (triangles coloured per box)
        axt.add_collection(matplotlib.collections.PolyCollection(T[:, :, :2], facecolors=cols[k % 20], edgecolors='none', alpha=0.6))
        x0, y0, x1, y1 = b['box']
        axt.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 'r-', lw=0.8)
        axt.text(0.5 * (x0 + x1), y1 - 0.02, name.split('_')[-1], ha='center', fontsize=8, color='r')
    axt.set_xlim(-0.7, 0.7)
    axt.set_ylim(-0.7, 0.7)
    axt.set_aspect('equal')
    axt.set_title(f'{label}: the 9 FoV STLs (top view, one colour per box)')
    for ax, name in zip(axs3, [f'{label}_fov_r1c1', f'{label}_fov_r0c1', f'{label}_fov_r0c0']):
        T = read_stl(os.path.join(d, f'{name}.stl'))
        zc = T[:, :, 2].mean(1)
        col = plt.cm.viridis((zc - zc.min()) / (zc.max() - zc.min() + 1e-12))
        ax.add_collection3d(Poly3DCollection(T, facecolors=col, edgecolors='none'))
        b = boxes[name]['box']
        ax.set_xlim(b[0], b[2])
        ax.set_ylim(b[1], b[3])
        ax.set_zlim(-0.02, 0.32)
        ax.set_box_aspect((1, 1, 0.75))
        ax.view_init(elev=30, azim=-50)
        ax.set_title(f'{name}: {out[name]["tris"]} tris, {out[name]["n_solids"]} solids, open edges {out[name]["open_edges"]}', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(d, f'check_{label}.png'), dpi=110)
    json.dump(out, open(os.path.join(d, f'check_{label}.json'), 'w'), indent=1)
    for name, st in sorted(out.items()):
        print(f'{name}: solids {st["n_solids"]:2d} tris {st["tris"]:6d} vol {st["volume_um3"]:10.0f} um3 inside {st["inside_box"]} open_edges {st["open_edges"]} z [{st["zmin_um"]:.1f}, {st["zmax_um"]:.1f}] um')


if __name__ == '__main__':
    main(sys.argv[1])
