"""fig4_devices.py -- Fig. 4 of the NCS manuscript (2026-11-04; 11/10: three columns, two rows; 11/16: one row, close-ups only, user request).

Columns: the starting trap (it0), the cryogenic design and the room-temperature design.
One row: close-up of the four RF blades.
12/15: default = SEMs of the printed chips (out/sem_real/<design>_centre.png, sem_real22.py: it0; 12/16: E2E23B2 it 199, E2E23R it 199);
--cad = the earlier CAD renders of the tape-out STL (out/sem/<design>_centre.png, render_sem.py) -> fig4_devices_cad.
Output: figures/fig4_devices.pdf / .png"""
import json
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

import data22 as D

D.style()
COLS = [('it0', 'seed', 'conventional design'), (D.DES['k12'], 'k12', 'cryogenic design (12 K)'), (D.DES['rt'], 'rt', 'room-temperature design')]
ROWS = [('centre', (0.0, 1.0, 0.0, 1.0), 100)]
WMM, GAP, TOP, RGAP = 183.0, 1.6, 5.0, 5.0                             # figure width, column gap, top margin, row gap (mm)
cw = (WMM - 2 * GAP) / 3


CAD = '--cad' in sys.argv                                              # 11/17 (user): renders without the placeholder tag -> fig4_devices_cad
BLANK = '--blank' in sys.argv                                          # 11/17 (user): blank grey placeholders -> fig4_devices_blank
SRC = f'{D.OUT}/sem' if CAD or BLANK else f'{D.OUT}/sem_real'          # 12/15: real SEMs by default


def aspect(view, crop):
    h, w = mpimg.imread(f'{SRC}/it0_{view}.png').shape[:2]
    return (crop[3] - crop[2]) * h / ((crop[1] - crop[0]) * w)


hs = [cw * aspect(v, c) for v, c, _ in ROWS]
HMM = TOP + hs[0]
fig = plt.figure(figsize=(WMM * D.MM, HMM * D.MM))



def sem(ax, name, crop, bar_um):
    if BLANK:
        ax.axis('off')
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=D.SEM_BLANK, lw=0))
        return
    im = mpimg.imread(f'{SRC}/{name}.png')
    meta = json.load(open(f'{SRC}/{name}.json'))
    h, w = im.shape[:2]
    x0, x1, y0, y1 = int(crop[0] * w), int(crop[1] * w), int(crop[2] * h), int(crop[3] * h)
    ax.imshow(im[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=1 if im.max() <= 1 else 255, aspect='auto')
    ax.axis('off')
    c = im[y0:y1, x0:x1]
    patch = c[int(0.80 * c.shape[0]):, :int(0.30 * c.shape[1])] / (1.0 if c.max() <= 1 else 255.0)
    ink = '#111111' if patch.mean() > 0.62 else 'white'                # 12/15: dark bar on the bright room-temperature SEM
    D.scale_bar(ax, x1 - x0, meta['um_per_px_horizontal'], bar_um, f'{bar_um} µm', color=ink)


ytops = [HMM - TOP]
for r, (view, crop, bar) in enumerate(ROWS):
    for c, (run, env, lab) in enumerate(COLS):
        a = fig.add_axes([c * (cw + GAP) / WMM, (ytops[r] - hs[r]) / HMM, cw / WMM, hs[r] / HMM])
        sem(a, f'{run}_{view}', crop, bar)
        D.panel(a, 'abc'[c], x=0.0, y=1.01)
        if r == 0:
            a.text(0.055, 1.012, lab, transform=a.transAxes, ha='left', va='bottom', fontsize=8.5, color=D.COL[env], fontweight='bold')
D.save(fig, 'fig4_devices_blank' if BLANK else 'fig4_devices_cad' if CAD else 'fig4_devices', min_pt=D.MAIN_MIN_PT)
