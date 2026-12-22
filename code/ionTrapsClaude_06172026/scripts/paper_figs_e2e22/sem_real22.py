"""sem_real22.py -- crops of the scanning electron micrographs of the printed chips (2026-12-15), for Figs. 1b and 3.

Source: the LLNL SEMs in tapeout_11082026_LLNL_combined/SEMs (FEI/Thermo TIFF, ETD secondary electrons, 15 kV, 30 deg stage tilt,
100x). Each image was matched to its print file by cross-correlating its trench lines with the top-view trench masks of the
tape-out STLs (job scratch semmatch/match.py): S1_068 = it0 (rational design), S1_053 = E2E22S3 it 259 (printed cryogenic design),
S2_033 = E2E22SR2 it 259 (printed room-temperature design); best score 0.35-0.47, every other design <= 0.25.
12/16: all ten SEMs matched (semmatch/allout): S1_048 / S2_030 = E2E23B2 it 199 (12 K), S1_046 / S1_051 / S1_066 = E2E23R it 199 (RT),
best 0.36-0.49, next design <= 0.25. The manuscript now uses E2E23B2 / E2E23R.
CHIP gives the chip centre (pixels) found by that match.

Processing: crop, then a linear levels stretch between the 0.3 and 99.7 percentiles of the crop. Nothing else.
The image horizontal is undistorted (pixel width from the TIFF tags); the vertical is foreshortened by cos(30 deg), so scale bars are
horizontal.

usage: python3 sem_real22.py      -> out/sem_real/<name>.png + .json"""
import json
import os
import re

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SEMS = ('/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign/tapeout/'
        'tapeout_11082026_LLNL_combined/SEMs')
OUT = os.path.join(HERE, 'out', 'sem_real')
CHIP = {'S1_053': (1530.1, 1004.1), 'S1_068': (1530.1, 1060.6), 'S2_033': (1503.4, 1045.2),
        'S1_048': (1518.2, 1055.4), 'S2_030': (1530.1, 1016.9), 'S1_066': (1533.0, 1024.6), 'S1_046': (1515.2, 1029.8),
        'S1_051': (1583.4, 1014.4)}
DESIGN = {'S1_053': 'E2E22S3_it259', 'S1_068': 'it0', 'S2_033': 'E2E22SR2_it259', 'S1_048': 'E2E23B2_it199', 'S2_030': 'E2E23B2_it199',
          'S1_066': 'E2E23R_it199', 'S1_046': 'E2E23R_it199', 'S1_051': 'E2E23R_it199'}
# name: (SEM, field width um, aspect w/h, upward shift of the crop centre from the chip centre, um in the image)
CROPS = {'E2E22_hero': ('S1_053', 1150.0, 84 / 55, 70.0),              # Fig. 1b (84 x 55 mm panel); slide 17
         'it0_centre': ('S1_068', 720.0, 4 / 3, 90.0),                 # Fig. 3a-c (4:3 panels)
         'E2E22_centre': ('S1_053', 720.0, 4 / 3, 90.0),
         'E2E22R_centre': ('S2_033', 720.0, 4 / 3, 40.0),             # its wider blade feet sit lower
         # 12/16 (user): the manuscript designs are the printed E2E23B2 (12 K) and E2E23R (RT), it 199. Best-looking images:
         # S1_048 (S2_030 charges: dark lower blades, banding) and S1_066 (S1_046 / S1_051 carry debris flakes)
         'E2E23B2_hero': ('S1_048', 1150.0, 84 / 55, 70.0),                # Fig. 1b
         'E2E23B2_centre': ('S1_048', 720.0, 4 / 3, 90.0),                 # Fig. 3b
         'E2E23R_centre': ('S1_066', 720.0, 4 / 3, 40.0)}                  # Fig. 3c


def load(sem):
    im = Image.open(os.path.join(SEMS, sem + '.tif'))
    tags = ' '.join(v.decode('latin1', 'ignore') if isinstance(v, bytes) else str(v) for v in im.tag_v2.values())
    px_um = float(re.search(r'PixelWidth=([0-9.eE+-]+)', tags).group(1)) * 1e6
    a = np.asarray(im).astype(np.float64)
    return (a.mean(axis=2) if a.ndim == 3 else a), px_um


def crop(name):
    sem, width_um, aspect, up_um = CROPS[name]
    a, px = load(sem)
    cx, cy = CHIP[sem]
    w = width_um / px
    h = w / aspect
    x0, y0 = int(round(cx - w / 2)), int(round(cy - up_um / px - h / 2))
    x1, y1 = x0 + int(round(w)), y0 + int(round(h))
    assert x0 >= 0 and y0 >= 0 and x1 <= a.shape[1] and y1 <= int(0.93 * a.shape[0]), (name, x0, y0, x1, y1)  # clear of the databar
    c = a[y0:y1, x0:x1]
    lo, hi = np.percentile(c, [0.3, 99.7])
    g = np.clip((c - lo) / (hi - lo), 0, 1) * 255.0
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(g.round().astype(np.uint8)).save(os.path.join(OUT, name + '.png'))
    meta = dict(name=name, sem=sem + '.tif', design=DESIGN[sem], crop_px=[x0, y0, x1, y1], um_per_px_horizontal=px,
                tilt_deg=30.0, levels=[float(lo), float(hi)], note='SEM of the printed chip, cropped and level-stretched only')
    json.dump(meta, open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
    print('wrote', os.path.join(OUT, name + '.png'), c.shape)


if __name__ == '__main__':
    import sys
    for n in (sys.argv[1:] or CROPS):
        crop(n)
