"""blade_sections22.py -- horizontal sections of the RF blades of the print files (2026-11-04, NCS Fig. 4).

The tape-out STL of each design (rev 2 package; it0 for the seed) is cut at heights z with codesign/tapeout/stl_sections.section
(ray-parity classification of the noded section arrangement). The section of the blade in the first quadrant (x, y > 0) is kept.
It is rotated by -45 deg so that the diagonal on which the blade stands runs along +u. v is the coordinate across the diagonal.
-> out/blade_sections.json {design: {z_um: WKT in um (u, v)}}, plus the width across the diagonal per height."""
import json
import os
import sys

import numpy as np
from shapely import wkt
from shapely.affinity import rotate, scale
from shapely.geometry import box

sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign/tapeout')
import stl_sections as SS                                                   # noqa: E402
import data22 as D                                                          # noqa: E402

STL = dict(seed=f'{D.PKG}/it0/full_it0.stl', E2E22=f'{D.PKG}/E2E22_it199/full_E2E22_it199.stl',
           E2E22R=f'{D.PKG}/E2E22R_it199/full_E2E22R_it199.stl')
# 12/16: the printed manuscript designs (11/08 combined package)
_C = D.CO + '/tapeout/tapeout_11082026_LLNL_combined'
STL.update(E2E23B2=f'{_C}/E2E23B2_it199/full_E2E23B2_it199.stl', E2E23R=f'{_C}/E2E23R_it199/full_E2E23R_it199.stl')
ZS = [40.0, 70.0, 100.0, 130.0, 160.0, 190.0, 220.0, 250.0, 280.0]
out = {}
for name, p in STL.items():
    tri = SS.read_stl(p)                                                    # um
    tri = tri[tri[:, :, 2].max(1) > 32.0]                                   # blades only (pads are 30 um high)
    res, width = {}, {}
    for z in ZS:
        g, _, _ = SS.section(tri, z)
        q = g.intersection(box(0, 0, 2000, 2000))
        q = rotate(q, -45, origin=(0, 0))
        res[f'{z:g}'] = q.wkt
        b = q.bounds
        width[f'{z:g}'] = dict(across_um=b[3] - b[1], along_um=b[2] - b[0], area_um2=q.area, u_min_um=b[0])
        print(name, z, f'width across {b[3] - b[1]:.1f} um, along {b[2] - b[0]:.1f} um, inner edge {b[0]:.1f} um', flush=True)
    out[name] = dict(sections=res, width=width)
os.makedirs(D.OUT, exist_ok=True)
json.dump(out, open(f'{D.OUT}/blade_sections.json', 'w'))
print('wrote', f'{D.OUT}/blade_sections.json')
