"""extract_controls22.py -- design variables of a loop iterate for Fig. 1e (2026-11-13): the RF-blade control points phi (13 heights x
30 points on the half cross-section, (u along the diagonal, v across), mm) and the DC cap outlines of the sector |y| <= x with the
B-spline control knots (pad_param.Outline, 10-um spacing; knots fixed at the chip edge flagged), centre-box top outline and pedestal.
Loaded with e2e3_bem.load_state (runs_anh/<run>/phi_it<it>.txt, spec_gen<it>.npz, podium_it<it>.wkt).
usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate): python3 extract_controls22.py E2E22 199 -> out/controls_<run>_it<it>.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/e2e_fidelity/E2E18_CAMPAIGNS_2026-10-23/scripts')
import render_e2e18 as RE                                              # noqa: E402  (sets the codesign paths)
import e2e7_certify as C7                                              # noqa: E402
import pad_param as PP                                                 # noqa: E402
from shapely.geometry import Polygon                                   # noqa: E402

run, it = sys.argv[1], int(sys.argv[2])
phi, spec, pod = C7.EB.load_state(os.path.join(RE.CO, 'runs_anh', run), it)
out = dict(run=run, it=it, phi=phi.tolist(), cb_top=np.asarray(spec.cb_top).tolist(), pod=np.asarray(pod.exterior.coords).tolist())
for nm, Q in (('OUT', spec.Q_OUT), ('IN', spec.Q_IN)):
    o = PP.Outline(nm, Polygon(Q))
    out[nm] = dict(outline=np.asarray(Q).tolist(), knots=np.asarray(o.knots_xy()).tolist(), fixed=np.asarray(o.knot_fixed).tolist())
json.dump(out, open(f'{HERE}/out/controls_{run}_it{it}.json', 'w'))
print('wrote', f'{HERE}/out/controls_{run}_it{it}.json', {k: len(out[k]['knots']) for k in ('OUT', 'IN')})
