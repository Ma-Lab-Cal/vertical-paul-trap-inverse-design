"""render_snapshots22.py -- net-coloured renders of loop iterates of E2E22 / E2E22R for the NCS manuscript (2026-11-04).

The geometry is the loop's own BEM surface model of each iterate (render_e2e18.loop_mesh: N is checked against
metrics.csv). It is drawn with render_e2e18's unchanged renderer and net colours, but written to PF22/out/snap/.

usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate, DISPLAY=:1):
  python3 render_snapshots22.py <run>:<it> ...   -> out/snap/<run>_it<it>{,_centre}.png + <run>_it<it>.json"""
import json
import os
import sys

sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/e2e_fidelity/'
                   'E2E18_CAMPAIGNS_2026-10-23/scripts')
import render_e2e18 as RE                                                 # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'snap')
os.makedirs(OUT, exist_ok=True)
# whole 1-mm cell from the slide camera, and the central region
VIEW_CELL = dict(RE.VIEW_CELL, size=(1600, 1200))
VIEW_CENTRE = dict(RE.VIEW_CENTRE, size=(1600, 1200))

for a in sys.argv[1:]:
    run, it = a.split(':')[0], int(a.split(':')[1])
    jm, info = RE.loop_mesh(run, it)
    nets = RE.nets_of(jm)
    RE.rs_render(nets, os.path.join(OUT, f'{run}_it{it}.png'), VIEW_CELL, RE.FLOOR_PLANE)
    RE.rs_render(nets, os.path.join(OUT, f'{run}_it{it}_centre.png'), VIEW_CENTRE, RE.FLOOR_PLANE)
    json.dump(info, open(os.path.join(OUT, f'{run}_it{it}.json'), 'w'), indent=1, default=str)
