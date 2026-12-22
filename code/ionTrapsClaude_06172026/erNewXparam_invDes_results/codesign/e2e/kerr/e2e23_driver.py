"""e2e23_driver.py -- E2E23 campaigns (2026-11-05, user: "That unsupported lip is really bad.  We can't have that, and we also need the
10um overhang, just filling it is no good either.  Rerun the room temperature ... with better DRC"; both 12 K and RT, fresh from the seed):
E2E22 (e2e22_driver.py: objective, configs and every flag unchanged) with the LLNL support rule (>= 20-um support under every 10-um
overhang of the 20/5/5 profile, i.e. every printed top part >= 40 um wide) enforced in the loop (drc40/):
  1. ground: mesh_v2.GND_MIN_W 15 -> 40 um and the ground not supported by a >= 20-um neck cut (drc40.install_ground), in the BEM mesher,
     the flush-pedestal layout, the in-loop closure targets and every closure of this process;
  2. pads: the CAD seed made drc40-legal before iteration 0 (drc40/seed40.py: acute tips rounded with radius 21 um), --pad-wmin 40
     (E2E13 ray width rows, run_e2e23.sh, rows across tips dropped) + DC hold rows at the pad tips (drc40/rows40.py DC_MODE 'hold');
  3. RF pedestal: ball radius of the front blade foot >= 10 um (rows40 RF rows; the pedestal neck is the foot);
  4. fab push guard fabclose.PED_MIN 24 -> 40 um (the flush fill between a pushed pad and the raw pedestal stays >= 40 um wide);
  5. --gap-reach 61 (= 40 + 2 x 10.24 um: pads closer than that cannot hold a ground strip; run_e2e23.sh);
  6. the 5-iteration closed-geometry DRC monitor and the iterate pickers use the drc40 check (drc40.install_check(support_drc)).
Usage: as e2e22_driver.py.  Settings appended to runs_anh/<tag>/drc40_settings.json."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'drc14'), os.path.join(HERE, 'drc15'), os.path.join(HERE, 'drc40')):
    if p not in sys.path:
        sys.path.insert(0, p)
import e2e22_driver as E22                                               # noqa: E402
import drc40 as D4                                                       # noqa: E402
import rows40 as R4                                                      # noqa: E402
import seed40 as S40                                                     # noqa: E402
import support_drc as SD                                                 # noqa: E402
import fabclose as FC                                                    # noqa: E402
from surrogate3d import mesh_v2 as MV                                    # noqa: E402


SEED_INFO = {}


def main():
    import gap_closure                                                   # noqa: F401  (imported before the patch, so it is re-pointed)
    import ground_variants                                               # noqa: F401
    import kr3_driver                                                    # noqa: F401
    D4.install_ground(MV)
    D4.install_check(SD)
    FC.PED_MIN = D4.W_TOP
    import co_geom as G
    init0 = G.initial_spec

    def initial_spec(*a, **kw):                                          # v5: drc40-legal CAD seed (acute pad tips rounded, seed40)
        sp, info = S40.legal_spec(init0(*a, **kw), log=lambda m: print(m, flush=True))
        SEED_INFO.update(info)
        return sp
    G.initial_spec = initial_spec
    E16 = E22.E16
    D7, AD, D10 = E16.D7, E16.AD, E16.E13.D10
    d10 = D10.main

    def run_d10():                                                       # innermost: after the E13 / E14 / E15 / E16 patches
        R4.install(D7, AD, log=lambda m: print(m, flush=True), E13=E16.E13)
        d10()
    D10.main = run_d10
    argv = sys.argv[1:]
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E23'
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    fs = os.path.join(out, 'drc40_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []
    starts.append(dict(gnd_min_w_um=MV.GND_MIN_W * 1e3, ped_min_um=FC.PED_MIN * 1e3, r_pad_um=R4.R_PAD * 1e3, r_foot_um=R4.R_FOOT * 1e3,
                       step_dc_um=R4.STEP_DC * 1e3, step_rf_um=R4.STEP_RF * 1e3, band_um=R4.BAND * 1e3, corner_um2=D4.CORNER_UM2,
                       w_top_um=D4.W_TOP * 1e3, edge_um=D4.EDGE * 1e3, dc_mode=R4.DC_MODE, seed_round_um=S40.R_ROUND * 1e3, started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=argv))
    json.dump(starts, open(fs, 'w'), indent=1)
    print(f'[E2E23] LLNL 40-um support rule: ground >= {MV.GND_MIN_W * 1e3:.0f} um (unsupported ground cut), fab push pedestal guard '
          f'{FC.PED_MIN * 1e3:.0f} um, DRC monitor = drc40', flush=True)
    E22.main()


if __name__ == '__main__':
    main()
