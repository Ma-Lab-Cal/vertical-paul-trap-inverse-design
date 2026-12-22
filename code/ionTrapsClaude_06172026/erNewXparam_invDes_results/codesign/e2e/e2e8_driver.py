"""e2e8_driver.py -- E2E8 (2026-10-05, user request after the E2E7 it 90 fabricability audit: "islands should merge with neighboring
electrodes ... re-optimize").  The E2E7 problem (all E2E7 design variables, physics, floors, gap rule, trust region, head / zigzag rows,
stop rule) re-optimised FROM THE CAD SEED with
  1. ground islands merged into the flush RF pedestal in every mesh (kr3_driver.MERGE_ISLANDS -> ground_variants.podium_flush
     merge_islands): the optimiser never sees a floor patch inside the electrode field that the fabricated chip would not have
     (E2E7 had one between OUT and the pedestal from it ~60 on);
  2. the exact non-physics accelerations of fastloop.py (hand-off HANDOFF_FAST_LOOP_2026-10-05.md items R1, R3a, R3b, R4a, R8 and the
     sanitize_ground Phi reuse; validated by the fastloop_ab.py replay on E2E7 iterations);
  3. certification (e2e7_certify.py) with the two-stage closure (gap_closure.close_gaps: islands / slivers / junction tips merge into the
     neighbouring electrodes; exported ground = the mesher's ground) and the trench DRC on the BEM mesh itself (mesh_drc.py).
Usage: exactly as e2e7_driver.py, plus --no-fastloop / --no-merge-islands (A/B switches).  Settings recorded in runs_anh/<tag>/e2e8_settings.json."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CO, 'anh_run')); sys.path.insert(0, os.path.join(CO, 'pkg'))
import e2e7_driver as D7                                                    # noqa: E402
import fastloop as FL                                                       # noqa: E402
import kr3_driver as K3                                                     # noqa: E402


def main():
    argv = sys.argv[1:]
    fast, merge = '--no-fastloop' not in argv, '--no-merge-islands' not in argv
    sys.argv = [D7.__file__] + [x for x in argv if x not in ('--no-fastloop', '--no-merge-islands')]
    msgs = []
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E8'
    out = os.path.join(CO, 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    if fast:
        FL.LOG_FILE = os.path.join(out, 'log.txt')                         # projection-guard events go to the run log
        FL.apply(lambda m: msgs.append(m))
    K3.MERGE_ISLANDS = merge
    msgs.append(f'[E2E8] fastloop {"ON" if fast else "off"}, ground islands merged into the flush pedestal {merge}')
    with open(os.path.join(out, 'log.txt'), 'a') as f:
        for m in msgs:
            print(m, flush=True)
            f.write(m + '\n')
    fs = os.path.join(out, 'e2e8_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []                 # one entry per (re)start
    starts.append(dict(fastloop=fast, merge_islands=merge, flags=dict(FAST_SPLINE=FL.FAST_SPLINE, PROJ_GUARD=FL.PROJ_GUARD, FAST_GREEDY=FL.FAST_GREEDY,
                                                                       FAST_SANITIZE=FL.FAST_SANITIZE, FAST_RASTER=FL.FAST_RASTER),
                       started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=argv))
    json.dump(starts, open(fs, 'w'), indent=1)
    D7.main()


if __name__ == '__main__':
    main()
