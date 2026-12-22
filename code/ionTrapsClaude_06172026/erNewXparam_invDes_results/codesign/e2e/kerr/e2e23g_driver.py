"""e2e23g_driver.py (2026-11-06) -- e2e23s_driver.py (E2E23 objective, flags and drc40 rows + drc40/ring_clean.py) with drc40/head_guard.py:
the certifier's feasibility floors held in the loop (E2E22S / E2E22S2 it 204: shim heads 611/678 -> 517/486 V/m in one step, below the
certifier's 600 V/m; E2E22SR: C22 parked at 0.56497 < the certifier's 0.5655).  a2 restore after the scalar block, a heads / C22 step guard
(rejected candidate -> state kept, persisted as cand_it<it>.pkl, next step halved), stall stop, loop C22 floor 0.5665.
Usage: as e2e23_driver.py (run_e2e23g.sh)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'drc40')):
    if p not in sys.path:
        sys.path.insert(0, p)
import e2e23_driver as E23                                               # noqa: E402
import ring_clean as RC                                                  # noqa: E402
import head_guard as HG                                                  # noqa: E402


def main():
    import ground_variants as GV
    E16 = E23.E22.E16
    lg = lambda m: print(m, flush=True)
    RC.install(GV, E16.JN, log=lg)
    D10, AD = E16.E13.D10, E16.AD
    d10 = D10.main

    def run_d10():                                                       # innermost: after E2E16 sets build_jm_jn and E2E23 its rows
        RC.install_guard(AD, log=lg)
        HG.install(sys.modules['e2e5_driver'], sys.modules['e2e7_driver'], log=lg)
        d10()
    D10.main = run_d10
    E23.main()


if __name__ == '__main__':
    main()
