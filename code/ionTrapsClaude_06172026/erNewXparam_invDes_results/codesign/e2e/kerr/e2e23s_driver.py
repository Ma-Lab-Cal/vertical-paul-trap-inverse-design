"""e2e23s_driver.py (2026-11-06) -- e2e23_driver.py (E2E23: E2E22 objective + LLNL 40-um support rule, every flag unchanged) with
drc40/ring_clean.py: degenerate (zero-area) interior rings dropped from the flush RF pedestal, its fill, the ground and the junction-
narrowed tops before the BEM mesh is built, and every loop mesh checked for coincident opposite panels (RuntimeError instead of a
near-singular K0).  E2E22S it 210-212: a 3.18-um zero-area ring of the flush pedestal was walled into two coincident strips and the
surface-noise covariance Q11 jumped 1.645e-3 -> 9.74e-3 (r 4.79e-5 -> 6.37e-5) with the geometry moving <= 5 um.
Usage: as e2e23_driver.py (run_e2e23s.sh)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'drc40')):
    if p not in sys.path:
        sys.path.insert(0, p)
import e2e23_driver as E23                                               # noqa: E402
import ring_clean as RC                                                  # noqa: E402


def main():
    import ground_variants as GV
    E16 = E23.E22.E16
    RC.install(GV, E16.JN, log=lambda m: print(m, flush=True))
    D10, AD = E16.E13.D10, E16.AD
    d10 = D10.main

    def run_d10():                                                       # innermost: after E2E16 sets build_jm_jn and E2E23 its rows
        RC.install_guard(AD, log=lambda m: print(m, flush=True))
        d10()
    D10.main = run_d10
    E23.main()


if __name__ == '__main__':
    main()
