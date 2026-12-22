"""e2e23h_driver.py (2026-11-06) -- e2e23g_driver.py (E2E23 objective and flags, drc40 rows, ring_clean, head_guard) with drc40/strip_rows.py:
pad-strip rows on the loop and certification blade builders, a post-step strip check, inverted STRIP panels rejected in the loop mesh,
RF retries in the rebuild ladder, and a stop (SystemExit 5) instead of the e2e5 (0, 0) fallback.  E2E23B (11/06): the pad strip folded at
the front-foot neck from it 14-15 and the geometry froze at it 17 for 24 iterations (strip_rows.py note).
Usage: as e2e23_driver.py (run_e2e23h.sh)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'drc40')):
    if p not in sys.path:
        sys.path.insert(0, p)
import e2e23_driver as E23                                               # noqa: E402
import ring_clean as RC                                                  # noqa: E402
import head_guard as HG                                                  # noqa: E402
import strip_rows as SR                                                  # noqa: E402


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
        SR.install(sys.modules['e2e7_driver'], AD, log=lg)
        d10()
    D10.main = run_d10
    E23.main()


if __name__ == '__main__':
    main()
