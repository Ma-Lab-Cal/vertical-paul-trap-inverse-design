"""e2e_gap_driver.py -- the end-to-end gate-fidelity campaign (e2e_driver.E2ECampaign) with the 8-12 um separation rule enforced
inside the optimisation (anh_run/kr3_driver.KR3Campaign): flush RF pedestals in every mesh, maximum-gap rows in the DC projection
(each outline sample's nearest metal of any kind must stay within --gap-target), bound fixed from the start (--gap-max-start 12).
Usage: like e2e_driver.py plus the --gap-* options of kr3_driver.py; results in codesign/runs_anh/<tag> (symlinked from e2e_fidelity/runs)."""
from __future__ import annotations
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run')); sys.path.insert(0, HERE)
import kr3_driver as K          # patches anh_driver.build_jm (flush pedestals) and extends the metrics keys
import e2e_driver as E          # E2EEvaluator / E2ECampaign (two-call protocol, GGI objective)
import anh_driver as AD


class E2EGapCampaign(K.KR3Campaign, E.E2ECampaign):
    """MRO: KR3Campaign (gap rows, gap stats, trench stats) -> E2ECampaign (evaluator, fmt) -> anh_driver.Campaign."""

    def __init__(self, a):
        E.E2ECampaign.__init__(self, a)
        self._log(f'[{a.tag}] separation rule inside the campaign: bound {a.gap_max_start:.1f} -> {a.gap_target:.1f} um, {a.gap_rate:.2f} um per accepted iteration, '
                  f'pair search radius {a.gap_reach:.1f} um, flush RF pedestals in every mesh')


def main():
    import argparse, textwrap
    src = open(os.path.join(CO, 'anh_run', 'anh_driver.py')).read()
    body = src[src.index('def main():'):src.index('    a = ap.parse_args()')]
    ap = argparse.ArgumentParser()
    exec(textwrap.dedent(body.split('ap = argparse.ArgumentParser()\n', 1)[1]), dict(argparse=argparse, ap=ap))
    ap.add_argument('--e2e-zeta', type=float, default=1e-4)
    ap.add_argument('--e2e-free-cubic', action='store_true')
    ap.add_argument('--e2e-norefine', action='store_true')
    ap.add_argument('--e2e-workers', type=int, default=7)
    ap.add_argument('--e2e-fd-rel', type=float, default=0.10)
    ap.add_argument('--e2e-fd-rel-sig', type=float, default=0.05)
    ap.add_argument('--e2e-gate-config', default=None)
    ap.add_argument('--gap-target', type=float, default=12.0)
    ap.add_argument('--gap-rate', type=float, default=0.3)
    ap.add_argument('--gap-max-start', type=float, default=12.0)
    ap.add_argument('--gap-reach', type=float, default=35.3)
    a = ap.parse_args()
    if a.floor_on == 'c2c' and a.dc_obj not in ('cancel', 'both'):
        ap.error('--floor-on c2c needs --dc-obj cancel')
    AD.Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'
    AD.Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'
    AD.Campaign.CURV = not a.no_curv_row
    E2EGapCampaign(a).run()


if __name__ == '__main__':
    main()
