"""with_tipmargin40.py (2026-11-06) -- run a script with the drc40 piece threshold lowered from 30 to DRC40_TIP_UM2 (default 25 um2), so the
printable closure (print_closure tips_of / drc40.cut_tips, the mesher's ground cut, the cert40 verdict) cuts tips that would otherwise be
left just under the rule.
Why: the tape-out STL has smooth B-spline walls within 0.6 um of the certified outline, which add up to ~4 um2 (net ~2 um2) at an acute tip.
E2E22SR2 it 259: the RF pedestal tips at the RF0 / IN0 / GROUND_1 junctions (+-349, +-271.5 um and C4 copies) have 28.7 um2 of top outside
the support band on the closure, so print_closure and layout40 keep them (<= 30 um2), and the STL support check (stl_support40.py, 30 um2
on the printed sections) fails them at 30.3-30.8 um2.  A square 90-deg corner of an exact 10-um lip leaves ~22 um2, so 25 um2 leaves
ordinary corners alone.  drc40.py itself is unchanged (the running loops import it); the STL check keeps the 30-um2 rule.
usage: [DRC40_TIP_UM2=25] python3 with_tipmargin40.py <script.py> [script arguments ...]"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drc40 as D4                                          # noqa: E402

D4.CORNER_UM2 = float(os.environ.get('DRC40_TIP_UM2', '25'))
print(f'[tipmargin40] drc40 piece threshold {D4.CORNER_UM2:g} um2 (rule 30 um2; STL wall margin)', flush=True)
script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
