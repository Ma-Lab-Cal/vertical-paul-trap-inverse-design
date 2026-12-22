"""run_guarded_cmd.py -- run a command under the memory guard (codesign/fem_e2e/memguard.run_guarded).
Recreated 2026-10-11 after the machine crash wiped /tmp (the original lived in the session scratchpad).
Usage: python3 run_guarded_cmd.py <need GB> <max cap GB> <command ...>
10/12: exits with the child's return code; 3 when the watchdog tripped (killed for low system memory), so supervisors can resume."""
import sys
sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign/fem_e2e')
import memguard as MG
need, cap = float(sys.argv[1]), float(sys.argv[2])
r, st = MG.run_guarded(sys.argv[3:], need_gb=need, max_cap=cap, name='bemtest', log=print)
print('guard', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in st.items()}, flush=True)
sys.exit(3 if st.get('tripped') else (r['returncode'] if (r['returncode'] or 0) > 0 else (0 if r['returncode'] == 0 else 1)))
