#!/bin/bash
# run_e2e23h.sh (2026-11-06) -- run_e2e23g.sh with e2e23h_driver.py (= e2e23g_driver.py + drc40/strip_rows.py: pad-strip rows on the loop and
# certification blade builders, post-step strip check, inverted STRIP panels rejected, RF retries in the rebuild ladder, SystemExit 5 instead
# of a silent geometry freeze).  Everything else unchanged.
# Usage: as run_e2e23.sh.
# run_e2e23g.sh (2026-11-06) -- run_e2e23s.sh with e2e23g_driver.py (= e2e23s_driver.py + drc40/head_guard.py: a2 restore after the scalar
# block, shim-heads / C22 step guard with the state kept on rejection and the next step halved, stall stop, loop C22 floor 0.5665; the
# C32/C42 caps keep --c22-floor 0.5655).  Everything else unchanged.
# Usage: as run_e2e23.sh.
# run_e2e23s.sh (2026-11-06) -- run_e2e23.sh with e2e23s_driver.py (= e2e23_driver.py + drc40/ring_clean.py: degenerate interior rings
# dropped from the flush pedestal / ground / narrowed tops before meshing, coincident-panel guard on every loop mesh).  Everything else unchanged.
# Usage: as run_e2e23.sh.
# run_e2e23.sh (2026-11-05) -- one E2E23 campaign run: run_e2e22.sh (E2E22 objective, configs cfg/E2E22_12K.json / cfg/E2E22R_RT.json,
# every flag unchanged) with e2e23_driver.py (LLNL 40-um support rule in the loop: ground >= 40 um with unsupported ground cut, DC ball
# rows at the loop-pad faults, RF front-foot ball radius >= 10 um, fab push pedestal guard 40 um, drc40 monitor; v5 11/05 20:55: drc40-legal
# seed (seed40) + DC hold rows at the pad tips) and
#   --pad-wmin 40 (was 35) and --gap-reach 61 (was 35.3; = 40 + 2 x 10.24 um).
# Usage: ENVN=12K|RT CFG=<cfg> bash run_e2e23.sh <tag> <iters> [fresh|resume]
#   env: CODESIGN_LAMBDA_URL (BEM server), PY (python), GUARD=0 to skip run_guarded_cmd, CFG (config path)
TAG=${1:?tag}; ITERS=${2:?iters}; MODE=${3:-fresh}
ENVN=${ENVN:?ENVN}
R=/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results
X=$R/e2e_fidelity/E2E20_2026-10-27
X18=$R/e2e_fidelity/E2E18_CAMPAIGNS_2026-10-23
RUN=$R/e2e_fidelity/runs/$TAG
mkdir -p $RUN
[ -e $R/codesign/runs_anh/$TAG ] || ln -s $RUN $R/codesign/runs_anh/$TAG
CFG=${CFG:?CFG}                                              # cfg/E2E22_12K.json or cfg/E2E22R_RT.json
[ "$MODE" = "resume" ] && [ -f $RUN/v6_config.json ] && CFG=$RUN/v6_config.json   # resume: the run's own copy (CLI values match it)
if [ "$ENVN" = "12K" ]; then ANCHOR=K12; else ANCHOR=RT; fi
J="import json,sys;c=json.load(open('$CFG'))"
STRAY=$(python3 -c "$J;print(c['cli']['stray'])"); KERR=$(python3 -c "$J;print(c['cli']['kerr'])")
CALIB=$(python3 -c "$J;print(c['calib'])"); GC=$(python3 -c "$J;print(c['gate_config'])")
RHOMAX=$(python3 -c "$J;print(c['e2e20_launch']['rho_max'])"); RHOMIN=$(python3 -c "$J;print(c['e2e20_launch']['rho_min'])")
TMAX=$(python3 -c "$J;print(c['e2e20_launch']['T_max_s'])"); TINIT=$(python3 -c "$J;print(c['e2e20_launch']['T_init_s'])")
ELN=$(python3 -c "$J;print(c['e2e20_launch']['electrode_noise_V_rtHz'])"); BIAS=$(python3 -c "$J;print(c['e2e20_launch']['bias_cancel_Vpm'])")
RFV=$(python3 -c "$J;print(c['e2e22']['V_max'])")
if [ "$MODE" = "fresh" ]; then cp -f $GC $RUN/gate_config_axial4.json; cp -f $CFG $RUN/v6_config.json; fi   # resume keeps the run's own copies
cd /home/openam/Desktop/Nate/ionTrapsSurrogate
export CODESIGN_LAMBDA_URL=${CODESIGN_LAMBDA_URL:-http://127.0.0.1:8765/} RICH_MESH_MEM_GB=24 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=1
export E2E_SCRATCH=$RUN/scratch
FLAGS="--tag $TAG --stray $STRAY --kerr $KERR --objective-version 4 --electrode-noise $ELN --no-a2-hinge --anchor $ANCHOR --calib $CALIB --e2e-gate-config $RUN/gate_config_axial4.json --geo-batch --scal-lr 0.02 --dc-adam-keep --z-ion 0.180 --nu 80 --nv 40 --h-pad 0.006 --vmax 12 --c22-floor 0.5655 --c2-floor 2.476e-05 --dc-adam-only --shim-min 600 --iters $ITERS --no-stop-met --stop-flat-n 8 --stop-flat-tol 2e-4 --rf-tol 0.3 --rf-tol-rel --dc-lr 1e-3 --dc-lr-min 5e-4 --dc-sched 100 --tol-a 0.15 --mem-limit-gb ${MEM_LIMIT_GB:-70} --gap-max-start 12 --gap-target 12 --gap-rate 0.2 --gap-reach 61 --tau-init 1.5e-6 --z-free --z-min 0.140 --z-max 0.240 --capsule-half 0.010 --z-lr-um 1.0 --raman --rho-max $RHOMAX --rho-min $RHOMIN --confinement shared --T-max $TMAX --T-init $TINIT --rf-vmax $RFV"
FAB="--fab-allow0 6 --fab-allow-end 0.8 --fab-close-it 84 --fab-step 1.0 --fab-step-late 1.5 --fab-edge closure"   # as run H
EXTRA=""; [ "$MODE" = "resume" ] && EXTRA="--resume"
PY=${PY:-/bin/python3}
CMD="$PY $X18/scripts/audit_run.py $R/codesign/e2e/kerr/e2e23h_driver.py $FLAGS --bias $BIAS --v6-config $RUN/v6_config.json --pad-wmin 40 --stop-flat-n 0 --drc-every 5 $FAB $EXTRA"
echo "# $(date): start $TAG E2E23h $ENVN ($MODE; V_rf <= $RFV V, Omega_rf corner; anchor $ANCHOR calib $CALIB stray $STRAY kerr $KERR bias $BIAS rho_max $RHOMAX T_max $TMAX T_init $TINIT; server $CODESIGN_LAMBDA_URL)" >> $RUN/supervisor.log
if [ "${GUARD:-1}" = "1" ]; then
  python3 $R/e2e_fidelity/tools/run_guarded_cmd.py ${GUARD_NEED:-40} ${GUARD_CAP:-40} $CMD >> $RUN/stdout.txt 2>&1 < /dev/null   # 10/28: need settable (E2E20 pair used ~19 GB each)
else
  $CMD >> $RUN/stdout.txt 2>&1 < /dev/null
fi
rc=$?; echo "# $(date): driver exited with code $rc" >> $RUN/supervisor.log; exit $rc
