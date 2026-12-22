#!/bin/bash
# run_tapeout_e2e23r199b.sh (2026-11-07) -- run_tapeout_e2e23r199.sh with the cell built from the trace-straightened closure: the first
# build stopped in seam_layout.trace_edges ("certified RF trace edges not straight before the cut (spread 0.060 um)"): the ground beside the
# low-w trace edge slants by 0.086 deg near the cell corner and the print closure regrew the trace to it.  tapeout/trace_straighten.py holds
# that trace edge and the ground edge at their values 45 um before the cut (RF -1.66 um2, ground +1.66 um2 per copy, trench 10.242 um kept)
# -> work_11072026_E2E23R/E2E23R_closed_it199_tracefix.wkt.json, read by the cell build and the rule maps (TAPEOUT_CLOSED_WKT); the
# certified closure file is not touched.  Otherwise identical:
# run_tapeout_e2e23r199.sh (2026-11-07) -- final evaluation + printable files of the room-temperature campaign's LAST iterate, E2E23R it 199
# (user 11/07: printout of it0, E2E23R it199, E2E23B2, E2E22S3 it 259, E2E22SR2 it 259).  run_tapeout_e2e23b2.sh for an RT design, except
#   - the drc40 width scan ignores erosion crumbs < 0.001 um2 (drc40/with_crumb40.py) in the certification, the cell build and the rule
#     maps: it 199 was rejected on 11/06 for "narrowest pad 31.0 um", a 4.4e-5 um2 GEOS crumb under a corner of the IN pad top edge at
#     (410, 325) um; the IN pad's narrowest section is 40.8 um (scan with crumbs ignored 41.0 um);
#   - certification output in runs/E2E23R/cert_it199 (cert_global holds the it 197 certification of the 11-06 package; left untouched),
#     fine BEM on the Modal B200 tunnel under the key E2E23R (modal_e2e22s/modal_bem_tunnel.py --tags E2E23R);
#   - this runner writes an intermediate package (no README, no zip): the hand-off package with all five states is assembled and checked
#     by assemble_print_1107.sh.
# Usage: run_tapeout_e2e23r199.sh   (skip-if-done at every stage)
E=/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results
T=$E/codesign/tapeout
KR=E2E23R
IT=199
ENVN=rt
OTH=k12
UKEY=E2E23R
DATE=11072026
W=$T/work_${DATE}_${KR}
PKG=$T/tapeout_${DATE}_LLNL_${KR}
W0=$T/work_11062026_it0fix2
P0=$T/tapeout_11062026_it0fix2
WR=$T/work_11042026_E2E22_rev2
L=${KR}_it${IT}
export PKG_RUNS="$KR:$IT:$ENVN" PKG_DATE=$DATE PKG_SMOOTH=1 PKG_NO_ASPRINTED=1 PKG_IT0_REBUILD=1 PKG_SEAM=1
export SMOOTH_STAIR_UM=2.5
export SMOOTH_MIN_STEP_UM=0.1
K=$E/codesign/e2e/kerr
F=$E/e2e_fidelity/runs
SUR=/home/openam/Desktop/Nate/ionTrapsSurrogate
G="python3 $E/e2e_fidelity/tools/run_guarded_cmd.py"
CERT=$K/e2e23s_certify.py
export DRC40_TIP_UM2=25 DRC40_CRUMB_UM2=0.001
TM="/bin/python3 $K/drc40/with_tipmargin40.py"
CR=$K/drc40/with_crumb40.py
export RICH_MESH_MEM_GB=12 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
BENV="TAPEOUT_C4_COPIES=1 TAPEOUT_CORNER_MERGE=1 TAPEOUT_PAD_TRIM_UM=8.25 TAPEOUT_CB_LIP_TRIM_UM=8.6"
SELFX=$T/stl_selfx.py
mkdir -p $W/checks $PKG/it0 $PKG/design_rule
CWO=$E/codesign/runs_anh/$KR/closed_it$IT.wkt.json
O=$F/$KR/cert_it$IT
LOG=$W/run_tapeout_e2e23r199b.log
CWB=$W/${KR}_closed_it${IT}_tracefix.wkt.json
log() { echo "[$(date '+%m-%d %T')] $*" | tee -a $LOG; }
ok() { grep -q "'tripped': False" "$1" && grep -q "'returncode': 0" "$1"; }
done_cert() { [ -f "$1" ] && python3 -c "import json,sys; sys.exit(0 if 't' in json.load(open('$1')) else 1)" 2>/dev/null; }
url() { python3 -c "import modal; print(modal.Dict.from_name('e2e22s-tunnels')['$1']['url'])" 2>/dev/null; }
log "start: $KR it $IT (intermediate package $PKG)"

python3 -c "import json,sys; sys.exit(0 if json.load(open('$P0/it0/mesh_gate_it0.json'))['verdict'] == 'PASS' else 1)" 2>/dev/null \
  || { log "it0 rev 2 has no PASSING mesh gate record ($P0/it0/mesh_gate_it0.json): stop"; exit 1; }

# ---- 0. design certification (background; fine BEM on the B200 tunnel; the printable closure is written in the first minutes)
certify() {
  done_cert $O/certify10_it$IT.json && { log "$KR it $IT: design certification already done"; return; }
  if [ -f $O/certify.pid ] && ps -p $(cat $O/certify.pid) > /dev/null 2>&1; then
    log "$KR: certification already running (pid $(cat $O/certify.pid)); waiting for it"
    while ps -p $(cat $O/certify.pid) > /dev/null 2>&1; do sleep 30; done
    log "$KR design certification: $(ok $O/certify.log && echo OK || echo FAILED) | $(grep -E 'MESH DRC' $O/certify.log | cut -c1-170)"
    return
  fi
  local U=$(url $UKEY)
  until [ -n "$U" ] && curl -s -m 30 $U/ | grep -q alive; do log "$KR: BEM tunnel $UKEY not answering ($U); waiting"; sleep 60; U=$(url $UKEY); done
  mkdir -p $O/scratch
  cd $SUR
  E2E3_CERT_URL=$U/ E2E_SCRATCH=$O/scratch MESHER_TINY_LOG=$O/tiny_pieces.tsv $G 30 25 $TM $CR $CERT $KR $IT --env $ENVN \
    --others $OTH --a2T-global --out $O > $O/certify.log 2>&1 < /dev/null &
  echo $! > $O/certify.pid
  wait $!
  log "$KR design certification: $(ok $O/certify.log && echo OK || echo FAILED) | $(grep -E 'MESH DRC' $O/certify.log | cut -c1-170)"
}
mkdir -p $O
certify &
CP=$!

# ---- it0 (rev 2 rebuild) and its rule map
if [ ! -d $W/it0 ]; then
  cp -pr $W0/it0 $W/it0
  cp -p $W0/build_it0.out $W0/package_it0.log $W0/mesh_gate_it0.log $W/
  for f in clearance_it0.json full_it0.step full_it0.stl full_it0_stl.json; do cp -p $P0/it0/$f $PKG/it0/; done
  mkdir -p $W/checks/meshgate/it0
  cp -p $P0/it0/mesh_gate_it0.json $W/checks/meshgate/it0/
  for f in design_rule_8_12um_it0.json design_rule_8_12um_it0.png dr_it0.log; do cp -p $WR/checks/$f $W/checks/; done
  log "it0 copied from the 11-06 rev 2 rebuild (mesh gate PASS); rule map from 11-04 rev 2"
fi

# ---- 1. cell (as soon as the printable closure exists and passes drc40)
if [ -f $W/build_$L.out ] && ok $W/build_$L.out; then log "$L build already done"; else
  n=0
  while [ ! -s $CWO ] || ! grep -q "\[cert40\] printable closure" $O/certify.log 2>/dev/null; do
    sleep 30; n=$((n+1)); [ $n -gt 240 ] && { log "$L: no closed polygons after 2 h: stop"; exit 1; }
  done
  sleep 5
  v=$(grep "\[cert40\] printable closure" $O/certify.log | tail -1)
  log "$L: $v"
  log "$L: printable closure $(grep '\[print closure\]' $O/certify.log | tail -1 | grep -o 'widest gap [0-9.]* um, trench > 15 um [0-9]* um2; min separation [0-9.]* um')"
  echo "$v" | grep -q "drc40 PASS" || { log "$L: printable closure FAILS drc40 -- cell not built: stop"; exit 1; }
  if [ ! -s $CWB ] || [ $CWB -ot $CWO ]; then
    /bin/python3 $T/trace_straighten.py $CWO $CWB > $W/trace_straighten.log 2>&1 || { log "$L: trace_straighten failed: stop"; exit 1; }
  fi
  log "$L: $(grep -E 'edge: held|^after' $W/trace_straighten.log | tr '\n' ' ' | cut -c1-300)"
  mkdir -p $W/$L
  cd $E/codesign
  env $BENV TAPEOUT_TRIMMED_OUT=$W/${KR}_closed_it${IT}_tapeout_c4.wkt.json TAPEOUT_CLOSED_WKT=$CWB \
    TAPEOUT_LAYOUT_OUT=$W/$L/layout_$L.wkt.json TAPEOUT_SEAM_RECORD=$W/$L/seam_layout_$L.json \
    $G 40 14 $TM $CR tapeout/with_seam_podfill.py tapeout/with_smooth_minstep.py tapeout/build_fov_e2e40.py --tag $KR --it $IT --label $L \
    --run-dir $E/codesign/runs_anh/$KR --outroot $W --ground-fill --ground-profile --podium-fallback --skip-boxes > $W/build_$L.out 2>&1
  if ok $W/build_$L.out; then log "$L build OK: $(grep -E '\[layout40\]' $W/build_$L.out | tail -1 | cut -c1-220)"
  else log "$L build FAILED: $(grep -E 'Error|layout40|seam' $W/build_$L.out | tail -2 | cut -c1-220): stop"; exit 1; fi
fi

# ---- 2. RF pedestal C4 patch
cd $T
if [ -f $W/$L/cell_${L}_rfloft.step ]; then log "$L RF patch already applied"; else
  $G 10 16 /bin/python3 $T/patch_rf_c4.py $W/$L $L > $W/$L/patch_rf_c4.out 2>&1
  log "$L RF patch: $(grep -E 'wrote|refuse|Error' $W/$L/patch_rf_c4.out | tail -1 | cut -c1-160)"
fi

# ---- 3. package stages + rule maps on the same layout
grep -q "wrote " $W/$L/patch_rf_c4.out 2>/dev/null || { log "$L: RF patch did not write: stop"; exit 1; }
[ -f $E/codesign/runs_anh/$KR/closed_it${IT}_tapeout.wkt.json ] || cp -p $W/${KR}_closed_it${IT}_tapeout_c4.wkt.json $E/codesign/runs_anh/$KR/closed_it${IT}_tapeout.wkt.json
if [ -f $W/package_$L.log ] && ok $W/package_$L.log; then log "$L package stages already done"; else
  PKG_WORK=$W PKG_DIR=$PKG PKG_LABELS=$L $G 45 50 /bin/python3 $T/make_package_e2e23b2.py stl fix step clear > $W/package_$L.log 2>&1
  log "$L package stages: $(ok $W/package_$L.log && echo OK || echo FAILED) | $(grep 'min clearance' $W/package_$L.log | tail -1 | cut -c1-160)"
  ok $W/package_$L.log || { log "$L package stages FAILED: stop"; exit 1; }
fi
cd $E/codesign
if ! { [ -f $W/checks/wide_$KR.log ] && grep -q "'returncode': 0" $W/checks/wide_$KR.log; }; then
  env $BENV TAPEOUT_CLOSED_WKT=$CWB TAPEOUT_TRIMMED_OUT=$W/checks/trimmed_${L}_wide.wkt.json \
    $G 40 14 $TM $CR tapeout/with_seam_podfill.py tapeout/with_layout40.py tapeout/dr_wide_map.py $W/checks $L $KR $IT > $W/checks/wide_$KR.log 2>&1
  log "$L dr_wide_map: $(grep -E 'spots wider than 12' $W/checks/wide_$KR.log | tail -1 | cut -c1-120)"
fi
if ! { [ -f $W/checks/dr_$KR.log ] && ok $W/checks/dr_$KR.log; }; then
  env $BENV TAPEOUT_CLOSED_WKT=$CWB TAPEOUT_TRIMMED_OUT=$W/checks/trimmed_${L}_dr.wkt.json \
    $G 40 14 $TM $CR tapeout/with_seam_podfill.py tapeout/with_layout40.py tapeout/dr_check_e2e.py $W/checks $L $KR $IT $CWB > $W/checks/dr_$KR.log 2>&1
  log "$L dr_check_e2e: $(ok $W/checks/dr_$KR.log && echo OK || echo FAILED)"
fi

# ---- 4. it0 files, renders, rule-map files, STL gaps [5, 15], seam + ripple check, STL support check, mesh gate (no README / zip)
cd $T
PKG_WORK=$W PKG_DIR=$PKG $G 40 40 /bin/python3 $T/make_package_e2e23b2.py it0 render drcheck stlgaps seamcheck support40 meshgate > $W/package_final.log 2>&1
log "STL gaps: $(grep -E 'STL top face|inside \[5, 8\)' $W/package_final.log | tr '\n' ' ')"
log "seam check: $(grep -E 'seam check (PASS|FAIL)' $W/package_final.log | tr '\n' ' ')"
log "STL support check: $(grep -E 'STL support check (PASS|FAIL)' $W/package_final.log | tr '\n' ' ')"
log "mesh gate: $(grep -E 'mesh gate (PASS|FAIL)' $W/package_final.log | cut -c1-200 | tr '\n' ' ')"
log "package checks: $(ok $W/package_final.log && echo OK || echo FAILED)"

# ---- 5. self-intersection scan of the design STL
if [ -f $SELFX ] && [ -f $PKG/$L/full_$L.stl ]; then
  $G 20 16 /bin/python3 $SELFX $PKG/$L/full_$L.stl > $W/checks/selfx_$L.log 2>&1
  log "$L STL self-intersections: $(grep -E '^HITS|^hit bbox' $W/checks/selfx_$L.log | tr '\n' ' ' | cut -c1-200)"
fi

# ---- 6. wait for the certification
wait $CP
done_cert $O/certify10_it$IT.json && log "certified: $KR it $IT" || log "MISSING / unfinished certification: $KR"
log "run_tapeout_e2e23r199b done"
