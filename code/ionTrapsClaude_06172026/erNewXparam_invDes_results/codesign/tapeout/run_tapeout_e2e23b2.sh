#!/bin/bash
# run_tapeout_e2e23b2.sh (2026-11-06) -- certification + tape-out of the 12 K rerun E2E23B2 (user 11/06: "having to backtrack to prior
# iterations is a total failure ... Rerun 12K. use a B200 GPU"; fresh from it0, drc40 rule in the loop from the start, e2e23h_driver with the
# pad-strip rows).  End to end on the LAST iterate (no backtracking), one design + the rev 2 it0.  run_tapeout_e2e22s_ms.sh for one run:
#   0. certification by e2e23s_certify.py under drc40/with_tipmargin40.py (DRC40_TIP_UM2=25), fine BEM on the E2E22S Modal B200 tunnel
#      (E2E3_CERT_URL from the modal.Dict 'e2e22s-tunnels'; the fine mesh does not fit the Lambda A100);
#   1. cell build through tapeout/with_seam_podfill.py (pinholes < 1 um2 in the seam-joined RF pedestals filled before the seam check;
#      E2E23B2 it 199 failed it on a 28-nm Z fold of the certified pedestal outline) and with_smooth_minstep.py (smooth-wall loft samples
#      >= 0.1 um apart), behind with_tipmargin40.py;
#   2. RF pedestal C4 patch; 3. package stages stl / fix / step / clear + rule maps (dr_wide_map, dr_check_e2e) computed fresh;
#   4. make_package_e2e23b2.py: it0, renders, rule-map files, STL gaps in [5, 15] um, seam + ripple check, STL support check, volume-mesh
#      gate (it0 included), README (refuses a missing certification), zip;  5. stl_selfx.py on the design STL (0 hits required).
# Earlier packages are not touched (own work_/tapeout_ folders).
# Usage: [KRUN=E2E23B2] run_tapeout_e2e23b2.sh <it> [DATE mmddyyyy]   (skip-if-done at every stage)
E=/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results
T=$E/codesign/tapeout
KR=${KRUN:-E2E23B2}
IT=${1:?it}
UKEY=${KURL_KEY:-E2E22S}
DATE=${2:-11062026}
W=$T/work_${DATE}_${KR}
PKG=$T/tapeout_${DATE}_LLNL_${KR}
W0=$T/work_11062026_it0fix2
P0=$T/tapeout_11062026_it0fix2
WR=$T/work_11042026_E2E22_rev2
L=${KR}_it${IT}
export PKG_RUNS="$KR:$IT:k12" PKG_DATE=$DATE PKG_SMOOTH=1 PKG_NO_ASPRINTED=1 PKG_IT0_REBUILD=1 PKG_SEAM=1
export SMOOTH_STAIR_UM=2.5
export SMOOTH_MIN_STEP_UM=0.1
K=$E/codesign/e2e/kerr
F=$E/e2e_fidelity/runs
SUR=/home/openam/Desktop/Nate/ionTrapsSurrogate
G="python3 $E/e2e_fidelity/tools/run_guarded_cmd.py"
CERT=$K/e2e23s_certify.py
export DRC40_TIP_UM2=25
TM="/bin/python3 $K/drc40/with_tipmargin40.py"
export RICH_MESH_MEM_GB=12 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
BENV="TAPEOUT_C4_COPIES=1 TAPEOUT_CORNER_MERGE=1 TAPEOUT_PAD_TRIM_UM=8.25 TAPEOUT_CB_LIP_TRIM_UM=8.6"
SELFX=$T/stl_selfx.py                                  # edge-facet piercings (TetGen 'a segment and a facet intersect')
mkdir -p $W/checks $PKG/it0 $PKG/design_rule
CWO=$E/codesign/runs_anh/$KR/closed_it$IT.wkt.json
O=$F/$KR/cert_global
LOG=$W/run_tapeout_e2e23b2.log
log() { echo "[$(date '+%m-%d %T')] $*" | tee -a $LOG; }
ok() { grep -q "'tripped': False" "$1" && grep -q "'returncode': 0" "$1"; }
done_cert() { [ -f "$1" ] && python3 -c "import json,sys; sys.exit(0 if 't' in json.load(open('$1')) else 1)" 2>/dev/null; }
url() { python3 -c "import modal; print(modal.Dict.from_name('e2e22s-tunnels')['$1']['url'])" 2>/dev/null; }
log "start: $KR it $IT (package $PKG)"

# ---- it0 gate first: the rebuilt it0 must have passed the volume-mesh gate
python3 -c "import json,sys; sys.exit(0 if json.load(open('$P0/it0/mesh_gate_it0.json'))['verdict'] == 'PASS' else 1)" 2>/dev/null \
  || { log "it0 rev 2 has no PASSING mesh gate record ($P0/it0/mesh_gate_it0.json): stop"; exit 1; }

# ---- 0. design certification (background; fine BEM on the B200 tunnel; the printable closure is written in the first minutes)
certify() {
  done_cert $O/certify10_it$IT.json && { log "$KR it $IT: design certification already done"; return; }
  if [ -f $O/certify.pid ] && ps -p $(cat $O/certify.pid) > /dev/null 2>&1; then      # a certification of an earlier launch is running
    log "$KR: certification already running (pid $(cat $O/certify.pid)); waiting for it"
    while ps -p $(cat $O/certify.pid) > /dev/null 2>&1; do sleep 30; done
    log "$KR design certification: $(ok $O/certify.log && echo OK || echo FAILED) | $(grep -E 'MESH DRC' $O/certify.log | cut -c1-170)"
    return
  fi
  local U=$(url $UKEY)
  until [ -n "$U" ] && curl -s -m 30 $U/ | grep -q alive; do log "$KR: BEM tunnel $UKEY not answering ($U); waiting"; sleep 60; U=$(url $UKEY); done
  mkdir -p $O/scratch
  cd $SUR
  E2E3_CERT_URL=$U/ E2E_SCRATCH=$O/scratch MESHER_TINY_LOG=$O/tiny_pieces.tsv $G 30 25 $TM $CERT $KR $IT --env k12 \
    --others rt --a2T-global --out $O > $O/certify.log 2>&1 < /dev/null &
  echo $! > $O/certify.pid
  wait $!
  log "$KR design certification: $(ok $O/certify.log && echo OK || echo FAILED) | $(grep -E 'MESH DRC' $O/certify.log | cut -c1-170)"
}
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
  mkdir -p $W/$L
  cd $E/codesign
  env $BENV TAPEOUT_TRIMMED_OUT=$W/${KR}_closed_it${IT}_tapeout_c4.wkt.json TAPEOUT_CLOSED_WKT=$CWO \
    TAPEOUT_LAYOUT_OUT=$W/$L/layout_$L.wkt.json TAPEOUT_SEAM_RECORD=$W/$L/seam_layout_$L.json \
    $G 40 14 $TM tapeout/with_seam_podfill.py tapeout/with_smooth_minstep.py tapeout/build_fov_e2e40.py --tag $KR --it $IT --label $L --run-dir $E/codesign/runs_anh/$KR --outroot $W \
    --ground-fill --ground-profile --podium-fallback --skip-boxes > $W/build_$L.out 2>&1
  if ok $W/build_$L.out; then log "$L build OK: $(grep -E '\[layout40\]' $W/build_$L.out | tail -1 | cut -c1-220)"
  else log "$L build FAILED: $(grep -E 'Error|layout40|seam' $W/build_$L.out | tail -2 | cut -c1-220): stop"; exit 1; fi
fi

# ---- 2. RF pedestal C4 patch
cd $T
if [ -f $W/$L/cell_${L}_rfloft.step ]; then log "$L RF patch already applied"; else
  $G 10 16 /bin/python3 $T/patch_rf_c4.py $W/$L $L > $W/$L/patch_rf_c4.out 2>&1
  log "$L RF patch: $(grep -E 'wrote|refuse|Error' $W/$L/patch_rf_c4.out | tail -1 | cut -c1-160)"
fi

# ---- 3. package stages (OCC fragment peaks at 34 GB) + rule maps on the same layout
grep -q "wrote " $W/$L/patch_rf_c4.out 2>/dev/null || log "$L: WARNING RF patch did not write (packaging the unpatched cell)"
[ -f $E/codesign/runs_anh/$KR/closed_it${IT}_tapeout.wkt.json ] || cp -p $W/${KR}_closed_it${IT}_tapeout_c4.wkt.json $E/codesign/runs_anh/$KR/closed_it${IT}_tapeout.wkt.json
if [ -f $W/package_$L.log ] && ok $W/package_$L.log; then log "$L package stages already done"; else
  PKG_WORK=$W PKG_DIR=$PKG PKG_LABELS=$L $G 45 50 /bin/python3 $T/make_package_e2e23b2.py stl fix step clear > $W/package_$L.log 2>&1
  log "$L package stages: $(ok $W/package_$L.log && echo OK || echo FAILED) | $(grep 'min clearance' $W/package_$L.log | tail -1 | cut -c1-160)"
fi
cd $E/codesign
if ! { [ -f $W/checks/wide_$KR.log ] && grep -q "'returncode': 0" $W/checks/wide_$KR.log; }; then
  env $BENV TAPEOUT_CLOSED_WKT=$CWO TAPEOUT_TRIMMED_OUT=$W/checks/trimmed_${L}_wide.wkt.json \
    $G 40 14 $TM tapeout/with_seam_podfill.py tapeout/with_layout40.py tapeout/dr_wide_map.py $W/checks $L $KR $IT > $W/checks/wide_$KR.log 2>&1
  log "$L dr_wide_map: $(grep -E 'spots wider than 12' $W/checks/wide_$KR.log | tail -1 | cut -c1-120)"
fi
if ! { [ -f $W/checks/dr_$KR.log ] && ok $W/checks/dr_$KR.log; }; then
  env $BENV TAPEOUT_CLOSED_WKT=$CWO TAPEOUT_TRIMMED_OUT=$W/checks/trimmed_${L}_dr.wkt.json \
    $G 40 14 $TM tapeout/with_seam_podfill.py tapeout/with_layout40.py tapeout/dr_check_e2e.py $W/checks $L $KR $IT $CWO > $W/checks/dr_$KR.log 2>&1
  log "$L dr_check_e2e: $(ok $W/checks/dr_$KR.log && echo OK || echo FAILED)"
fi

# ---- 4. wait for the certification (README refuses a missing one)
wait $CP
done_cert $O/certify10_it$IT.json && log "certified: $KR it $IT" || log "MISSING / unfinished certification: $KR"

# ---- 5. it0 files, renders, rule-map files, STL gaps [5, 15], seam + ripple check, STL support check, mesh gate, README, zip
cd $T
PKG_WORK=$W PKG_DIR=$PKG $G 40 40 /bin/python3 $T/make_package_e2e23b2.py it0 render drcheck stlgaps seamcheck support40 meshgate readme zip > $W/package_final.log 2>&1
log "STL gaps: $(grep -E 'STL top face|inside \[5, 8\)' $W/package_final.log | tr '\n' ' ')"
log "seam check: $(grep -E 'seam check (PASS|FAIL)' $W/package_final.log | tr '\n' ' ')"
log "STL support check: $(grep -E 'STL support check (PASS|FAIL)' $W/package_final.log | tr '\n' ' ')"
log "mesh gate: $(grep -E 'mesh gate (PASS|FAIL)' $W/package_final.log | cut -c1-200 | tr '\n' ' ')"
log "package it0/render/drcheck/stlgaps/seamcheck/support40/meshgate/readme/zip: $(ok $W/package_final.log && echo OK || echo FAILED) | $(grep 'zip written' $W/package_final.log)"

# ---- 6. self-intersection scan of the design STL
if [ -f $SELFX ] && [ -f $PKG/$L/full_$L.stl ]; then
  $G 20 16 /bin/python3 $SELFX $PKG/$L/full_$L.stl > $W/checks/selfx_$L.log 2>&1
  log "$L STL self-intersections: $(grep -E '^HITS|^hit bbox' $W/checks/selfx_$L.log | tr '\n' ' ' | cut -c1-200)"
fi
log "run_tapeout_e2e23b2 done"
