"""make_package_e2e23.py (2026-11-05) -- package of the E2E23 (12 K) / E2E23R (RT) designs (user 11/05: "That unsupported lip is really bad.
We can't have that, and we also need the 10um overhang, just filling it is no good either.  Rerun ... with better DRC"; LLNL rule: >= 20-um
support under every 10-um overhang, i.e. every printed top part >= 40 um wide).  make_package_e2e22.py imported as a module: its stages
stl / fix / step / clear / it0 / render / drcheck / stlgaps / seamcheck / zip unchanged (environment as run_tapeout_e2e23.sh), plus
  support40  stl_support40.py on the printed STL of every design (sections of the seamcheck stage); fails unless all pass
  readme     a bare-bones README (user 11/05: "keep the README bare bones")
usage: python3 make_package_e2e23.py [stage ...]"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_package_e2e22 as MP                             # noqa: E402  (reads PKG_RUNS / PKG_WORK / PKG_DIR ... at import)

log = MP.log
SEEDC = MP.SEEDC                                            # the closed CAD seed certified under the E2E22 objective (= the E2E23 objective)


def stage_support40():
    import stl_support40 as SS
    d = os.path.join(MP.PKG, 'design_rule')
    os.makedirs(d, exist_ok=True)
    out = os.path.join(MP.DR, 'support40')
    bad = []
    for l in MP.LABELS:
        sl = os.path.join(MP.DR, 'seam', f'sections_{l}.json')
        if not os.path.exists(sl):
            raise SystemExit(f'{l}: no STL sections ({sl}); run the seamcheck stage first')
        r = SS.main(sl, l, out)
        for ext in ('json', 'png'):
            shutil.copy(os.path.join(out, f'support40_{l}.{ext}'), d)
        log(f'{l}: STL support check {r["verdict"]}')
        if r['verdict'] != 'PASS':
            bad.append(l)
    if bad:
        raise SystemExit('STL support check failed: ' + ', '.join(bad))


def _ld(p):
    return json.load(open(p)) if os.path.exists(p) else None


def stage_readme():
    L = []
    A = L.append
    cert = {l: _ld(os.path.join(MP.E2E, 'runs', MP.RUNS[l][0], 'cert_global', f'certify10_it{MP.RUNS[l][1]}.json')) for l in MP.LABELS}
    seed = _ld(SEEDC)
    sup = {l: _ld(os.path.join(MP.PKG, 'design_rule', f'support40_{l}.json')) for l in MP.LABELS}
    gaps = {l: _ld(os.path.join(MP.PKG, 'design_rule', f'stl_gaps_{l}.json')) for l in MP.LABELS}
    clr = {l: _ld(os.path.join(MP.PKG, l, f'clearance_{l}.json')) for l in MP.ALL}
    rec = {l: _ld(os.path.join(MP.WORK, l, f'seam_layout_{l}.json')) for l in MP.LABELS}
    d = MP.DATE
    title = f'Nanoscribe tape-out of the E2E23 (12 K) and E2E23R (room-temperature) ion-trap designs  --  hand-off package {d[:2]}-{d[2:4]}-{d[4:]}'
    A(title)
    A('=' * len(title))
    A('')
    A('One STEP file and one STL file per state for the whole 1350 um x 1350 um chip (mm units), same conventions as the 11-04 package.')
    A('')
    A('States')
    A('------')
    A('  it0            the CAD seed (unchanged from the 11-04 package).')
    for l in MP.LABELS:
        run, it, env = MP.RUNS[l]
        what = '12 K trap' if env == 'k12' else 'room-temperature trap'
        A(f'  {l:<13}  {run}, iteration {it}: designed for a {what}.  Objective and settings of E2E22{"R" if env == "rt" else ""} unchanged; rerun from')
        A('                 the seed with the LLNL support rule below enforced in the optimisation.')
        cbr = _ld(os.path.join(MP.CO, 'runs_anh', run, f'cb_lobe_it{it}.json'))
        if cbr and cbr.get('changed'):
            p0, p1 = cbr['passes'][0], cbr['passes'][-1]
            A(f'                 = {cbr["run"]} iteration {it} with the centre-box corners grown: beside each corner a four-way junction')
            A(f'                 (two IN pads, RF pedestal, centre box) left a {p0["widest_gap_um"]:.1f} um gap that no pad or pedestal can fill under the')
            A(f'                 support rule.  The centre box (a frustum, no overhang) grows into it by {cbr["added_um2_per_copy"]:.0f} um2 per corner (corner')
            sa = cbr.get('sep_added_final_um')
            A(f'                 {p0["cb_c_um"]:.1f} -> {p1["cb_c_um"]:.1f} um along the diagonals)' + (f'; the added metal is {sa:.2f} um or more from every' if sa else '.'))
            if sa:
                A('                 other electrode.')
            if sum((p1.get('junction_fill_um2') or {}).values()) > 0:
                A('                 Next to such junctions the pads / RF pedestal may come to 8.5 um of each other.')
            A('                 All figures below are for this geometry.')
    A('')
    A('Print profile and support rule')
    A('------------------------------')
    A('  Every electrode is printed with the 20/5/5 profile: 30 um tall, a vertical support (neck) 20 um tall, a 5 um sloped underside and a')
    A('  5 um lip; the top face overhangs the neck by 10 um on every side.  LLNL rule (11-05): the neck under a 10 um overhang must be at least')
    A('  20 um wide, so every printed top part is at least 40 um wide.  The centre box is a frustum (base wider than top) and needs no support.')
    A('  Check on the printed STL (tapeout/stl_support40.py, design_rule/support40_<state>.png / .json): sections at z = 29.99 um (top) and')
    A('  z = 10 um (neck); a top region more than 10.2 um from a neck at least 19.5 um wide, or a neck narrower than 19.5 um, larger than 30 um2')
    A('  (a 90-degree corner of an exact 10 um lip leaves ~21 um2), is a finding.')
    for l in MP.LABELS:
        s = sup[l]
        if s:
            A(f'    {l}: {s["verdict"]} (unsupported {s["stats"]["unsupported_um2"]:.1f} um2, thin neck {s["stats"]["thin_neck_um2"]:.1f} um2)')
            cb = s['stats'].get('cb') or {}
            if cb.get('found') and cb['narrower_than_19p5_top_um2'] > 100:
                A(f'      centre box: frustum, no overhang, so not subject to the rule; but {cb["narrower_than_19p5_top_um2"]:.0f} of its {cb["top_um2"]:.0f} um2 '
                  f'top is narrower than 19.5 um:')
                A(f'      four arms along the diagonals, reaching {cb["max_radius_top_um"]:.0f} um from the centre, down to {cb["arm_min_width_top_um"]} um wide '
                  f'at the top and {cb["arm_min_width_neck_um"]} um at z = 10 um.')
    A('  Chip corners: outside the 1000 um simulation cell, each RF trace now ends in a 100 um x 100 um square at its chip corner, so the ground')
    A('  beside it meets the chip edge at 90 degrees (it ended in a 45-degree wedge narrower than 40 um before); the trench stays 10.24 um.')
    for l in MP.LABELS:
        r40 = (rec[l] or {}).get('layout40')
        if r40:
            A(f'    {l}: metal changed inside the simulation cell by the support-rule clean-up: {r40["changed_inside_cell_um2"]:.2f} um2.')
        run, it, _ = MP.RUNS[l]
        nf = (_ld(os.path.join(MP.WORK, f'{run}_closed_it{it}_notchfill.wkt.json')) or {}).get('notch_fill')     # tapeout/notch_fill.py
        for k, v in ((nf or {}).get('pieces') or {}).items():
            for q in v:
                A(f'    {l}: a {q["depth_um"]:.2f} um deep print-raster V-notch ({q["area_um2"]:.2f} um2) in the {k[4:] if k.startswith("cap_") else k} pad wall at '
                  f'({q["x_um"]:.0f}, {q["y_um"]:.0f}) um and its 3 copies filled (seam check).')
    A('')
    A('Gaps and clearances')
    A('-------------------')
    A('  Gaps on the printed STL top face (z = 29.99 um; rule 5-15 um) and the smallest 3-D distance between two electrodes:')
    for l in MP.ALL:
        g, c = gaps.get(l), clr.get(l)
        txt = ''
        if g:
            mins = [v[0] for v in g['min_gap_by_kind_z29'].values()]
            wid = max(v for v in g['max_disk_exact_um'].values() if v is not None)
            txt += f'gaps {min(mins):.2f}-{wid:.2f} um; '
        if c:
            txt += f'min clearance {c["min_clearance_um"]:.2f} um ({c["closest_pairs"][0][1]}-{c["closest_pairs"][0][2]})' if c.get('closest_pairs') else f'min clearance {c["min_clearance_um"]:.2f} um'
        if txt:
            A(f'    {l}: {txt}')
    A('  Seam check (tapeout/seam_check.py, design_rule/seam_check_<state>.png): no crack, pinhole, wall step or ripple; all states pass.')
    A('')
    A('Certified figures of merit')
    A('--------------------------')
    A('  r = summed gate infidelity of the wrapped Moelmer-Soerensen gate (sum of the error channels of the E2E22 objective), certified on a')
    A('  higher-resolution mesh with the axial curvature a2 and gate time T re-optimised in each environment (12 K and room temperature).')
    for l in MP.LABELS:
        c = cert[l]
        if c:
            p = c['points']
            A(f'    {l}: r = {p["best@k12"]["r_lin"]:.3e} at 12 K, {p["best@rt"]["r_lin"]:.3e} at room temperature (ion height {c["z_ion_um"]:.1f} um)')
        else:
            A(f'    {l}: certification missing')
    if seed:
        p = seed['points']
        A(f'    seed (it0): r = {p["best@k12"]["r_lin"]:.3e} at 12 K, {p["best@rt"]["r_lin"]:.3e} at room temperature')
    A('')
    A('Files')
    A('-----')
    A('  <state>/full_<state>.step, .stl   full chip; <state>/clearance_<state>.json   3-D clearances; full_all.png   renders;')
    A('  design_rule/   support40_*, stl_gaps_*, seam_check_*, design_rule_8_12um_*, wide_gaps_* (check maps and data).')
    open(os.path.join(MP.PKG, 'README.txt'), 'w').write('\n'.join(L) + '\n')
    log('README.txt written (bare bones)')


STAGES = dict(MP.STAGES, support40=stage_support40, readme=stage_readme)

if __name__ == '__main__':
    for s in (sys.argv[1:] or ['stl', 'fix', 'step', 'clear', 'it0', 'render', 'drcheck', 'stlgaps', 'seamcheck', 'support40', 'readme', 'zip']):
        log(f'--- stage {s}')
        STAGES[s]()
