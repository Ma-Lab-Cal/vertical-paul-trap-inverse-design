"""make_package_e2e22s.py (2026-11-06) -- package of the drc40-tuned E2E22 designs (user 11/06: "Add some more tuning steps on the E2E22
and E2E22R designs to just get rid of the unsupported segments, starting from it199"; runs E2E22S3 / E2E22SR2, loop e2e23g_driver.py).
make_package_e2e23.py imported as a module: stages stl / fix / step / clear / it0 / render / drcheck / seamcheck / support40 / zip
unchanged (environment as run_tapeout_e2e22s.sh), plus
  stlgaps    make_package_e2e22's stage, then fails unless every design's STL top-face gaps lie in [5, 15] um (user rule; 5-8 um reported)
  meshgate   stl_mesh_gate.py on every package STL, it0 included (folds >= 1 deg, closed manifold skin, gmsh 3-D volume mesh within
             MESH_GATE_TIMEOUT s; LLNL 11/06: the it0 STL "is taking a ridiculously long time to mesh"); STLs gated in parallel through
             symlinks in WORK/checks/meshgate/<state>/ (a record newer than its STL is reused); fails unless all pass
  readme     bare-bones README (make_package_e2e23's, with these designs' history, the rebuilt it0 and the mesh gate); fails if a design
             certification is missing or infeasible
usage: python3 make_package_e2e22s.py [stage ...]"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_package_e2e23 as M23                            # noqa: E402  (imports make_package_e2e22 = MP)

MP = M23.MP
log = MP.log
GATE_TMO = os.environ.get('MESH_GATE_TIMEOUT', '2400')
BASE_IT = int(os.environ.get('PKG_BASE_IT', '199'))         # the E2E22 / E2E22R iterate the tuning started from


def stage_stlgaps():
    MP.stage_stlgaps()
    bad = []
    for l in MP.LABELS:
        g = json.load(open(os.path.join(MP.PKG, 'design_rule', f'stl_gaps_{l}.json')))
        lo = min(v[0] for v in g['min_gap_by_kind_z29'].values())
        hi = max(v for v in g['max_disk_exact_um'].values() if v is not None)
        if lo < 5 or hi > 15:
            bad.append(f'{l} ({lo:.2f}-{hi:.2f} um)')
        elif lo < 8:
            log(f'{l}: narrowest STL top-face gap {lo:.2f} um is inside [5, 8) um (legal; below the 8-um design margin)')
    if bad:
        raise SystemExit('STL top-face gaps outside [5, 15] um: ' + ', '.join(bad))


def _gate_rec(l):
    return os.path.join(MP.DR, 'meshgate', l, f'mesh_gate_{l}.json')


def stage_meshgate():
    d = os.path.join(MP.PKG, 'design_rule')
    os.makedirs(d, exist_ok=True)
    procs = {}
    for l in MP.ALL:
        stl = os.path.join(MP.PKG, l, f'full_{l}.stl')
        g = os.path.join(MP.DR, 'meshgate', l)
        os.makedirs(g, exist_ok=True)
        lk = os.path.join(g, f'full_{l}.stl')
        if not os.path.lexists(lk):
            os.symlink(stl, lk)
        rec = _gate_rec(l)
        if os.path.exists(rec) and os.path.getmtime(rec) >= os.path.getmtime(stl):
            log(f'{l}: mesh gate record newer than the STL, reused')
            continue
        fh = open(os.path.join(g, f'mesh_gate_{l}.log'), 'w')
        procs[l] = (subprocess.Popen([sys.executable, os.path.join(HERE, 'stl_mesh_gate.py'), lk, '--timeout', GATE_TMO, '--threads', '4'],
                                     stdout=fh, stderr=subprocess.STDOUT), fh)
    for l, (p, fh) in procs.items():
        p.wait()
        fh.close()
    bad = []
    for l in MP.ALL:
        r = json.load(open(_gate_rec(l)))
        shutil.copy(_gate_rec(l), d)
        log(f'{l}: mesh gate {r["verdict"]} | min dihedral {r["min_dihedral_deg"]:.2f} deg, folds < 1 deg {r["folds_lt_1deg"]}, open '
            f'{r["open_edges"]}, non-manifold {r["nonmanifold_edges"]} | volume mesh: {r.get("volume_mesh", "skipped")}')
        if r['verdict'] != 'PASS':
            bad.append(l)
    if bad:
        raise SystemExit('mesh gate failed: ' + ', '.join(bad))


def _ld(p):
    return json.load(open(p)) if os.path.exists(p) else None


def stage_readme():
    L = []
    A = L.append
    cert = {l: _ld(os.path.join(MP.E2E, 'runs', MP.RUNS[l][0], 'cert_global', f'certify10_it{MP.RUNS[l][1]}.json')) for l in MP.LABELS}
    miss = [l for l in MP.LABELS if not cert[l]]
    if miss:
        raise SystemExit('design certification missing: ' + ', '.join(miss))
    seed = _ld(M23.SEEDC)
    sup = {l: _ld(os.path.join(MP.PKG, 'design_rule', f'support40_{l}.json')) for l in MP.LABELS}
    gaps = {l: _ld(os.path.join(MP.PKG, 'design_rule', f'stl_gaps_{l}.json')) for l in MP.LABELS}
    clr = {l: _ld(os.path.join(MP.PKG, l, f'clearance_{l}.json')) for l in MP.ALL}
    rec = {l: _ld(os.path.join(MP.WORK, l, f'seam_layout_{l}.json')) for l in MP.LABELS}
    mg = {l: _ld(_gate_rec(l)) for l in MP.ALL}
    if any(not mg[l] or mg[l]['verdict'] != 'PASS' for l in MP.ALL):
        raise SystemExit('mesh gate missing or failed: run the meshgate stage first')
    d = MP.DATE
    names = ' and '.join(f'{MP.RUNS[l][0]} ({"12 K" if MP.RUNS[l][2] == "k12" else "room-temperature"})' for l in MP.LABELS)
    title = f'Nanoscribe tape-out of the {names} ion-trap designs  --  hand-off package {d[:2]}-{d[2:4]}-{d[4:]}'
    A(title)
    A('=' * len(title))
    A('')
    A('One STEP file and one STL file per state for the whole 1350 um x 1350 um chip (mm units), same conventions as the 11-04 package.')
    A('')
    A('States')
    A('------')
    A('  it0            the CAD seed.  Rebuilt 11-06 (LLNL: the it0 STL took very long to volume-mesh): the pad outlines are simplified by')
    A('                 at most 0.2 um before the 3-D profile is lofted, which removes folded facet pairs at one IN pad corner.')
    for l in MP.LABELS:
        run, it, env = MP.RUNS[l]
        what = '12 K trap' if env == 'k12' else 'room-temperature trap'
        base = 'E2E22R' if env == 'rt' else 'E2E22'
        A(f'  {l:<13}  {run}, iteration {it}: designed for a {what}.  {base} iteration {BASE_IT} (11-04 package) optimised for {it - BASE_IT}')
        A('                 more iterations with the LLNL support rule below enforced; objective and settings unchanged.')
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
    A('  Chip corners: outside the 1000 um simulation cell, each RF trace ends in a 100 um x 100 um square at its chip corner, so the ground')
    A('  beside it meets the chip edge at 90 degrees; the trench stays 10.24 um.')
    for l in MP.LABELS:
        r40 = (rec[l] or {}).get('layout40')
        if r40:
            A(f'    {l}: metal changed inside the simulation cell by the support-rule clean-up: {r40["changed_inside_cell_um2"]:.2f} um2.')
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
    A('STL volume-mesh check')
    A('---------------------')
    A('  tapeout/stl_mesh_gate.py (design_rule/mesh_gate_<state>.json): closed manifold skin, no facet pair folded to less than 1 degree, and a')
    A('  gmsh 3-D Delaunay volume mesh with the STL triangles as the boundary.')
    for l in MP.ALL:
        r = mg[l]
        vm = r.get('volume_mesh', '').split()
        A(f'    {l}: {r["verdict"]} (smallest dihedral angle {r["min_dihedral_deg"]:.1f} deg; ' +
          (f'{int(vm[1]):,} tetrahedra in {float(vm[2]):.0f} s)' if len(vm) >= 3 and vm[0] == 'VOLUME_OK' else 'volume mesh skipped)'))
    A('')
    A('Certified figures of merit')
    A('--------------------------')
    A('  r = summed gate infidelity of the wrapped Moelmer-Soerensen gate (sum of the error channels of the E2E22 objective), certified on a')
    A('  higher-resolution mesh with the axial curvature a2 and gate time T re-optimised in each environment (12 K and room temperature).')
    for l in MP.LABELS:
        p = cert[l]['points']
        A(f'    {l}: r = {p["best@k12"]["r_lin"]:.3e} at 12 K, {p["best@rt"]["r_lin"]:.3e} at room temperature (ion height {cert[l]["z_ion_um"]:.1f} um)')
    if seed:
        p = seed['points']
        A(f'    seed (it0): r = {p["best@k12"]["r_lin"]:.3e} at 12 K, {p["best@rt"]["r_lin"]:.3e} at room temperature')
    A('')
    A('Files')
    A('-----')
    A('  <state>/full_<state>.step, .stl   full chip; <state>/clearance_<state>.json   3-D clearances; full_all.png   renders;')
    A('  design_rule/   support40_*, stl_gaps_*, seam_check_*, mesh_gate_*, design_rule_8_12um_*, wide_gaps_* (check maps and data).')
    open(os.path.join(MP.PKG, 'README.txt'), 'w').write('\n'.join(L) + '\n')
    log('README.txt written (bare bones)')


STAGES = dict(M23.STAGES, stlgaps=stage_stlgaps, meshgate=stage_meshgate, readme=stage_readme)

if __name__ == '__main__':
    for s in (sys.argv[1:] or ['stl', 'fix', 'step', 'clear', 'it0', 'render', 'drcheck', 'stlgaps', 'seamcheck', 'support40', 'meshgate',
                               'readme', 'zip']):
        log(f'--- stage {s}')
        STAGES[s]()
