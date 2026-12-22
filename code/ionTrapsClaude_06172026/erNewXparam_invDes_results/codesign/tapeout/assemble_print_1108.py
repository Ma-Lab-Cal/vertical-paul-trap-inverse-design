"""assemble_print_1108.py (2026-11-08) -- assemble_print_1107.py with the it0 RF blades made smooth (user 11/08: "The pillars on some STEPs
look too faceted, with possible divots. Please recheck them and increase resolution if possible").  The 11-07 package and its zip are not
touched; this writes tapeout_11082026_LLNL_combined(.zip).
States and sources (STEP / STL copied byte for byte, sha256 checked):
  it0             tapeout_11082026_it0print/it0 (run_tapeout_it0print_sb.sh: as the 11-07 it0 -- supported 45-degree tips, centre box with
                  vertical walls, exact ground / RF pedestal corners -- with each RF blade the model's closed cubic spline extruded, one
                  smooth side face, instead of the 121-face prism of its sample polygon)
  E2E22S3_it259   tapeout_11062026_LLNL_E2E22S        E2E22SR2_it259  tapeout_11062026_LLNL_E2E22S
  E2E23B2_it199   tapeout_11062026_LLNL_E2E23B2       E2E23R_it199    tapeout_11072026_LLNL_E2E23R (run_tapeout_e2e23r199b.sh)
Design check files as in the 11-07 package (work_11072026_combined); new for every state: blade_surface_check.py (work_11082026_combined).
Every check file is named explicitly per state (CHK); a missing file or a failed check stops the readme stage.
Stages: copy (state folders + check files into design_rule/), render (render_full.py), readme (every number read from the check records),
zip.  usage: python3 assemble_print_1108.py [stage ...]"""
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'e2e_fidelity')
NAME = 'tapeout_11082026_LLNL_combined'
PKG = os.path.join(HERE, NAME)
WC = os.path.join(HERE, 'work_11082026_combined')
WC7 = os.path.join(HERE, 'work_11072026_combined')                # the designs' 11-07 check files
DR = os.path.join(PKG, 'design_rule')
H = lambda *p: os.path.join(HERE, *p)
R = lambda *p: os.path.join(E2E, 'runs', *p)
# state -> (source state dir, certification json)
SRC = {
    'it0': (H('tapeout_11082026_it0print', 'it0'), R('E2E22', 'cert_seed_global', 'certify10_it-1.json')),
    'E2E22S3_it259': (H('tapeout_11062026_LLNL_E2E22S', 'E2E22S3_it259'), R('E2E22S3', 'cert_global', 'certify10_it259.json')),
    'E2E22SR2_it259': (H('tapeout_11062026_LLNL_E2E22S', 'E2E22SR2_it259'), R('E2E22SR2', 'cert_global', 'certify10_it259.json')),
    'E2E23B2_it199': (H('tapeout_11062026_LLNL_E2E23B2', 'E2E23B2_it199'), R('E2E23B2', 'cert_global', 'certify10_it199.json')),
    'E2E23R_it199': (H('tapeout_11072026_LLNL_E2E23R', 'E2E23R_it199'), R('E2E23R', 'cert_it199', 'certify10_it199.json')),
}
STATES = list(SRC)
DESIGNS = STATES[1:]


def _chk(s, pkgdir, work):
    d = os.path.join(pkgdir, 'design_rule')
    c = {f'{k}_{s}.{e}': os.path.join(d, f'{k}_{s}.{e}') for k in ('support40', 'stl_gaps', 'seam_check', 'wide_gaps', 'design_rule_8_12um')
         for e in ('json', 'png')}
    c[f'mesh_gate_{s}.json'] = os.path.join(d, f'mesh_gate_{s}.json')
    c.update({f'support_lip_{s}.{e}': os.path.join(WC7, 'support_lip', f'support_lip_{s}.{e}') for e in ('json', 'png')})
    c.update({f'verify_{s}.{e}': os.path.join(WC7, 'verify', f'verify_{s}.{e}') for e in ('json', 'png')})
    c[f'selfx_{s}.log'] = os.path.join(WC7, 'selfx', f'selfx_{s}.log') if work is None else os.path.join(work, 'checks', f'selfx_{s}.log')
    c[f'stepcover_{s}.json'] = os.path.join(WC7, 'stepcover', f'stepcover_{s}.json')
    c[f'blade_surface_{s}.json'] = os.path.join(WC, 'blade_surface', f'blade_surface_{s}.json')
    return c


W0 = H('work_11082026_it0print')
CHK = {
    'it0': {'seam_check_it0.json': H('tapeout_11082026_it0print', 'design_rule', 'seam_check_it0.json'),
            'seam_check_it0.png': H('tapeout_11082026_it0print', 'design_rule', 'seam_check_it0.png'),
            'mesh_gate_it0.json': H('tapeout_11082026_it0print', 'it0', 'mesh_gate_it0.json'),
            'blade_surface_it0.json': os.path.join(WC, 'blade_surface', 'blade_surface_it0.json'),
            'stepcover_it0.json': os.path.join(W0, 'checks', 'stepcover_it0.json'),
            'support_lip_it0.json': os.path.join(W0, 'checks', 'support_lip_it0.json'),
            'support_lip_it0.png': os.path.join(W0, 'checks', 'support_lip_it0.png'),
            'verify_it0.json': os.path.join(W0, 'verify', 'verify_it0.json'),
            'verify_it0.png': os.path.join(W0, 'verify', 'verify_it0.png'),
            'selfx_it0.log': os.path.join(W0, 'checks', 'selfx_it0.log'),
            'it0_gaps.json': os.path.join(W0, 'checks', 'it0_gaps.json'),
            'support_it0_build.json': os.path.join(W0, 'it0', 'support_it0_it0.json')},
    'E2E22S3_it259': _chk('E2E22S3_it259', H('tapeout_11062026_LLNL_E2E22S'), None),
    'E2E22SR2_it259': _chk('E2E22SR2_it259', H('tapeout_11062026_LLNL_E2E22S'), None),
    'E2E23B2_it199': _chk('E2E23B2_it199', H('tapeout_11062026_LLNL_E2E23B2'), None),
    'E2E23R_it199': _chk('E2E23R_it199', H('tapeout_11072026_LLNL_E2E23R'), H('work_11072026_E2E23R')),
}
NOT_SHIPPED = ('selfx_', 'support_it0_build')                    # read for the README, kept out of design_rule/
SEAM = {'it0': os.path.join(W0, 'it0', 'seam_layout_it0.json'),
        'E2E22S3_it259': H('work_11062026_E2E22S', 'E2E22S3_it259', 'seam_layout_E2E22S3_it259.json'),
        'E2E22SR2_it259': H('work_11062026_E2E22S', 'E2E22SR2_it259', 'seam_layout_E2E22SR2_it259.json'),
        'E2E23B2_it199': H('work_11062026_E2E23B2', 'E2E23B2_it199', 'seam_layout_E2E23B2_it199.json'),
        'E2E23R_it199': H('work_11072026_E2E23R', 'E2E23R_it199', 'seam_layout_E2E23R_it199.json')}
TFIX = H('work_11072026_E2E23R', 'E2E23R_closed_it199_tracefix_record.json')
IT0_BEFORE = H('work_11072026c_it0support', 'checks', 'it0_gaps_nref40.json')    # it0 with the seed's frustum centre box and 2-um resampled corners


def step_ok(v, c):
    """STEP = STL: no import error, STEP surface within 1 um of the STL skin both ways (verify: STEP nodes outside the skin; step_cover_check:
    every STL vertex to the STEP surface), one-to-one solids, and the volume enclosed by the STEP surface mesh within 1 % of the STL volume
    (OpenCASCADE's own CAD volume is reported, not used: it can differ from the volume a lofted solid's surface encloses)."""
    import math
    sp = (v or {}).get('step_file') or {}
    return bool(sp and c and sp.get('n_errors') == 0 and sp['dist_to_stl_um']['max_outside'] < 1.0 and c['reverse_cover_um']['max'] < 1.0
                and sp['solids'] == len(c['solids']) and math.isfinite(c['mesh_vs_stl_rel']) and abs(c['mesh_vs_stl_rel']) < 0.01)


def log(m):
    print(m, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def ld(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def stage_copy():
    os.makedirs(DR, exist_ok=True)
    man, miss = {}, []
    for st, (sd, _) in SRC.items():
        dd = os.path.join(PKG, st)
        os.makedirs(dd, exist_ok=True)
        for fn in (f'full_{st}.step', f'full_{st}.stl', f'full_{st}_stl.json', f'clearance_{st}.json'):
            a, b = os.path.join(sd, fn), os.path.join(dd, fn)
            if not os.path.exists(a):
                miss.append(a)
                continue
            if not os.path.exists(b) or sha(a) != sha(b):
                shutil.copy2(a, b)
            assert sha(a) == sha(b), (a, b)
        n = 0
        for dst, src in CHK[st].items():
            if not os.path.exists(src):
                miss.append(src)
                continue
            if not dst.startswith(NOT_SHIPPED):
                shutil.copy2(src, os.path.join(DR, dst))
                n += 1
        man[st] = dict(source=os.path.relpath(sd, HERE), stl_sha256=sha(os.path.join(dd, f'full_{st}.stl')),
                       step_sha256=sha(os.path.join(dd, f'full_{st}.step')))
        log(f'{st}: STEP/STL from {man[st]["source"]} (sha256 {man[st]["stl_sha256"][:12]} / {man[st]["step_sha256"][:12]}), {n} check files')
    extra = sorted(set(os.listdir(DR)) - {k for c in CHK.values() for k in c})
    if extra:
        log(f'design_rule/ holds files not in the check lists (left as they are): {extra}')
    json.dump(man, open(os.path.join(WC, 'manifest_sha256.json'), 'w'), indent=1)
    if miss:
        log('MISSING: ' + '; '.join(miss))


def stage_render():
    sys.path.insert(0, HERE)
    import render_full
    render_full.main(PKG, STATES)
    log('renders written')


def selfx_hits(st):
    p = CHK[st][f'selfx_{st}.log']
    m = re.search(r'^HITS (\d+)', open(p).read(), re.M) if os.path.exists(p) else None
    return int(m.group(1)) if m else None


def stage_readme():
    L = []
    A = L.append
    g = lambda st, k: ld(os.path.join(DR, f'{k}_{st}.json'))
    cert = {s: ld(SRC[s][1]) for s in STATES}
    sup = {s: g(s, 'support40') for s in DESIGNS}
    lip = {s: g(s, 'support_lip') for s in STATES}
    gaps = {s: g(s, 'stl_gaps') for s in DESIGNS}
    clr = {s: ld(os.path.join(PKG, s, f'clearance_{s}.json')) for s in STATES}
    mg = {s: g(s, 'mesh_gate') for s in STATES}
    sc = {s: g(s, 'seam_check') for s in STATES}
    ver = {s: g(s, 'verify') for s in STATES}
    cov = {s: g(s, 'stepcover') for s in STATES}
    bsc = {s: g(s, 'blade_surface') for s in STATES}
    g0b = ld(IT0_BEFORE)
    sx = {s: selfx_hits(s) for s in STATES}
    lay = {s: ld(SEAM[s]) for s in STATES}
    tfix = ld(TFIX)
    b0 = ld(CHK['it0']['support_it0_build.json'])
    g0 = ld(CHK['it0']['it0_gaps.json'])
    bad = []

    def exact_wide(s):
        """widest top-face gap measured on the exact STL section (stl_gaps for the designs, it0_gap_check for it0)."""
        if s in gaps:
            return gaps[s] and max(v for v in gaps[s]['max_disk_exact_um'].values() if v is not None)
        return g0 and max(g0['widest_top_gap_away_exact_um'], g0['widest_top_gap_at_cb_um'])

    for s in STATES:
        if not cert[s] or 't' not in cert[s]:
            bad.append(f'{s}: certification')
        if s in sup and (not sup[s] or sup[s]['verdict'] != 'PASS'):
            bad.append(f'{s}: support40 {sup[s] and sup[s]["verdict"]}')
        if not lip[s] or lip[s]['verdict'] != 'PASS':
            bad.append(f'{s}: overhang support {lip[s] and lip[s]["verdict"]}')
        if s in gaps:
            gg = gaps[s]
            if not gg or min(v[0] for v in gg['min_gap_by_kind_z29'].values()) < 5 or max(v for v in gg['max_disk_exact_um'].values() if v is not None) > 15:
                bad.append(f'{s}: stl_gaps')
        if not mg[s] or mg[s]['verdict'] != 'PASS':
            bad.append(f'{s}: mesh gate')
        if not sc[s] or sc[s].get('verdict') != 'PASS':
            bad.append(f'{s}: seam check')
        v = ver[s]
        # verify's widest lip gap is a 0.5-um raster value; within 1 um of the rule the exact measurement decides (stl_gaps / it0_gap_check)
        ew = exact_wide(s)
        geo_ok = v and (v['summary']['verdict'] == 'PASS' or (all(x.startswith('top-face gap') for x in v['summary']['fails'])
                                                              and v['summary']['widest_top_gap_um'] <= 16 and ew is not None and ew <= 15))
        if not v or not geo_ok or v['stl_file']['verdict'] != 'PASS':
            bad.append(f'{s}: verify')
        elif v['summary']['max_overhang_um'] > 20 or (v['summary'].get('min_gap_fine_um') or v['summary']['min_gap_um']) < 5:
            bad.append(f'{s}: verify limits')
        if not ew or ew > 15:
            bad.append(f'{s}: widest top-face gap {ew}')
        if not step_ok(v, cov[s]):
            bad.append(f'{s}: STEP vs STL')
        if sx[s] != 0:
            bad.append(f'{s}: self-intersections {sx[s]}')
        if not clr[s]:
            bad.append(f'{s}: clearance')
        if not bsc[s] or bsc[s]['verdict'] != 'PASS' or len(bsc[s]['blades']) != 4:
            bad.append(f'{s}: blade surface {bsc[s] and bsc[s]["verdict"]}')
    if not tfix or not b0 or not b0.get('blades') or not g0b:
        bad.append('E2E23R trace record, it0 support record or 11072026c it0 gap record')
    if not (b0 or {}).get('settings', {}).get('cb_vertical') or not b0['settings'].get('exact_corners') or not b0.get('cb') or not b0.get('corner_rings'):
        bad.append('it0 build without the centre-box / corner fixes')
    if not (b0 or {}).get('settings', {}).get('smooth_blade') or not b0['blades'][0]['construction'].startswith('extruded closed cubic B-spline'):
        bad.append('it0 build without the smooth blades')
    if bad:
        raise SystemExit('README refused, missing or failed records: ' + '; '.join(bad))
    zs = [z for r in b0['solids'] for z in r['zones']]
    title = 'Nanoscribe tape-out of it0 and the E2E22S3, E2E22SR2, E2E23B2 and E2E23R ion-trap designs  --  hand-off package 11-08-2026'
    A(title)
    A('=' * len(title))
    A('')
    A('One STEP file and one STL file per state for the whole 1350 um x 1350 um chip (mm units), same conventions as the 11-04 package.')
    A('All five states: no overhang above 20 um, every gap between electrodes within 5-15 um, closed manifold STL without self-intersections,')
    A('STEP describing the same solid as the STL, RF blades with smooth side surfaces on the model blade.')
    A('')
    A('States')
    A('------')
    cbw = lambda b: 2 * max(abs(x) for x in b)
    A('  it0             the CAD seed (the starting geometry of the E2E22 designs).  NEW in this package, four changes for printing:')
    A('                  - support: where its pads, ground and RF pedestal meet the diagonal RF traces at 45-degree tips, the support under the')
    A(f'                    tip is widened so that the top no longer overhangs by up to 23.5 um: {len(zs)} tips, {sum(not z["meets_w_sup"] for z in zs)} of them '
      f'narrower than 22 um and therefore')
    A('                    solid down to the substrate (1 um lip), the others with a support at least 20 um wide and a lip of at most '
      f'{max(z["overhang_um"] for z in zs if z["meets_w_sup"]):.0f} um;')
    A(f'                  - centre box: vertical walls on the seed\'s base outline ({cbw(b0["cb"]["base_bounds_um"]):.0f} um square).  The seed\'s centre box narrows '
      f'to a {cbw(b0["cb"]["seed_top_bounds_um"]):.0f} um top,')
    A(f'                    which left top-face gaps of {g0b["layout_cb_top_to_in_pads_um"]:.0f} um to the IN pads and up to {g0b["widest_top_gap_at_cb_um"]:.1f} um '
      f'at its corners.  Seen from above it is unchanged;')
    A('                  - ground plates and RF pedestals: their top outlines keep their exact corners.  The 11-06 construction resampled them')
    A(f'                    every 2 um and so cut the corners, which widened the gap junctions (widest {g0b["layout_widest_away_um"]:.2f} um in the layout) '
      f'to up to {g0b["widest_top_gap_away_exact_um"]:.2f} um;')
    bl = b0['blades'][0]
    A('                  - RF blades (z-invariant in the seed): the model\'s blade section, a closed cubic spline, extruded straight up: one smooth')
    A(f'                    side surface per blade, its seam along the blade\'s sharp edge (radius {bl["crest_radius_um"]:.2f} um); section {bl["section_area_um2"]:.1f} um2.')
    A('                    In the 11-06 STEP the lofted blade solids were inconsistent (CAD volume about half the true one, STEP 3.4 % below the STL).')
    A('                  Its figures of merit below are those of the seed model (centre box narrowing to the top).')
    A('  E2E22S3_it259   E2E22S3, iteration 259 (the final iterate): designed for a 12 K trap.  E2E22 iteration 199 (11-04 package) optimised')
    A('                  for 60 more iterations with the support rule enforced.  Files identical to the 11-06 E2E22S package.')
    A('  E2E22SR2_it259  E2E22SR2, iteration 259 (the final iterate): designed for a room-temperature trap.  E2E22R iteration 199 (11-04')
    A('                  package) optimised for 60 more iterations with the support rule enforced.  Files identical to the 11-06 E2E22S package.')
    A('  E2E23B2_it199   E2E23B2, iteration 199 (the final iterate): designed for a 12 K trap, optimised for 199 iterations with the support')
    A('                  rule enforced throughout.  Files identical to the 11-06 E2E23B2 package.')
    A('  E2E23R_it199    E2E23R, iteration 199 (the final iterate): designed for a room-temperature trap, optimised for 199 iterations with')
    A('                  the support rule enforced throughout.  NEW in this package (the 11-06 E2E23 package had iteration 197).')
    sd = tfix['sides'].get('low') or next(iter(tfix['sides'].values()))
    A(f'                  Over the last {tfix["u_cut_um"] - tfix["u_a_um"]:.0f} um of each RF trace before the chip-corner square, the trace edge and the '
      f'ground edge beside it, which')
    A(f'                  ran at a 0.09-degree slant, are held straight ({sd["removed_rf_um2"]:.2f} um2 of RF and {sd["added_ground_um2_per_copy"][0]:.2f} '
      f'um2 of ground moved per trace, at most 0.1 um;')
    A(f'                  trench width unchanged, {sd["trench_um"]:.2f} um), so that the trace meets the chip extension without a step.')
    A('')
    A('Print profile and support rule')
    A('------------------------------')
    A('  Every electrode is printed with the 20/5/5 profile: 30 um tall, a vertical support (neck) 20 um tall, a 5 um sloped underside and a')
    A('  5 um lip; the top face overhangs the neck by 10 um on every side.  LLNL rule (11-05): a support at least 20 um wide that reaches the')
    A('  substrate under every 10 um overhang.  The centre box has no overhang (vertical walls in it0, wider at its base in the designs).')
    A('  Overhang check on the printed STL (tapeout/stl_support_lip.py, design_rule/support_lip_<state>.png / .json): sections at z = 29.99 um')
    A('  (top) and z = 10 um (neck); every part of the top that overhangs the neck by more than 1.5 um must lie within 10.2 um of a neck at')
    A('  least 19.5 um wide (pieces above 30 um2 are findings; a 90-degree corner of an exact 10-um lip leaves ~21 um2).')
    for s in STATES:
        st = lip[s]['stats']
        A(f'    {s}: {lip[s]["verdict"]} (largest overhang {st["max_overhang_um"]:.1f} um' +
          (f'; neck narrower than 19.5 um only under the solid it0 tips, {st["thin_neck_um2"]:.0f} um2, top over it overhanging <= '
           f'{st["max_tip_overhang_um"]:.1f} um)' if st['thin_neck_pieces'] else ')'))
    A('  The designs also pass the stronger form used during their optimisation (tapeout/stl_support40.py, design_rule/support40_<state>):')
    A('  every printed top part at least 40 um wide, so the full 10 um lip sits on a neck at least 20 um wide everywhere.')
    for s in DESIGNS:
        st = sup[s]['stats']
        A(f'    {s}: {sup[s]["verdict"]} (unsupported {st["unsupported_um2"]:.1f} um2, thin neck {st["thin_neck_um2"]:.1f} um2)')
        cb = st.get('cb') or {}
        if cb.get('found') and cb['narrower_than_19p5_top_um2'] > 100:
            A(f'      centre box (frustum, no overhang): {cb["narrower_than_19p5_top_um2"]:.0f} of its {cb["top_um2"]:.0f} um2 top is narrower than '
              f'19.5 um: four arms along the diagonals,')
            A(f'      reaching {cb["max_radius_top_um"]:.0f} um from the centre, down to {cb["arm_min_width_top_um"]} um wide at the top and '
              f'{cb["arm_min_width_neck_um"]} um at z = 10 um.')
    A('  Chip corners of the designs: outside the 1000 um simulation cell each RF trace ends in a 100 um x 100 um square at its chip corner,')
    A('  so the ground beside it meets the chip edge at 90 degrees; the trench stays 10.24 um.')
    for s in DESIGNS:
        r40 = (lay[s] or {}).get('layout40')
        if r40:
            A(f'    {s}: metal changed inside the simulation cell by the support-rule clean-up: {r40["changed_inside_cell_um2"]:.2f} um2.')
    A('')
    A('Gaps and clearances')
    A('-------------------')
    A('  Gaps on the printed STL top face (z = 29.99 um; rule 5-15 um) and the smallest 3-D distance between two electrodes:')
    for s in STATES:
        c = clr[s]
        cp = c['closest_pairs'][0] if c.get('closest_pairs') else None
        cps = f' ({cp[1]}-{cp[2]})' if cp and len(cp) >= 3 else ''
        if s in gaps:
            gg = gaps[s]
            lo = min(v[0] for v in gg['min_gap_by_kind_z29'].values())
            hi = max(v for v in gg['max_disk_exact_um'].values() if v is not None)
            A(f'    {s}: gaps {lo:.2f}-{hi:.2f} um; min clearance {c["min_clearance_um"]:.2f} um{cps}')
        else:
            sm = ver[s]['summary']
            A(f'    {s}: gaps {sm.get("min_gap_fine_um") or sm["min_gap_um"]:.2f}-{max(g0["widest_top_gap_away_exact_um"], g0["widest_top_gap_at_cb_um"]):.2f} um; '
              f'min clearance {c["min_clearance_um"]:.2f} um{cps}')
            A(f'      (smallest: verify_print_1107.py, below; widest: tapeout/it0_gap_check.py, design_rule/it0_gaps.json, largest empty disk on the STL')
            A(f'      top-face section: {g0["widest_top_gap_away_exact_um"]:.2f} um at a gap junction next to a 45-degree pad tip, '
              f'{g0["layout_widest_away_um"]:.2f} um in the layout; {g0["widest_top_gap_at_cb_um"]:.2f} um at the centre box)')
    A('  Seam check (tapeout/seam_check.py, design_rule/seam_check_<state>.png): no crack, pinhole, wall step or ripple; all states pass.')
    A('')
    A('Independent check of the delivered files (tapeout/verify_print_1107.py, design_rule/verify_<state>.json / .png)')
    A('-------------------------------------------------------------------------------------------------------------')
    A('  Reads only the STL and STEP of each state.  STL: every edge shared by exactly two triangles with opposite winding (closed, manifold,')
    A('  consistently oriented), no degenerate triangle, one connected skin, positive volume; no triangle pierces another (tapeout/stl_selfx.py).')
    A('  Horizontal sections every 0.25 um from z = 0 to 30 um and every 1 um over the RF blades, on a 0.5 um raster: every section closes,')
    A('  no part starts in mid-air, no two electrodes merge; smallest gap between two electrodes at any height (rule >= 5 um, re-measured')
    A('  on a 0.1 um raster when close); widest gap in the 5 um lip (rule <= 15 um; within 1 um of the rule the exact top-face measurement')
    A('  under Gaps and clearances decides); largest overhang = farthest distance of a section from')
    A('  the material 10 um and 20 um below it (rule <= 20 um; the 10 um lip reads 10 um on straight edges and 14.1 um at a 90-degree corner).')
    A('  STEP (OpenCASCADE via gmsh): solids, import errors, distance of the STEP surface outside the STL skin; tapeout/step_cover_check.py')
    A('  (design_rule/stepcover_<state>.json): distance of every STL vertex to the STEP surface, and the volume enclosed by the STEP surface')
    A('  (its surface mesh, solid by solid) against the STL volume.  OpenCASCADE\'s own CAD volume is listed too; on solids bounded by spline')
    A('  surfaces its quick integration can differ from the volume their surface encloses by a few percent, so it is not the criterion.')
    for s in STATES:
        v = ver[s]
        sm, sf, sp = v['summary'], v['stl_file'], v['step_file']
        A(f'    {s}: STL {sf["triangles"]:,} triangles, {sf["boundary_edges"]} open / {sf["nonmanifold_edges"]} non-manifold / '
          f'{sf["inconsistent_winding_edges"]} mis-wound edges, {sf["components"]} skin, {sx[s]} self-intersections;')
        A(f'      smallest gap {sm.get("min_gap_fine_um") or sm["min_gap_um"]:.2f} um, widest lip gap {sm["widest_top_gap_um"]:.2f} um'
          + (f' on the 0.5 um raster ({exact_wide(s):.2f} um on the exact section, see Gaps)' if sm['widest_top_gap_um'] > 15 else '') + ', '
          f'largest overhang {sm["max_overhang_planar_um"]:.1f} um (electrodes) / {sm["max_overhang_blades_um"]:.1f} um (RF blades);')
        cv = cov[s]
        A(f'      STEP {sp["solids"]} solids, {sp["n_errors"]} import errors; surface at most {sp["dist_to_stl_um"]["max_outside"]:.2f} um outside the STL skin, '
          f'every STL vertex within {cv["reverse_cover_um"]["max"]:.2f} um of it;')
        A(f'      enclosed volume {cv["mesh_vs_stl_rel"] * 100:+.2f} % of the STL (OpenCASCADE CAD volume {cv["occ_vs_stl_rel"] * 100:+.2f} %).')
    A('')
    A('RF blade surfaces (tapeout/blade_surface_check.py, design_rule/blade_surface_<state>.json)')
    A('------------------------------------------------------------------------------------------')
    A('  Every RF blade of each STEP against the model blade (the optimiser\'s 13 closed spline sections joined in z by a natural cubic spline,')
    A('  as the electrostatics model meshes it): distance of a dense grid of points on its side surface (0.25 um apart in height), and the angle')
    A('  between the surface normals where side faces meet (a faceted surface shows its facet angles here; rule < 1 degree, distance < 0.1 um).')
    for s in STATES:
        b = bsc[s]
        nf = b['side_faces']
        how = 'extruded' if s == 'it0' else 'lofted through 25 sections'
        A(f'    {s}: {b["verdict"]}; {"/".join(str(x) for x in nf)} smooth side face{"s" if nf != [1] else ""} per blade ({how}), largest angle where '
          f'faces meet {b["max_crease_deg"]:.2f} deg; within {b["max_abs_dev_um"]:.3f} um of the model blade')
    A('')
    A('STL volume-mesh check')
    A('---------------------')
    A('  tapeout/stl_mesh_gate.py (design_rule/mesh_gate_<state>.json): closed manifold skin, no facet pair folded to less than 1 degree, and a')
    A('  gmsh 3-D Delaunay volume mesh with the STL triangles as the boundary.')
    for s in STATES:
        r = mg[s]
        vm = r.get('volume_mesh', '').split()
        A(f'    {s}: {r["verdict"]} (smallest dihedral angle {r["min_dihedral_deg"]:.1f} deg; ' +
          (f'{int(vm[1]):,} tetrahedra in {float(vm[2]):.0f} s)' if len(vm) >= 3 and vm[0] == 'VOLUME_OK' else 'volume mesh skipped)'))
    A('')
    A('Figures of merit')
    A('----------------')
    A('  r = summed gate infidelity of the wrapped Moelmer-Soerensen gate (sum of the error channels of the E2E22 objective), evaluated on a')
    A('  higher-resolution mesh with the axial curvature a2 and gate time T re-optimised in the environment the design is for.')
    ENV = {'E2E22S3_it259': ('k12', '12 K'), 'E2E22SR2_it259': ('rt', 'room temperature'), 'E2E23B2_it199': ('k12', '12 K'),
           'E2E23R_it199': ('rt', 'room temperature')}
    for s in DESIGNS:
        e, en = ENV[s]
        A(f'    {s}: r = {cert[s]["points"]["best@" + e]["r_lin"]:.3e} at {en} (ion height {cert[s]["z_ion_um"]:.1f} um)')
    p = cert['it0']['points']
    A(f'    seed (it0, reference in both environments): r = {p["best@k12"]["r_lin"]:.3e} at 12 K, {p["best@rt"]["r_lin"]:.3e} at room temperature')
    A('')
    A('Files')
    A('-----')
    A('  <state>/full_<state>.step, .stl   full chip; <state>/clearance_<state>.json   3-D clearances; full_all.png   renders;')
    A('  design_rule/   support_lip_*, support40_*, stl_gaps_*, it0_gaps, seam_check_*, mesh_gate_*, verify_*, stepcover_*, blade_surface_*,')
    A('                 design_rule_8_12um_*, wide_gaps_* (check maps and data).')
    open(os.path.join(PKG, 'README.txt'), 'w').write('\n'.join(L) + '\n')
    log('README.txt written')


def stage_zip():
    out = PKG + '.zip'
    assert not os.path.exists(out), f'{out} exists'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(PKG):
            for fn in sorted(files):
                p = os.path.join(root, fn)
                z.write(p, os.path.relpath(p, HERE))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        names = z.namelist()
    log(f'zip written: {out} ({os.path.getsize(out) / 1e6:.1f} MB, {len(names)} files, CRC test passed)')


STAGES = dict(copy=stage_copy, render=stage_render, readme=stage_readme, zip=stage_zip)

if __name__ == '__main__':
    for s in sys.argv[1:] or ['copy', 'render', 'readme', 'zip']:
        log(f'--- stage {s}')
        STAGES[s]()
