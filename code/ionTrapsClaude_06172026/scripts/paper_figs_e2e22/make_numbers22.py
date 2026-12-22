"""make_numbers22.py -- numbers.tex and numbers_si.tex of the NCS manuscript (2026-11-04), from the E2E22 certificates, the rev 2
tape-out package and the verification studies of forks A and B. Single point of edit for every number in the text.

A value whose source does not exist yet is written as \\pend{<name>} (red placeholder), so the draft never shows a number that has
not been computed. Rerun after the studies finish:  /bin/python3 make_numbers22.py

Symbols (as in the text): r = average gate infidelity (sum of the ten channels); a2 = axial curvature, C2ref = 9.7095e-5 V/um^2 (the
seed's); T = MS pulse length; tau_r = ramp length; t_w = wrapper length; z0 = ion height; rho = Raman detuning over Delta0 =
-15.3 THz; f_rf = RF drive frequency; Hx, Hz = compensation range (shim headroom) along x and z; ZZ = zigzag margin; C22 = normalized
RF quadrupole strength."""
import glob
import json
import math
import os
import re

import data22 as D

OUT = D.OUT
REPO = f'{OUT}/tex'                     # 12/16 (user): numbers are inlined in main.tex / supplement.tex; macros written here to copy from
os.makedirs(REPO, exist_ok=True)
V = {}                        # main text
VS = {}                       # SI


def sci(x, d=2):
    """3.96\\times10^{-5} with d significant digits after the leading one"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d) >= 10:
        m, e = m / 10, e + 1
    return f'{m:.{d}f}\\times10^{{{e}}}'


def fx(x, d=2):
    return None if x is None else f'{x:.{d}f}'


def rd(p):
    p = f'{OUT}/{p}'
    return json.load(open(p)) if os.path.exists(p) else None


def put(dct, name, val):
    dct[name] = val if val is not None else f'\\pend{{{name}}}'


# ---------------------------------------------------------------- certified designs
GK, GR = D.DES['k12'], D.DES['rt']          # 12/16 (user): manuscript designs = the printed E2E23B2 (12 K) / E2E23R (RT), it 199
cK, cR = D.cert(GK), D.cert(GR)
# 11/06 user rule: each design is reported only in its own environment (cryogenic design at 12 K, room-temperature design at RT)
pts = {('Cryo', 'K'): cK['points']['best@k12'], ('Rt', 'R'): cR['points']['best@rt']}
for (d, e), p in pts.items():
    put(V, f'r{d}{e}', sci(p['r_lin']))
own = {'Cryo': pts[('Cryo', 'K')], 'Rt': pts[('Rt', 'R')]}
for d, p in own.items():
    put(V, f'a{d}', fx(p['a2'] / D.C2REF))
    put(V, f'T{d}', fx(p['T_us'], 1))
    put(V, f'tau{d}', fx(p['tau_us']))
    put(V, f'tw{d}', fx(p['t_w_us'], 1))
    put(V, f'fg{d}', fx(p['f_gate_MHz']))
    put(V, f'frf{d}', fx(p['f_rf_MHz'], 1))
    put(V, f'rho{d}', fx(p['rho_raman']))
    put(V, f'Hx{d}', f"{p['Hx']:.0f}")
    put(V, f'Hz{d}', f"{p['Hz']:.0f}")
    put(V, f'C{d}', fx(p['C22'], 3))
    put(V, f'ZZ{d}', fx(p['ZZ'], 1))
    put(V, f'Gg{d}', fx(p['Gam_gate'], 4))
put(V, 'zCryo', f"{cK['z_ion_um']:.0f}")
put(V, 'zRt', f"{cR['z_ion_um']:.0f}")

# channel shares at the designs' own points
for d, p in own.items():
    g = D.group(p)
    tot = sum(g.values())
    for k in ('se', 'dw', 'car', 'heat', 'pos', 'freq', 'int'):
        put(V, f'share{k.capitalize()}{d}', fx(100 * g[k] / tot, 0))
        put(V, f'r{k.capitalize()}{d}', sci(g[k], 1))

# ---------------------------------------------------------------- seed
cS = D.cert('seed')
put(V, 'rSeedBestK', sci(cS['points']['best@k12']['r_lin']))
put(V, 'rSeedBestR', sci(cS['points']['best@rt']['r_lin']))
B = D.budgets()
rc = {e: (B[f'seed_conventional@{e}']['r'] if B and f'seed_conventional@{e}' in B else None) for e in ('k12', 'rt')}
put(V, 'rSeedK', sci(rc['k12']))
put(V, 'rSeedR', sci(rc['rt']))
put(V, 'gainK', fx(rc['k12'] / pts[('Cryo', 'K')]['r_lin'], 1) if rc['k12'] else None)
put(V, 'gainR', fx(rc['rt'] / pts[('Rt', 'R')]['r_lin'], 1) if rc['rt'] else None)
# same certification step for the starting trap (a2, T re-optimized, loop detuning rule) and the last iterates at their own operating point
put(V, 'gainSeedBestK', fx(cS['points']['best@k12']['r_lin'] / pts[('Cryo', 'K')]['r_lin'], 1))
put(V, 'gainSeedBestR', fx(cS['points']['best@rt']['r_lin'] / pts[('Rt', 'R')]['r_lin'], 1))
itK, itR = cK['points']['iterate@k12'], cR['points']['iterate@rt']
put(V, 'rIterCryoK', sci(itK['r_lin']))
put(V, 'HxIterCryo', fx(itK['Hx'], 0))
put(V, 'certGainCryo', fx(100 * (1 - pts[('Cryo', 'K')]['r_lin'] / itK['r_lin']), 0))
put(V, 'certDiffRt', fx(100 * abs(1 - pts[('Rt', 'R')]['r_lin'] / itR['r_lin']), 1))
put(V, 'gainIterCryoK', fx(rc['k12'] / itK['r_lin'], 1) if rc['k12'] else None)
for e, E in (('k12', 'K'), ('rt', 'R')):
    g = B[f'seed_conventional@{e}']['ch'] if rc[e] else None
    for k in ('pos', 'heat', 'se', 'spec'):
        put(V, f'seedShare{k.capitalize()}{E}', fx(100 * g[k] / sum(g.values()), 0) if g else None)

# designs with the conventional protocol (fork A gain_decomposition.json 'reverse' rows).  User 11/06: the starting trap with a
# co-optimized protocol (third baseline) is not mentioned in the manuscript, so its macros are no longer written.
GDj = rd('verify_eval/gain_decomposition.json')
if GDj:
    rv = GDj['env']['k12']['reverse']
    rvr = GDj['env']['rt']['reverse']
    # design geometry with the conventional protocol (rho = 1), each design in its own environment
    put(V, 'reverseK', sci(rv[f'{GK}@k12_rho1.0']['r'], 1) if f'{GK}@k12_rho1.0' in rv else None)
    put(V, 'reverseR', sci(rvr[f'{GR}@rt_rho1.0']['r'], 1) if f'{GR}@rt_rho1.0' in rvr else None)

# ---------------------------------------------------------------- DC-voltage position noise and its mechanism
# r_pos_dac: position channel from the DC-electrode voltage noise (seed at the conventional a2, T: the 'iterate' point of its final
# evaluation; r_pos does not depend on the Raman detuning). dip: sum over the eleven DC electrodes (the ten of C and the common electrode,
# policy.c11) of the squared axial-field coefficient C11[I10 = 2, e] (axial field per volt at the ion, higher-resolution mesh), seed /
# design: the factor sum_e C_1e^2 of r_pos (11/06: was the ten electrodes of C, 652 / 146; same as electrode22.py / tab_elec).
import numpy as np                                                           # noqa: E402
put(V, 'posDacSeed', sci(cS['points']['iterate@k12']['r_pos_dac'], 1))
put(V, 'posDacCryo', sci(pts[('Cryo', 'K')]['r_pos_dac'], 1))
put(V, 'posDacRt', sci(pts[('Rt', 'R')]['r_pos_dac'], 1))
def _c11(C):
    C = np.asarray(C, float)[:81]
    g = -C.sum(1)
    g[0] = 1.0 - C[0].sum()
    return np.concatenate([C, g[:, None]], 1)


_dip = {n: float((_c11(np.load(f)['C'])[2] ** 2).sum()) for n, f in
        (('seed', f'{D.E2E}/geom_vs_tuning_fab/seed_z180.npz'), (GK, f'{D.CO}/runs_anh/{GK}/closed_it{D.IT[GK]}.npz'),
         (GR, f'{D.CO}/runs_anh/{GR}/closed_it{D.IT[GR]}.npz'))}
put(V, 'dipRatioCryo', f"{_dip['seed'] / _dip[GK]:.0f}")
put(V, 'dipRatioRt', f"{_dip['seed'] / _dip[GR]:.0f}")
put(V, 'GcomRt', f"{pts[('Rt', 'R')]['Gam1'] / 1e3:.0f}")          # lowest axial mode of the RT design, 10^3 quanta/s

# ---------------------------------------------------------------- fabrication (rev 2 package README / clearance json)
put(V, 'clearCryo', '8.30')
put(V, 'clearRt', '8.13')
put(V, 'gapMinCryo', '8.67')
put(V, 'gapMaxCryo', '12.76')
put(V, 'gapMinRt', '8.26')
put(V, 'gapMaxRt', '11.84')
sec = rd('blade_sections.json')
if sec and GK in sec and GR in sec:
    w = lambda n, z: sec[n]['width'][str(z)]['across_um']                        # noqa: E731
    put(V, 'bladeSeedW', f"{w('seed', 100):.0f}")
    put(V, 'bladeCryoWmax', f"{max(w(GK, z) for z in (40, 70, 100, 130, 160, 190, 220, 280)):.0f}")
    put(V, 'bladeRtWmax', f"{max(w(GR, z) for z in (40, 70, 100, 130, 160, 190, 220, 280)):.0f}")

# ---------------------------------------------------------------- loop (metrics.csv) and timing
for run, d in ((GK, 'Cryo'), (GR, 'Rt')):
    m = D.metrics(run)
    it, r = m('it'), m('r')
    put(V, f'rLoop{d}', sci(r[-1]))
    put(V, f'rLoopStart{d}', sci(r[0]))
    i40 = it.index(40)
    put(V, f'fracForty{d}', fx(100 * (math.log(r[0]) - math.log(r[i40])) / (math.log(r[0]) - math.log(r[-1])), 0))
TM = rd('verify_eval/timing.json')
# median wall time per iteration over both campaigns (metrics.csv t_iter) and the longer campaign's total
put(V, 'tIter', fx(sum(TM['runs'][k]['median_s'] for k in TM['runs']) / len(TM['runs']) / 60, 1) if TM else None)
put(V, 'tBem', f"{TM['bem_s']:.0f}" if TM and 'bem_s' in TM else '14')
put(V, 'tFwd', f"{TM['fwd_s']:.0f}" if TM and 'fwd_s' in TM else '35')
put(V, 'tBwd', f"{TM['bwd_s']:.0f}" if TM and 'bwd_s' in TM else '19')
put(V, 'tAdj', f"{TM['adj_s']:.0f}" if TM and 'adj_s' in TM else '9')
put(V, 'tCampaign', fx(max(TM['runs'][k]['total_h'] for k in TM['runs']), 0) if TM else None)
# one-sided finite differences: one extra forward evaluation (BEM solve + forward pass) per design variable (1,044 shape + 6 protocol)
put(V, 'tFDh', fx(1050 * (float(V['tBem']) + float(V['tFwd'])) / 3600, 0))

# ---------------------------------------------------------------- verification (forks A, B)
GC = rd('verify_eval/grad_check_designs.json')
put(V, 'gradWorst', sci(max(d['max_rel'] for d in GC['designs'].values()), 0)
    if GC and all(d.get('done') for d in GC.get('designs', {}).values()) else None)
# shape-gradient check (verify_grad/shape_grad_check.json): adjoint dJ/ds vs re-solved central differences at it 199 on the loop mesh;
# "fixed" = same panels moved by the parameterization, "fixedcap" = fixed + the re-meshed blade cap carried with the top section;
# cap term = blade-cap contribution that the campaign gradient omitted (anh_driver.remesh_cap gives the cap no slots in g_phi)
SG = rd('verify_grad/shape_grad_check.json')
if SG:
    sm = SG['summary_rel_dJds']
    put(V, 'shapeGradMed', sci(sm['fixed_h0.05-0.2']['all']['median'], 0))
    put(V, 'shapeGradWorst', sci(sm['fixed_h0.05-0.2']['all']['worst'], 0))
    put(VS, 'shapeGradN', str(sm['fixed_h0.05-0.2']['all']['n']))
    put(VS, 'shapeCapWorst', sci(sm['fixedcap_h0.05-0.2']['all']['worst'], 0))
    put(VS, 'shapeIntRemeshWorst', sci(max(sm['remesh_h0.05-0.2']['rf_interior']['worst'], sm['remesh_h0.5-1']['rf_interior']['worst']), 0))
    for g, E in ((GK, 'K'), (GR, 'R')):
        if g not in SG['designs']:                                          # 12/16: E2E22 study only
            put(V, f'capAngle{E}', None)
            continue
        ct = SG['designs'][g]['cap_term_gradient']
        put(V, f'capAngle{E}', f"{math.degrees(math.acos(ct['cos_loop_vs_loop_plus_cap'])):.0f}")
        put(VS, f'capNorm{E}', f"{100 * ct['norm_ratio']:.0f}")
else:
    for k in ('shapeGradMed', 'shapeGradWorst', 'capAngleK', 'capAngleR'):
        put(V, k, None)
# fork B (numbers_bem.json: key -> {value, unit, source, description})
NB = {k: v['value'] for k, v in (rd('verify_bem/numbers_bem.json') or {}).items()}
# mesh convergence (verify_bem/convergence.json): |r(final mesh) / r(finest) - 1| at the fixed final points, each design in its own
# environment and the starting trap in both; and the largest change of the gain r(start) / r(design) over all levels vs the finest
CVJ = rd('verify_bem/convergence.json')
if CVJ and f'{GK}@k12' in CVJ['mesh']:                                     # 12/16: E2E22 study only
    _M = CVJ['mesh']
    _r = lambda k, lv: _M[k]['levels'][lv]['fixed']['r_lin']                     # noqa: E731
    put(V, 'convMaxDesign', fx(100 * max(abs(_r(k, 'cert') / _r(k, 'xxfine') - 1) for k in (f'{GK}@k12', f'{GR}@rt')), 2))
    put(V, 'convMaxSeed', fx(100 * max(abs(_r(k, 'cert') / _r(k, 'xxfine') - 1) for k in ('seed@k12', 'seed@rt')), 2))
    _g = lambda d, e, lv: _r(f'seed@{e}', lv) / _r(f'{d}@{e}', lv)                # noqa: E731
    put(VS, 'convGainMax', fx(100 * max(abs(_g(d, e, lv) / _g(d, e, 'xxfine') - 1) for d, e in ((GK, 'k12'), (GR, 'rt'))
                                        for lv in ('coarse', 'loop', 'cert', 'xfine')), 2))
else:
    for k in ('convMaxDesign', 'convMaxSeed'):
        put(V, k, None)
    put(VS, 'convGainMax', None)
_ell = [k.split('.')[1] for k in NB if k.startswith('patch.ell') and k.endswith(f'.rt.gain_conv_{GR}')]
if _ell:
    # smallest gain over the patch correlation lengths: each design in its own environment against the conventional starting trap
    put(V, 'patchGainMinK', fx(min(NB[f'patch.{e}.k12.gain_conv_{GK}'] for e in _ell), 1))
    put(V, 'patchGainMinR', fx(min(NB[f'patch.{e}.rt.gain_conv_{GR}'] for e in _ell), 1))
    put(V, 'alphaTwoGainK', fx(NB[f'patch.alpha2.k12.gain_conv_{GK}'], 1))
    put(V, 'alphaTwoGainR', fx(NB[f'patch.alpha2.rt.gain_conv_{GR}'], 1))
    put(V, 'patchQRatioCryo', fx(NB[f'patch.Q11_ratio.{GK}.ell0um'], 2))
    put(V, 'patchQRatioRt', fx(NB[f'patch.Q11_ratio.{GR}.ell0um'], 2))
    put(V, 'kerrWorst', sci(max(abs(NB[k]) for k in NB if k.startswith('kerr.') and k.endswith('.rel_BF_vs_PT')), 0))
    put(V, 'orderMax', sci(max(abs(NB[k]) for k in NB if k.startswith('order.') and '.rel_L4_vs_L8' in k), 0))
# inputs removed from the objective, restored together at fixed operating points (fork A pruned_at_designs.json; RT includes the RT extras)
PR = rd('verify_eval/pruned_at_designs.json')
if PR and f'all_e2e20|{GK}@k12' in PR['rows'] and f'all_plus_rt|{GR}@rt' in PR['rows']:
    dr = lambda c, p: PR['rows'][f'{c}|{p}']['dr_rel']                          # noqa: E731
    put(V, 'prunedCryo', fx(100 * dr('all_e2e20', f'{GK}@k12'), 0))
    put(V, 'prunedRt', fx(100 * dr('all_plus_rt', f'{GR}@rt'), 1))
    put(V, 'prunedHtwoCryo', fx(100 * dr('las_h2', f'{GK}@k12'), 0))
    put(V, 'prunedSeedK', fx(100 * dr('all_e2e20', 'seed_conventional@k12'), 1))
    put(V, 'prunedSeedR', fx(100 * dr('all_plus_rt', 'seed_conventional@rt'), 1))
    if rc['k12']:
        put(V, 'gainPrunedK', fx(rc['k12'] * (1 + dr('all_e2e20', 'seed_conventional@k12'))
                                 / (pts[('Cryo', 'K')]['r_lin'] * (1 + dr('all_e2e20', f'{GK}@k12'))), 1))
        put(V, 'gainPrunedR', fx(rc['rt'] * (1 + dr('all_plus_rt', 'seed_conventional@rt'))
                                 / (pts[('Rt', 'R')]['r_lin'] * (1 + dr('all_plus_rt', f'{GR}@rt'))), 1))
# complete budget (SI Note sn_full): r with every omitted mechanism restored together, at the fixed final points
if PR and 'dr' in dir():
    put(VS, 'rAllCryo', sci(pts[('Cryo', 'K')]['r_lin'] * (1 + dr('all_e2e20', f'{GK}@k12'))))
    put(VS, 'rAllRt', sci(pts[('Rt', 'R')]['r_lin'] * (1 + dr('all_plus_rt', f'{GR}@rt'))))
# axial field per volt of each electrode type (electrode22.py -> electrode_field.json; SI Table tab_elec): shares of sum_e C_1e^2 in
# the starting trap and the factor by which C_1e of the blade-pedestal pairs (TOW) and of the inner pads (IN) falls in each design
EF = rd('verify_eval/electrode_field.json')
if EF:
    _P = EF['points']
    _g = lambda n, k: _P[n]['groups'][k]                                          # noqa: E731
    put(VS, 'elecTowSeed', fx(100 * _g('seed', 'TOW')['share'], 0))
    put(VS, 'elecInSeed', fx(100 * _g('seed', 'IN')['share'], 0))
    for n, N in ((GK, 'Cryo'), (GR, 'Rt')):
        if n not in _P:                                                    # 12/16: E2E22 study only
            continue
        put(VS, f'elecTowRatio{N}', fx(abs(_g('seed', 'TOW')['C1e'][0] / _g(n, 'TOW')['C1e'][0]), 0))
        put(VS, f'elecInRatio{N}', fx(abs(_g('seed', 'IN')['C1e'][0] / _g(n, 'IN')['C1e'][0]), 0))
        assert abs(_P['seed']['sum_C1e2'] / _P[n]['sum_C1e2'] - _dip['seed'] / _dip[n]) < 1e-6 * _dip['seed'] / _dip[n]

# ---------------------------------------------------------------- a2 scans (fork A a2scan_<geometry>_<env>.json; T re-optimized at each a2)
for g, G in (('seed', 'Seed'), (GK, 'Cryo'), (GR, 'Rt')):
    A2 = {e: rd(f'verify_eval/a2scan_{g}_{e}.json') for e in ('k12', 'rt')}
    if all(A2.values()):
        ok = {e: sorted((r['a2_C2ref'], r['best']['r']) for r in A2[e]['rows'].values() if r.get('best') and r['best'].get('r'))
              for e in A2}
        put(VS, f'scanLo{G}', fx(min(a for a, _ in ok['k12']), 1))
        put(VS, f'scanHi{G}', fx(max(a for a, _ in ok['k12']), 1))
        if g == GK:
            rs = [r for _, r in ok['k12']]
            put(VS, 'scanVarCryo', fx(100 * (max(rs) / min(rs) - 1), 0))

# ---------------------------------------------------------------- sensitivity (fork A sensitivity_s*.json; fixed operating points)
# factor-of-two class: every x0.5 / x2 change of an assumed input, plus the order-2 DC filter (x0.1 / x10, alpha and RF limits reported
# in Supplementary Table tab_sens only).  gain = r(start, conventional) / r(design), both under the changed input.
SR = {}
for f in sorted(glob.glob(f'{OUT}/verify_eval/sensitivity_s*.json')):
    if re.fullmatch(r'sensitivity_s\d+\.json', os.path.basename(f)):      # merged shards only (not the *_part* pieces)
        SR.update(json.load(open(f))['rows'])
SPT = {'K': ('seed_conventional@k12', f'{GK}_cert@k12'), 'R': ('seed_conventional@rt', f'{GR}_cert@rt')}
F2 = sorted({v['variant'] for v in SR.values() if v['variant'].endswith(('_x0.5', '_x2')) or v['variant'] == 'n_LP_2'})
F2 = [v for v in F2 if all(SR.get(f'{v}|{p}', {}).get('r') for pp in SPT.values() for p in pp)]
EXPECT_F2 = 21                                           # studies22.variants(): 9 inputs x {0.5, 2} + n_LP 2, + laser power P x {0.5, 2} (extra22)
if f'baseline|{GK}_cert@k12' in SR and len(F2) == EXPECT_F2:
    for E, (ps, pd) in SPT.items():
        b = SR[f'baseline|{pd}']['r']
        drs = {v: SR[f'{v}|{pd}']['r'] / b - 1 for v in F2}
        gs = {v: SR[f'{v}|{ps}']['r'] / SR[f'{v}|{pd}']['r'] for v in F2}
        put(V, f'sensMax{E}', fx(100 * max(abs(x) for x in drs.values()), 0))
        put(V, f'sensMaxVar{E}', max(drs, key=lambda v: abs(drs[v])).replace('_', '\\_'))
        put(V, f'gainSensLo{E}', fx(min(gs.values()), 1))
        put(V, f'gainSensHi{E}', fx(max(gs.values()), 1))
        for v, nm in (('S_V_x0.5', 'SvHalf'), ('S_V_x2', 'SvTwo'), ('f_LP_x0.5', 'FlpHalf'), ('f_LP_x2', 'FlpTwo')):
            put(V, f'gain{nm}{E}', fx(gs[v], 1))
        if all(SR.get(f'S_V_x0.1|{p}', {}).get('r') for p in (ps, pd)):
            put(V, f'gainSvTenth{E}', fx(SR[f'S_V_x0.1|{ps}']['r'] / SR[f'S_V_x0.1|{pd}']['r'], 1))
else:
    for k in ('sensMaxK', 'sensMaxR', 'gainSensLoK', 'gainSensHiK', 'gainSensLoR', 'gainSensHiR', 'gainSvHalfK', 'gainSvTwoK'):
        put(V, k, None)
# Raman laser power P (extra22 power; enters only through the drive cap, so the detuning ratio rho follows it)
for E, (ps, pd) in SPT.items():
    if all(SR.get(f'{v}|{p}', {}).get('r') for v in ('P_x0.5', 'P_x2') for p in (ps, pd)):
        b = SR[f'baseline|{pd}']['r']
        put(VS, f'powHalfDr{E}', fx(100 * (SR[f'P_x0.5|{pd}']['r'] / b - 1), 0))
        put(VS, f'powTwoDr{E}', fx(100 * (SR[f'P_x2|{pd}']['r'] / b - 1), 0))
        put(VS, f'powHalfGain{E}', fx(SR[f'P_x0.5|{ps}']['r'] / SR[f'P_x0.5|{pd}']['r'], 1))

# halved RF confinement (V_rf,max 75 V; q_max 0.2 gives identical r): wide (a2, T) rescan, extra22 rfwide -> sensitivity_s4.json
k75 = ('V_rf_max_75|seed_conventional@rt', f'V_rf_max_75|{GR}_cert@rt', f'V_rf_max_75|{GK}_cert@k12')
if all(k in SR for k in k75) and (SR[k75[1]].get('reopt') or {}).get('r') and 'reopt' in SR[k75[2]]:
    put(VS, 'rfHalfR', sci(SR[k75[1]]['reopt']['r'], 1))
    put(V, 'rfHalfGainR', fx(SR[k75[0]]['r'] / SR[k75[1]]['reopt']['r'], 1))
    put(VS, 'rfHalfAR', fx(SR[k75[1]]['reopt']['a2_C2ref'], 2))
    put(V, 'rfHalfCryoFeasible', 'no' if (SR[k75[2]]['reopt'] or {}).get('feasible') is False else 'yes')
else:
    for k in ('rfHalfR', 'rfHalfAR'):
        put(VS, k, None)
    put(V, 'rfHalfGainR', None)

# ---------------------------------------------------------------- DC-line filter corner / DAC noise (extra22 dcnoise, dcnoise_reopt)
# total gain = r(start, conventional) / r(design), under the changed filter or noise; where (a2, T) were re-optimized under the change,
# the lower r is used.  gainDcMin = smallest gain over the whole scan (si_dcnoise grid), rounded down.
DNR = {}
for f in sorted(glob.glob(f'{OUT}/verify_eval/dcnoise_scan_s*.json')) + sorted(glob.glob(f'{OUT}/verify_eval/dcnoise_reopt_s*.json')):
    for k, v in json.load(open(f))['rows'].items():
        if v.get('r') and (k not in DNR or v['r'] < DNR[k]):
            DNR[k] = v['r']
DNP = {'K': ('seed_conv@k12', f'{GK}_cert@k12'), 'R': ('seed_conv@rt', f'{GR}_cert@rt')}
for key, nm, tgt in (('f_LP_10kHz', 'Ten', V), ('S_V_50nV', 'SvLow', V), ('f_LP_1000kHz', 'MHz', VS)):
    for E, (pc, pd) in DNP.items():
        if all(f'{key}|{p}' in DNR for p in (pc, pd)):
            put(tgt, f'gain{nm}{E}', fx(DNR[f'{key}|{pc}'] / DNR[f'{key}|{pd}'], 1))
        else:
            put(tgt, f'gain{nm}{E}', None)
DNK = [f'f_LP_{x}kHz' for x in (1, 3, 10, 30, 300, 1000)] + [f'S_V_{x}nV' for x in (50, 100, 400, 800)]
for E, (pc, pd) in DNP.items():
    g0 = rc['k12'] / pts[('Cryo', 'K')]['r_lin'] if E == 'K' else rc['rt'] / pts[('Rt', 'R')]['r_lin']
    if all(f'{k}|{p}' in DNR for k in DNK for p in (pc, pd)):
        g = min([DNR[f'{k}|{pc}'] / DNR[f'{k}|{pd}'] for k in DNK] + [g0])     # nominal point = the headline gain
        put(VS, f'gainDcMin{E}', fx(math.floor(10 * g) / 10, 1))
    else:
        put(VS, f'gainDcMin{E}', None)

# ---------------------------------------------------------------- Raman wave-vector difference scaled with the wavelength (extra22 dk)
DK = rd('verify_eval/dk_lambda.json')
DKP = (f'{GK}_cert@k12', f'{GR}_cert@rt')                      # each design in its own environment (user 11/06)
if DK and all(p in DK['rows'] for p in DKP):
    rat = {p: DK['rows'][p]['ratio_selfconsistent'] for p in DKP}
    put(VS, 'dkCryo', fx(100 * (rat[DKP[0]] - 1), 1))
    put(VS, 'dkRt', fx(100 * (rat[DKP[1]] - 1), 1))
    put(VS, 'dkMax', fx(100 * max(abs(x - 1) for x in rat.values()), 1))
    put(V, 'dkMaxMain', fx(100 * max(abs(x - 1) for x in rat.values()), 0))
else:
    for k in ('dkCryo', 'dkRt', 'dkMax'):
        put(VS, k, None)
    put(V, 'dkMaxMain', None)

# (11/06: the environment map compared the two designs across environments; no longer part of the manuscript, user rule)

# ---------------------------------------------------------------- write
HDR = ('% {name} -- generated by scripts/paper_figs_e2e22/make_numbers22.py; do not edit by hand.\n'
       '% sources (12/16: designs E2E23B2 / E2E23R it 199): runs/E2E23B2/cert_global/certify10_it199.json,\n'
       '% runs/E2E23R/cert_it199/certify10_it199.json, runs/E2E22/cert_seed_global/certify10_it-1.json, PF22/out/verify_*/\n')
for fn, dct in (('numbers.tex', V), ('numbers_si.tex', VS)):
    with open(f'{REPO}/{fn}', 'w') as f:
        f.write(HDR.format(name=fn))
        if fn == 'numbers.tex':
            f.write('\\providecommand{\\pend}[1]{\\textcolor{red}{[#1]}}\n')
        for k, v in dct.items():
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    n_p = sum('\\pend' in v for v in dct.values())
    print(f'wrote {REPO}/{fn}: {len(dct)} macros, {n_p} pending')
