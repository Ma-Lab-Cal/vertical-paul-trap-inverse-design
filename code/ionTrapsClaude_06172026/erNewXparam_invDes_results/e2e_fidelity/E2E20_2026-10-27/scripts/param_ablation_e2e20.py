"""param_ablation_e2e20.py (2026-10-27, user: "using the seed, I want you to try removing each parameter one at a time, eliminating
whatever infidelity channels or subterms within infidelity channels become uncomputable without it, and from that estimate the change in
infidelity when that term is eliminated.  Please record the exact data for future use").

Objective: the unpruned E2E20 objective (objective_e2e20 on objective v6 'wrap' = the run-H objective; cfg/E2E20_{12K,RT}.json:
w0 10 um, s = 1).  Every assumed input is removed one at a time:
  A (strict, the user's definition)  delete every subterm whose formula needs the parameter, at the level where the parameter enters,
                                     and recompute everything downstream (e.g. a heating amplitude removed -> lower occupations -> smaller
                                     Debye-Waller, spectator and Kerr errors).  For an amplitude this is amplitude -> 0; for a shape or
                                     correction parameter it deletes the subterm it shapes (e.g. no DC-line filter corner -> no filtered
                                     DAC spectrum -> the DAC white and 1/f parts are deleted everywhere).
  B (fallback, shape / correction parameters only)  keep the subterm in its simplest form without the parameter (filter off, roll-off
                                     off, exponent 0, factor 1), i.e. what the model would become if only that parameter were deleted.
Designs: 'seed' = the campaign seed (the CAD seed geometry of run H = E2E18-H / E2E18R-H it -1: z 180 um, a2 = C2_ref, T 15.94 us,
tau 1.5 us, t_w 2 us, t_g 0) at the conventional detuning Delta0 = -15.3 THz (rho fixed at 1; invDes rule 10/26: the seed does not
pre-optimise the detuning); 'h199' (robustness probe, not requested) = the run-H final geometry and timing (it 199 of each environment)
under the E2E20 objective with the in-loop detuning rule rho = min(10, cap / (1.05 D)).
Geometry: the loop's own BEM surface model of each iterate (render_e2e18.loop_mesh) solved on the Lambda server for the surface-noise
tensor Q (the seed's is E2E19_2026-10-26/out/param_ablation/seed_loopbem.npz: the same CAD seed); the loop's saved C_it<it>.npy.
Validation ('check'): the same machinery with the run-H settings (s fitted, run-H drive cap, rho <= 10) reproduces metrics.csv of
E2E18-H / E2E18R-H at it -1 and it 199.  No optimisation, no certification; project files are not edited (configs written to out/).

usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate, through e2e_fidelity/tools/run_guarded_cmd.py):
  python3 param_ablation_e2e20.py bem       -> out/ablation/h199_{12K,RT}_loopbem.npz
  python3 param_ablation_e2e20.py check     -> run-H reproduction (seed + it 199, both environments)
  python3 param_ablation_e2e20.py run [N]   -> out/ablation/results/<design>__<env>__<case>.json (N workers, default 4; resumable)
  python3 param_ablation_e2e20.py report    -> out/ablation/ablation_e2e20.json (incl. combined removals), ablation_table.csv"""
import copy
import csv
import json
import math
import os
import sys
import time

import numpy as np

RES = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results'
E = RES + '/e2e_fidelity'
X = E + '/E2E20_2026-10-27'
X18 = E + '/E2E18_CAMPAIGNS_2026-10-23'
OUT = X + '/out/ablation'
CFGD, RESD = OUT + '/cfg', OUT + '/results'
RUNS = {'12K': E + '/runs/E2E18-H', 'RT': E + '/runs/E2E18R-H'}
TAGS = {'12K': 'E2E18-H', 'RT': 'E2E18R-H'}
SEED_Q = E + '/E2E19_2026-10-26/out/param_ablation/seed_loopbem.npz'
DESIGN_IT = {'seed': -1, 'h199': 199}
ENVS = ('12K', 'RT')
for d in (OUT, CFGD, RESD):
    os.makedirs(d, exist_ok=True)
for p in (RES + '/codesign/e2e/kerr', RES + '/codesign/e2e', X18 + '/scripts'):
    if p not in sys.path:
        sys.path.insert(0, p)

# channels of the spec (deck grouping, wrapper SE / DW / intensity folded into scattering / Debye-Waller / intensity)
CHANNELS = dict(phase_pos=('r_pos',), phase_las=('r_laser',), freq=('r_freq', 'r_stray', 'r_kerr'), heat=('r_heat',), spec=('r_spec',),
                dw=('r_dw', 'r_wrap_dw'), se=('r_se', 'r_wrap_se'), car=('r_car',), int=('r_int', 'r_wrap_int'), rwa=('r_rwa',),
                leak=('r_wrap_leak', 'r_wrap_cal'))
CH_LABEL = dict(phase_pos='phase: ion position', phase_las='phase: laser', freq='mode frequency', heat='heating', spec='spectators',
                dw='Debye-Waller', se='scattering', car='carrier flips', int='intensity', rwa='RWA', leak='wrapper leakage')
SUBTERMS = dict(r_pos_dac='position: DAC', r_pos_gain='position: DAC gain', r_pos_ref='position: reference', r_pos_stray6='position: stray drift',
                r_pos_surf6='position: surface', r_pos_vib6='position: vibration', r_laser6='laser phase', r_freq6='frequency (v6)',
                d4_r_stray_uniform='stray (uniform)', d4_r_stray_gradient='stray (gradient)', r_kerr='Kerr',
                d4_r_heat_surface_only='heating (surface)', d4_r_heat_electrode='heating (DAC)', r_spec_gate='spectators (gate)',
                r_spec_sb2='spectators (2-phonon)', r_dw='DW (MS)', r_wrap_dw='DW (wrappers)', r_se='SE (MS)', r_wrap_se='SE (wrappers)',
                r_car='carrier flips', r_int='intensity (MS)', r_wrap_int='intensity (wrappers)', r_rwa='RWA', r_wrap_leak='wrapper leakage',
                r_wrap_cal='wrapper calibration')
SUM_KEYS = ('r_spec', 'r_pos', 'r_laser', 'r_freq', 'r_dw', 'r_heat', 'r_kerr', 'r_stray', 'r_se', 'r_rwa', 'r_car', 'r_int', 'r_wrap_se',
            'r_wrap_dw', 'r_wrap_leak', 'r_wrap_int', 'r_wrap_cal')
DIAG_KEYS = ('p_se', 'rho_raman', 'drive_rad_s', 's_drive', 'eta_g', 'K_f', 'sig2_nu_eff', 'T_cap_us', 'stray_sigma_Vpm', 'f4_MHz', 'f1_MHz',
             'V_rf_star', 'sigma_f_kerr_gate_Hz', 'sigma_f_stray_gate_Hz', 'Omega_rad_s', 'e2e_infeasible')


def metrics_row(env, it):
    for r in csv.DictReader(open(os.path.join(RUNS[env], 'metrics.csv'))):
        if r['it'] == str(it):
            return r
    raise KeyError(it)


def stage_bem():
    import render_e2e18 as RE
    import e2e7_certify as C7
    EB = C7.EB
    for env in ENVS:
        f = os.path.join(OUT, f'h199_{env}_loopbem.npz')
        if os.path.exists(f):
            print(f, 'exists', flush=True)
            continue
        jm, info = RE.loop_mesh(TAGS[env], 199)
        r = EB.solve(jm, EB.URL_GPU, maps=False)
        C, Q = np.asarray(r['C'], float), np.asarray(r['Q'], float)
        C0 = np.load(os.path.join(RUNS[env], 'C_it199.npy'))
        n = min(C.shape[0], C0.shape[0])
        rel = float(np.max(np.abs(C[:n] - C0[:n])) / np.max(np.abs(C0[:n])))
        np.savez(f, C=C, Q=Q, N=jm.N, z_um=info['z_ion_um'], C_rel_maxdiff_vs_loop=rel, info=json.dumps(info))
        print(f"{env}: BEM {r['t_wall']:.0f} s, N {jm.N} (logged {info['N_logged']}), C vs C_it199.npy max |dC| / max |C| = {rel:.2e}; "
              f"Q00 {Q.reshape(4, 4)[0, 0]:.6e}", flush=True)


# ------------------------------------------------------------------------------------------------------------------------ the inputs
def base_inputs(design, env, model='e2e20'):
    """editable inputs of one evaluation: v6 + e2e20 config, calibration, gate config, spec e2e block, vmax.  model 'H' = run H as run."""
    run, it = RUNS[env], DESIGN_IT[design]
    if model == 'H':
        cfg = json.load(open(os.path.join(X18, 'cfg', f'H_{env}.json')))
        cfg['e2e20'] = dict(rwa_drive_scale=True, drop=[])
    else:
        cfg = json.load(open(os.path.join(X, 'cfg', f'E2E20_{env}.json')))
    cal = json.load(open(cfg['calib']))
    gc = json.load(open(cfg['gate_config']))
    s = json.load(open(os.path.join(run, f'scalars_it{it}.json')))
    s18 = json.load(open(os.path.join(run, f'scalars18_it{it}.json')))
    bias = json.load(open(os.path.join(run, 'e2e16_settings.json')))[0]['bias_cancel_Vpm']
    rho_max = 1.0 if (design == 'seed' and model == 'e2e20') else 10.0
    e2e = dict(anchor='K12' if env == '12K' else 'RT', a2=float(s['a2']), T=float(s['T']), tau_r=float(s['tau']), spectator='direct',
               core_steps='adaptive', confinement='shared', conf_rank=1, conf_order=3, conf_exact_nodes=True, workers=1, log_dir=None,
               tag='ablation_e2e20', stray_sigma=float(cfg['cli']['stray']), kerr=dict(nbar_radial=float(cfg['cli']['kerr'])),
               pos_stray=True, objective_version=4, kappa_c=0.0, zeta=1e-4, electrode_noise_V_rtHz=1e-9,
               rf=dict(Omega=2 * math.pi * 51.6e6, V_max=160.0, q_max=0.4, zz_margin=1.2), bias_cancel_Vpm=float(bias),
               t_w=float(s18['t_w']), t_gap=float(s18['t_gap']), raman=dict(rho_max=rho_max, rho_min=0.5, margin=1.05))
    return dict(cfg=cfg, cal=cal, gc=gc, e2e=e2e, vmax=12.0)


def _set(root, path, val=None, fac=None):
    def f(S):
        d = S[root] if root != 'params' else S['cfg']['params']
        ks = path.split('.')
        for k in ks[:-1]:
            d = d[k]
        d[ks[-1]] = val if fac is None else d[ks[-1]] * fac
    return f


def _p(path, val=None, fac=None):
    return _set('params', path, val, fac)


def _cal(path, val=None, fac=None):
    return _set('cal', path, val, fac)


def _e2e(key, val):
    return _set('e2e', key, val)


def _anchor(fac):
    def f(S):
        S['cal']['anchors'][S['e2e']['anchor']] *= fac
    return f


def _alpha(al):
    """surface-noise exponent -> al with the single-ion anchor kept at 0.97 MHz: A_H' = A_H (2 pi 0.97 MHz / omega0)^(al - alpha)."""
    def f(S):
        h = S['cal']['heat']
        S['cal']['anchors'][S['e2e']['anchor']] *= (2 * math.pi * 0.97e6 / h['omega0']) ** (al - h['alpha_f'])
        h['alpha_f'] = al
    return f


def _drop(*keys):
    def f(S):
        S['cfg']['e2e20']['drop'] = sorted(set(S['cfg']['e2e20']['drop']) | set(keys))
    return f


def _many(*fs):
    def f(S):
        for g in fs:
            g(S)
    return f


BIG = 1e30
CASES = {  # name: (what is evaluated, edit)
    'base': ('baseline (no change)', None),
    'dac_white_0': ('DAC white level -> 0', _p('electrode.white', 0.0)),
    'dac_flicker_0': ('DAC 1/f level -> 0', _p('electrode.flicker1k', 0.0)),
    'dac_spec_0': ('filtered DAC spectrum deleted (white and 1/f parts -> 0)', _many(_p('electrode.white', 0.0), _p('electrode.flicker1k', 0.0))),
    'dac_nofilter': ('DC-line filter off (unfiltered DAC spectrum)', _p('electrode.fLP', BIG)),
    'dac_line_0': ('31 kHz pickup line deleted', _p('electrode.lines', [])),
    'dac_drift_0': ('DAC offset drift -> 0', _p('electrode.drift_V_per_h', 0.0)),
    'gain_h1_0': ('DAC gain 1/f -> 0', _p('prop_independent.h1', 0.0)),
    'gain_drift_0': ('DAC gain drift -> 0', _p('prop_independent.drift_per_h', 0.0)),
    'bias_field_0': ('shim voltages for the cancelled static field -> 0 (gain noise on them deleted)', _p('static_field.E_cancel_Vpm', 0.0)),
    'ref_h0_0': ('reference white -> 0', _p('prop_shared.h0', 0.0)),
    'ref_h1_0': ('reference 1/f -> 0', _p('prop_shared.h1', 0.0)),
    'ref_drift_0': ('reference drift -> 0', _p('prop_shared.drift_per_h', 0.0)),
    'axial_field_0': ('static axial field -> 0 (reference-noise position term deleted)', _p('static_field.E_axial_Vpm', 0.0)),
    'fcal_sigma_0': ('mode-frequency calibration residual -> 0', _p('freqcal.sigma_cal_Hz', 0.0)),
    'fcal_hold_drop': ('recalibration interval deleted: t_F-dependent frequency terms and the stray sigma_s deleted', _drop('freq_hold')),
    'stray_drift_0': ('stray-field drift -> 0', _p('stray.drift_Vpm_per_h', 0.0)),
    'surf_0': ('surface-noise heating anchor -> 0 (surface heating and surface phase noise deleted)', _anchor(0.0)),
    'surf_alpha_0': ('surface exponent alpha -> 0 (white, anchor kept at 0.97 MHz)', _alpha(0.0)),
    'pin_off': ('S_E pin off (design Q00 used)', _p('heating.pin_Q00_code', None)),
    'cool_cmin_0': ('cooling floor c_min -> 0', _cal('cool.c_min', 0.0)),
    'cool_W0_drop': ('heating-limited occupation Gamma / W deleted (W0 -> infinity)', _cal('cool.W0', BIG)),
    'kerr_nr_0': ('radial occupation -> 0', _p('kerr.nbar_radial', 0.0)),
    'rf_drop': ('RF pseudopotential deleted: Kerr and uniform-field stray channels deleted', _drop('rf_trap')),
    'vib_A100_0': ('vibration below 100 Hz -> 0 (whole 0.1 nm term)', _p('vibration.A100', 0.0)),
    'vib_a_drop': ('vibration roll-off exponent deleted: the > 100 Hz part of the 0.1 nm term deleted', _p('vibration.a', 1e3)),
    'vib_Ahf_0': ('vibration floor -> 0', _p('vibration.Ahf', 0.0)),
    'vib_line_0': ('1.2 Hz vibration line deleted', _p('vibration.lines', [])),
    'las_h2_0': ('beam-path phase wander h2 -> 0', _p('laser.h2_free', 0.0)),
    'las_fac_inf': ('path-noise roll-off off', _p('laser.fac', BIG)),
    'las_S0_0': ('GHz-reference pedestal -> 0', _p('laser.pedestal.S0', 0.0)),
    'las_ffl_flat': ('pedestal flat down to DC (no 1/f corner)', _p('laser.pedestal.ffl', 1e-30)),
    'las_fbw_flat': ('pedestal flat to high frequency (no roll-off)', _p('laser.pedestal.fbw', BIG)),
    'las_Snu_0': ('laser frequency noise x path mismatch term deleted (S_nu -> 0)', _p('laser.Snu', 0.0)),
    'las_dL_0': ('path mismatch -> 0 (same term deleted)', _p('laser.dL', 0.0)),
    'las_white_0': ('RF (DDS) phase floor -> 0', _p('laser.white', 0.0)),
    'las_line_0': ('2 kHz acoustic line deleted', _p('laser.lines', [])),
    'int_eps_0': ('intensity noise -> 0 (MS and wrappers)', _p('intensity.eps', 0.0)),
    'se_kappa_0': ('scattering per unit drive area -> 0 (MS and wrapper scattering deleted)', _cal('se.kappa', 0.0)),
    'se_geom_0': ('wrapper scattering deleted (geometry factor -> 0)', _p('wrapper.se_geom_factor', 0.0)),
    'se_geom_1': ('wrapper scattering geometry factor -> 1 (Ozeri 4-beam)', _p('wrapper.se_geom_factor', 1.0)),
    'rwa_off': ('RWA residual deleted', _e2e('rwa', False)),
    'zeta_x10': ('legacy zeta 1e-4 -> 1e-3 (numerical probe)', _e2e('zeta', 1e-3)),
    'zeta_x0.1': ('legacy zeta 1e-4 -> 1e-5 (numerical probe)', _e2e('zeta', 1e-5)),
    'elnoise_0': ('legacy v4 electrode white noise 1e-9 -> 0', _e2e('electrode_noise_V_rtHz', 0.0)),
    'bias_cancel_0': ('legacy v4 bias_cancel_Vpm -> 0', _e2e('bias_cancel_Vpm', 0.0)),
}
# combined removals (added after the one-at-a-time study): the proposed E2E20 pruning removes every parameter whose strict removal changes
# r by < 5 % at the seed in both environments, except the rule / core inputs and the terms that are large at the run-H final design or
# guard a direction the optimiser can move in (cooling fit, DDS floor, intensity, beam-path wander = long-T penalty, RWA = fast-gate guard)
_PRUNE = (_p('electrode.flicker1k', 0.0), _p('electrode.lines', []), _p('electrode.drift_V_per_h', 0.0),
          _p('prop_independent.h1', 0.0), _p('prop_independent.drift_per_h', 0.0), _p('static_field.E_cancel_Vpm', 0.0),
          _p('prop_shared.h0', 0.0), _p('prop_shared.h1', 0.0), _p('prop_shared.drift_per_h', 0.0), _p('static_field.E_axial_Vpm', 0.0),
          _p('freqcal.sigma_cal_Hz', 0.0), _drop('freq_hold'), _p('stray.drift_Vpm_per_h', 0.0),
          _p('vibration.A100', 0.0), _p('vibration.Ahf', 0.0), _p('vibration.lines', []),
          _p('laser.pedestal.S0', 0.0), _p('laser.Snu', 0.0), _p('laser.lines', []),
          _e2e('electrode_noise_V_rtHz', 0.0), _e2e('bias_cancel_Vpm', 0.0))
_PRUNE5 = (_p('laser.h2_free', 0.0), _cal('cool.W0', BIG), _e2e('rwa', False))
CASES.update({
    'prune_rec': ('PROPOSED pruning: 25 parameters + 2 legacy removed, wrapper geometry factor -> 1', _many(*_PRUNE, _p('wrapper.se_geom_factor', 1.0))),
    'prune_rec_strict': ('proposed pruning with the wrapper geometry factor deleted strictly (wrapper scattering -> 0)',
                         _many(*_PRUNE, _p('wrapper.se_geom_factor', 0.0))),
    'prune_5pct': ('aggressive: proposed pruning + every other non-rule parameter < 5 % at all four points (h2 + roll-off, W0, RWA)',
                   _many(*_PRUNE, *_PRUNE5, _p('wrapper.se_geom_factor', 1.0))),
    # user 10/27 (2nd round): "let's ditch h2 (if that is beam path wander) and r_RWA entirely" -> prune_rec + h2 + RWA, W0 kept
    'prune_v2': ('USER-REVISED pruning: proposed 25 + beam-path wander h2 (with its roll-off) + RWA residual removed (W0 kept)',
                 _many(*_PRUNE, _p('laser.h2_free', 0.0), _e2e('rwa', False), _p('wrapper.se_geom_factor', 1.0))),
})
PRUNED_KEYS = ('dac_flicker', 'dac_line', 'dac_drift', 'gain_h1', 'gain_drift', 'bias_field', 'ref_h0', 'ref_h1', 'ref_drift', 'axial_field',
               'fcal_sigma', 'fcal_hold', 'stray_drift', 'vib_A100', 'vib_a', 'vib_Ahf', 'vib_fhf', 'vib_line', 'las_S0', 'las_ffl', 'las_fbw',
               'las_Snu', 'las_dL', 'las_line', 'se_geom')
PRUNED5_KEYS = PRUNED_KEYS + ('las_h2', 'las_fac', 'cool_W0', 'rwa')
PRUNEDV2_KEYS = PRUNED_KEYS + ('las_h2', 'las_fac', 'rwa')
COMBOS = {'prune_rec': PRUNED_KEYS, 'prune_rec_strict': PRUNED_KEYS, 'prune_5pct': PRUNED5_KEYS, 'prune_v2': PRUNEDV2_KEYS}

H12, HRT = 'H_12K.json', 'H_RT.json'
SIGN = 'FG_hyperparameters_for_signoff.md'
PARAMS = [  # key, group, label, value, provenance, strict case, fallback case, kind
    ('dac_white', 'DAC voltage noise', 'DAC white noise', '200 nV/rtHz', 'Sinara Zotino 5432 data sheet (210 nV/rtHz at 50 kHz)',
     'dac_white_0', None, 'noise'),
    ('dac_flicker', 'DAC voltage noise', 'DAC 1/f noise', '77.5 nV/rtHz at 1 kHz', 'Zotino measured corner 0.3-0.5 kHz (corner ~150 Hz at 200 nV)',
     'dac_flicker_0', None, 'noise'),
    ('dac_fLP', 'DAC voltage noise', 'DC-line filter corner', '100 kHz', 'Kaushal et al., AVS Quantum Sci. 2, 014101 (2020)',
     'dac_spec_0', 'dac_nofilter', 'shape'),
    ('dac_order', 'DAC voltage noise', 'DC-line filter order', '1', 'Kaushal et al. 2020 (audit P8: Zotino has its own 3rd-order 75 kHz filter)',
     'dac_spec_0', 'dac_nofilter', 'shape'),
    ('dac_line', 'DAC voltage noise', 'pickup field line', '0.1 mV/m at 31 kHz', 'frequency Keller et al., PRL 126, 250507 (2021); amplitude assumed',
     'dac_line_0', None, 'noise'),
    ('dac_drift', 'DAC voltage noise', 'DAC offset drift', '6 uV/h', 'AD5764 / LTC2666 / DAC81416 30 uV/K x 0.2 K/h (Johnson et al., RSI 87, 053110 (2016))',
     'dac_drift_0', None, 'noise'),
    ('gain_h1', 'DAC gain and reference', 'DAC gain 1/f', '8.7e-17 /f', 'Beev et al., arXiv:2109.02448 (2021)', 'gain_h1_0', None, 'noise'),
    ('gain_drift', 'DAC gain and reference', 'DAC gain drift', '1.2e-7 /h', 'AD5372 2 ppm/K, 30 % channel mismatch, x 0.2 K/h',
     'gain_drift_0', None, 'noise'),
    ('bias_field', 'DAC gain and reference', 'cancelled static field (shim voltages)', '30 V/m', 'Pino et al., Nature 592, 209 (2021)',
     'bias_field_0', None, 'noise'),
    ('ref_h0', 'DAC gain and reference', 'reference white', '2.56e-16 /Hz', 'MAX6250 data sheet (Zotino reference)', 'ref_h0_0', None, 'noise'),
    ('ref_h1', 'DAC gain and reference', 'reference 1/f', '1.6e-15 /f', 'MAX6250 data sheet', 'ref_h1_0', None, 'noise'),
    ('ref_drift', 'DAC gain and reference', 'reference drift', '4e-7 /h', 'MAX6250 data sheet', 'ref_drift_0', None, 'noise'),
    ('axial_field', 'DAC gain and reference', 'static axial field (reference noise)', '30 V/m', 'Pino et al. 2021', 'axial_field_0', None, 'noise'),
    ('fcal_sigma', 'mode-frequency calibration', 'calibration residual', '10 Hz', 'Johnson et al., RSI 87, 053110 (2016)', 'fcal_sigma_0', None, 'noise'),
    ('fcal_hold', 'mode-frequency calibration', 'recalibration interval', '15 s', 'Mehta et al., Nature 586, 533 (2020)', 'fcal_hold_drop', None,
     'shape'),
    ('stray_drift', 'stray field', 'stray-field drift', '0.2 V/m/h', 'Pino et al. 2021; Nadlinger et al., arXiv:2107.00056 (2021)',
     'stray_drift_0', None, 'noise'),
    ('surf_anchor', 'surface noise', 'heating anchor (single Yb+, 0.97 MHz)', '1e3 /s (12 K), 1e5 /s (RT)',
     'Pino et al. 2021 (100-500 /s, top x2); RT x100 rule (Labaziewicz 2008, Chiaverini & Sage 2014, Sedlacek 2018)', 'surf_0', None, 'noise'),
    ('surf_alpha', 'surface noise', 'surface-noise exponent alpha', '1 (1/f)', 'Labaziewicz et al., PRL 100, 013001 (2008); Sedlacek et al., PRA 98, 063430 (2018)',
     'surf_0', 'surf_alpha_0', 'shape'),
    ('surf_pin', 'surface noise', 'S_E pinned to the seed (no height credit)', 'Q00 = seed value', 'user rule 10/10; audit P1 (applied in the loop since run H)',
     'pin_off', None, 'rule'),
    ('cool_cmin', 'cooling', 'cooling floor c_min', '0.0932 at 3.175 MHz', 'fit to the GGI-preset occupations (audit P3: no cited source)',
     'cool_cmin_0', None, 'noise'),
    ('cool_W0', 'cooling', 'cooling rate W0', '4.76e5 /s', 'same fit (audit P3)', 'cool_W0_drop', None, 'shape'),
    ('kerr_nr', 'radial modes', 'radial occupation', '0.3 (12 K), 1.0 (RT)', 'Burton et al., PRL 130, 173202 (2023); RT: Baldwin 2020 "< 1" (audit P2)',
     'kerr_nr_0', None, 'noise'),
    ('rf_drive', 'radial modes', 'RF drive (51.6 MHz, <= 160 V, q <= 0.4)', '51.6 MHz / 160 V / 0.4', 'user inputs 10/04 (Nature-paper experiment)',
     'rf_drop', None, 'core'),
    ('vib_A100', 'vibration', 'trap-beam vibration below 100 Hz', '0.1 nm/rtHz', 'Spivey et al., IEEE TQE 3 (2022); Hartsell et al., arXiv:2510.01557 (2025)',
     'vib_A100_0', None, 'noise'),
    ('vib_a', 'vibration', 'vibration roll-off exponent above 100 Hz', '2', 'assumed shape (Spivey 2022)', 'vib_a_drop', None, 'shape'),
    ('vib_Ahf', 'vibration', 'vibration floor', '3e-4 nm/rtHz', 'Spivey 2022; Hartsell 2025', 'vib_Ahf_0', None, 'noise'),
    ('vib_fhf', 'vibration', 'vibration floor cut-off', '20 kHz', 'Spivey 2022; Hartsell 2025', 'vib_Ahf_0', None, 'shape'),
    ('vib_line', 'vibration', 'vibration line', '3 nm at 1.2 Hz', 'Spivey 2022 (2.4 nm rms)', 'vib_line_0', None, 'noise'),
    ('las_h2', 'laser phase', 'beam-path phase wander h2', '0.205 rad^2 Hz', 'Fang et al., PRL 129, 240504 (2022); Kang et al., PR Applied 19, 014014 (2023)',
     'las_h2_0', None, 'noise'),
    ('las_fac', 'laser phase', 'path-noise roll-off', '1 kHz', 'C. J. Ballance, DPhil thesis, Oxford (2014)', 'las_h2_0', 'las_fac_inf', 'shape'),
    ('las_S0', 'laser phase', 'GHz-reference pedestal', '2e-13 rad^2/Hz', 'R&S SMA100B (B711) data sheet: -130 dBc/Hz', 'las_S0_0', None, 'noise'),
    ('las_ffl', 'laser phase', 'pedestal 1/f corner', '1 kHz', 'assumed (SMA100B close-in)', 'las_S0_0', 'las_ffl_flat', 'shape'),
    ('las_fbw', 'laser phase', 'pedestal roll-off', '300 kHz', 'SMA100B data sheet (flat to 300 kHz)', 'las_S0_0', 'las_fbw_flat', 'shape'),
    ('las_Snu', 'laser phase', 'UV laser frequency noise', '3.8e3 Hz^2/Hz', 'Toptica 369/370 nm product spec (audit P11)', 'las_Snu_0', None, 'noise'),
    ('las_dL', 'laser phase', 'Raman path-length mismatch', '1 mm', 'assumed (Mizrahi et al., PRL 110, 203001 (2013))', 'las_dL_0', None, 'noise'),
    ('las_white', 'laser phase', 'RF (DDS) phase floor', '4e-14 rad^2/Hz', 'assumed: 2 x -140 dBc/Hz (audit P4)', 'las_white_0', None, 'noise'),
    ('las_line', 'laser phase', 'acoustic mirror line', '3 mrad at 2 kHz', 'assumed (Ballance 2014; Gaebler et al., PRL 117, 060505 (2016))',
     'las_line_0', None, 'noise'),
    ('int_eps', 'intensity', 'Rabi-rate (intensity) noise', '1e-3', 'Gaebler et al., PRL 117, 060505 (2016)', 'int_eps_0', None, 'noise'),
    ('se_kappa', 'scattering', 'scattering per unit drive area kappa', '2.56e-6 /rad (1e-4 at Delta0, area pi/0.0402)',
     'Moore et al., PRA 107, 032413 (2023), Table II', 'se_kappa_0', None, 'noise'),
    ('se_event', 'scattering', 'error per scattering event', '0.75', 'Haljan et al., PRA 72, 062316 (2005)', 'se_kappa_0', None, 'noise'),
    ('se_geom', 'scattering', 'wrapper scattering geometry factor', '1.5', 'audit M5 (Moore 3-beam geometry)', 'se_geom_0', 'se_geom_1', 'shape'),
    ('rwa', 'RWA', 'RWA-breakdown residual (calibration table)', 'calib/rwa_table.json', 'full bichromatic simulation (e2e_fidelity/calib)',
     'rwa_off', None, 'noise'),
]
LEGACY = [  # key, label, value, why it should be inert, case(s)
    ('zeta', 'v4 quasi-static voltage noise zeta', '1e-4', 'numerical probe: cancels in K_f = r_freq(v4) / C_f[g, g]; v4 position channel replaced',
     ('zeta_x10', 'zeta_x0.1')),
    ('elnoise', 'v4 electrode white noise', '1e-9 V/rtHz', 'replaced by the DAC spectrum at each mode (v6)', ('elnoise_0',)),
    ('bias_cancel', 'v4 bias-cancellation field', '1 V/m (12 K), 20 V/m (RT)', 'enters only the zeta probe', ('bias_cancel_0',)),
]


def materialise(design, env, name, model='e2e20'):
    S = base_inputs(design, env, model)
    fn = CASES[name][1]
    if fn is not None:
        fn(S)
    tag = f"{design}__{env}__{name}"
    base = base_inputs(design, env, model)
    if S['cal'] != base['cal']:
        p = os.path.join(CFGD, tag + '_calib.json')
        json.dump(S['cal'], open(p, 'w'), indent=1)
        S['cfg']['calib'] = p
    if S['gc'] != base['gc']:
        p = os.path.join(CFGD, tag + '_gate_config.json')
        json.dump(S['gc'], open(p, 'w'), indent=1)
        S['cfg']['gate_config'] = p
    if S['cfg'] != base['cfg']:
        json.dump(S['cfg'], open(os.path.join(CFGD, tag + '_v6.json'), 'w'), indent=1)
    S['e2e']['calib'] = S['cfg']['calib']
    S['e2e']['gate_config'] = S['cfg']['gate_config']
    return S, tag


_LOADED = {}


def design_CQ(design, env):
    if (design, env) not in _LOADED:
        it = DESIGN_IT[design]
        q = SEED_Q if design == 'seed' else os.path.join(OUT, f'h199_{env}_loopbem.npz')
        _LOADED[(design, env)] = (np.load(os.path.join(RUNS[env], f'C_it{it}.npy'))[:81], np.asarray(np.load(q)['Q'], float))
    return _LOADED[(design, env)]


def evaluate(design, env, name, model='e2e20'):
    import objective_lin as OL
    import objective_e2e20 as OE
    C, Q = design_CQ(design, env)
    S, tag = materialise(design, env, name, model)
    OE.install(copy.deepcopy(S['cfg']), log=None)
    t0 = time.time()
    v, _, _ = OL.build3L(C, Q, dict(vmax=S['vmax'], e2e=S['e2e']), want_grad=False)
    out = {k: (float(x) if not isinstance(x, bool) else x) for k, x in v.items() if isinstance(x, (int, float, bool))}
    for k in ('nbar', 'Gamma', 'd4_gamma_electrode', 'nbar_rad', 'f_rad_MHz'):
        if k in v:
            out[k] = [float(x) for x in v[k]]
    out['sum_check'] = sum(out[k] for k in SUM_KEYS) - out['r_lin']
    out['t_s'] = time.time() - t0
    out.update(case=name, env=env, design=design, model=model, drops=S['cfg']['e2e20']['drop'])
    return out


def _job(args):
    design, env, name = args
    import torch
    torch.set_num_threads(int(os.environ.get('ABL_THREADS', '4')))
    f = os.path.join(RESD, f'{design}__{env}__{name}.json')
    if os.path.exists(f):
        return design, env, name, 'cached', 0.0
    try:
        out = evaluate(design, env, name)
        json.dump(out, open(f, 'w'), indent=1)
        return design, env, name, f"r_lin {out['r_lin']:.4e} (sum check {out['sum_check']:+.1e})", out['t_s']
    except Exception as e:                                                       # noqa: BLE001  (record and continue)
        import traceback
        json.dump(dict(case=name, env=env, design=design, error=repr(e), tb=traceback.format_exc()), open(f + '.err', 'w'), indent=1)
        return design, env, name, 'ERROR ' + repr(e)[:200], 0.0


def stage_check():
    """run-H machinery check: model 'H' (s fitted, run-H cap, rho <= 10) must reproduce metrics.csv at it -1 and it 199."""
    import torch
    torch.set_num_threads(8)
    keys = ['r_lin', 'r_se', 'r_dw', 'r_heat', 'r_spec', 'r_freq', 'r_pos', 'r_laser', 'r_kerr', 'r_stray', 'r_car', 'r_wrap', 'p_se',
            'rho_raman', 's_drive', 'nbar1', 'nbar4', 'Gam1', 'Gam4', 'f4_MHz', 'eta_g', 'drive_rad_s']
    rep = {}
    for design in ('seed', 'h199'):
        for env in ENVS:
            if design == 'h199' and not os.path.exists(os.path.join(OUT, f'h199_{env}_loopbem.npz')):
                print(f'[{design} {env}] no loop BEM yet (stage bem)', flush=True)
                continue
            v = evaluate(design, env, 'base', model='H')
            m = metrics_row(env, DESIGN_IT[design])
            diffs = {k: (v[k] - float(m[k])) / max(abs(float(m[k])), 1e-30) for k in keys if k in v and m.get(k) not in (None, '', 'nan')}
            worst = max((abs(d), k) for k, d in diffs.items())
            rep[f'{design}__{env}'] = dict(worst_rel=worst[0], worst_key=worst[1], r_lin=v['r_lin'], logged=float(m['r_lin']), diffs=diffs,
                                           t_s=v['t_s'], sum_check=v['sum_check'])
            print(f"[{design} {env}] run-H model r_lin {v['r_lin']:.6e} vs logged {float(m['r_lin']):.6e}; worst relative difference "
                  f"{worst[0]:.2e} ({worst[1]}); sum check {v['sum_check']:+.1e}; {v['t_s']:.0f} s", flush=True)
    json.dump(rep, open(os.path.join(OUT, 'check_runH.json'), 'w'), indent=1)


def stage_run(n, designs):
    import multiprocessing as mp
    jobs = [(d, env, c) for d in designs for env in ENVS for c in CASES]
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(n) as pool:
        for i, (d, env, name, msg, t) in enumerate(pool.imap_unordered(_job, jobs)):
            print(f'[{i + 1:3d}/{len(jobs)}] {d:4s} {env:3s} {name:16s} {msg}  ({t:.0f} s; wall {time.time() - t0:.0f} s)', flush=True)


def _channels(v):
    return {c: sum(v.get(k, 0.0) for k in ks) for c, ks in CHANNELS.items()}


def stage_report():
    res = dict(note=__doc__, cases={k: c[0] for k, c in CASES.items()}, channels=CH_LABEL, subterms=SUBTERMS, designs={})
    for design in DESIGN_IT:
        D = {}
        for env in ENVS:
            f = os.path.join(RESD, f'{design}__{env}__base.json')
            if not os.path.exists(f):
                continue
            b = json.load(open(f))
            tot = b['r_lin']
            E_ = dict(base=dict(r_lin=tot, channels=_channels(b), subterms={k: b.get(k) for k in SUBTERMS}, diag={k: b.get(k) for k in DIAG_KEYS}),
                      cases={})
            for name in CASES:
                g = os.path.join(RESD, f'{design}__{env}__{name}.json')
                if name == 'base' or not os.path.exists(g):
                    continue
                v = json.load(open(g))
                dch = {c: x - E_['base']['channels'][c] for c, x in _channels(v).items()}
                dsub = {k: v.get(k, 0.0) - b.get(k, 0.0) for k in SUBTERMS}
                E_['cases'][name] = dict(r_lin=v['r_lin'], d_abs=v['r_lin'] - tot, d_rel=(v['r_lin'] - tot) / tot, d_channels=dch, d_subterms=dsub,
                                         touched=[CH_LABEL[c] for c, x in dch.items() if abs(x) > 1e-3 * tot],
                                         touched_sub=[SUBTERMS[k] for k, x in dsub.items() if abs(x) > 1e-3 * tot],
                                         infeasible=v.get('e2e_infeasible', False), diag={k: v.get(k) for k in DIAG_KEYS})
            D[env] = E_
        res['designs'][design] = D
    # per-parameter rows
    rows = []
    for key, grp, lab, val, prov, ca, cb, kind in PARAMS:
        row = dict(key=key, group=grp, label=lab, value=val, provenance=prov, kind=kind, strict_case=ca, fallback_case=cb)
        for design, D in res['designs'].items():
            for env, E_ in D.items():
                A = E_['cases'].get(ca)
                B = E_['cases'].get(cb) if cb else None
                if A:
                    row[f'{design}_{env}_strict_pct'] = 100 * A['d_rel']
                    row[f'{design}_{env}_touched'] = A['touched']
                    row[f'{design}_{env}_touched_sub'] = A['touched_sub']
                if B:
                    row[f'{design}_{env}_fallback_pct'] = 100 * B['d_rel']
        rows.append(row)
    res['parameters'] = rows
    res['legacy'] = [dict(key=k, label=l, value=v, why=w, cases={c: {f'{d}_{env}': 100 * res['designs'][d][env]['cases'][c]['d_rel']
                                                                    for d in res['designs'] for env in res['designs'][d]
                                                                    if c in res['designs'][d][env]['cases']} for c in cs})
                     for k, l, v, w, cs in LEGACY]
    # combined removals vs the sum of the one-at-a-time strict deltas of the same parameters (cases shared by several keys counted once)
    res['combined'] = {}
    for name, keys in COMBOS.items():
        C_ = {}
        for design, D in res['designs'].items():
            for env, E_ in D.items():
                A = E_['cases'].get(name)
                if not A:
                    continue
                cases = sorted({ca if (cb is None or name == 'prune_rec_strict' or k != 'se_geom') else cb
                                for k, g_, l_, v_, p_, ca, cb, kd in PARAMS if k in keys})
                C_[f'{design}_{env}'] = dict(r_lin=A['r_lin'], d_rel_pct=100 * A['d_rel'], d_channels=A['d_channels'], d_subterms=A['d_subterms'],
                                             sum_single_pct=sum(100 * E_['cases'][c]['d_rel'] for c in cases if c in E_['cases']), single_cases=cases)
        res['combined'][name] = dict(what=CASES[name][0], keys=list(keys), results=C_)
    json.dump(res, open(os.path.join(OUT, 'ablation_e2e20.json'), 'w'), indent=1, default=float)
    cols = ['key', 'group', 'label', 'value', 'kind', 'seed_12K_strict_pct', 'seed_RT_strict_pct', 'seed_12K_fallback_pct', 'seed_RT_fallback_pct',
            'h199_12K_strict_pct', 'h199_RT_strict_pct', 'h199_12K_fallback_pct', 'h199_RT_fallback_pct', 'touched', 'provenance']
    with open(os.path.join(OUT, 'ablation_table.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            t = sorted(set(r.get('seed_12K_touched', [])) | set(r.get('seed_RT_touched', [])))
            w.writerow([r['key'], r['group'], r['label'], r['value'], r['kind']] + [r.get(c, '') for c in cols[5:13]] + ['; '.join(t), r['provenance']])
    for design, D in res['designs'].items():
        for env, E_ in D.items():
            print(f"\n=== {design} {env}: r_lin {E_['base']['r_lin']:.4e}; " + '  '.join(f"{c} {x:.2e}" for c, x in E_['base']['channels'].items()))
    order = sorted(rows, key=lambda r: -max(abs(r.get('seed_12K_strict_pct', 0)), abs(r.get('seed_RT_strict_pct', 0))))
    print(f"\n{'parameter':34s} {'12K A':>8s} {'RT A':>8s} {'12K B':>8s} {'RT B':>8s} | {'h199 12K':>8s} {'h199 RT':>8s}  touched")
    for r in order:
        g = lambda k: f"{r[k]:+8.2f}" if k in r else f"{'':8s}"
        print(f"{r['label'][:34]:34s} {g('seed_12K_strict_pct')} {g('seed_RT_strict_pct')} {g('seed_12K_fallback_pct')} {g('seed_RT_fallback_pct')} | "
              f"{g('h199_12K_strict_pct')} {g('h199_RT_strict_pct')}  {'; '.join(sorted(set(r.get('seed_12K_touched', [])) | set(r.get('seed_RT_touched', []))))}")
    print('wrote', os.path.join(OUT, 'ablation_e2e20.json'))


if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'bem':
        stage_bem()
    elif st == 'check':
        stage_check()
    elif st == 'run':
        stage_run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3].split(',') if len(sys.argv) > 3 else list(DESIGN_IT))
    elif st == 'report':
        stage_report()
