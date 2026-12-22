#!/usr/bin/env python3
"""e2e_infidelity.py -- MS-gate infidelity of a trap design with the CURRENT end-to-end model (objective v4, the model of the paper),
in the style of the GGI code: one configuration of physical inputs in, the gate budget out.  (2026-10-19)

The physics is not re-implemented here.  Every number comes from the differentiable torch model used in the optimization loop and the
certificates: objective_lin.build3L (linear additive channels on the driven gate, full anharmonic trap, joint channel) with the spec
built exactly as e2e10_certify / e2e16_certify build it (objective v4, no a2 hinge, direct spectators, Raman at fixed laser power,
shared electrode-voltage noise source, bias-cancellation voltage noise).  This script only
  1. turns physical inputs (heating rate, stray field, cancelled bias field, voltage noise, laser and RF limits, ...) into the model's
     calibration file and gate configuration (written to <output>/inputs/, the project files are never edited);
  2. evaluates a design at its certified operating point, at a user point, or re-optimizes the operating point (a2, T) with the
     certifier's search (coarse global grid, then the local 2 % x 1.25 % scan; tau_r and the ion height stay at the certified iterate);
  3. reports the budget per channel, the joint channel (every source at once), the operating parameters and the constraints.

Geometry: the certified fine-mesh BEM solution of each design (C: 81 multipoles x 10 electrodes, Q: surface-noise tensor), so the
electrodes are those of the paper; only the environment and operating inputs change.

Command line (any working directory; heavy runs through e2e_fidelity/tools/run_guarded_cmd.py):
  python3 e2e_infidelity.py --write-config my.json        # the default configuration as an editable template
  python3 e2e_infidelity.py --check                       # reproduce the certificates (paper environments, certified points)
  python3 e2e_infidelity.py [--config my.json] [--designs E2E16,E2E16R] [--envs 12K,RT] [--op both|certified|reopt]
                            [--a2 <C2ref units> --T <us> [--tau <us>]] [--workers 8] --output results/my_run
  Output directories are never overwritten.  --a2/--T evaluate exactly that operating point (op 'user').
  Cost: one evaluation ~10 s and < 1 GB per process (forward only); a re-optimization is a few hundred evaluations (parallel over
  --workers).
  Validation (10/19): --check reproduces the four certified budgets (both designs, both paper environments, every channel and the joint
  channel) to <= 6e-12.
Python:
  import e2e_infidelity as EI
  calc = EI.Calculator(EI.default_config(), workdir='some/dir')
  row = calc.evaluate('E2E16', '12K')                     # certified operating point of the matching paper environment
  best, scan = calc.optimize('E2E16', '12K')              # the certifier's (a2, T) search (serial; pass a pool for speed)

Environment inputs (config 'environments', each may also override any 'common' key):
  single_ion_heating_per_s   heating rate of one 171Yb+ at heating_reference_frequency_Hz in the STARTING geometry (sets A_H of the
                             surface-noise model, independent patches, BEM tensor Q; no ion-height credit, as in the paper)
  stray_field_Vpm            residual quasi-static stray field, standard deviation per Cartesian component between compensations
  bias_field_cancelled_Vpm   static field cancelled by the shims along x and z (a number, or [E_x, E_z]); enters through the shim
                             voltages' relative noise only
  certified_point            'k12' or 'rt': which certified operating point is the design's 'certified' point in this environment
"""
import argparse
import contextlib
import copy
import datetime
import functools
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time

import numpy as np

ROOT = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026'
RES = ROOT + '/erNewXparam_invDes_results'
CO = RES + '/codesign'
E2E = RES + '/e2e_fidelity'
SUR = '/home/openam/Desktop/Nate/ionTrapsSurrogate'
CALIB_SRC = E2E + '/calib/heat_anchor_pino.json'                  # heating / cooling / Raman-scattering calibration (read only)
GCFG_SRC = CO + '/runs_anh/E2E14/gate_config_axial4.json'         # gate configuration (identical to runs_anh/E2E16*/gate_config_axial4.json)
C2REF = 9.7095e-05                                                # V/um^2: the starting design's maximum axial curvature at +-10 V
QE, HBAR, AMU = 1.602176634e-19, 1.0545718176461565e-34, 1.66053906892e-27   # calib_heating_pino.py constants
M_YB = 171 * AMU

DESIGNS = {
    'E2E16': dict(npz=CO + '/runs_anh/E2E16/closed_it199.npz', cert=E2E + '/runs/E2E16/cert_global/certify10_it199.json',
                  label='cryogenic design (E2E16 it 199)'),
    'E2E16R': dict(npz=CO + '/runs_anh/E2E16R/closed_it199.npz', cert=E2E + '/runs/E2E16R/cert_global/certify10_it199.json',
                   label='room-temperature design (E2E16R it 199)'),
    'seed': dict(npz=E2E + '/geom_vs_tuning_fab/seed_z180.npz', cert=None, label='starting design (reference operating point)',
                 reference=dict(a2_rel=1.0, T_us=15.94085, tau_us=1.5)),
}

# channels of r_lin (Eq. 1 of the paper) and the reported quantities (e2e10_certify KEYS)
CHANNELS = ['r_spec', 'r_pos', 'r_laser', 'r_freq', 'r_heat', 'r_dw', 'r_kerr', 'r_stray', 'r_se', 'r_rwa']
KEYS = ['r_lin', 'r_joint', 'r_cross'] + CHANNELS + [
    'r_pos_volt', 'r_pos_stray', 'r_spec_gate', 'r_spec_sb2', 'r_heat_alone', 'd4_r_heat_electrode', 'd4_r_stray_gradient',
    'd4_r_stray_uniform', 'sigma_f_gate_Hz', 'sigma_f_kerr_gate_Hz', 'sigma_f_stray_gate_Hz', 'dfdEz_gate_Hz_per_Vpm', 'chi_gate_zz_Hz',
    'zz_gap_MHz', 'f_zz_op_MHz', 'f1_MHz', 'f2_MHz', 'f3_MHz', 'f4_MHz', 'Gam1', 'Gam2', 'Gam3', 'Gam4', 'nbar1', 'nbar2', 'nbar3',
    'nbar4', 'sigE_Vm', 'pos_rms_nm', 'rho_raman', 'p_se', 'V_rf_star', 'q_Ba_star', 'f_rad_Yb_MHz', 'f_zz_MHz', 'D_over_wg', 'eta_g',
    'f_gate_MHz', 'Gam_gate', 'nbar_gate', 'a3', 'a4', 'f_rad_MHz', 'nbar_rad', 'd4_sigE_bias_Vpm']
SCAN_KEYS = ['r_lin'] + CHANNELS + ['r_pos_volt', 'r_pos_stray']


def default_config():
    """paper inputs everywhere except the two environments, which carry the 10/19 collaborator-list stray-field values."""
    return {
        'note': 'e2e_infidelity.py configuration. environments: 10/19 collaborator values (cancelled bias 50 / 100 V/m, residual stray '
                '0.1 / 1 V/m); paper_environments: the values of the paper (used by --check).',
        'designs': ['E2E16', 'E2E16R'],
        'environments': {
            '12K': dict(single_ion_heating_per_s=1.0e3, stray_field_Vpm=0.1, bias_field_cancelled_Vpm=50.0, certified_point='k12'),
            'RT': dict(single_ion_heating_per_s=1.0e5, stray_field_Vpm=1.0, bias_field_cancelled_Vpm=100.0, certified_point='rt'),
        },
        'paper_environments': {
            '12K_paper': dict(single_ion_heating_per_s=1.0e3, stray_field_Vpm=0.055, bias_field_cancelled_Vpm=1.0, certified_point='k12'),
            'RT_paper': dict(single_ion_heating_per_s=1.0e5, stray_field_Vpm=1.0, bias_field_cancelled_Vpm=20.0, certified_point='rt'),
        },
        'common': {
            'heating_reference_frequency_Hz': 0.97e6,     # Pino et al.: single 171Yb+ axial heating quoted at 0.97 MHz
            'heating_spectral_exponent': 1.0,             # S(omega) ~ omega^-alpha (the single-ion rate at the reference frequency is kept)
            'relative_voltage_noise': 1e-4,               # quasi-static, independent per DC channel, on trap + shim voltages
            'electrode_white_noise_V_per_rtHz': 1e-9,     # white technical noise on every electrode (heating)
            'laser_phase_offset_rad': 0.0163884,          # static, per qubit
            'raman_scattering_reference_gate': 0.002,     # p_SE of the reference gate (starting design, 15.9 us, 1.5 us ramps, Delta0)
            'max_drive_at_reference_detuning_Hz': 2.0e6,  # drive cap 2 pi x this at Delta0; falls as Delta0 / Delta at fixed power
            'raman_detuning_max': 10.0,                   # Delta / Delta0 upper limit
            'raman_detuning_min': 0.5,                    # below this the gate is infeasible
            'raman_power_margin': 1.05,
            'delta_k_per_m': 23996127.13020992,           # 370.3 nm beams at 90 deg, along the vertical trap axis
            'nbar_radial': 0.05,
            'cooling_c_min': 0.09319982740680018,         # axial nbar floor c_min (omega_ref / omega)^2, omega_ref = 2 pi 3.18 MHz
            'cooling_W0_per_s': 475799.4297806492,        # sympathetic cooling rate at omega_ref, scaled by the Ba participation
            'rf_frequency_Hz': 51.6e6,
            'rf_amplitude_max_V': 160.0,
            'mathieu_q_max_Ba': 0.4,
            'zigzag_rf_headroom': 1.2,                    # zigzag margin evaluated at V_rf / this
            'dc_voltage_max_V': 12.0,                     # trap bias + shims on every electrode
        },
        'feasibility': {
            'compensation_range_min_Vpm': 600.0,
            'zigzag_margin_min_MHz2': 0.25,
            'C22_floor': 0.5655 * 0.999,                  # 10/18: 0.1 % C22 shortfall of the RT design accepted
            'gate_time_max_us': 40.0,
            'ramp_fraction_max': 0.4,                     # tau_r <= 0.4 T  (T > 2.5 tau_r)
        },
        'search': {                                       # e2e10_certify --a2T-global
            'a2_grid_rel': [round(0.6 + 0.1 * i, 1) for i in range(17)],
            'T_grid_us': [10, 13, 16, 18, 20, 22, 25, 28, 32, 38],
            'a2_step': 0.02, 'a2_window': 3, 'T_step': 0.0125, 'T_window': 12, 'T_extend': 8, 'max_rounds': 4,
        },
    }


# ---------------------------------------------------------------------------------------------------- model import (lazy, read only)
_M = {}


def _model(threads=2):
    if not _M:
        for p in (CO + '/e2e/kerr', CO + '/e2e', CO + '/anh_run', CO + '/pkg', SUR):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        torch.set_num_threads(int(threads))
        import objective_lin as OL
        import e2e_objective2 as O2
        from torchphys import objective3 as O3
        _M.update(torch=torch, OL=OL, O2=O2, O3=O3)
    return _M


@contextlib.contextmanager
def _joint(on):
    """the joint channel (every source at once) is a no-grad diagnostic of build3L; it is skipped during operating-point scans
    (r_lin and every channel are unchanged) by passing joint=False to objective_lin.linear_channels for the duration of the call."""
    OL = _M['OL']
    f = OL._o3_ns['linear_channels']
    if not on:
        OL._o3_ns['linear_channels'] = functools.partial(f, joint=False)
    try:
        yield
    finally:
        OL._o3_ns['linear_channels'] = f


def single_ion_rate(A_H, f_Hz, alpha, Q00, omega0, m=M_YB):
    """heating rate (1/s) of one ion at frequency f in the starting geometry: Gamma = e^2 S_E / (4 m hbar w),
    S_E = A_H (w / w0)^-alpha Q_si[0, 0] (calib_heating_pino.py)."""
    w = 2 * math.pi * f_Hz
    S_E = A_H * (w / omega0) ** (-alpha) * Q00
    return QE ** 2 * S_E / (4 * m * HBAR * w)


def _f(x):
    if isinstance(x, (list, tuple)):
        return [_f(y) for y in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


class Calculator:
    def __init__(self, config, workdir=None, files=None, threads=2):
        _model(threads)
        self.cfg = config
        self.envs = dict(config.get('paper_environments') or {}, **config['environments'])
        self._design = {}
        self._feas = {}
        self.files = files if files is not None else self._write_inputs(workdir or tempfile.mkdtemp(prefix='e2e_infidelity_'))

    # ---- inputs
    def env(self, name):
        if name not in self.envs:
            raise KeyError(f'unknown environment {name!r} (known: {sorted(self.envs)})')
        return dict(self.cfg['common'], **self.envs[name])

    def _write_inputs(self, workdir):
        """per-environment calibration file and gate configuration (copies of the project files with the physical inputs applied)."""
        d = os.path.join(workdir, 'inputs')
        os.makedirs(d, exist_ok=True)
        files = {}
        cal0 = json.load(open(CALIB_SRC))
        g0 = json.load(open(GCFG_SRC))
        for name in self.envs:
            P = self.env(name)
            cal = copy.deepcopy(cal0)
            alpha = float(P['heating_spectral_exponent'])
            Q00, w0 = float(cal['Q_si'][0][0]), float(cal['heat']['omega0'])
            A_H = float(P['single_ion_heating_per_s']) / single_ion_rate(1.0, float(P['heating_reference_frequency_Hz']), alpha, Q00, w0)
            cal['heat']['alpha_f'] = alpha
            cal['anchors']['CUSTOM'] = A_H
            cal['se']['kappa'] = float(cal0['se']['kappa']) * float(P['raman_scattering_reference_gate']) / 0.002
            cal['cool']['c_min'] = float(P['cooling_c_min'])
            cal['cool']['W0'] = float(P['cooling_W0_per_s'])
            cal['e2e_infidelity'] = dict(source=CALIB_SRC, environment=name, inputs=P, A_H=A_H,
                                         single_ion_check_per_s=single_ion_rate(A_H, float(P['heating_reference_frequency_Hz']), alpha, Q00, w0))
            g = copy.deepcopy(g0)
            mu = float(P['laser_phase_offset_rad'])
            dk = float(P['delta_k_per_m'])
            g['laser_phase_mean_rad'] = [mu, mu]
            g['drive_cap_rad_s'] = 2 * math.pi * float(P['max_drive_at_reference_detuning_Hz'])
            g['delta_k_ms_per_m'] = [[0.0, 0.0, dk], [0.0, 0.0, dk]]
            g['delta_k_position_per_m'] = [[0.0, 0.0, dk], [0.0, 0.0, dk]]
            g['description'] = f'e2e_infidelity.py ({name}): {GCFG_SRC} with laser phase, drive cap and delta k from the configuration'
            fc, fg = os.path.join(d, f'calib_{name}.json'), os.path.join(d, f'gate_config_{name}.json')
            json.dump(cal, open(fc, 'w'), indent=1)
            json.dump(g, open(fg, 'w'), indent=1)
            files[name] = dict(calib=os.path.abspath(fc), gcfg=os.path.abspath(fg), A_H=A_H)
        return files

    def design(self, name):
        if name not in self._design:
            ent = DESIGNS[name]
            z = np.load(ent['npz'])
            D = dict(name=name, label=ent['label'], C=np.asarray(z['C'], float)[:81], Q=np.asarray(z['Q'], float),
                     z_ion_um=float(z['z_ion']) * 1e3 if 'z_ion' in z.files else float(z['z_um']))
            if ent.get('cert'):
                c = json.load(open(ent['cert']))
                D.update(tau=float(c['tau_us']) * 1e-6, points=c['points'], cert=ent['cert'])
                it = c['points'].get('iterate@k12') or c['points'].get('iterate@rt')
                D['iterate'] = (float(it['a2']), float(it['T_us']) * 1e-6)
            else:
                ref = ent['reference']
                D.update(tau=ref['tau_us'] * 1e-6, points={}, cert=None, iterate=(ref['a2_rel'] * C2REF, ref['T_us'] * 1e-6))
            self._design[name] = D
        return self._design[name]

    def operating_point(self, design, env):
        """(a2, T) of the design's certified point for this environment (the starting design: its reference point)."""
        D = self.design(design)
        key = 'best@' + self.env(env).get('certified_point', 'k12')
        if key in D['points']:
            p = D['points'][key]
            return float(p['a2']), float(p['T_us']) * 1e-6, key
        return D['iterate'][0], D['iterate'][1], 'reference'

    def spec(self, env, a2, T, tau):
        """the certifier's spec (e2e7_certify.e7cfg + e2e10_certify.spec_env + e2e16_certify bias) with the configured inputs."""
        P, f = self.env(env), self.files[env]
        e2e = dict(anchor='CUSTOM', a2=float(a2), T=float(T), tau_r=float(tau), gate_config=f['gcfg'], spectator='direct',
                   core_steps='adaptive', raman=dict(rho_max=float(P['raman_detuning_max']), rho_min=float(P['raman_detuning_min']),
                                                     margin=float(P['raman_power_margin'])),
                   confinement='shared', conf_rank=1, conf_order=3, conf_exact_nodes=True, workers=1, log_dir=None, tag='e2e_infidelity',
                   stray_sigma=float(P['stray_field_Vpm']), kerr=dict(nbar_radial=float(P['nbar_radial'])), pos_stray=True,
                   objective_version=4, calib=f['calib'], kappa_c=0.0, zeta=float(P['relative_voltage_noise']),
                   electrode_noise_V_rtHz=float(P['electrode_white_noise_V_per_rtHz']),
                   rf=dict(Omega=2 * math.pi * float(P['rf_frequency_Hz']), V_max=float(P['rf_amplitude_max_V']),
                           q_max=float(P['mathieu_q_max_Ba']), zz_margin=float(P['zigzag_rf_headroom'])))
        b = P.get('bias_field_cancelled_Vpm')
        if b:
            e2e['bias_cancel_Vpm'] = [float(x) for x in b] if isinstance(b, (list, tuple)) else float(b)
        return dict(vmax=float(P['dc_voltage_max_V']), e2e=e2e)

    # ---- constraints and evaluation
    def feasibility(self, design, env, a2):
        """compensation range (Hx, Hz), zigzag margin at V_rf* / headroom, C22 floor -- the certifier's feas()."""
        key = (design, env, round(float(a2) / C2REF, 9))
        if key not in self._feas:
            D, F = self.design(design), self.cfg['feasibility']
            sp = self.spec(env, a2, 20e-6, D['tau'])
            hx, hz, ok = _M['O2'].heads(D['C'], a2, sp)
            zz = _M['O3'].zz_at(D['C'], a2, sp)
            self._feas[key] = dict(ok=bool(ok and min(hx, hz) >= F['compensation_range_min_Vpm'] and zz['ZZ'] >= F['zigzag_margin_min_MHz2']
                                           and abs(zz['C22']) >= F['C22_floor']),
                                   Hx=float(hx), Hz=float(hz), ZZ=float(zz['ZZ']), C22=float(abs(zz['C22'])), policy_ok=bool(ok))
        return self._feas[key]

    def T_allowed(self, design, T):
        F, tau = self.cfg['feasibility'], self.design(design)['tau']
        return tau <= F['ramp_fraction_max'] * T + 1e-15 and T <= F['gate_time_max_us'] * 1e-6 * (1 + 1e-9)

    def evaluate(self, design, env, a2=None, T=None, tau=None, joint=True, light=False):
        """the gate budget at (a2, T, tau): one build3L forward (no gradients).  Defaults: the certified point."""
        D = self.design(design)
        if a2 is None or T is None:
            a2, T, _ = self.operating_point(design, env)
        tau = D['tau'] if tau is None else tau
        sp = self.spec(env, a2, T, tau)
        t0 = time.time()
        with _joint(joint and not light):
            v, _, _ = _M['OL'].build3L(D['C'], D['Q'], sp, want_grad=False)
        fz = self.feasibility(design, env, a2)
        ok_model = (not v['e2e_infeasible']) and bool(v['policy_feasible'])
        row = {k: _f(v[k]) for k in (SCAN_KEYS if light else KEYS) if k in v}
        row.update(a2=float(a2), a2_rel=float(a2) / C2REF, T_us=float(T) * 1e6, tau_us=float(tau) * 1e6, ok_model=ok_model,
                   feasible=bool(ok_model and fz['ok'] and self.T_allowed(design, T)), Hx=fz['Hx'], Hz=fz['Hz'], ZZ=fz['ZZ'], C22=fz['C22'],
                   t_eval_s=time.time() - t0)
        if not light:
            row['z_ion_um'] = D['z_ion_um']
        return row

    # ---- operating-point search (e2e10_certify scan_env with --a2T-global)
    def optimize(self, design, env, pool=None, log=None):
        D, S = self.design(design), self.cfg['search']
        tau = D['tau']
        a2_it, T_it = D['iterate']
        log = log or (lambda s: None)
        rows = {}

        def batch(pts):
            todo = [(a, t) for a, t in pts if (round(a / C2REF, 9), round(t * 1e6, 6)) not in rows]
            res = (pool.map(_wtask, [(design, env, a, t) for a, t in todo]) if pool is not None
                   else [_eval_safe(self, design, env, a, t) for a, t in todo])
            for (a, t), r in zip(todo, res):
                rows[(round(a / C2REF, 9), round(t * 1e6, 6))] = r

        def best(keys):
            ok = [rows[k] for k in keys if k in rows and rows[k].get('feasible') and np.isfinite(rows[k].get('r_lin', np.inf))]
            return min(ok, key=lambda r: r['r_lin']) if ok else None
        # coarse global grid (+ the iterate's own a2 and T)
        a2s = sorted(set(S['a2_grid_rel']) | {round(a2_it / C2REF, 6)})
        Ts = sorted(set(t * 1e-6 for t in S['T_grid_us']) | {T_it})
        coarse = [(ar * C2REF, t) for ar in a2s if self.feasibility(design, env, ar * C2REF)['ok'] for t in Ts if self.T_allowed(design, t)]
        t0 = time.time()
        batch(coarse)
        keys_c = [(round(a / C2REF, 9), round(t * 1e6, 6)) for a, t in coarse]
        cb = best(keys_c)
        if cb is None:
            log(f'{design} {env}: no feasible coarse point')
            return None, rows
        log(f"{design} {env}: coarse grid {len(coarse)} points ({time.time() - t0:.0f} s), best r_lin {cb['r_lin']:.4e} at a2 "
            f"{cb['a2_rel']:.3f} C2ref, T {cb['T_us']:.2f} us")
        # local scan around the coarse optimum, T window extended while the optimum sits on its edge
        a2c, Tc = cb['a2'], cb['T_us'] * 1e-6
        I = [i for i in range(-S['a2_window'], S['a2_window'] + 1) if self.feasibility(design, env, a2c * (1 + S['a2_step'] * i))['ok']]
        Js = list(range(-S['T_window'], S['T_window'] + 1))
        loc = {}
        b = cb
        for _ in range(S['max_rounds']):
            pts = {}
            for i in I:
                for j in Js:
                    a, t = a2c * (1 + S['a2_step'] * i), Tc * (1 + S['T_step'] * j)
                    if self.T_allowed(design, t):
                        pts[(i, j)] = (a, t)
            batch(list(pts.values()))
            loc.update({ij: (round(a / C2REF, 9), round(t * 1e6, 6)) for ij, (a, t) in pts.items()})
            b = best(list(loc.values())) or cb
            jb = next((ij[1] for ij, k in loc.items() if rows.get(k) is b), 0)
            if jb >= max(Js) - 1 and self.T_allowed(design, Tc * (1 + S['T_step'] * (max(Js) + 1))):
                Js += list(range(max(Js) + 1, max(Js) + 1 + S['T_extend']))
            elif jb <= min(Js) + 1 and self.T_allowed(design, Tc * (1 + S['T_step'] * (min(Js) - 1))):
                Js = list(range(min(Js) - S['T_extend'], min(Js))) + Js
            else:
                break
        log(f"{design} {env}: local scan {len(loc)} points ({time.time() - t0:.0f} s total), best r_lin {b['r_lin']:.4e} at a2 "
            f"{b['a2_rel']:.3f} C2ref, T {b['T_us']:.2f} us")
        return b, rows


def _eval_safe(calc, design, env, a2, T):
    try:
        return calc.evaluate(design, env, a2, T, joint=False, light=True)
    except Exception as ex:                                                    # noqa: BLE001
        return dict(a2=a2, a2_rel=a2 / C2REF, T_us=T * 1e6, feasible=False, r_lin=float('inf'), err=str(ex)[:200])


_W = {}


def _winit(config, files, threads):
    _W['calc'] = Calculator(config, files=files, threads=threads)


def _wtask(args):
    design, env, a2, T = args
    return _eval_safe(_W['calc'], design, env, a2, T)


# ---------------------------------------------------------------------------------------------------- reporting
GROUPS = [('laser', ['r_laser']), ('SE', ['r_se']), ('freq', ['r_freq']), ('pos:stray', ['r_pos_stray']), ('pos:volt', ['r_pos_volt']),
          ('heat', ['r_heat']), ('DW', ['r_dw']), ('stray', ['r_stray']), ('other', ['r_spec', 'r_kerr', 'r_rwa'])]


def shares(row):
    r = row['r_lin']
    return {g: 100 * sum(row.get(k, 0.0) for k in ks) / r for g, ks in GROUPS}


def line(design, env, op, row, ref=None):
    s = shares(row)
    refs = f" | paper {ref:.3e} ({100 * (row['r_lin'] / ref - 1):+.1f} %)" if ref else ''
    j = row.get('r_joint')
    js = f'{j:.3e}' if j is not None and np.isfinite(j) else '   -     '
    return (f"{design:7s} {env:10s} {op:9s} a2 {row['a2_rel']:.3f} T {row['T_us']:6.2f} | r_lin {row['r_lin']:.3e} joint {js} | "
            + ' '.join(f'{g} {v:4.1f}' for g, v in s.items()) + f" | {'ok' if row['feasible'] else 'INFEASIBLE'}{refs}")


def paper_value(calc, design, env):
    D = calc.design(design)
    key = 'best@' + calc.env(env).get('certified_point', 'k12')
    return float(D['points'][key]['r_lin']) if key in D['points'] else None


def check(calc, out=print):
    """reproduce the certificates: paper environments at the certified points, every channel (joint included)."""
    worst = 0.0
    ok = True
    cal = json.load(open(CALIB_SRC))
    for env, anchor in (('12K_paper', 'K12'), ('RT_paper', 'RT')):
        a, b = calc.files[env]['A_H'], float(cal['anchors'][anchor])
        out(f'A_H {env}: {a:.12e} vs calibration anchor {anchor} {b:.12e} (rel {a / b - 1:+.1e})')
        ok &= abs(a / b - 1) < 1e-12
    for design in ('E2E16', 'E2E16R'):
        D = calc.design(design)
        for env in ('12K_paper', 'RT_paper'):
            row = calc.evaluate(design, env)
            cert = D['points']['best@' + calc.env(env)['certified_point']]
            diffs = {k: abs(row[k] / cert[k] - 1) if cert[k] else abs(row[k]) for k in ['r_lin', 'r_joint'] + CHANNELS + ['r_pos_volt', 'r_pos_stray']
                     if k in cert and k in row}
            m = max(diffs.values())
            worst = max(worst, m)
            out(f"{design:7s} {env:10s} r_lin {row['r_lin']:.10e} (certificate {cert['r_lin']:.10e}), joint {row['r_joint']:.6e}; "
                f"largest relative difference over {len(diffs)} quantities {m:.1e} ({max(diffs, key=diffs.get)}); {row['t_eval_s']:.1f} s")
    ok &= worst < 1e-9
    out(f"CHECK {'PASS' if ok else 'FAIL'} (largest relative difference {worst:.1e}, tolerance 1e-9)")
    return ok


def write_summary(path, cfg, results):
    L = ['# e2e_infidelity results', '', f"{datetime.datetime.now():%Y-%m-%d %H:%M}. Model: objective_lin.build3L (objective v4), the "
         'paper\'s model; geometry: certified fine-mesh BEM solutions. r_lin = sum of the channels (the paper\'s headline number); '
         'joint = every source at once.', '', '## Environments', '',
         '| environment | single-ion heating (1/s) | residual stray (V/m) | cancelled bias (V/m) |', '|---|---|---|---|']
    envs = dict(cfg.get('paper_environments') or {}, **cfg['environments'])
    for e in sorted({r['env'] for r in results}):
        P = envs[e]
        L.append(f"| {e} | {P['single_ion_heating_per_s']:.3g} | {P['stray_field_Vpm']:g} | {P['bias_field_cancelled_Vpm']} |")
    L += ['', '## Budgets (percent of r_lin)', '',
          '| design | environment | operating point | a2 / C2ref | T (us) | r_lin | joint | paper | ' + ' | '.join(g for g, _ in GROUPS)
          + ' | feasible |', '|' + '---|' * (9 + len(GROUPS))]
    for r in results:
        row = r['row']
        s = shares(row)
        j = row.get('r_joint')
        L.append(f"| {r['design']} | {r['env']} | {r['op']} | {row['a2_rel']:.3f} | {row['T_us']:.2f} | {row['r_lin']:.3e} | "
                 + (f'{j:.3e}' if j is not None and np.isfinite(j) else '') + ' | '
                 + (f"{r['paper']:.3e}" if r.get('paper') else '') + ' | ' + ' | '.join(f'{v:.1f}' for v in s.values())
                 + f" | {'yes' if row['feasible'] else 'NO'} |")
    open(path, 'w').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', help='configuration JSON (default: built in; see --write-config)')
    ap.add_argument('--write-config', metavar='PATH', help='write the default configuration and exit')
    ap.add_argument('--check', action='store_true', help='reproduce the certificates with the paper environments')
    ap.add_argument('--designs', help='comma-separated (E2E16, E2E16R, seed)')
    ap.add_argument('--envs', help='comma-separated environment names (default: the configuration\'s environments)')
    ap.add_argument('--op', default='both', choices=('both', 'certified', 'reopt'))
    ap.add_argument('--a2', type=float, help='axial curvature in C2ref units (with --T: evaluate this operating point only)')
    ap.add_argument('--T', type=float, help='gate duration in us')
    ap.add_argument('--tau', type=float, help='ramp duration in us (default: the certified iterate\'s)')
    ap.add_argument('--workers', type=int, default=min(8, max(1, (os.cpu_count() or 2) // 4)))
    ap.add_argument('--threads', type=int, default=2, help='torch threads per process')
    ap.add_argument('--output', help='result directory (must not exist)')
    ap.add_argument('--workdir', help='--check only: where the input files go (default: a temporary directory)')
    a = ap.parse_args()
    if a.write_config:
        if os.path.exists(a.write_config):
            sys.exit(f'{a.write_config} exists; not overwritten')
        json.dump(default_config(), open(a.write_config, 'w'), indent=1)
        print(f'wrote {a.write_config}')
        return
    cfg = json.load(open(a.config)) if a.config else default_config()
    if a.check:
        calc = Calculator(cfg, workdir=a.workdir or a.output, threads=a.threads)
        sys.exit(0 if check(calc) else 1)
    if not a.output:
        sys.exit('--output is required')
    if os.path.exists(a.output):
        sys.exit(f'{a.output} exists; result directories are never overwritten')
    os.makedirs(a.output)
    designs = a.designs.split(',') if a.designs else cfg['designs']
    calc = Calculator(cfg, workdir=a.output, threads=a.threads)
    envs = a.envs.split(',') if a.envs else list(cfg['environments'])
    logf = open(os.path.join(a.output, 'log.txt'), 'w')

    def log(s):
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    json.dump(dict(config=cfg, argv=sys.argv, files=calc.files, environments={e: calc.env(e) for e in envs}),
              open(os.path.join(a.output, 'config_used.json'), 'w'), indent=1)
    log(f"e2e_infidelity: designs {designs}, environments {envs}, op {a.op if a.a2 is None else 'user'}; inputs in "
        f"{os.path.join(a.output, 'inputs')}")
    for e in envs:
        P = calc.env(e)
        log(f"  {e}: single-ion heating {P['single_ion_heating_per_s']:.3g} /s at {P['heating_reference_frequency_Hz'] / 1e6:.2f} MHz "
            f"(A_H {calc.files[e]['A_H']:.4e}), residual stray {P['stray_field_Vpm']} V/m, cancelled bias {P['bias_field_cancelled_Vpm']} V/m")
    pool = None
    if a.op in ('both', 'reopt') and a.a2 is None and a.workers > 1:
        pool = mp.get_context('spawn').Pool(a.workers, initializer=_winit, initargs=(cfg, calc.files, a.threads))
    results, scans = [], {}
    t0 = time.time()
    for d in designs:
        for e in envs:
            todo = []
            if a.a2 is not None:
                todo.append(('user', a.a2 * C2REF, a.T * 1e-6, None if a.tau is None else a.tau * 1e-6))
            else:
                if a.op in ('both', 'certified'):
                    a2c, Tc, key = calc.operating_point(d, e)
                    todo.append((f'cert:{key}' if key != 'reference' else 'reference', a2c, Tc, None))
                if a.op in ('both', 'reopt'):
                    b, rows = calc.optimize(d, e, pool=pool, log=log)
                    scans[f'{d}/{e}'] = [dict(r, a2_rel=r.get('a2_rel')) for r in rows.values()]
                    if b is not None:
                        todo.append(('reopt', b['a2'], b['T_us'] * 1e-6, None))
            for op, a2_, T_, tau_ in todo:
                row = calc.evaluate(d, e, a2_, T_, tau=tau_, joint=True)
                ref = paper_value(calc, d, e)
                results.append(dict(design=d, env=e, op=op, row=row, paper=ref))
                log(line(d, e, op, row, ref))
                json.dump(dict(results=results, scans=scans, t=time.time() - t0), open(os.path.join(a.output, 'results.json'), 'w'),
                          indent=1, default=_f)
    if pool is not None:
        pool.close()
        pool.join()
    write_summary(os.path.join(a.output, 'summary.md'), cfg, results)
    log(f'done in {time.time() - t0:.0f} s -> {a.output}/results.json, summary.md')


if __name__ == '__main__':
    main()
