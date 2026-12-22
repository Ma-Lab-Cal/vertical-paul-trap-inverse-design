"""e2e22_slides_data.py (2026-10-30, user 10/29: "When these campaigns finish later tonight/tomorrow morning, please update the slides with
the new designs") -- the numbers of the objective / levers slides of the E2E22 deck, from the objective the E2E22 / E2E22R campaigns ran:
cfg/E2E22_12K.json (= E2E21_12K, the cryogenic design of record's model) and cfg/E2E22R_RT.json (= E2E21R2_RT, RT-only extras pruned), each
+ the 'e2e22' block (V_rf <= 150 V, Omega_rf designable = the corner of q_Ba = 0.4 and V_rf = 150 V, evaluated in the graph from C22;
objective_e2e22.py on objective_e2e20 v1.1 on objective v6 'wrap').  e2e21_slides_data.py with these differences:
  * configs, rf V_max 150 V and objective_e2e22.install (rf_op refuses a V_max that differs from the config's e2e22.V_max);
  * check against runs/E2E22 / E2E22R metrics.csv it -1 (Lambda);
  * the seed values carry f_rf_MHz, V_rf_star, q_Ba_star and the corner certificate dJ_dlnVoOm = dJ / d ln(V_rf / Omega_rf) (< 0: optimal);
  * one more gradient row: the pure-c22 direction d (c22 -> c22 (1 + h), C + h d; c22 = |C22| / KAPPA2), which moves Omega_rf(c22) with
    the geometry and so checks that path of the backward pass (central FD, h 1e-4).
Symbols: r = r_lin (sum of the channel infidelities), J = ln r, C = multipole coefficients (BEM), Q = 4 x 4 surface-noise tensor (BEM),
rho = Raman detuning ratio, Omega_rf / 2 pi = f_rf = RF drive frequency, V_rf* = RF amplitude, q_Ba = Mathieu q of Ba+.
-> out/slides_e2e22/seed_e2e22.json (phases already finished are cached in out/slides_e2e22/partial_<env>.json and reused).  No optimisation,
no certification, no BEM solves.
usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate): SCREEN_THREADS=4 python3 e2e22_slides_data.py [12K] [RT]   (one process per
environment may run in parallel; the combined json is written from the partial files of every environment that has finished)"""
import copy
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get('SCREEN_THREADS', '4')))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import param_ablation_e2e20 as PA                                               # noqa: E402
import e2e21_slides_data as SD                                                  # noqa: E402  (inputs, chans, scal)

X = os.path.dirname(HERE)
OUTD = os.path.join(X, 'out', 'slides_e2e22')
os.makedirs(OUTD, exist_ok=True)
GEOM = SD.GEOM
ST0 = SD.ST0
CFGS = {'12K': 'E2E22_12K.json', 'RT': 'E2E22R_RT.json'}
RUNS = {'12K': 'E2E22', 'RT': 'E2E22R'}
ENVS = tuple(sys.argv[1:]) or ('12K', 'RT')
ALL_ENVS = ('12K', 'RT')


def loop_it_m1(env):
    return float({r['it']: r for r in csv.DictReader(open(os.path.join(PA.E, 'runs', RUNS[env], 'metrics.csv')))}['-1']['r_lin'])


def inputs(env, rho=None):
    """the E2E22 objective inputs at the seed: SD.inputs (calib, gate config, detuning rule), then the E2E22 config verbatim, its stray /
    radial-occupation settings and the 150 V RF limit."""
    S = SD.inputs(env, rho)
    cfg = json.load(open(os.path.join(X, 'cfg', CFGS[env])))
    assert cfg['e2e22']['omega_mode'] == 'corner' and 'pin_Q00_code' not in json.dumps(cfg['params'])
    assert cfg['calib'] == S['cfg']['calib'] and cfg['gate_config'] == S['cfg']['gate_config'], 'calib / gate config differ from E2E21'
    assert cfg['e2e20_launch'] == S['cfg']['e2e20_launch']
    S['cfg'] = copy.deepcopy(cfg)
    S['e2e'].update(stray_sigma=float(cfg['cli']['stray']), kerr=dict(nbar_radial=float(cfg['cli']['kerr'])),
                    rf=dict(Omega=2 * math.pi * 51.6e6, V_max=float(cfg['e2e22']['V_max']), q_max=0.4, zz_margin=1.2))
    return S


def ev(env, C, Q, want_grad=False, rho=None, **kw):
    import objective_lin as OL
    import objective_e2e22 as OE22
    S = inputs(env, rho)
    S['e2e'].update(kw)
    OE22.install(copy.deepcopy(S['cfg']), log=None)
    v, objs, dFdQ = OL.build3L(np.asarray(C, float), np.asarray(Q, float), dict(vmax=S['vmax'], e2e=S['e2e']), want_grad=want_grad)
    return v, objs, dFdQ


chans, scal = SD.chans, SD.scal


def main():
    sys.path.insert(0, os.path.join(os.path.dirname(PA.E), 'codesign', 'e2e', 'kerr'))
    G = np.load(GEOM)
    st = np.load(ST0)
    out = dict(doc=__doc__.split('\n')[0], configs={e: f'cfg/{CFGS[e]}' for e in ENVS}, channels=PA.CHANNELS, labels=PA.CH_LABEL,
               subterms=PA.SUBTERMS, env={})
    for env in ENVS:
        t0 = time.time()
        C0, Q0 = PA.design_CQ('seed', env)
        pfn = os.path.join(OUTD, f'partial_{env}.json')
        R = json.load(open(pfn)) if os.path.exists(pfn) else dict()

        def keep():
            json.dump(R, open(pfn, 'w'), indent=1, default=float)

        ref = loop_it_m1(env)
        v, _, _ = ev(env, C0, Q0, rho='loop')
        R['check'] = dict(r_loop_rule=float(v['r_lin']), r_lambda_it_m1=ref, rho=float(v['rho_raman']), rel=float(v['r_lin'] / ref - 1),
                          f_rf_MHz=float(v['f_rf_MHz']), V_rf_star=float(v['V_rf_star']), q_Ba_star=float(v['q_Ba_star']))
        print(f'[{env}] check: r {v["r_lin"]:.10e} vs Lambda it -1 {ref:.10e} (rel {R["check"]["rel"]:+.1e}), rho {v["rho_raman"]:.4f}, '
              f'f_rf {float(v["f_rf_MHz"]):.4f} MHz, V* {float(v["V_rf_star"]):.2f} V, q {float(v["q_Ba_star"]):.4f}', flush=True)
        assert abs(R['check']['rel']) < 1e-6, R['check']
        v0, objs, dFdQ = ev(env, C0, Q0, want_grad=True)
        c0, r0 = chans(v0)
        R['seed'] = dict(r_lin=r0, channels=c0, values=scal(v0), Q00=float(np.asarray(Q0).reshape(4, 4)[0, 0]))
        print(f'[{env}] seed rho 1: r {r0:.6e} f_rf {float(v0["f_rf_MHz"]):.4f} MHz cert {float(v0["dJ_dlnVoOm"]):+.4e} '
              + ' '.join(f'{c}:{x:.3e}' for c, x in c0.items()), flush=True)
        J0 = float(v0['J_dc'])
        assert abs(J0 - math.log(r0)) < 1e-9, (J0, math.log(r0))
        keep()
        # ---------------------------------------------------------------- levers (as e2e21_slides_data.py)
        S0 = inputs(env)['e2e']
        base = dict(a2=float(S0['a2']), T=float(S0['T']), tau_r=float(S0['tau_r']), t_w=float(S0['t_w']), t_gap=float(S0['t_gap']))
        rows = R.get('levers', {}).get('rows', {})

        def put(name, vp, vm, step, one_sided=False):
            cp, _ = chans(vp)
            cm, _ = chans(vm)
            S = {c: (math.log(abs(cp[c])) - math.log(abs(cm[c]))) / (1 if one_sided else 2) if cp[c] != 0 and cm[c] != 0 else
                 (0.0 if cp[c] == cm[c] else float('nan')) for c in cp}
            rows[name] = dict(step=step, S=S, plus=cp, minus=cm, r_plus=float(vp['r_lin']), r_minus=float(vm['r_lin']), one_sided=one_sided,
                              f_rf_plus=float(vp['f_rf_MHz']), f_rf_minus=float(vm['f_rf_MHz']))
            print(f'[{env}] {name:22s} ' + ' '.join(f'{c}:{x:+.2e}' for c, x in S.items()), flush=True)
            R['levers'] = dict(base=base, rows=rows)
            keep()

        todo = [nm for nm in ('axial curvature a2', 'gate time T', 'ramp time tau', 'wrapper length t_w', 'MS-wrapper gap t_gap',
                              'Raman detuning rho', 'ion height z', 'RF blade geometry', 'DC pad geometry') if nm not in rows]
        for nm, k in (('axial curvature a2', 'a2'), ('gate time T', 'T'), ('ramp time tau', 'tau_r'), ('wrapper length t_w', 't_w')):
            if nm in todo:
                put(nm, ev(env, C0, Q0, **{k: base[k] * 1.01})[0], ev(env, C0, Q0, **{k: base[k] / 1.01})[0], '+-1 %')
        if 'MS-wrapper gap t_gap' in todo:
            put('MS-wrapper gap t_gap', ev(env, C0, Q0, t_gap=0.1e-6)[0], v0, 'one-sided 0 -> 0.1 us (lower bound 0)', one_sided=True)
        if 'Raman detuning rho' in todo:
            put('Raman detuning rho', ev(env, C0, Q0, rho=1.01)[0], ev(env, C0, Q0, rho=1 / 1.01)[0], 'rho 1.01 / (1 / 1.01)')
        for name, key in (('ion height z', 'z'), ('RF blade geometry', 'rf'), ('DC pad geometry', 'dc')):
            if name in todo:
                Cp, Qp = C0 + (G[f'C_{key}_p'] - st['C']), Q0 + (G[f'Q_{key}_p'] - st['Q'])
                Cm, Qm = C0 + (G[f'C_{key}_m'] - st['C']), Q0 + (G[f'Q_{key}_m'] - st['Q'])
                put(name, ev(env, Cp, Qp)[0], ev(env, Cm, Qm)[0], '+-0.5 um (BEM increments of levers_geom_CQ.npz)')
        R['levers'] = dict(base=base, rows=rows)
        keep()
        # ---------------------------------------------------------------- gradient check
        gC = -np.asarray(dict(objs)['Fj'], float).reshape(np.shape(C0))
        gQ = -np.asarray(dFdQ, float).reshape(4, 4)
        gr = list(R.get('grad_partial', []))
        done = {(g['name'], g['h']) for g in gr}

        def Jof(vv):
            return float(vv['J_dc'])

        def add(nm, h, ad, fd):
            gr.append(dict(name=nm, h=h, adjoint=ad, fd=fd, rel=abs(ad - fd) / max(abs(fd), 1e-300)))
            print(f'[{env}] grad {nm:32s} h {h:.0e}: autograd {ad:+.6e} FD {fd:+.6e} rel {gr[-1]["rel"]:.1e}', flush=True)
            R['grad_partial'] = gr
            keep()

        for nm, k, key in (('ln a2', 'a2', 'dJ_dlna2'), ('ln T', 'T', 'dJ_dlnT'), ('ln tau (ramp)', 'tau_r', 'dJ_dlntau'),
                           ('ln t_w (wrapper)', 't_w', 'dJ_dlntw')):
            for h in (1e-4, 1e-3):
                if (nm, h) not in done:
                    jp = Jof(ev(env, C0, Q0, **{k: base[k] * math.exp(h)})[0])
                    jm = Jof(ev(env, C0, Q0, **{k: base[k] * math.exp(-h)})[0])
                    add(nm, h, float(v0[key]), (jp - jm) / (2 * h))
        # t_w = 2 us is a node of the wrapper-filter table (t_w grid 1, 2, 3.5, 6 us): one-sided checks (see e2e21_slides_data.py)
        for nm, sgn in (('ln t_w, one-sided below node', -1), ('ln t_w, one-sided above node', +1)):
            h = 1e-4
            if (nm, h) not in done:
                add(nm, h, float(v0['dJ_dlntw']), sgn * (Jof(ev(env, C0, Q0, t_w=base['t_w'] * math.exp(sgn * h))[0]) - J0) / h)
        rng = np.random.default_rng(28)
        u = rng.standard_normal(np.shape(C0)) * np.asarray(C0, float)
        w = rng.standard_normal((4, 4))
        w = 0.5 * (w + w.T) * np.asarray(Q0, float).reshape(4, 4)
        for nm, adir in (('multipoles C, random direction', float((gC * u).sum())), ('noise tensor Q, random direction', float((gQ * w).sum()))):
            for h in (1e-5, 1e-4):
                if (nm, h) in done:
                    continue
                if nm.startswith('multipoles'):
                    jp, jm = Jof(ev(env, C0 + h * u, Q0)[0]), Jof(ev(env, C0 - h * u, Q0)[0])
                else:
                    jp, jm = Jof(ev(env, C0, (Q0.reshape(4, 4) + h * w).reshape(np.shape(Q0)))[0]), \
                        Jof(ev(env, C0, (Q0.reshape(4, 4) - h * w).reshape(np.shape(Q0)))[0])
                add(nm, h, adir, (jp - jm) / (2 * h))
        # pure-c22 direction: Omega_rf = Omega_c(c22) moves with the geometry, so this checks the corner path of the backward pass
        from torchphys import objective3 as O3
        Ct = torch.tensor(np.asarray(C0, float), dtype=torch.float64, requires_grad=True)
        c22 = O3.P.rf_coeffs(Ct)['C22'].abs() / O3.KAPPA2
        (gc,) = torch.autograd.grad(c22, Ct)
        gc = gc.numpy()
        d = gc * float(c22) / float((gc ** 2).sum())
        nm, h = 'ln c22 (RF strength, moves Omega_rf)', 1e-4
        if (nm, h) not in done:
            add(nm, h, float((gC * d).sum()), (Jof(ev(env, C0 + h * d, Q0)[0]) - Jof(ev(env, C0 - h * d, Q0)[0])) / (2 * h))
        R['grad'] = dict(rows=gr, J=J0, direction_norms='u = xi * C elementwise (xi ~ N(0, 1), seed 28), w = sym(xi) * Q elementwise; h is the '
                                                         'relative step; c22 direction d = grad(c22) c22 / |grad(c22)|^2',
                         elasticity_Q00=float(gQ[0, 0] * np.asarray(Q0).reshape(4, 4)[0, 0]), euler_Q=float((gQ * np.asarray(Q0).reshape(4, 4)).sum()),
                         scalars={k: float(v0[k]) for k in ('dJ_dlna2', 'dJ_dlnT', 'dJ_dlntau', 'dJ_dlntw', 'dJ_dtgap', 'dJ_dlnVoOm') if k in v0},
                         omega_path_share=float(-0.5 * float(v0['dJ_dlnVoOm']) / float((gC * d).sum())))
        R['t_s'] = time.time() - t0
        R['finished'] = True
        keep()
        print(f'[{env}] done in {R["t_s"]:.0f} s', flush=True)
    for env in ALL_ENVS:
        pfn = os.path.join(OUTD, f'partial_{env}.json')
        if os.path.exists(pfn) and json.load(open(pfn)).get('finished'):
            out['env'][env] = json.load(open(pfn))
    json.dump(out, open(os.path.join(OUTD, 'seed_e2e22.json'), 'w'), indent=1, default=float)
    print('->', os.path.join(OUTD, 'seed_e2e22.json'), 'environments', list(out['env']), flush=True)


if __name__ == '__main__':
    main()
