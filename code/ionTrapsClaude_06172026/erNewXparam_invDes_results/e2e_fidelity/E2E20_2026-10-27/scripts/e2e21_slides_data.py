"""e2e21_slides_data.py (2026-10-28, user: "Please create an update version of slides 60-64 in ~/Downloads/2026 Fall Group Meeting (3).pptx
for the current objective") -- the numbers of the updated objective / levers slides, from the objective the E2E21 / E2E21R campaigns run:
cfg/E2E21_12K.json (E2E20 pruned 12 K, S_E pin removed) and cfg/E2E21_RT.json (E2E20R2 noisier RT, S_E pin removed), objective_e2e20 v1.1
on objective v6 'wrap'.  Machinery of param_ablation_e2e20.py (seed C = runs/E2E18-H C_it-1.npy, seed Q = the loop-BEM Q of the CAD seed).

Per environment (12K, RT):
  check    the seed under the loop's detuning rule (rho = min(5.672, cap / (1.05 D))) must reproduce the E2E21 / E2E21R it -1 r on Lambda
  seed     the conventional seed (rho = 1, Delta0 = -15.3 THz; invDes rule 10/26): every channel of r_lin, grouped as the deck does
  levers   S[lever, c] = (ln|r_c(+)| - ln|r_c(-)|) / 2 for a symmetric step (t_gap: one-sided 0 -> 0.1 us, its lower bound is 0):
           a2, T, tau, t_w x 1.01 / 1.01; rho 1.01 / (1 / 1.01); ion height z, RF blade, DC pads: +-0.5 um geometry steps, as the BEM
           increments (C, Q)(step) - (C, Q)(seed) of month2_v6/levers_geom_CQ.npz (same CAD seed, E2E8 loop mesh) added to this seed's (C, Q)
  grad     autograd (1 forward + 1 backward) vs central finite differences of J = ln r at the seed: ln a2, ln T, ln tau, ln t_w (h 1e-4,
           1e-3), a random
           direction in the multipoles C (u = xi * C elementwise, xi ~ N(0, 1): every multipole moves by the same small fraction of
           itself; a direction of norm |C| spread evenly broke the axial equilibrium, 10/28) and a symmetric direction in the
           surface-noise tensor Q (w = sym(xi) * Q elementwise; |w| = |Q| crashed the RT forward pass,
           10/29), relative steps 1e-5 and 1e-4; one-sided ln t_w (h 1e-4) because t_w = 2 us is a node of the W_wrap table
-> out/slides_e2e21/seed_e2e21.json (phases already finished are cached in out/slides_e2e21/partial_<env>.json and reused).  No optimisation, no certification, no BEM solves.
usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate): python3 e2e21_slides_data.py [12K] [RT]   (one process per environment may run
in parallel; the combined json is written from the partial files of every environment that has finished)"""
import copy
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import param_ablation_e2e20 as PA                                               # noqa: E402

X = os.path.dirname(HERE)
OUTD = os.path.join(X, 'out', 'slides_e2e21')
os.makedirs(OUTD, exist_ok=True)
GEOM = PA.E + '/E2E18_CAMPAIGNS_2026-10-23/month2_v6/levers_geom_CQ.npz'
ST0 = PA.E + '/month2_iter0/iter0_state.npz'
LOOP_IT_M1 = {'12K': 2.4598921573665140e-04, 'RT': 1.0969165721052446e-03}      # E2E21 / E2E21R metrics.csv it -1 (Lambda), r_lin
ENVS = tuple(sys.argv[1:]) or ('12K', 'RT')
ALL_ENVS = ('12K', 'RT')


def inputs(env, rho=None):
    """the E2E21 objective inputs at the seed: config = cfg/E2E21_<env>.json verbatim, spec as param_ablation_e2e20 (prune_v2)."""
    S, _ = PA.materialise('seed', env, 'prune_v2')
    cfg = json.load(open(os.path.join(X, 'cfg', f'E2E21_{env}.json')))
    assert 'pin_Q00_code' not in json.dumps(cfg['params'])
    S['cfg'] = copy.deepcopy(cfg)
    e = S['e2e']
    e.update(calib=cfg['calib'], gate_config=cfg['gate_config'], stray_sigma=float(cfg['cli']['stray']),
             kerr=dict(nbar_radial=float(cfg['cli']['kerr'])), electrode_noise_V_rtHz=0.0, bias_cancel_Vpm=0.0, rwa=False)
    assert cfg['e2e20'].get('rwa_residual') is False
    if rho == 'loop':
        e['raman'] = dict(rho_max=float(cfg['e2e20_launch']['rho_max']), rho_min=float(cfg['e2e20_launch']['rho_min']), margin=1.05)
    else:
        e['raman'] = dict(rho_max=1.0 if rho is None else float(rho), rho_min=0.5, margin=1.05)
    return S


def ev(env, C, Q, want_grad=False, rho=None, **kw):
    import objective_lin as OL
    import objective_e2e20 as OE
    S = inputs(env, rho)
    S['e2e'].update(kw)
    OE.install(copy.deepcopy(S['cfg']), log=None)
    v, objs, dFdQ = OL.build3L(np.asarray(C, float), np.asarray(Q, float), dict(vmax=S['vmax'], e2e=S['e2e']), want_grad=want_grad)
    return v, objs, dFdQ


def chans(v):
    rl = float(v['r_lin'])
    tot = sum(float(v[k]) for k in PA.SUM_KEYS)
    assert abs(tot / rl - 1) < 1e-9, (tot, rl)
    return {c: sum(float(v[k]) for k in ks) for c, ks in PA.CHANNELS.items()}, rl


def scal(v):
    return {k: (float(v[k]) if not isinstance(v[k], bool) else v[k]) for k in v if isinstance(v[k], (int, float, bool))}


def main():
    G = np.load(GEOM)
    st = np.load(ST0)
    out = dict(doc=__doc__.split('\n')[0], configs={e: f'cfg/E2E21_{e}.json' for e in ENVS}, channels=PA.CHANNELS, labels=PA.CH_LABEL,
               subterms=PA.SUBTERMS, env={})
    for env in ENVS:
        t0 = time.time()
        C0, Q0 = PA.design_CQ('seed', env)
        pfn = os.path.join(OUTD, f'partial_{env}.json')
        R = json.load(open(pfn)) if os.path.exists(pfn) else dict()

        def keep():
            json.dump(R, open(pfn, 'w'), indent=1, default=float)

        v, _, _ = ev(env, C0, Q0, rho='loop')
        R['check'] = dict(r_loop_rule=float(v['r_lin']), r_lambda_it_m1=LOOP_IT_M1[env], rho=float(v['rho_raman']),
                          rel=float(v['r_lin'] / LOOP_IT_M1[env] - 1))
        print(f'[{env}] check: r {v["r_lin"]:.10e} vs Lambda it -1 {LOOP_IT_M1[env]:.10e} (rel {R["check"]["rel"]:+.1e}), rho {v["rho_raman"]:.4f}',
              flush=True)
        assert abs(R['check']['rel']) < 1e-6, R['check']
        v0, objs, dFdQ = ev(env, C0, Q0, want_grad=True)
        c0, r0 = chans(v0)
        R['seed'] = dict(r_lin=r0, channels=c0, values=scal(v0), Q00=float(np.asarray(Q0).reshape(4, 4)[0, 0]))
        print(f'[{env}] seed rho 1: r {r0:.6e} ' + ' '.join(f'{c}:{x:.3e}' for c, x in c0.items()), flush=True)
        J0 = float(v0['J_dc'])
        assert abs(J0 - math.log(r0)) < 1e-9, (J0, math.log(r0))
        # ---------------------------------------------------------------- levers
        S0 = inputs(env)['e2e']
        base = dict(a2=float(S0['a2']), T=float(S0['T']), tau_r=float(S0['tau_r']), t_w=float(S0['t_w']), t_gap=float(S0['t_gap']))
        rows = R.get('levers', {}).get('rows', {})

        def put(name, vp, vm, step, one_sided=False):
            cp, _ = chans(vp)
            cm, _ = chans(vm)
            S = {c: (math.log(abs(cp[c])) - math.log(abs(cm[c]))) / (1 if one_sided else 2) if cp[c] != 0 and cm[c] != 0 else
                 (0.0 if cp[c] == cm[c] else float('nan')) for c in cp}
            rows[name] = dict(step=step, S=S, plus=cp, minus=cm, r_plus=float(vp['r_lin']), r_minus=float(vm['r_lin']), one_sided=one_sided)
            print(f'[{env}] {name:22s} ' + ' '.join(f'{c}:{x:+.2e}' for c, x in S.items()), flush=True)

        if len(rows) < 9:
            for nm, k in (('axial curvature a2', 'a2'), ('gate time T', 'T'), ('ramp time tau', 'tau_r'), ('wrapper length t_w', 't_w')):
                put(nm, ev(env, C0, Q0, **{k: base[k] * 1.01})[0], ev(env, C0, Q0, **{k: base[k] / 1.01})[0], '+-1 %')
            put('MS-wrapper gap t_gap', ev(env, C0, Q0, t_gap=0.1e-6)[0], v0, 'one-sided 0 -> 0.1 us (lower bound 0)', one_sided=True)
            put('Raman detuning rho', ev(env, C0, Q0, rho=1.01)[0], ev(env, C0, Q0, rho=1 / 1.01)[0], 'rho 1.01 / (1 / 1.01)')
            for name, key in (('ion height z', 'z'), ('RF blade geometry', 'rf'), ('DC pad geometry', 'dc')):
                Cp, Qp = C0 + (G[f'C_{key}_p'] - st['C']), Q0 + (G[f'Q_{key}_p'] - st['Q'])
                Cm, Qm = C0 + (G[f'C_{key}_m'] - st['C']), Q0 + (G[f'Q_{key}_m'] - st['Q'])
                put(name, ev(env, Cp, Qp)[0], ev(env, Cm, Qm)[0], '+-0.5 um (BEM increments of levers_geom_CQ.npz)')
        else:
            print(f'[{env}] levers: {len(rows)} rows from {pfn}', flush=True)
        R['levers'] = dict(base=base, rows=rows)
        keep()
        # ---------------------------------------------------------------- gradient check
        gC = -np.asarray(dict(objs)['Fj'], float).reshape(np.shape(C0))
        gQ = -np.asarray(dFdQ, float).reshape(4, 4)
        gr = [g for g in R.get('grad_partial', []) if g['name'].startswith('ln ')]

        def Jof(vv):
            return float(vv['J_dc'])

        done = {(g['name'], g['h']) for g in gr}
        for nm, k, key in (('ln a2', 'a2', 'dJ_dlna2'), ('ln T', 'T', 'dJ_dlnT'), ('ln tau (ramp)', 'tau_r', 'dJ_dlntau'),
                           ('ln t_w (wrapper)', 't_w', 'dJ_dlntw')):
            for h in (1e-4, 1e-3):
                if (nm, h) in done:
                    continue
                jp = Jof(ev(env, C0, Q0, **{k: base[k] * math.exp(h)})[0])
                jm = Jof(ev(env, C0, Q0, **{k: base[k] * math.exp(-h)})[0])
                fd = (jp - jm) / (2 * h)
                ad = float(v0[key])
                gr.append(dict(name=nm, h=h, adjoint=ad, fd=fd, rel=abs(ad - fd) / max(abs(fd), 1e-300)))
                print(f'[{env}] grad {nm:14s} h {h:.0e}: autograd {ad:+.6e} FD {fd:+.6e} rel {gr[-1]["rel"]:.1e}', flush=True)
                R['grad_partial'] = gr
                keep()
        # t_w = 2 us is a node of the wrapper-filter table (t_w grid 1, 2, 3.5, 6 us; W_wrap piecewise linear in t_w): autograd returns
        # the slope of the segment below the node (searchsorted 'left'), a central difference the mean of both slopes -> one-sided checks
        for nm, sgn in (('ln t_w, one-sided below node', -1), ('ln t_w, one-sided above node', +1)):
            h = 1e-4
            if (nm, h) in done:
                continue
            fd = sgn * (Jof(ev(env, C0, Q0, t_w=base['t_w'] * math.exp(sgn * h))[0]) - J0) / h
            ad = float(v0['dJ_dlntw'])
            gr.append(dict(name=nm, h=h, adjoint=ad, fd=fd, rel=abs(ad - fd) / max(abs(fd), 1e-300)))
            print(f'[{env}] grad {nm:30s} h {h:.0e}: autograd {ad:+.6e} FD {fd:+.6e} rel {gr[-1]["rel"]:.1e}', flush=True)
            R['grad_partial'] = gr
            keep()
        rng = np.random.default_rng(28)
        u = rng.standard_normal(np.shape(C0)) * np.asarray(C0, float)
        w = rng.standard_normal((4, 4))
        w = 0.5 * (w + w.T) * np.asarray(Q0, float).reshape(4, 4)      # elementwise-relative, symmetric (|w| = |Q| crashed the RT forward, 10/29)
        for nm, adir in (('multipoles C, random direction', float((gC * u).sum())), ('noise tensor Q, random direction', float((gQ * w).sum()))):
            for h in (1e-5, 1e-4):
                if nm.startswith('multipoles'):
                    jp, jm = Jof(ev(env, C0 + h * u, Q0)[0]), Jof(ev(env, C0 - h * u, Q0)[0])
                else:
                    jp, jm = Jof(ev(env, C0, (Q0.reshape(4, 4) + h * w).reshape(np.shape(Q0)))[0]), \
                        Jof(ev(env, C0, (Q0.reshape(4, 4) - h * w).reshape(np.shape(Q0)))[0])
                fd = (jp - jm) / (2 * h)
                gr.append(dict(name=nm, h=h, adjoint=adir, fd=fd, rel=abs(adir - fd) / max(abs(fd), 1e-300)))
                print(f'[{env}] grad {nm:32s} h {h:.0e}: autograd {adir:+.6e} FD {fd:+.6e} rel {gr[-1]["rel"]:.1e}', flush=True)
        R['grad'] = dict(rows=gr, J=J0, direction_norms='u = xi * C elementwise (xi ~ N(0, 1), seed 28), w = sym(xi) * Q elementwise; h is the '
                                                         'relative step',
                         elasticity_Q00=float(gQ[0, 0] * np.asarray(Q0).reshape(4, 4)[0, 0]), euler_Q=float((gQ * np.asarray(Q0).reshape(4, 4)).sum()),
                         scalars={k: float(v0[k]) for k in ('dJ_dlna2', 'dJ_dlnT', 'dJ_dlntau', 'dJ_dlntw', 'dJ_dtgap') if k in v0})
        R['t_s'] = time.time() - t0
        R['finished'] = True
        keep()
        print(f'[{env}] done in {R["t_s"]:.0f} s', flush=True)
    for env in ALL_ENVS:
        pfn = os.path.join(OUTD, f'partial_{env}.json')
        if os.path.exists(pfn) and json.load(open(pfn)).get('finished'):
            out['env'][env] = json.load(open(pfn))
    json.dump(out, open(os.path.join(OUTD, 'seed_e2e21.json'), 'w'), indent=1, default=float)
    print('->', os.path.join(OUTD, 'seed_e2e21.json'), 'environments', list(out['env']), flush=True)


if __name__ == '__main__':
    main()
