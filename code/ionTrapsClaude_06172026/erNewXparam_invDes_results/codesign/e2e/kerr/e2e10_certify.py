"""e2e10_certify.py -- certification of an E2E10 iterate (2026-10-08): the linear additive objective (objective_lin.build3L) on the
fabricable geometry.

  1. closure + mesh DRC + fine BEM of the closed tape-out geometry at the iterate's ion height: the E2E7/E2E8 front end
     (e2e7_certify.main up to the fine BEM, run unchanged; reuses closed_it<it>.npz with --reuse-bem);
  2. torch scan of (a2, T) on the closed geometry with build3L (feasibility: shim heads >= 600 V/m, chain linear at V*/1.2, C22
     floor), tau_r and the ion height at the iterate;
  3. the linear budget (every channel, r_joint, cross terms, the stray field's laser-phase diagnostic) at the best feasible point and
     at the iterate scalars, in the design environment AND in the other environment (nominal: heating anchor A, stray 0.05 V/m;
     hot: anchor Ax10, stray 0.5 V/m) -- the 2 x 2 table of designs x environments;
  4. GGI cross-check of the joint channel at the certified point (ggi_k10: the same gate-aligned shared source as the torch joint
     channel -- voltage + Kerr (trap3d) + stray-field frequency noise with the correlated position part).
Usage (cwd ionTrapsSurrogate):  python3 e2e10_certify.py <run> <it> --env nominal|hot|stray [--stray-env <V/m>] [--others e1,e2]
                                [--no-pos-stray] [--reuse-bem] [--no-ggi] [--cq <closed npz> --out <dir>]
  --env stray      heating anchor A (100 /s) with the stray field of --stray-env (E2E10S, 10/09)
  --others         environments evaluated besides --env (default: nominal <-> hot; stray -> nominal)
  --no-pos-stray   objective v2 (stray laser-phase effect not in r_pos); default v3
-> runs_anh/<run>/certify10_it<it>.json"""
import inspect
import json
import os
import sys
import textwrap
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.dirname(HERE)
CO = os.path.dirname(E2E)
for _p in (HERE, E2E, os.path.join(CO, 'anh_run'), os.path.join(CO, 'pkg')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import objective_lin as OL                                   # noqa: E402
import e2e_objective2 as O2                                  # noqa: E402
import e2e7_certify as C7                                    # noqa: E402
from torchphys import objective3 as O3                       # noqa: E402

ENVS = dict(nominal=dict(anchor='A', stray=0.05), hot=dict(anchor='Ax10', stray=0.5),
            n4=dict(anchor='A', stray=0.055), h4=dict(anchor='Ax10', stray=1.0),          # E2E11 environments (10/09)
            k12=dict(anchor='K12', stray=0.055, calib='heat_anchor_pino.json'),           # E2E12 (10/10): Pino-based heating, 12 K
            rt=dict(anchor='RT', stray=1.0, calib='heat_anchor_pino.json'))               # E2E12R (10/10): room temperature, 1 V/m (user)
VER = int(sys.argv[sys.argv.index('--objective-version') + 1]) if '--objective-version' in sys.argv else 4
NO_HINGE = '--no-a2-hinge' in sys.argv
if '--stray-env' in sys.argv:
    ENVS['stray'] = dict(anchor='A', stray=float(sys.argv[sys.argv.index('--stray-env') + 1]))
POS_STRAY = '--no-pos-stray' not in sys.argv
KEYS = ['r_spec_gate', 'r_spec_sb2', 'd4_r_heat_electrode', 'd4_r_stray_gradient', 'd4_r_stray_uniform', 'r_lin', 'r_spec', 'r_pos', 'r_pos_volt', 'r_pos_stray', 'r_laser', 'r_freq', 'r_heat', 'r_dw', 'r_kerr', 'r_stray', 'r_se', 'r_rwa', 'r_joint', 'r_cross',
        'r_stray_pos_diag', 'sigma_f_gate_Hz', 'sigma_f_kerr_gate_Hz', 'sigma_f_stray_gate_Hz', 'dfdEz_gate_Hz_per_Vpm', 'chi_gate_zz_Hz',
        'zz_gap_MHz', 'f_zz_op_MHz', 'f1_MHz', 'f2_MHz', 'f3_MHz', 'f4_MHz', 'Gam1', 'Gam2', 'Gam3', 'Gam4', 'nbar1', 'nbar2', 'nbar3', 'nbar4',
        'sigE_Vm', 'pos_rms_nm', 'rho_raman', 'p_se', 'V_rf_star', 'q_Ba_star', 'f_rad_Yb_MHz', 'ZZ', 'f_zz_MHz', 'C22', 'Hx', 'Hz',
        'a2', 'T_us', 'tau_us', 'D_over_wg', 'eta_g', 'f_gate_MHz', 'Gam_gate', 'nbar_gate', 'a3', 'a4', 'f_rad_MHz', 'nbar_rad']


def front_end(run, it):
    """e2e7_certify.main up to (and including) the fine BEM: returns C, Q, scalars, gate config, closure stats."""
    src = textwrap.dedent(inspect.getsource(C7.main))
    cut = "    sp0 = e7cfg(gcfg, a2, T, tau)\n"
    if src.count(cut) != 1:
        raise RuntimeError('e2e7_certify.main changed: cannot reuse its front end')
    src = src[:src.index(cut)] + "    return dict(C=C, Q=Q, a2=a2, T=T, tau=tau, z=z, gcfg=gcfg, d=d, cl_stats=cl_stats)\n"
    ns = dict(C7.__dict__)
    exec(compile(src.replace('def main():', 'def _front():'), C7.__file__ + ' [front end]', 'exec'), ns)
    argv0 = sys.argv
    sys.argv = [C7.__file__, run, str(it)] + (['--reuse-bem'] if '--reuse-bem' in argv0 else [])
    try:
        return ns['_front']()
    finally:
        sys.argv = argv0


def spec_env(gcfg, a2, T, tau, env, log_dir=None, workers=4):
    s = C7.e7cfg(gcfg, a2, T, tau, anchor=ENVS[env]['anchor'], log_dir=log_dir, workers=workers)
    s['e2e'].update(stray_sigma=ENVS[env]['stray'], kerr=dict(nbar_radial=0.05), pos_stray=POS_STRAY, objective_version=VER,
                    calib=ENVS[env].get('calib', 'heat_anchor.json'),
                    **({'kappa_c': 0.0} if NO_HINGE else {}))
    return s


def main():
    run, it = sys.argv[1], int(sys.argv[2])
    env = sys.argv[sys.argv.index('--env') + 1] if '--env' in sys.argv else 'nominal'
    others = ([] if '--others' in sys.argv and sys.argv[sys.argv.index('--others') + 1] == 'none' else
              sys.argv[sys.argv.index('--others') + 1].split(',') if '--others' in sys.argv
              else [dict(nominal='hot', hot='nominal', n4='h4', h4='n4', k12='rt', rt='k12').get(env, 'nominal')])
    t0 = time.time()
    if '--cq' in sys.argv:                                  # reference geometries already closed and solved (seed, E2E8 it 88)
        d0 = os.path.join(CO, 'runs_anh', run)
        zf = np.load(sys.argv[sys.argv.index('--cq') + 1])
        sc = json.load(open(os.path.join(d0, f'scalars_it{it}.json')))
        z = float(zf['z_ion']) if 'z_ion' in zf.files else float(sc.get('z', 0.180))
        C7.AD.set_ion_height(z)
        fe = dict(C=zf['C'], Q=zf['Q'], a2=float(sc['a2']), T=float(sc['T']), tau=float(sc.get('tau', 1.5e-6)), z=z,
                  gcfg=O2.run_gate_config(d0), d=d0, cl_stats=dict(source=sys.argv[sys.argv.index('--cq') + 1]))
    else:
        fe = front_end(run, it)
    C, Q, a2, T, tau, z, gcfg, d = fe['C'], fe['Q'], fe['a2'], fe['T'], fe['tau'], fe['z'], fe['gcfg'], fe['d']
    if '--out' in sys.argv:
        d = sys.argv[sys.argv.index('--out') + 1]
        os.makedirs(d, exist_ok=True)
    sp0 = spec_env(gcfg, a2, T, tau, env)

    def feas(a2_):
        hx, hz, ok = O2.heads(C, a2_, sp0)
        zz = O3.zz_at(C, a2_, sp0)
        return bool(ok and min(hx, hz) >= C7.HEAD_MIN and zz['ZZ'] >= C7.ZZ_MIN and abs(zz['C22']) >= C7.C22_FLOOR), hx, hz, zz

    def ev(a2_, T_, env_):
        v, _, _ = OL.build3L(C, Q, spec_env(gcfg, a2_, T_, tau, env_), want_grad=False)
        return v
    def scan_env(env_):
        """torch scan of (a2, T) with the linear objective in environment env_ (tau_r, z at the iterate)."""
        I = [i for i in range(-3, 4) if feas(a2 * (1 + 0.02 * i))[0]]
        if not I:       # 10/12 (E2E13A it 96): the iterate's a2 is head/zigzag-infeasible on the closed geometry: extend the grid DOWN
            for i in range(-4, -31, -1):                     # (heads and the zigzag margin rise as a2 falls); first 4 feasible points
                if feas(a2 * (1 + 0.02 * i))[0]:
                    I.append(i)
                    if len(I) >= 4:
                        break
            print(f'{run} it {it}: no feasible a2 in +-6 %; extended down to a2 x {1 + 0.02 * min(I, default=0):.2f} ({len(I)} feasible)', flush=True)
        scan = []
        Js = list(range(-12, 13))
        Tc = T
        a2c = a2
        if '--a2T-global' in sys.argv:        # 10/12: coarse global (a2, T) grid over the whole feasible curvature range, then the fine
            coarse = []                         # scan around its best point (the cross-environment optimum can lie far from the iterate a2)
            for ar in sorted(set(np.round(np.arange(0.6, 2.201, 0.1), 3)) | {a2 / O2.C2_REF}):   # + the iterate's own a2 and T, so the
                a2g = ar * O2.C2_REF                                                              # global search never ends worse than
                if not feas(a2g)[0]:                                                              # the local one (E2E12R rt: the
                    coarse.append(dict(a2=a2g, ok=False, why='infeasible a2'))                    # optimum sits at the zigzag limit,
                    continue                                                                      # between the 0.1 grid points)
                for Tg in sorted(set(np.array([10, 13, 16, 18, 20, 22, 25, 28, 32, 38]) * 1e-6) | {T}):
                    if Tg <= 2.5 * tau:
                        continue
                    try:
                        v = ev(a2g, Tg, env_)
                        coarse.append(dict(a2=a2g, T=Tg, r=v['r_lin'], J=v['J_dc'], ok=not v['e2e_infeasible'] and bool(v['policy_feasible'])))
                    except Exception as ex:
                        coarse.append(dict(a2=a2g, T=Tg, ok=False, err=str(ex)[:100]))
            out_coarse[env_] = coarse
            cb = min((c_ for c_ in coarse if c_['ok']), key=lambda c_: c_['J'], default=None)
            if cb is not None:
                a2c, Tc = cb['a2'], cb['T']
                I = [i for i in range(-3, 4) if feas(a2c * (1 + 0.02 * i))[0]]
                print(f"{run} it {it} {env_}: global (a2, T) pre-scan best r_lin {cb['r']:.4e} at a2 {a2c / O2.C2_REF:.3f} C2ref, T "
                      f"{Tc * 1e6:.1f} us ({sum(c_['ok'] for c_ in coarse)} feasible coarse points)", flush=True)
        elif '--T-global' in sys.argv and I:      # 10/12: r(T) has several local minima (spectator-loop closure vs SE vs frequency noise):
            i0 = min(I, key=abs)                  # coarse 8-40 us pre-scan at the a2 nearest the iterate, then the fine scan around its best T
            pre = []
            for Tg in np.array([8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32, 36, 40]) * 1e-6:
                if Tg <= 2.5 * tau:
                    continue
                try:
                    v = ev(a2 * (1 + 0.02 * i0), Tg, env_)
                    if not v['e2e_infeasible'] and bool(v['policy_feasible']):
                        pre.append((v['J_dc'], Tg))
                except Exception:
                    pass
            if pre:
                Tc = min(pre)[1]
                print(f'{run} it {it} {env_}: global T pre-scan best at {Tc * 1e6:.1f} us (iterate T {T * 1e6:.2f} us)', flush=True)
        for _ in range(4):
            for i in I:
                for j in Js:
                    if any(s_['i'] == i and s_['j'] == j for s_ in scan):
                        continue
                    a2_, T_ = a2c * (1 + 0.02 * i), Tc * (1 + 0.0125 * j)
                    try:
                        v = ev(a2_, T_, env_)
                        scan.append(dict(i=i, j=j, a2=a2_, T=T_, r=v['r_lin'], J=v['J_dc'], ok=not v['e2e_infeasible'] and bool(v['policy_feasible'])))
                    except Exception as ex:
                        scan.append(dict(i=i, j=j, a2=a2_, T=T_, ok=False, err=str(ex)[:100]))
            b_ = min((s_ for s_ in scan if s_['ok']), key=lambda s_: s_['J'])
            if b_['j'] >= max(Js) - 1 and Tc * (1 + 0.0125 * (max(Js) + 1)) <= 40e-6:
                Js += list(range(max(Js) + 1, max(Js) + 9))
            elif b_['j'] <= min(Js) + 1:
                Js = list(range(min(Js) - 8, min(Js))) + Js
            else:
                break
        return scan, min((s_ for s_ in scan if s_['ok']), key=lambda s_: s_['J'])
    out = dict(run=run, it=it, env=env, envs=ENVS, z_ion_um=z * 1e3, tau_us=tau * 1e6, closure=fe['cl_stats'], scans={}, points={},
               objective_version=OL.VERSIONS[4] if VER >= 4 else OL.VERSIONS[POS_STRAY], a2_hinge=not NO_HINGE)
    bests = {}
    out_coarse = out['coarse'] = {}
    for e_ in [env] + others:
        scan, best_e = scan_env(e_)
        out['scans'][e_] = scan
        bests[e_] = best_e
        print(f"{run} it {it} [{e_}]: torch scan {len(scan)} points ({time.time()-t0:.0f}s); best r_lin {best_e['r']:.5e} at a2 "
              f"{best_e['a2']/O2.C2_REF:.3f} C2ref, T {best_e['T']*1e6:.2f} us (scan centre {next((s_['r'] for s_ in scan if s_['i']==0 and s_['j']==0), float('nan')):.5e})",
              flush=True)
    best = bests[env]
    # the linear budget: best point of each environment (scalars re-optimised there) and the iterate scalars in both environments
    for lab, e_, (a2_, T_) in ([('best', e_, (bests[e_]['a2'], bests[e_]['T'])) for e_ in [env] + others] +
                               [('iterate', e_, (a2, T)) for e_ in [env] + others]):
        ok, hx, hz, zz = feas(a2_)
        v = ev(a2_, T_, e_)
        row = {k: v.get(k) for k in KEYS}
        row.update(Hx=hx, Hz=hz, ZZ=zz['ZZ'], feasible=ok)
        out['points'][f'{lab}@{e_}'] = row
        print(f"{run} it {it} {lab}@{e_}: r_lin {v['r_lin']:.4e} (joint {v['r_joint']:.4e}, cross {100*v['r_cross']/v['r_lin']:+.1f} %) | spec "
              f"{v['r_spec']:.1e} pos {v['r_pos']:.1e} laser {v['r_laser']:.1e} freq {v['r_freq']:.1e} heat {v['r_heat']:.1e} dw {v['r_dw']:.1e} "
              f"kerr {v['r_kerr']:.1e} stray {v['r_stray']:.1e} SE {v['r_se']:.1e} RWA {v['r_rwa']:.1e} | pos split V {v['r_pos_volt']:.1e} S "
              f"{v['r_pos_stray']:.1e} | heads {hx:.0f}/{hz:.0f} ZZ {zz['ZZ']:+.2f}",
              flush=True)
        json.dump(out, open(os.path.join(d, f'certify10_it{it}.json'), 'w'), indent=1, default=float)
    # ---- GGI cross-check of the joint channel at the certified point
    if '--no-ggi' not in sys.argv:
        import ggi_k10 as GK
        GK.install()
        sp = spec_env(gcfg, best['a2'], best['T'], tau, env, log_dir=os.path.join(d, 'cert10_evals'), workers=4)
        vg, _, _ = O2.build2(C, Q, sp, want_grad=False)
        vt = ev(best['a2'], best['T'], env)
        tj = vt['r_joint'] - (vt.get('r_spec_sb2') or 0.0)                 # GGI has no two-phonon sidebands (v4 subterm of r_spec)
        out['ggi'] = dict(ggi_r_joint=vg['r'], torch_r_joint=tj, torch_r_joint_with_sb2=vt['r_joint'], rel=tj / vg['r'] - 1,
                          ggi_conv=vg.get('ggi_conv'))
        print(f"{run} it {it}: GGI joint r {vg['r']:.5e} vs torch joint (without the sideband subterm) {tj:.5e} ({100*(tj/vg['r']-1):+.2f} %)",
              flush=True)
    out['t'] = time.time() - t0
    json.dump(out, open(os.path.join(d, f'certify10_it{it}.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
