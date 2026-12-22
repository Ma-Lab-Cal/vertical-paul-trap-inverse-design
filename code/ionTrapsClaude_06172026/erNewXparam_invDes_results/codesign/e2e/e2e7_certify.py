"""e2e7_certify.py -- certification of an E2E7 iterate (2026-10-04): Voronoi gap closure + fine BEM of the closed tape-out geometry AT THE
ITERATE'S ION HEIGHT, local re-optimisation of the design scalars (a2, T) on the closed geometry with the exact E2E7 torch model (tau_r,
ion height fixed at the iterate), then GGI certification with the E2E7 physics (direct spectators, tau_r, Raman at fixed laser power,
exact shared trap-frequency / position noise): candidates (joint) and per-source budgets at the heating anchors A / x0.1 / x10 / x0.01 and at
the iterate scalars.  Feasibility everywhere: shim heads >= 600 V/m, chain linear at V*/1.2 (ZZ >= 0.25 MHz^2), C22 floor.
Usage (cwd ionTrapsSurrogate):  python3 e2e7_certify.py <run> <it>  -> runs_anh/<run>/closed_it<it>.{json,npz,png}, certify_it<it>.json
"""
import os, sys, json, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run')); sys.path.insert(0, os.path.join(CO, 'pkg')); sys.path.insert(0, HERE)
os.environ.setdefault('E2E_SCRATCH', '/tmp/claude-1000/-home-openam-Desktop-Nate-ionTrapsClaude-06172026/b588bbcd-3b71-4d91-a9ad-266be90cabb2/scratchpad')
import anh_driver as AD, ground_variants as GV, gap_closure as GC                 # noqa: E402
import e2e_objective2 as O2, e2e3_bem as EB, e2e3_certify as EC                   # noqa: E402
from torchphys import objective3 as O3                                             # noqa: E402
G, SD = AD.G, AD.SD
HEAD_MIN, ZZ_MIN, C22_FLOOR = 600.0, 0.25, 0.5655


def e7cfg(gcfg, a2, T, tau, anchor='A', log_dir=None, workers=4):
    return dict(EC.spec_e2e2(), e2e=dict(anchor=anchor, a2=float(a2), T=float(T), tau_r=float(tau), gate_config=gcfg, spectator='direct',
                                         core_steps='adaptive', raman=True, confinement='shared', conf_rank=1, conf_order=3,
                                         conf_exact_nodes=True, workers=workers, log_dir=log_dir, tag='e2e7_cert'))


def main():
    run, it = sys.argv[1], int(sys.argv[2])
    d = os.path.join(CO, 'runs_anh', run)
    sc = json.load(open(os.path.join(d, f'scalars_it{it}.json')))
    a2, T = float(sc['a2']), float(sc['T'])
    tau, z = float(sc.get('tau', 1.5e-6)), float(sc.get('z', 0.180))           # pre-E2E7 runs: the fixed 1.5 us ramp, 180 um ion
    AD.set_ion_height(z)                                                   # BEM expansion point = the iterate's ion height
    t0 = time.time()
    gcfg = O2.run_gate_config(d)
    npz = os.path.join(d, f'closed_it{it}.npz')
    if os.path.exists(npz) and '--reuse-bem' in sys.argv:
        zf = np.load(npz); C, Q = zf['C'], zf['Q']; cl_stats = json.load(open(os.path.join(d, f'closed_it{it}.json')))['closure']['stats']
    else:
        phi, specg, pod = EB.load_state(d, it)
        W = G.CoPadWedge(pod, specg, h_pad=GV.H)
        cl = GC.close_gaps(W, pod)
        cl_stats = cl['stats']
        json.dump(dict(cap_OUT=cl['cap_OUT'].wkt, cap_IN=cl['cap_IN'].wkt, pod=cl['pod'].wkt, gnd_full=cl['gnd_full'].wkt, grown_um2=cl['grown_um2'],
                       stats=cl_stats), open(os.path.join(d, f'closed_it{it}.wkt.json'), 'w'))
        print(f"{run} it {it}: closure ({time.time()-t0:.0f}s) trench {cl_stats['trench_um2']:.0f} um2, < 8 um {cl_stats['narrow_um2']:.0f}, "
              f"> 12 um {cl_stats['wide_um2']:.0f}; ion height {z*1e3:.1f} um", flush=True)
        W.cap['OUT'], W.cap['IN'] = cl['cap_OUT'], cl['cap_IN']
        jm, info = GV.build_variant(W, SD.builder_res(104, 60), phi, cl['pod'], 'overhang')
        import mesh_drc as MD                                              # E2E8: trench DRC on the SOLVED geometry (BEM mesh footprint)
        drc = MD.mesh_drc(jm, cl, W)
        print(f"{run} it {it}: MESH DRC {drc['verdict']}: widest trench {drc['mesh_max_width_um']:.1f} um at {drc['mesh_max_at_um']}, "
              f"> 12 um {drc['mesh_wide_gt12_um2']:.0f} um2, < 8 um {drc['mesh_narrow_lt8_um2']:.0f} um2; exported metal missing from the mesh "
              f"{drc['missing_metal_um2']:.0f} um2 (largest patches {drc['missing_largest'][:3]}); closure passes {cl.get('fab_log')}", flush=True)
        cl_stats = dict(cl_stats, mesh_drc=drc, fab_log=cl.get('fab_log'))
        r = EB.solve(jm, os.environ.get('E2E3_CERT_URL', EB.URL_CPU), maps=True)
        C, Q = np.asarray(r['C'], float), np.asarray(r['Q'], float)
        np.savez(npz, C=C, Q=Q, psiQ=r['psiQ'], areaQ=r['areaQ'], tris=r['tris'], N=jm.N, z_ion=z)
        json.dump(dict(run=run, it=it, N=int(jm.N), z_ion=z, a2=a2, T=T, tau=tau, closure=dict(stats=cl_stats, grown_um2=cl['grown_um2']),
                       Q_code=Q.tolist(), t_bem=r['t_wall']), open(os.path.join(d, f'closed_it{it}.json'), 'w'), indent=1)
        print(f"{run} it {it}: fine BEM N={jm.N} at z {z*1e3:.1f} um ({r['t_wall']:.0f}s)", flush=True)
    sp0 = e7cfg(gcfg, a2, T, tau)

    def feas(a2_):
        hx, hz, ok = O2.heads(C, a2_, sp0)
        zz = O3.zz_at(C, a2_, sp0)
        return bool(ok and min(hx, hz) >= HEAD_MIN and zz['ZZ'] >= ZZ_MIN and abs(zz['C22']) >= C22_FLOOR), hx, hz, zz
    # ---- torch scan of (a2, T) on the closed geometry (tau_r, z at the iterate)
    I = [i for i in range(-3, 4) if feas(a2 * (1 + 0.02 * i))[0]]
    scan = []
    Js = list(range(-12, 13))
    for _ in range(4):
        for i in I:
            for j in Js:
                if any(s['i'] == i and s['j'] == j for s in scan):
                    continue
                a2_, T_ = a2 * (1 + 0.02 * i), T * (1 + 0.0125 * j)
                try:
                    v, _, _ = O3.build3(C, Q, e7cfg(gcfg, a2_, T_, tau), want_grad=False)
                    scan.append(dict(i=i, j=j, a2=a2_, T=T_, r=v['r'], J=v['J_dc'], ok=not v['e2e_infeasible'] and bool(v['policy_feasible'])))
                except Exception as ex:
                    scan.append(dict(i=i, j=j, a2=a2_, T=T_, ok=False, err=str(ex)[:100]))
        b = min((s for s in scan if s['ok']), key=lambda s: s['J'])
        if b['j'] >= max(Js) - 1 and T * (1 + 0.0125 * (max(Js) + 1)) <= 40e-6:
            Js += list(range(max(Js) + 1, max(Js) + 9))
        elif b['j'] <= min(Js) + 1:
            Js = list(range(min(Js) - 8, min(Js))) + Js
        else:
            break
    good = sorted([s for s in scan if s['ok']], key=lambda s: s['J'])
    print(f"{run} it {it}: torch scan {len(scan)} points on {len(I)} feasible a2 ({time.time()-t0:.0f}s); best r {good[0]['r']:.5e} at a2 "
          f"{good[0]['a2']/O2.C2_REF:.3f} C2ref, T {good[0]['T']*1e6:.2f} us (iterate r {next(s['r'] for s in scan if s['i']==0 and s['j']==0):.5e})", flush=True)
    picks = []
    for s in good:
        if all(abs(s['T'] - p['T']) > 0.3e-6 or s['a2'] != p['a2'] for p in picks):
            picks.append(s)
        if len(picks) == 3:
            break
    cands = [(p['a2'], p['T']) for p in picks] + [(a2, T)]
    logd = os.path.join(d, 'cert_evals')
    q = O2.quick_r(C, Q, cands[0][0], cands[0][1], e7cfg(gcfg, *cands[0], tau, log_dir=logd, workers=len(cands)), extra=cands[1:],
                   workdir=os.path.join(logd, 'cands'))
    for x, s in zip(q, picks + [dict(r=next(s['r'] for s in scan if s['i'] == 0 and s['j'] == 0))]):
        x['torch_r'] = s['r']
    okq = [x for x in q if x['ok'] and x['feasible_policy'] and feas(x['a2'])[0]]
    best = min(okq, key=lambda x: x['J'])
    print(f"{run} it {it}: GGI candidates " + ' '.join(f"[{x['a2']/O2.C2_REF:.3f},{x['T']*1e6:.2f}us GGI {x['r']:.5e} torch {x['torch_r']:.5e}]" for x in q), flush=True)
    jobs = [('A_reopt', 'A', best['a2'], best['T']), ('Ax0.1_reopt', 'Ax0.1', best['a2'], best['T']), ('Ax10_reopt', 'Ax10', best['a2'], best['T']),
            ('Ax0.01_reopt', 'Ax0.01', best['a2'], best['T']), ('A_iterate', 'A', a2, T)]

    def job(jb):
        lab, anc, a2_, T_ = jb
        v, _, _ = O2.build2(C, Q, e7cfg(gcfg, a2_, T_, tau, anchor=anc, log_dir=os.path.join(logd, lab), workers=1), want_grad=False)
        tv, _, _ = O3.build3(C, Q, e7cfg(gcfg, a2_, T_, tau, anchor=anc), want_grad=False)
        ok, hx, hz, zz = feas(a2_)
        keep = O2.E2E3_KEYS + ['T_cap_us', 'C22', 'C32', 'C42', 'C2dc_max', 'Ex', 'Ez11']
        return lab, dict({k: v.get(k) for k in keep if k in v}, Hx=hx, Hz=hz, ZZ=zz['ZZ'], V_rf_star=zz['V_rf_star'], torch_r=tv['r'],
                         f_zz_MHz=tv['f_zz_MHz'], q_Ba_star=tv['q_Ba_star'], f_rad_Yb_MHz=tv['f_rad_Yb_MHz'], sigma_f_gate_Hz=tv.get('sigma_f_gate_Hz'),
                         tau_us=tau * 1e6, z_ion_um=z * 1e3)
    with ThreadPoolExecutor(len(jobs)) as pool:
        anchors = dict(pool.map(job, jobs))
    for lab, v in anchors.items():
        print(f"{run} it {it} {lab:12s} (a2 {v['a2']/O2.C2_REF:.3f} C2ref, T {v['T_us']:.2f} us, tau {tau*1e6:.2f} us, z {z*1e3:.1f} um): GGI r={v['r']:.4e} "
              f"(torch {v['torch_r']:.4e}) SE={v['r_se_marg']:.2e} freq={v.get('r_freq', 0):.2e} spec(loo)={v['r_spec_loo']:.2e} pos={v['r_pos']:.2e} "
              f"heat={v['r_heat']:.2e} dw={v['r_dw']:.2e} laser={v['r_laser']:.2e} rho={v.get('rho_raman', 1):.2f} heads {v['Hx']:.0f}/{v['Hz']:.0f} "
              f"ZZ {v['ZZ']:+.2f} V* {v['V_rf_star']:.0f}V q {v['q_Ba_star']:.2f}", flush=True)
    res = dict(run=run, it=it, z_ion_um=z * 1e3, tau_us=tau * 1e6, closure=cl_stats, scan=scan, candidates=q, best_scalars=dict(a2=best['a2'], T=best['T']),
               anchors=anchors, t=time.time() - t0)
    json.dump(res, open(os.path.join(d, f'certify_e2e7physics_it{it}.json' if 'tau' not in sc else f'certify_it{it}.json'), 'w'), indent=1, default=float)
    print(f"{run} it {it}: CERTIFIED (E2E7 physics, GGI) anchor A r = {anchors['A_reopt']['r']:.4e} at a2 {best['a2']/O2.C2_REF:.3f} C2ref, "
          f"T {best['T']*1e6:.2f} us (iterate scalars {anchors['A_iterate']['r']:.4e}) ({res['t']:.0f} s)", flush=True)


if __name__ == '__main__':
    main()
