"""e2e_objective.py -- end-to-end two-qubit-gate infidelity objective for the C4 BEM co-design (2026-09-28, experimental).

The objective is the GENESIS gate-infidelity r = 1 - F_avg of the Pino (wrapper-MS-wrapper) gate on the two Yb qubits of a
Ba-Yb-Yb-Ba axial chain (GGI package, effective-spectator semi-analytic backend, ggi_bridge.py), evaluated for the axial
potential of a BEM coefficient matrix C at a bias v chosen by a fidelity-aware policy:

    J(C) = ln r(C)                                    (Fj = -J is maximised by the driver)
    r(C) = GGI( a3(C, v*), a4(C, v*), sigma_E(C, v*) ; gate config )
    a_k  = Ck[(k,0)] . v*         on-axis DC Taylor coefficients (V/um^k), a1 = 0, a2 = C2_ref by the policy
    sigma_E^2 = zeta^2 sum_e (v_e c10_e)^2 = zeta^2 sum_g n_g v_g^2 (S_g/n_g)^2   uniform-Ez voltage-noise RMS (V/m)
    v*   = argmin sigma_E^2  s.t.  d10 = 0, d20 = C2_ref, |d30| <= max(LP-min |d30|, D30_FLOOR), |v| <= Vmax   (convex QP)

The pseudopotential vanishes identically on the RF null line (C4), so the RF geometry does not enter r; the RF column keeps its
floor/cap rows (C22, C32, C42) from the KR2 apparatus.  Gradient: dJ/dC = sum_k (dJ/ds_k)(ds_k/dCk) with s = (a3, a4, sigma_E),
dJ/ds by central finite differences of the GGI backend (7 evaluations, run in parallel in the GGI venv) and ds/dCk by central
differences of the cheap policy pipeline over the group rows (1,0)..(4,0); the group chart is exact because the (1,0) entry of
every pad of a group is C4-identical.  build(C, spec) returns (values, [(name, G)]) like fp_objective.build; the KR2 values
(chi's, S_z, shims, ...) are carried along for monitoring (Fj_kr2 = the KR2 objective at the KR2 inner bias).
"""
from __future__ import annotations
import os, sys, json, time, subprocess, hashlib
import numpy as np
from scipy.optimize import linprog, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
for _p in (CO + '/pkg', '/home/openam/Desktop/Nate/ionTrapsDC', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fp_objective as FP                      # noqa: E402
import anh_objective as AO                     # noqa: E402

E2E_ROOT = os.path.join(os.path.dirname(CO), 'e2e_fidelity')
VENV_PY = os.path.join(E2E_ROOT, 'ggi', 'source', '.venv', 'bin', 'python')
BRIDGE = os.path.join(HERE, 'ggi_bridge.py')
I10, I20, I30, I40 = FP.I10, FP.I20, FP.I30, FP.I40
ROWS = [I10, I20, I30, I40]
NPAD = np.array([4.0, 4.0, 2.0, 1.0])          # electrodes per group: OUT pads, IN pads, pillar pairs, centre/ground
E2E_DEFAULT = dict(zeta=1e-4, keep_null=True, refine=True, workers=7, fd_rel=0.10, fd_abs3=1e-7, fd_abs4=5e-10, fd_rel_sig=0.05,
                   fd_ck=1e-3, kappa_c=100.0, gate_config=None, log_dir=None, tag='e2e')
E2E_KEYS = ['r', 'ln_r', 'r_pos', 'r_heat', 'r_dw', 'r_laser', 'r_se', 'r_spec', 'sigE_Vm', 'pos_rms_nm', 'f1_MHz', 'f2_MHz', 'f3_MHz', 'f4_MHz',
            'drive_rad_s', 'a3', 'a4', 'd30_min', 'policy_feasible', 'Fj_kr2', 'dr_da3', 'dr_da4', 'dr_dsig', 't_ggi', 'ggi_conv',
            'v_e2e_OUT', 'v_e2e_IN', 'v_e2e_TOW', 'v_e2e_GND', 'Ex_head_e2e', 'Ez_head_e2e']


def v11_of(v):
    v = np.asarray(v, float)
    return np.array([v[0]] * 4 + [v[1]] * 4 + [v[2]] * 2 + [v[3]])


def sigma_E2(Ck10, v, zeta):
    """(V/m)^2: independent relative voltage RMS zeta|V_e| on each of the 11 electrodes, one-point uniform E_z = -c10_e per volt."""
    return float(zeta ** 2 * np.sum(np.asarray(v, float) ** 2 * np.asarray(Ck10, float) ** 2 / NPAD) * 1e12)


def policy(Ck, C2_ref, vmax, zeta, keep_null=True, v_start=None):
    """Fidelity-aware bias: minimise sigma_E^2 on {d10 = 0, d20 = C2_ref, |d30| <= t, |v| <= vmax}.  Infeasible curvature ->
    the max-curvature bias (the driver's floor rows / hinge take over).  Returns v (4,), info."""
    Ck = np.asarray(Ck, float)
    bounds = [(-vmax, vmax)] * 4
    r = linprog(-Ck[I20], A_eq=Ck[I10][None, :], b_eq=[0.0], bounds=bounds, method='highs')
    C2max = float(Ck[I20] @ r.x) if r.success else 0.0
    if not r.success or C2max < C2_ref * (1 - 1e-9):
        v = r.x if r.success else np.zeros(4)
        return v, dict(feasible=False, C2max=C2max, d30_min=abs(float(Ck[I30] @ v)), t30=None, sig2=sigma_E2(Ck[I10], v, zeta))
    Aeq = np.stack([Ck[I10], Ck[I20]]); beq = np.array([0.0, C2_ref])
    t30, d30_min = None, None
    starts = []
    if keep_null:                                                     # LP: the smallest |d30| reachable in the box
        c = np.r_[np.zeros(4), 1.0]
        A_ub = np.array([np.r_[Ck[I30], -1.0], np.r_[-Ck[I30], -1.0]])
        r3 = linprog(c, A_ub=A_ub, b_ub=[0.0, 0.0], A_eq=np.c_[Aeq, np.zeros(2)], b_eq=beq, bounds=bounds + [(0, None)], method='highs')
        if r3.success:
            d30_min = float(r3.x[4]); t30 = max(d30_min * (1 + 1e-6) + 1e-16, FP.D30_FLOOR); starts.append(r3.x[:4])
    w = Ck[I10] ** 2 / NPAD * 1e12 * zeta ** 2
    fun = lambda v: float(np.sum(w * v * v))
    jac = lambda v: 2.0 * w * v
    cons = [dict(type='eq', fun=lambda v: Aeq @ v - beq, jac=lambda v: Aeq)]
    if t30 is not None:
        cons.append(dict(type='ineq', fun=lambda v: np.array([t30 - Ck[I30] @ v, t30 + Ck[I30] @ v]), jac=lambda v: np.stack([-Ck[I30], Ck[I30]])))
    # minimum-norm feasible point (no cubic bound) as a second start
    vp = np.linalg.lstsq(Aeq, beq, rcond=None)[0]
    starts.append(np.clip(vp, -vmax, vmax))
    if v_start is not None:
        starts.append(np.asarray(v_start, float))
    best = None
    for v0 in starts:
        res = minimize(fun, v0, jac=jac, method='SLSQP', bounds=bounds, constraints=cons, options=dict(ftol=1e-15, maxiter=500))
        v = res.x
        ok = np.abs(Aeq @ v - beq).max() <= 1e-9 * max(1.0, abs(C2_ref) / 1e-5) and (t30 is None or abs(Ck[I30] @ v) <= t30 * (1 + 1e-6) + 1e-16) \
            and np.abs(v).max() <= vmax + 1e-9
        if ok and (best is None or fun(v) < best[0]):
            best = (fun(v), v)
    if best is None:                                                 # fall back to the LP point (feasible by construction)
        v = starts[0]
        return v, dict(feasible=True, C2max=C2max, d30_min=d30_min, t30=t30, sig2=fun(v), qp_ok=False)
    return best[1], dict(feasible=True, C2max=C2max, d30_min=d30_min, t30=t30, sig2=best[0], qp_ok=True)


def state_of(Ck, C2_ref, vmax, zeta, keep_null, v_start=None):
    v, info = policy(Ck, C2_ref, vmax, zeta, keep_null, v_start)
    a = np.array([float(Ck[I10] @ v), float(Ck[I20] @ v), float(Ck[I30] @ v), float(Ck[I40] @ v)])
    return dict(v=v, a=a, sig=float(np.sqrt(info['sig2'])), info=info)


def ggi_cases(a, Ck10, v, zeta, stencil):
    """nominal + central-difference stencil on (a3, a4, sigma) as bridge cases."""
    ez = (-np.asarray(Ck10, float) / NPAD).repeat(NPAD.astype(int)) * 1e6           # per electrode, V/m per V
    V = v11_of(v)
    base = dict(a_V_per_um=[float(x) for x in a], ez_V_per_m_per_V=ez.tolist(), V=V.tolist(), zeta=float(zeta))
    cases = [dict(base, id='nom')]
    for k, h in (('a3', stencil['h3']), ('a4', stencil['h4'])):
        i = 2 if k == 'a3' else 3
        for s, nm in ((+1, 'p'), (-1, 'm')):
            aa = list(base['a_V_per_um']); aa[i] += s * h
            cases.append(dict(base, id=f'{k}{nm}', a_V_per_um=aa))
    for s, nm in ((+1, 'p'), (-1, 'm')):                                              # sigma +- h: scale every electrode response
        cases.append(dict(base, id=f'sig{nm}', ez_V_per_m_per_V=(ez * (1 + s * stencil['hs_rel'])).tolist()))
    return cases


def run_bridge(cases, cfg, workdir):
    os.makedirs(workdir, exist_ok=True)
    job = os.path.join(workdir, 'job.json'); out = os.path.join(workdir, 'out.json')
    json.dump(dict(cases=cases, gate_config=cfg.get('gate_config'), refine=bool(cfg.get('refine', True)), workers=int(cfg.get('workers', 7)),
                   work_root=os.path.join(os.environ.get('E2E_SCRATCH', '/tmp'), 'ggi_work')), open(job, 'w'))
    t0 = time.time()
    p = subprocess.run([VENV_PY, BRIDGE, job, out], capture_output=True, text=True, cwd=os.path.dirname(VENV_PY))
    if p.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f'ggi_bridge failed ({p.returncode}): {p.stderr[-2000:]}')
    res = {r['id']: r for r in json.load(open(out))['results']}
    bad = [k for k, r in res.items() if not r.get('ok')]
    if bad:
        raise RuntimeError('ggi_bridge case errors: ' + '; '.join(f"{k}: {res[k].get('error', '')[-400:]}" for k in bad))
    return res, time.time() - t0


def build(C, spec, want_grad=True):
    """(values, [(name, G)]) -- e2e objective at the fidelity-aware bias, KR2 values carried for monitoring."""
    cfg = dict(E2E_DEFAULT, **(spec.get('e2e') or {}))
    C = np.asarray(C, float)
    spec_fp = dict(spec); spec_fp.pop('e2e', None)
    if not want_grad:
        spec_fp['want_grad'] = False; spec_fp['want'] = []
    vals, objs = FP.build(C, spec_fp)                                                  # KR2 apparatus: values + floor rows (and its Fj)
    C2_ref = float(vals['C2dc_ref']); Vmax = float(spec.get('vmax', FP.VMAX))
    Ck = AO.groups(C)
    zeta, keep_null = float(cfg['zeta']), bool(cfg['keep_null'])
    st = state_of(Ck, C2_ref, Vmax, zeta, keep_null, v_start=spec.get('v_e2e_start'))
    a, v, sig = st['a'], st['v'], st['sig']
    stencil = dict(h3=max(cfg['fd_rel'] * abs(a[2]), cfg['fd_abs3']), h4=max(cfg['fd_rel'] * abs(a[3]), cfg['fd_abs4']), hs_rel=cfg['fd_rel_sig'])
    cases = ggi_cases(a, Ck[I10], v, zeta, stencil) if want_grad else [ggi_cases(a, Ck[I10], v, zeta, stencil)[0]]
    n_eval = int(spec.get('n_eval', 0))
    wd = os.path.join(cfg['log_dir'] or os.path.join(E2E_ROOT, 'runs', cfg['tag'], 'e2e_evals'), f'eval_{n_eval:04d}_{hashlib.md5(C.tobytes()).hexdigest()[:8]}')
    res, t_ggi = run_bridge(cases, cfg, wd)
    nom = res['nom']
    r = float(nom['r'])
    dr = {k: (float(x) if x is not None else 0.0) for k, x in nom['delta_r'].items()}
    kappa_c = float(cfg['kappa_c'])
    C2max = float(st['info']['C2max'])
    hinge = FP.relu(1.0 - C2max / C2_ref)
    J = float(np.log(r)) + kappa_c * hinge ** 2
    gnd = -C.sum(1); gnd[0] = 1.0 - C[0].sum()
    C11 = np.column_stack([C, gnd])
    d30_now = float(Ck[I30] @ v)
    Ex_head = FP.ex_head_lp(C11, v11_of(v), Vmax, keep_null, d30_now)
    Ez_head = FP.ez_head_lp(Ck, -Vmax - v, Vmax - v, keep_null, d30_now)
    vals.update(Fj_kr2=float(vals['Fj']), J_kr2_dc=float(vals['J_dc']), J_kr2_rf=float(vals['J_rf']), v_kr2=list(vals['v_axial']))
    vals.update(Fj=-J, J_dc=J, J_dctot=J, J_rf=0.0, J_shim=0.0, v_axial=v.tolist(), C2dc=float(a[1]), C3dc=float(a[2]), C4dc=float(a[3]),
                f_axial_MHz=AO.f_axial_mhz(float(a[1])), Ex_head_e2e=float(Ex_head), Ez_head_e2e=float(Ez_head),
                r=r, ln_r=float(np.log(r)), r_pos=dr.get('position_fluctuations', 0.0), r_heat=dr.get('heating', 0.0), r_dw=dr.get('debye_waller', 0.0),
                r_laser=dr.get('laser_phase_noise', 0.0), r_se=dr.get('spontaneous_emission', 0.0), r_spec=dr.get('spectator_mode_coupling', 0.0),
                sigE_Vm=sig, pos_rms_nm=float(np.mean(nom['diag']['position_rms_nm'][1:3])),
                f1_MHz=nom['diag']['frequencies_Hz'][0] / 1e6, f2_MHz=nom['diag']['frequencies_Hz'][1] / 1e6, f3_MHz=nom['diag']['frequencies_Hz'][2] / 1e6,
                f4_MHz=nom['diag']['frequencies_Hz'][3] / 1e6, drive_rad_s=float(nom['controls']['required_drive_rad_per_s']),
                a3=float(a[2]), a4=float(a[3]), d30_min=float(st['info'].get('d30_min') or 0.0), policy_feasible=bool(st['info']['feasible']),
                t_ggi=float(t_ggi), ggi_conv=str(nom.get('numerical_convergence')), e2e_stencil=stencil, e2e_cfg={k: cfg[k] for k in ('zeta', 'keep_null', 'refine')},
                v_e2e_OUT=float(v[0]), v_e2e_IN=float(v[1]), v_e2e_TOW=float(v[2]), v_e2e_GND=float(v[3]), ggi_diag=nom['diag'], ggi_controls=nom['controls'])
    vals['all_met'] = False                                                          # never "all met": the driver runs to --iters / asymptote
    vals['met']['e2e'] = False
    if not want_grad:
        return vals, []
    # ---- dJ/ds by central differences of the backend
    g_s = {}
    for k, h in (('a3', stencil['h3']), ('a4', stencil['h4']), ('sig', stencil['hs_rel'] * sig)):
        g_s[k] = (float(res[k + 'p']['r']) - float(res[k + 'm']['r'])) / (2 * h)
    vals.update(dr_da3=g_s['a3'], dr_da4=g_s['a4'], dr_dsig=g_s['sig'])
    # ---- ds/dCk by central differences of the policy pipeline (group chart, rows (1,0)..(4,0))
    gJ = np.zeros((len(ROWS), 4))
    for ia, n in enumerate(ROWS):
        h = float(cfg['fd_ck']) * max(np.abs(Ck[n]).max(), 1e-30)
        for g in range(4):
            Cp, Cm = Ck.copy(), Ck.copy()
            Cp[n, g] += h; Cm[n, g] -= h
            sp_ = state_of(Cp, C2_ref, Vmax, zeta, keep_null, v_start=v)
            sm_ = state_of(Cm, C2_ref, Vmax, zeta, keep_null, v_start=v)
            ds = dict(a3=(sp_['a'][2] - sm_['a'][2]) / (2 * h), a4=(sp_['a'][3] - sm_['a'][3]) / (2 * h), sig=(sp_['sig'] - sm_['sig']) / (2 * h))
            gJ[ia, g] = sum(g_s[k] * ds[k] for k in g_s) / r                        # d ln r / dCk
    G = FP.to_phys_rows(ROWS, gJ)
    if hinge > 0:                                                                   # curvature-floor hinge through the C2max row
        G_C2max = dict(objs).get('C2max')
        if G_C2max is not None:
            G = G + kappa_c * 2.0 * hinge * (-1.0 / C2_ref) * np.asarray(G_C2max, float)
    vals['G_e2e_norm'] = float(np.abs(G).max())
    out = [('Fj', -G)] + [(nm, Gk) for nm, Gk in objs if nm not in ('Fj', 'Jdc')]
    json.dump(dict(values={k: vv for k, vv in vals.items() if not isinstance(vv, np.ndarray)}, gJ=gJ.tolist(), g_s=g_s, stencil=stencil),
              open(os.path.join(wd, 'summary.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return vals, out
