"""e2e_objective2.py -- E2E3 revised end-to-end gate-infidelity objective (2026-09-30; OBJECTIVE_REVISION_PROPOSAL_09292026.pdf with
the user's section-6 decisions: heating anchor A (+ x0.1 / x10 sensitivity), SE anchor p(seed) = 0.002, a2 in [0.25, 2.3] C2_ref,
T in [drive cap, 40 us], sympathetic resolved-sideband cooling).

    J(C, Q; a2, T) = ln r + kappa_c hinge^2,   r = compose(r0, p_SE, r_RWA)                       (Fj = -J is maximised by the driver)
    r0   = GGI channel (Pino gate, Ba-Yb-Yb-Ba, effective-spectator backend) with
             axial polynomial a_k = Ck[(k,0)] . v*   (a1 = 0, a2 = the design scalar a2, a3, a4 from the policy bias v*),
             voltage-noise field sigma_E (zeta 1e-4 per electrode at v*),
             Gamma_m = surface heating from the BEM tensor Q and the chain (noise_models.heating_rates),
             nbar_m  = sideband cooling model (noise_models.thermal_occupation),
             effective MS duration T (the design scalar), SE off inside GGI;
    p_SE = kappa_SE D (T - tau_r);  r_RWA = calibrated RWA-breakdown error (calib/rwa_model.py);  both composed as depolarisers.
    v*   = argmin sigma_E^2  s.t.  d10 = 0, d20 = a2, |d30| <= max(LP-min |d30|, D30_FLOOR), |v| <= Vmax   (as E2E1/E2E2 with C2_ref -> a2)
Gradient: finite differences of the GGI pipeline on the state s = (a2, a3, a4, sigma, T, ln Gamma_1..4) (central, 19 cases in parallel);
ds/dCk by central differences of the policy over the group rows (1,0)..(4,0) at fixed a2 (as before); dJ/dQ = sum_m (dJ/dGamma_m) dGamma_m/dQ
(Gamma linear in Q; the cooling model is applied inside each case, so dJ/dGamma_m includes nbar_m); total dJ/da2 includes the policy
response (a3, a4, sigma move with a2).  build2(C, Q, spec) -> (values, [(name, G)], dF_dQ_code) with G = dFj/dC and dF_dQ = dFj/dQ_code.
"""
from __future__ import annotations
import os, sys, json, time, subprocess, hashlib, copy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2e_objective as E1                    # noqa: E402  (policy, sigma_E2, groups, paths)
import noise_models as NM                     # noqa: E402
FP, AO = E1.FP, E1.AO
I10, I20, I30, I40, ROWS, NPAD = E1.I10, E1.I20, E1.I30, E1.I40, E1.ROWS, E1.NPAD
BRIDGE2 = os.path.join(HERE, 'ggi_bridge2.py')
C2_REF = 9.7095e-05
T0 = 15.94085e-6
TAU_R = 1.5e-6
DRIVE_CAP = 2 * np.pi * 2e6
E2E3_DEFAULT = dict(zeta=1e-4, keep_null=True, refine=True, workers=19, fd_rel=0.10, fd_abs3=1e-7, fd_abs4=5e-10, fd_rel_sig=0.05,
                    fd_ck=1e-3, fd_rel_a2=0.02, fd_T=0.15e-6, fd_rel_gamma=0.2, kappa_c=100.0, gate_config=None, log_dir=None, tag='e2e3',
                    calib='heat_anchor.json', anchor='A', rwa=True, rwa_calib='amp_det', a2=C2_REF, T=T0, head_grads=False,
                    spectator='effective')
STATE = ('a2', 'a3', 'a4', 'sig', 'T', 'g1', 'g2', 'g3', 'g4')
E2E3_KEYS = ['r', 'ln_r', 'r0', 'p_se', 'r_rwa', 'r_se_marg', 'r_rwa_marg', 'r_pos', 'r_heat', 'r_dw', 'r_laser', 'r_spec', 'r_spec_loo', 'spectator', 'r_freq', 'tau_us', 'rho_raman', 'confinement', 'sigE_Vm', 'pos_rms_nm',
             'f1_MHz', 'f2_MHz', 'f3_MHz', 'f4_MHz', 'Gam1', 'Gam2', 'Gam3', 'Gam4', 'nbar1', 'nbar2', 'nbar3', 'nbar4', 'drive_rad_s', 'D_over_wg',
             'eta_g', 's_drive', 'a2', 'T_us', 'a3', 'a4', 'd30_min', 'policy_feasible', 'Fj_kr2', 'dJ_dlna2', 'dJ_dlnT', 'dJ_dlnG1', 'dJ_dlnG2', 'dJ_dlnG3',
             'dJ_dlnG4', 'trQ_code', 'Q11_code', 'Q22_code', 't_ggi', 'ggi_conv', 'v_e2e_OUT', 'v_e2e_IN', 'v_e2e_TOW', 'v_e2e_GND',
             'Ex_head_e2e', 'Ez_head_e2e', 'C2max_e2e', 'f_gate_MHz', 'Gam_gate', 'nbar_gate', 'gate_mode']


def noise_cfg(cfg):
    """noise dict for ggi_bridge2 from the calibration file and the anchor name ('A', 'Ax0.1', 'Ax10', 'Ax0.01')."""
    cal = NM.load_calib(cfg['calib'])
    if cal is None:
        raise FileNotFoundError('missing calibration ' + cfg['calib'])
    heat = dict(cal['heat'])
    heat['A_H'] = float(cal['anchors'][cfg['anchor']])
    return dict(heat=heat, cool=dict(cal['cool']), se=dict(cal['se']), rwa=dict(enabled=bool(cfg['rwa']), calib=cfg.get('rwa_calib', 'amp_det')))


def gate_mode_of(cfg):
    """(gate_mode_id, index into the GGI mode list) of the gate config the bridge uses (E2E4: the gate mode is a campaign option)."""
    g = json.load(open(cfg.get('gate_config') or os.path.join(E1.E2E_ROOT, 'ggi', 'data', 'gate_config.json')))
    return g['gate_mode_id'], list(g['mode_ids']).index(g['gate_mode_id'])


def run_gate_config(run_dir):
    """the run's own gate config (runs/<run>/gate_config*.json, E2E4+) or None (GGI default, axial_2) -- used by closure / certification."""
    import glob
    f = sorted(glob.glob(os.path.join(run_dir, 'gate_config*.json')))
    if len(f) > 1:
        raise RuntimeError(f'several gate configs in {run_dir}: {f}')
    return os.path.abspath(f[0]) if f else None


def base_case(a, Ck10, v, zeta, Q_si, T, noise):
    ez = (-np.asarray(Ck10, float) / NPAD).repeat(NPAD.astype(int)) * 1e6
    return dict(a_V_per_um=[float(x) for x in a], ez_V_per_m_per_V=ez.tolist(), V=E1.v11_of(v).tolist(), zeta=float(zeta),
                Q_si=np.asarray(Q_si, float).tolist(), T_eff_s=float(T), noise=noise, gamma_scale=[1.0] * 4)


def e2e7_extras(C, a, v, cfg):
    """E2E7 keys of a GGI bridge case (same constructions as the torch model, torchphys.model / objective3):
    tau_r_s (designable ramp), raman (fixed laser power: rho = min(rho_max, cap0 / (margin s D))), shared1 (rank-1 shared DC-noise source
    for trap-frequency + correlated position fluctuations, residual field noise as independent position covariance)."""
    out = {}
    if cfg.get('tau_r'):
        out['tau_r_s'] = float(cfg['tau_r'])
    if cfg.get('raman'):
        from torchphys import objective3 as O3
        out['raman'] = dict(O3.RAMAN_DEFAULT, **(cfg['raman'] if isinstance(cfg['raman'], dict) else {}))
    if (cfg.get('confinement') or 'none') == 'shared':
        import torch
        from torchphys import model as MD, policy as P
        Ct = torch.tensor(np.asarray(C, float), dtype=torch.float64)
        C11 = P.c11(Ct)
        Sig, Jf, Jz = MD.shared_sources(torch.tensor(np.asarray(a, float), dtype=torch.float64), torch.stack([C11[P.I10], C11[P.I20]]),
                                        P.v11_of(torch.tensor(np.asarray(v, float), dtype=torch.float64)), float(cfg['zeta']))
        s1 = MD.shared_rank1(Jf, Jz, Sig)
        out['shared1'] = {k: s1[k].detach().numpy().tolist() for k in ('Rf', 'Rz', 'Rz_res', 'Rf_res')}
        out['shared1']['order'] = int(cfg.get('ggi_conf_order', 3))
    return out


def stencil_cases(base, st, steps, a2_states):
    """nominal + central differences on s = (a2, a3, a4, sigma, T, ln Gamma_m).  a2 +- steps: a2_states (policy re-solved)."""
    cases = [dict(base, id='nom', masks='delta')]
    for k, i in (('a3', 2), ('a4', 3)):
        for s, nm in ((+1, 'p'), (-1, 'm')):
            aa = list(base['a_V_per_um']); aa[i] += s * steps[k]
            cases.append(dict(base, id=f'{k}{nm}', a_V_per_um=aa, masks='joint'))
    for s, nm in ((+1, 'p'), (-1, 'm')):
        cases.append(dict(base, id=f'sig{nm}', ez_V_per_m_per_V=(np.asarray(base['ez_V_per_m_per_V']) * (1 + s * steps['sig_rel'])).tolist(), masks='joint'))
        cases.append(dict(base, id=f'T{nm}', T_eff_s=base['T_eff_s'] + s * steps['T'], masks='joint'))
        aa = list(base['a_V_per_um']); aa[1] = base['a_V_per_um'][1] * (1 + s * steps['a2_rel'])
        cases.append(dict(base, id=f'a2{nm}', a_V_per_um=aa, masks='joint'))                 # partial at fixed (a3, a4, sigma)
        for m in range(4):
            gs = [1.0] * 4; gs[m] = 1 + s * steps['g_rel']
            cases.append(dict(base, id=f'g{m+1}{nm}', gamma_scale=gs, masks='joint'))
    return cases


def run_bridge2(cases, cfg, workdir):
    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    job = os.path.join(workdir, 'job.json'); out = os.path.join(workdir, 'out.json')
    cases = [dict(c, spectator=c.get('spectator', cfg.get('spectator', 'effective'))) for c in cases]      # E2E6: 'effective' | 'direct'
    json.dump(dict(cases=cases, gate_config=cfg.get('gate_config'), refine=bool(cfg.get('refine', True)), workers=int(cfg.get('workers', 19)),
                   work_root=os.path.join(os.environ.get('E2E_SCRATCH', '/tmp'), 'ggi_work')), open(job, 'w'))
    t0 = time.time()
    p = subprocess.run([E1.VENV_PY, BRIDGE2, job, out], capture_output=True, text=True, cwd=os.path.dirname(E1.VENV_PY))
    if p.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f'ggi_bridge2 failed ({p.returncode}): {p.stderr[-2000:]}')
    res = {r['id']: r for r in json.load(open(out))['results']}
    bad = [k for k, r in res.items() if not r.get('ok') and not r.get('infeasible')]
    if bad:
        raise RuntimeError('ggi_bridge2 case errors: ' + '; '.join(f"{k}: {res[k].get('error', '')[-600:]}" for k in bad))
    return res, time.time() - t0


def policy_state(Ck, a2, vmax, zeta, keep_null, v_start=None):
    return E1.state_of(Ck, a2, vmax, zeta, keep_null, v_start=v_start)


def _lp_head(obj, A_eq, A_ub, b_ub, bounds):
    """max |obj . d| (the smaller of the two signs) with ROW-NORMALISED constraints: the raw rows (C_(2,0) ~ 1e-5, C_(3,0) ~ 1e-8, cubic
    tolerance ~ 4e-8 at the null) made HiGHS report false infeasibility -> FP.ex/ez_head_lp returned a spurious 0 (10/01)."""
    from scipy.optimize import linprog
    Ae = np.atleast_2d(A_eq); ne = np.linalg.norm(Ae, axis=1); ne[ne == 0] = 1.0
    Ae = Ae / ne[:, None]
    Au, bu = None, None
    if A_ub is not None:
        Au = np.atleast_2d(A_ub); nu = np.linalg.norm(Au, axis=1); nu[nu == 0] = 1.0
        Au, bu = Au / nu[:, None], np.asarray(b_ub, float) / nu
    on = float(np.linalg.norm(obj)) or 1.0
    vals = []
    for sgn in (1.0, -1.0):
        r = linprog(-sgn * obj / on, A_ub=Au, b_ub=bu, A_eq=Ae, b_eq=np.zeros(len(Ae)), bounds=bounds, method='highs')
        vals.append(abs(float(obj @ r.x)) if r.success else 0.0)
    return min(vals)


def ez_head(Ck, v, Vmax, keep_null, d30_now):
    A_ub = b_ub = None
    if keep_null:
        t = FP._tol30(d30_now); A_ub, b_ub = np.array([Ck[I30], -Ck[I30]]), np.array([t, t])
    return _lp_head(Ck[I10], np.array([Ck[I20]]), A_ub, b_ub, list(zip(-Vmax - v, Vmax - v))) * 1e6


def ex_head(C11, v11, Vmax, keep_null, d30_now):
    H = FP.H
    null = [H.index_of(1, 0), H.index_of(1, -1)] + [H.index_of(2, m) for m in range(-2, 3)]
    i11, i30 = H.index_of(1, 1), H.index_of(3, 0)
    A_ub = b_ub = None
    if keep_null:
        t = FP._tol30(d30_now); A_ub, b_ub = np.array([C11[i30], -C11[i30]]), np.array([t, t])
    return _lp_head(C11[i11], C11[null], A_ub, b_ub, [(-Vmax - x, Vmax - x) for x in v11]) * 1e6


def _heads_at(C, a2, Vmax, zeta, keep_null):
    """(Ex_head, Ez_head) at the e2e bias for curvature a2 -- the same chain as heads() (policy without a start vector)."""
    C = np.asarray(C, float)
    Ck = AO.groups(C)
    st = policy_state(Ck, a2, Vmax, zeta, keep_null)
    v = np.clip(st['v'], -Vmax, Vmax)
    gnd = -C.sum(1); gnd[0] = 1.0 - C[0].sum()
    d30 = float(Ck[I30] @ v)
    return float(ex_head(np.column_stack([C, gnd]), E1.v11_of(v), Vmax, keep_null, d30)), float(ez_head(Ck, v, Vmax, keep_null, d30))


def head_rows():
    """multipole rows read by the bias policy (I10..I40) and the two head LPs ((1,m), (2,m), (3,0))."""
    H = FP.H
    return sorted(set([I10, I20, I30, I40] + [H.index_of(1, m) for m in (-1, 0, 1)] + [H.index_of(2, m) for m in range(-2, 3)]))


def head_grads(C, a2, Vmax, zeta, keep_null, rel=3e-3, rows=None):
    """E2E4b (10/01): dHx/dC, dHz/dC (V/m per unit C, 81 x 10 physical columns; the ground column follows as -sum) by central differences
    over the rows the policy and the head LPs read.  The heads are LP optima (piecewise linear in C): the local slope is what the
    linearised geometry rows need.  Feeds the 'Hx' / 'Hz' adjoint pseudo-objectives -> headroom rows in the RF and DC steps."""
    C = np.asarray(C, float)
    Gx, Gz = np.zeros_like(C), np.zeros_like(C)
    for n in (rows if rows is not None else head_rows()):
        h = rel * max(float(np.abs(C[n]).max()), 1e-30)
        for e in range(C.shape[1]):
            Cp, Cm = C.copy(), C.copy()
            Cp[n, e] += h; Cm[n, e] -= h
            xp, zp = _heads_at(Cp, a2, Vmax, zeta, keep_null)
            xm, zm = _heads_at(Cm, a2, Vmax, zeta, keep_null)
            Gx[n, e], Gz[n, e] = (xp - xm) / (2 * h), (zp - zm) / (2 * h)
    return Gx, Gz


def heads(C, a2, spec, cfg=None):
    """(Ex_head, Ez_head) in V/m: shim headroom left in the +-Vmax box at the fidelity-aware bias for curvature a2 (no GGI)."""
    cfg = dict(E2E3_DEFAULT, **(cfg or (spec.get('e2e') or {})))
    C = np.asarray(C, float)
    Ck = AO.groups(C)
    Vmax = float(spec.get('vmax', FP.VMAX))
    st = policy_state(Ck, a2, Vmax, float(cfg['zeta']), bool(cfg['keep_null']))
    v = np.clip(st['v'], -Vmax, Vmax)                      # SLSQP may sit 1e-9 outside the box -> infeasible head LP -> spurious 0
    gnd = -C.sum(1); gnd[0] = 1.0 - C[0].sum()
    C11 = np.column_stack([C, gnd])
    d30 = float(Ck[I30] @ v)
    return (float(ex_head(C11, E1.v11_of(v), Vmax, bool(cfg['keep_null']), d30)),
            float(ez_head(Ck, v, Vmax, bool(cfg['keep_null']), d30)), bool(st['info']['feasible']))


def a2_head_limit(C, spec, head_min, a2_lo, a2_hi, cfg=None, n=24):
    """largest a2 in [a2_lo, a2_hi] with both shim headrooms >= head_min at the e2e bias (bisection; headroom falls with a2)."""
    ok = lambda a: (lambda h: h[2] and min(h[0], h[1]) >= head_min)(heads(C, a, spec, cfg))
    if ok(a2_hi):
        return a2_hi
    if not ok(a2_lo):
        return a2_lo
    lo, hi = a2_lo, a2_hi
    for _ in range(n):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def t_cap(D, T, tau_r=TAU_R, cap=DRIVE_CAP):
    """drive-cap duration estimate from one evaluation (D ~ 1/(T - tau_r))."""
    return tau_r + (T - tau_r) * D / cap


def quick_r(C, Q_code, a2, T, spec, cfg_over=None, workdir=None, extra=None):
    """nominal r only (joint mask) at (a2, T) for a list of scalar candidates -- the model line search of the scalar block.
    extra: list of (a2, T) -> returns list of dicts (r, infeasible, D, ...) in the same order, evaluated in one bridge call."""
    cfg = dict(E2E3_DEFAULT, **(spec.get('e2e') or {}), **(cfg_over or {}))
    Ck = AO.groups(np.asarray(C, float))
    Vmax = float(spec.get('vmax', FP.VMAX))
    noise = noise_cfg(cfg)
    Q_si = NM.q_code_to_si(Q_code)
    pts = [(a2, T)] + list(extra or [])
    cases = []
    for k, (a2_, T_) in enumerate(pts):
        st = policy_state(Ck, a2_, Vmax, cfg['zeta'], cfg['keep_null'], v_start=spec.get('v_e2e_start'))
        c = base_case(st['a'], Ck[I10], st['v'], cfg['zeta'], Q_si, T_, noise)
        c.update(e2e7_extras(C, st['a'], st['v'], cfg))
        c.update(id=f'q{k}', masks='joint')
        cases.append((c, st))
    wd = workdir or os.path.join(os.environ.get('E2E_SCRATCH', '/tmp'), 'quick_r')
    res, t = run_bridge2([c for c, _ in cases], dict(cfg, workers=min(len(cases), int(cfg['workers']))), wd)
    out = []
    for k, (c, st) in enumerate(cases):
        rr = res[f'q{k}']
        hinge = FP.relu(1.0 - st['info']['C2max'] / pts[k][0])
        J = (np.log(rr['r']) + cfg['kappa_c'] * hinge ** 2) if rr.get('ok') else np.inf
        out.append(dict(a2=pts[k][0], T=pts[k][1], ok=bool(rr.get('ok')), infeasible=bool(rr.get('infeasible')), r=rr.get('r'), J=float(J),
                        D=rr.get('D'), feasible_policy=bool(st['info']['feasible']), t=t))
    return out


def build2(C, Q_code, spec, want_grad=True):
    """(values, [(name, G)], dF_dQ_code) -- E2E3 objective at the fidelity-aware bias for the design scalars spec['e2e']['a2'], ['T']."""
    cfg = dict(E2E3_DEFAULT, **(spec.get('e2e') or {}))
    C = np.asarray(C, float)
    Q_code = np.asarray(Q_code, float).reshape(4, 4)
    spec_fp = dict(spec); spec_fp.pop('e2e', None)
    if not want_grad:
        spec_fp['want_grad'] = False; spec_fp['want'] = []
    vals, objs = FP.build(C, spec_fp)                                                 # KR2 apparatus: floor rows + monitor values
    a2, T = float(cfg['a2']), float(cfg['T'])
    Vmax = float(spec.get('vmax', FP.VMAX))
    Ck = AO.groups(C)
    zeta, keep_null = float(cfg['zeta']), bool(cfg['keep_null'])
    st = policy_state(Ck, a2, Vmax, zeta, keep_null, v_start=spec.get('v_e2e_start'))
    a, v, sig = st['a'], st['v'], st['sig']
    noise = noise_cfg(cfg)
    Q_si = NM.q_code_to_si(Q_code)
    base = base_case(a, Ck[I10], v, zeta, Q_si, T, noise)
    base.update(e2e7_extras(C, a, v, cfg))
    steps = dict(a3=max(cfg['fd_rel'] * abs(a[2]), cfg['fd_abs3']), a4=max(cfg['fd_rel'] * abs(a[3]), cfg['fd_abs4']), sig_rel=cfg['fd_rel_sig'],
                 T=cfg['fd_T'], a2_rel=cfg['fd_rel_a2'], g_rel=cfg['fd_rel_gamma'])
    cases = stencil_cases(base, st, steps, None) if want_grad else [dict(base, id='nom', masks='delta')]
    n_eval = int(spec.get('n_eval', 0))
    wd = os.path.join(cfg['log_dir'] or os.path.join(E1.E2E_ROOT, 'runs', cfg['tag'], 'e2e_evals'),
                      f'eval_{n_eval:04d}_{hashlib.md5(C.tobytes() + Q_code.tobytes() + np.array([a2, T]).tobytes()).hexdigest()[:8]}')
    res, t_ggi = run_bridge2(cases, cfg, wd)
    nom = res['nom']
    C2max = float(st['info']['C2max'])
    hinge = FP.relu(1.0 - C2max / a2)
    kappa_c = float(cfg['kappa_c'])
    if not nom.get('ok'):                                                            # infeasible controls at the nominal point
        vals.update(Fj=-1e9, J_dc=1e9, J_dctot=1e9, J_rf=0.0, r=1.0, ln_r=0.0, e2e_infeasible=True, e2e_error=str(nom.get('error', ''))[-300:],
                    a2=a2, T_us=T * 1e6, all_met=False, v_axial=v.tolist())
        vals['met']['e2e'] = False
        return vals, [], None
    r = float(nom['r'])
    J = float(np.log(r)) + kappa_c * hinge ** 2
    dr = {k: (float(x) if x is not None else 0.0) for k, x in (nom.get('delta_r') or {}).items()}
    gnd = -C.sum(1); gnd[0] = 1.0 - C[0].sum()
    C11 = np.column_stack([C, gnd])
    d30_now = float(Ck[I30] @ v)
    vc = np.clip(v, -Vmax, Vmax)                          # see heads(): a 1e-9 box violation made the head LPs infeasible (0)
    Ex_head = ex_head(C11, E1.v11_of(vc), Vmax, keep_null, d30_now)
    Ez_head = ez_head(Ck, vc, Vmax, keep_null, d30_now)
    fr = np.asarray(nom['omega']) / (2 * np.pi * 1e6)
    gmode, gi = gate_mode_of(cfg)                                               # was 1 (axial_2) before E2E4
    vals.update(Fj_kr2=float(vals['Fj']), J_kr2_dc=float(vals['J_dc']), J_kr2_rf=float(vals['J_rf']), v_kr2=list(vals['v_axial']))
    vals.update(Fj=-J, J_dc=J, J_dctot=J, J_rf=0.0, J_shim=0.0, v_axial=v.tolist(), C2dc=float(a[1]), C3dc=float(a[2]), C4dc=float(a[3]),
                f_axial_MHz=AO.f_axial_mhz(float(a[1])), Ex_head_e2e=float(Ex_head), Ez_head_e2e=float(Ez_head), C2max_e2e=C2max,
                r=r, ln_r=float(np.log(r)), r0=float(nom['r0']), p_se=float(nom['p_se']), r_rwa=float(nom['r_rwa']),
                r_se_marg=float(nom['r_se_marg']), r_rwa_marg=float(nom['r_rwa_marg']),
                r_pos=dr.get('position_fluctuations', 0.0), r_heat=dr.get('heating', 0.0), r_dw=dr.get('debye_waller', 0.0),
                r_laser=dr.get('laser_phase_noise', 0.0), r_spec=dr.get('spectator_mode_coupling', 0.0),
                r_spec_loo=dr.get('loo_spectator_mode_coupling', 0.0), spectator=cfg.get('spectator', 'effective'),
                r_freq=dr.get('trap_frequency_fluctuations', 0.0), tau_us=float(nom.get('tau_r', 1.5e-6)) * 1e6, rho_raman=float(nom.get('rho_raman', 1.0)),
                confinement=cfg.get('confinement') or 'none', sigE_Vm=sig, pos_rms_nm=float(np.mean(nom['diag']['position_rms_nm'][1:3])),
                f1_MHz=fr[0], f2_MHz=fr[1], f3_MHz=fr[2], f4_MHz=fr[3],
                Gam1=nom['Gamma'][0], Gam2=nom['Gamma'][1], Gam3=nom['Gamma'][2], Gam4=nom['Gamma'][3],
                nbar1=nom['nbar'][0], nbar2=nom['nbar'][1], nbar3=nom['nbar'][2], nbar4=nom['nbar'][3],
                drive_rad_s=float(nom['D']), s_drive=float(nom.get('s_drive', 1.0)), D_over_wg=float(nom['D'] / nom['omega'][gi]), eta_g=float(nom['eta_g']), a2=a2, T_us=T * 1e6,
                T_cap_us=t_cap(float(nom['D']) * float(nom.get('s_drive', 1.0)), T) * 1e6, a3=float(a[2]), a4=float(a[3]), d30_min=float(st['info'].get('d30_min') or 0.0),
                policy_feasible=bool(st['info']['feasible']), trQ_code=float(np.trace(Q_code)), Q11_code=float(Q_code[0, 0]), Q22_code=float(Q_code[1, 1]),
                t_ggi=float(t_ggi), ggi_conv=str(nom.get('numerical_convergence')), e2e_infeasible=False,
                e2e_cfg={k: cfg[k] for k in ('zeta', 'keep_null', 'refine', 'anchor', 'rwa', 'calib')},
                v_e2e_OUT=float(v[0]), v_e2e_IN=float(v[1]), v_e2e_TOW=float(v[2]), v_e2e_GND=float(v[3]), ggi_diag=nom['diag'], ggi_controls=nom['controls'],
                Gamma=nom['Gamma'], nbar=nom['nbar'], v_modes=nom['v_modes'],
                f_gate_MHz=float(fr[gi]), Gam_gate=float(nom['Gamma'][gi]), nbar_gate=float(nom['nbar'][gi]), gate_mode=gmode)
    vals['all_met'] = False
    vals['met']['e2e'] = False
    if not want_grad:
        return vals, [], None
    # ---- dr/ds by central differences (one-sided where a stencil point is infeasible)
    def d_of(key, h):
        p_, m_ = res.get(key + 'p'), res.get(key + 'm')
        okp, okm = bool(p_ and p_.get('ok')), bool(m_ and m_.get('ok'))
        if okp and okm:
            return (p_['r'] - m_['r']) / (2 * h)
        if okp:
            return (p_['r'] - r) / h
        if okm:
            return (r - m_['r']) / h
        return 0.0
    g = dict(a3=d_of('a3', steps['a3']), a4=d_of('a4', steps['a4']), sig=d_of('sig', steps['sig_rel'] * sig), T=d_of('T', steps['T']),
             a2p=d_of('a2', steps['a2_rel'] * a2))
    gG = np.array([d_of(f'g{m+1}', steps['g_rel']) for m in range(4)])          # dr/dln Gamma_m (total, incl. nbar_m)
    # ---- policy chain: ds/dCk at fixed a2 (group rows) and the policy response to a2
    gJ = np.zeros((len(ROWS), 4))
    for ia, n in enumerate(ROWS):
        h = float(cfg['fd_ck']) * max(np.abs(Ck[n]).max(), 1e-30)
        for gg in range(4):
            Cp, Cm = Ck.copy(), Ck.copy()
            Cp[n, gg] += h; Cm[n, gg] -= h
            sp_ = policy_state(Cp, a2, Vmax, zeta, keep_null, v_start=v)
            sm_ = policy_state(Cm, a2, Vmax, zeta, keep_null, v_start=v)
            ds = dict(a3=(sp_['a'][2] - sm_['a'][2]) / (2 * h), a4=(sp_['a'][3] - sm_['a'][3]) / (2 * h), sig=(sp_['sig'] - sm_['sig']) / (2 * h))
            gJ[ia, gg] = sum(g[k] * ds[k] for k in ('a3', 'a4', 'sig')) / r
    ha2 = 1e-3 * a2
    sp_ = policy_state(Ck, a2 + ha2, Vmax, zeta, keep_null, v_start=v)
    sm_ = policy_state(Ck, a2 - ha2, Vmax, zeta, keep_null, v_start=v)
    da = dict(a3=(sp_['a'][2] - sm_['a'][2]) / (2 * ha2), a4=(sp_['a'][3] - sm_['a'][3]) / (2 * ha2), sig=(sp_['sig'] - sm_['sig']) / (2 * ha2))
    dr_da2 = g['a2p'] + sum(g[k] * da[k] for k in ('a3', 'a4', 'sig'))
    dJ_dlna2 = dr_da2 * a2 / r + (kappa_c * 2 * hinge * (C2max / a2) if hinge > 0 else 0.0)          # d hinge / d ln a2 = C2max / a2
    dJ_dlnT = g['T'] * T / r
    G = FP.to_phys_rows(ROWS, gJ)
    if hinge > 0:
        G_C2max = dict(objs).get('C2max')
        if G_C2max is not None:
            G = G + kappa_c * 2.0 * hinge * (-1.0 / a2) * np.asarray(G_C2max, float)
    # ---- dJ/dQ: Gamma_m = sum K_m Q_si -> dJ/dQ_si = sum_m (dr/dln Gamma_m / (r Gamma_m)) K_m ; code units by the chain factor
    Gam = np.asarray(nom['Gamma'], float)
    K = NM.heating_unit_coeffs(np.asarray(nom['v_modes'], float), np.asarray(nom['omega'], float), noise['heat'])
    dJ_dQsi = np.einsum('m,mlk->lk', gG / (r * np.maximum(Gam, 1e-300)), K)
    dJ_dQcode = dJ_dQsi * NM.dqsi_dqcode()
    vals.update(dr_da3=g['a3'], dr_da4=g['a4'], dr_dsig=g['sig'], dr_dT=g['T'], dr_da2_partial=g['a2p'], dr_da2=dr_da2, dJ_dlna2=float(dJ_dlna2),
                dJ_dlnT=float(dJ_dlnT), dJ_dlnG1=float(gG[0] / r), dJ_dlnG2=float(gG[1] / r), dJ_dlnG3=float(gG[2] / r), dJ_dlnG4=float(gG[3] / r),
                G_e2e_norm=float(np.abs(G).max()), dJ_dQcode=dJ_dQcode.tolist(), stencil_infeasible=[k for k, x in res.items() if x.get('infeasible')])
    out = [('Fj', -G)] + [(nm, Gk) for nm, Gk in objs if nm not in ('Fj', 'Jdc')]
    if cfg.get('head_grads', False):                                                 # E2E4b: headroom pseudo-objectives for the step rows
        Gx, Gz = head_grads(C, a2, Vmax, zeta, keep_null)
        out += [('Hx', Gx), ('Hz', Gz)]
        vals.update(Hx=float(Ex_head), Hz=float(Ez_head), Hx_grad_norm=float(np.abs(Gx).max()), Hz_grad_norm=float(np.abs(Gz).max()))
    json.dump(dict(values={k: vv for k, vv in vals.items() if not isinstance(vv, np.ndarray)}, gJ=gJ.tolist(), g=g, gG=gG.tolist(), steps=steps,
                   da2=da, dJ_dQcode=dJ_dQcode.tolist(), Q_code=Q_code.tolist(), a2=a2, T=T),
              open(os.path.join(wd, 'summary.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return vals, out, -dJ_dQcode
