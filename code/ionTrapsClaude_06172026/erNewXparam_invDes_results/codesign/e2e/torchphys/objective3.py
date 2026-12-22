"""torchphys/objective3.py -- build3: the E2E3/E2E4 end-to-end objective as ONE torch forward + ONE torch backward (E2E5, 2026-10-02).

    vals, objs, dF_dQ_code = build3(C, Q_code, spec, want_grad=True)

Same contract as e2e_objective2.build2 (values dict with the E2E3 keys, [(name, dF/dC (81 x 10))], dF/dQ_code), but:
  * the gate channel is the torch port of GGI (torchphys.gate / model) -- no GGI process, no 19-case FD stencil;
  * the bias policy, C2max, Ez11, Ex, the e2e shim headroom Hx/Hz are torch functions of C (implicit KKT / LP duals);
  * J = ln r + kappa_c hinge^2 is differentiated ONCE (torch.autograd.grad over C, Q, a2, T and the source multipliers);
    the constraint rows (no gate physics) are differentiated through their own small graphs;
  * the KR2 FP.build objective (whose inner SLSQP uses finite-difference Jacobians) is not called.
Per-source budget: linearised attribution from the same backward (exact masked budgets only at certification).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import e2e_objective2 as O2                                                    # noqa: E402  (noise_cfg, defaults, C2_REF, TAU_R, DRIVE_CAP)
import noise_models as NM                                                      # noqa: E402
from . import gate as G                                                        # noqa: E402
from . import model as MD                                                      # noqa: E402
from . import policy as P                                                      # noqa: E402
from . import trap as TR                                                        # noqa: E402

RT = torch.float64
_CORE = {}
COUNTERS = dict(gate_forward=0, gate_backward=0)
KAPPA2 = 3963.3272976060134           # C22 = KAPPA2 * c22 (pkg/co_objective.KAPPA[2])
RF_DEFAULT = dict(Omega=2 * math.pi * 51.6e6, V_max=160.0, q_max=0.4, zz_margin=1.2)     # Nature-paper experiment (user 10/04)
RAMAN_DEFAULT = dict(rho_max=10.0, rho_min=0.5, margin=1.05)                              # fixed laser power = GGI reference (user 10/04)
DIRECT_STEPS = (80, 320, 80)        # RK4 grid of the all-modes-driven core (set by the GGI convergence test, torch_validation/test_direct_spectator.py)


def core(steps=(40, 160, 40)):
    if steps not in _CORE:
        _CORE[steps] = G.GateCore(4, steps=steps)
    return _CORE[steps]


def _gate_cfg(cfg):
    return json.load(open(cfg.get('gate_config') or os.path.join(O2.E1.E2E_ROOT, 'ggi', 'data', 'gate_config.json')))


def build3(C, Q_code, spec, want_grad=True, steps=None):
    t0 = time.time()
    cfg = dict(O2.E2E3_DEFAULT, **(spec.get('e2e') or {}))
    spectator = cfg.get('spectator', 'effective')
    if steps is None:
        steps = None if cfg.get('core_steps') == 'adaptive' else tuple(cfg.get('core_steps') or (DIRECT_STEPS if spectator == 'direct' else (40, 160, 40)))
    noise = O2.noise_cfg(cfg)
    gcfg = _gate_cfg(cfg)
    gmode = gcfg['gate_mode_id']
    Vmax = float(spec.get('vmax', 12.0))
    zeta, keep_null, kappa_c = float(cfg['zeta']), bool(cfg['keep_null']), float(cfg['kappa_c'])
    a2v, Tv = float(cfg['a2']), float(cfg['T'])
    tauv = float(cfg.get('tau_r') or noise['se'].get('tau_r', gcfg['ramp_duration_s']))                 # E2E7: designable ramp
    raman = cfg.get('raman')
    raman = (dict(RAMAN_DEFAULT, **raman) if isinstance(raman, dict) else dict(RAMAN_DEFAULT)) if raman else None
    rfc = dict(RF_DEFAULT, **(cfg.get('rf') or {}))
    confine = cfg.get('confinement') or 'none'
    adaptive = cfg.get('core_steps') == 'adaptive'
    if adaptive:
        steps = None
    Ct = torch.tensor(np.asarray(C, float), dtype=RT, requires_grad=want_grad)
    Qt = torch.tensor(np.asarray(Q_code, float).reshape(4, 4), dtype=RT, requires_grad=want_grad)
    a2t = torch.tensor(a2v, dtype=RT, requires_grad=want_grad)
    Tt = torch.tensor(Tv, dtype=RT, requires_grad=want_grad)
    taut = torch.tensor(tauv, dtype=RT, requires_grad=want_grad)
    sc = {k: torch.tensor(1.0, dtype=RT, requires_grad=want_grad) for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')}
    # ---- policy, axial potential, electrode noise
    Ck = P.groups(Ct)
    pol = P.policy(Ck, a2t, Vmax, zeta, keep_null)
    v = pol['v']
    a = torch.stack([Ck[P.I10] @ v, Ck[P.I20] @ v, Ck[P.I30] @ v, Ck[P.I40] @ v])
    ez11 = (-Ck[P.I10] / P.NPAD).repeat_interleave(P.NPAD.long()) * 1e6
    V11 = P.v11_of(v)
    Q_si = Qt * torch.as_tensor(NM.dqsi_dqcode(), dtype=RT)
    # ---- gate physics: ONE forward
    COUNTERS['gate_forward'] += 1
    conf = None
    if confine == 'shared':
        C11 = P.c11(Ct)
        conf = dict(c_a=torch.stack([C11[P.I10], C11[P.I20]]), order=int(cfg.get('conf_order', 5)), rank=int(cfg.get('conf_rank', 1)),
                    exact_nodes=bool(cfg.get('conf_exact_nodes', False)))
    out = MD.gate_infidelity(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core if steps is None else core(steps), scales=sc,
                             spectator=spectator, tau_r=taut, raman=raman, confinement=conf)
    steps = tuple(out['core_steps'])
    r = out['r']
    C2m = pol['C2max']
    hinge = torch.relu(1.0 - C2m / a2t)
    J = torch.log(r) + kappa_c * hinge ** 2
    # ---- constraint quantities (no gate physics)
    rf = P.rf_coeffs(Ct)
    Ex = P.ex_sym(Ct, Vmax)
    Ez11 = P.ez11(Ck, Vmax)
    d30 = Ck[P.I30] @ v
    Hz = P.ez_head(Ck, v, Vmax, keep_null, d30)
    Hx = P.ex_head(P.c11(Ct), P.v11_of(v), Vmax, keep_null, d30)
    # ---- E2E7: RF amplitude / radial frequency as a feasibility variable: V_rf* = min(V_max, V at q_Ba = q_max) (the radial confinement
    #      only enters constraints); the linear chain must survive at V_rf* / zz_margin (zigzag eigenvalue >= 0, in MHz^2)
    c22 = rf['C22'].abs() / KAPPA2
    Om = float(rfc['Omega'])
    V_q = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)
    V_star = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), V_q)
    lam_m = TR.zigzag_lambda(out['z'], a, c22, V_star / float(rfc['zz_margin']), Om)
    ZZ = lam_m / (2 * math.pi * 1e6) ** 2
    lam_s = TR.zigzag_lambda(out['z'], a, c22, V_star, Om)
    t_fwd = time.time() - t0
    gi, om = out['gi'], out['omega'].detach().numpy()
    fr = om / (2 * math.pi * 1e6)
    gam = out['gamma'].detach().numpy(); nb = out['nbar'].detach().numpy()
    r0, p_se, r_rwa = float(out['r0']), float(out['p_se']), float(out['r_rwa'])
    comp = lambda r0_, pse_, rr_: NM.compose(r0_, pse_, rr_)[0]
    vals = dict(r=float(r), ln_r=float(torch.log(r)), r0=r0, p_se=p_se, r_rwa=r_rwa,
                r_se_marg=comp(r0, p_se, r_rwa) - comp(r0, 0.0, r_rwa), r_rwa_marg=comp(r0, p_se, r_rwa) - comp(r0, p_se, 0.0),
                sigE_Vm=float(out['sigE']), pos_rms_nm=float(np.sqrt(np.mean(np.diag(out['pos_cov'].detach().numpy())[1:3]))) * 1e9,
                f1_MHz=fr[0], f2_MHz=fr[1], f3_MHz=fr[2], f4_MHz=fr[3], Gam1=gam[0], Gam2=gam[1], Gam3=gam[2], Gam4=gam[3],
                nbar1=nb[0], nbar2=nb[1], nbar3=nb[2], nbar4=nb[3], drive_rad_s=float(out['D']), s_drive=float(out['s_drive']),
                D_over_wg=float(out['D_over_wg']), eta_g=float(out['eta_g']), a2=a2v, T_us=Tv * 1e6,
                T_cap_us=O2.t_cap(float(out['D']) * float(out['s_drive']), Tv) * 1e6, a3=float(a[2]), a4=float(a[3]),
                d30_min=float(pol['d30_min']) if pol['d30_min'] is not None else 0.0, policy_feasible=pol['feasible'],
                trQ_code=float(np.trace(np.asarray(Q_code, float).reshape(4, 4))), Q11_code=float(np.asarray(Q_code).reshape(4, 4)[0, 0]),
                Q22_code=float(np.asarray(Q_code).reshape(4, 4)[1, 1]), v_e2e_OUT=float(v[0]), v_e2e_IN=float(v[1]), v_e2e_TOW=float(v[2]),
                v_e2e_GND=float(v[3]), Ex_head_e2e=float(Hx), Ez_head_e2e=float(Hz), C2max_e2e=float(C2m), Hx=float(Hx), Hz=float(Hz),
                f_gate_MHz=float(fr[gi]), Gam_gate=float(gam[gi]), nbar_gate=float(nb[gi]), gate_mode=gmode,
                C22=float(rf['C22']), C32=float(rf['C32']), C42=float(rf['C42']), C2dc=float(a[1]), C2dc_max=float(C2m), C3dc=float(a[2]),
                C4dc=float(a[3]), Ex=float(Ex), Ez=float(Ez11), Ez11=float(Ez11), f_axial_MHz=float(fr[0]), v_axial=v.detach().numpy().tolist(),
                Fj=-float(J), J_dc=float(J), J_dctot=float(J), J_rf=0.0, J_shim=0.0, all_met=False, item1_met=False,
                met=dict(e2e=False), e2e_infeasible=bool(out['infeasible']), policy_active=pol['active'], engine='torch', t_obj_fwd=t_fwd,
                Gamma=gam.tolist(), nbar=nb.tolist(), v_modes=out['v_modes'].detach().numpy().tolist(), spectator=spectator, core_steps=list(steps),
                tau_us=tauv * 1e6, rho_raman=float(out['rho']), kappa_eff=float(out['kappa_eff']), raman=bool(raman), confinement=confine,
                ZZ=float(ZZ), V_rf_star=float(V_star), q_Ba_star=float(TR.mathieu_q(V_star, c22, Om, TR.MASS_U[0])),
                f_zz_MHz=float(torch.sign(lam_s) * torch.sqrt(lam_s.abs())) / (2 * math.pi * 1e6),
                f_rad_Yb_MHz=float(V_star * math.sqrt(2 * 3 * TR.QE ** 2 * 1e24 / (4 * (TR.MASS_U[1] * TR.AMU) ** 2 * Om ** 2)) * c22) / (2 * math.pi * 1e6))
    if out['shared'] is not None:
        vals.update(sigma_f_gate_Hz=float(out['shared']['sigma_f_gate_Hz']), sigma_z_qubit_nm=(out['shared']['sigma_z_m'].detach().numpy() * 1e9).tolist(),
                    conf_rank=out['shared']['rank'], sigma_f_res_gate_Hz=float(out['shared']['Rf_res'][gi].abs()))
    if raman:
        vals['T_cap_us'] = O2.t_cap(float(out['D']) * float(out['s_drive']), Tv, tau_r=tauv, cap=float(gcfg['drive_cap_rad_s']) / raman['rho_min']) * 1e6
    if out['infeasible']:
        vals['e2e_error'] = ('the laser power cannot reach the drive even at rho_min' if raman else 'physical drive s D above the drive cap')
    if not want_grad:
        vals['t_obj'] = time.time() - t0
        return vals, [], None
    # ---- ONE backward through the gate physics
    t1 = time.time()
    COUNTERS['gate_backward'] += 1
    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')]
    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)
    zero = lambda x, ref: torch.zeros_like(ref) if x is None else x
    gC, gQ, ga2, gT, gtau = zero(gC, Ct), zero(gQ, Qt), zero(ga2, a2t), zero(gT, Tt), zero(gtau, taut)
    rv = float(r)
    vals.update(r_heat=rv * float(zero(gh, sc['heat'])), r_pos=rv * float(zero(gp, sc['pos'])), r_laser=0.5 * rv * float(zero(gl, sc['laser'])),
                r_spec=rv * float(zero(gs, sc['spec'])), r_dw=rv * float(zero(gd, sc['dw'])), r_freq=rv * float(zero(gf, sc['freq'])),
                budget='linearised (d r / d source scale)', dJ_dlna2=float(ga2) * a2v, dJ_dlnT=float(gT) * Tv, dJ_dlntau=float(gtau) * tauv)
    # ---- constraint rows: their own (cheap, physics-free) graphs; also d/da2 of the heads for the scalar block
    objs = [('Fj', -gC.detach().numpy())]
    for nm, f in (('C22', rf['C22']), ('C32', rf['C32']), ('C42', rf['C42']), ('C2max', C2m), ('Ex', Ex), ('Ez11', Ez11), ('Hx', Hx), ('Hz', Hz),
                  ('ZZ', ZZ)):
        g_, ga_ = torch.autograd.grad(f, (Ct, a2t), retain_graph=True, allow_unused=True)
        objs.append((nm, (torch.zeros_like(Ct) if g_ is None else g_).detach().numpy()))
        if nm in ('Hx', 'Hz', 'ZZ'):
            vals[f'd{nm}_da2'] = 0.0 if ga_ is None else float(ga_)
    vals['t_obj'] = time.time() - t0
    vals['t_obj_bwd'] = time.time() - t1
    vals['G_e2e_norm'] = float(gC.abs().max())
    return vals, objs, -gQ.detach().numpy()


def zz_at(C, a2, spec):
    """E2E7: the zigzag constraint value ZZ (MHz^2 at V_rf* / zz_margin), V_rf*, q_Ba and C22 at design scalar a2 for a coefficient
    matrix C (e.g. translated to a proposed ion height) -- no gate physics, no gradient (scalar-block feasibility check)."""
    cfg = dict(O2.E2E3_DEFAULT, **(spec.get('e2e') or {}))
    rfc = dict(RF_DEFAULT, **(cfg.get('rf') or {}))
    with torch.no_grad():
        Ct = torch.tensor(np.asarray(C, float), dtype=RT)
        Ck = P.groups(Ct)
        pol = P.policy(Ck, torch.tensor(float(a2), dtype=RT), float(spec.get('vmax', 12.0)), float(cfg['zeta']), bool(cfg['keep_null']))
        v = pol['v']
        a = torch.stack([Ck[P.I10] @ v, Ck[P.I20] @ v, Ck[P.I30] @ v, Ck[P.I40] @ v])
        md = TR.chain_modes(a)
        c22 = P.rf_coeffs(Ct)['C22'].abs() / KAPPA2
        Om = float(rfc['Omega'])
        V_q = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)
        V_star = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), V_q)
        lam = TR.zigzag_lambda(md['z'], a, c22, V_star / float(rfc['zz_margin']), Om)
    return dict(ZZ=float(lam / (2 * math.pi * 1e6) ** 2), V_rf_star=float(V_star), C22=float(P.rf_coeffs(Ct)['C22']), feasible=bool(pol['feasible']))
