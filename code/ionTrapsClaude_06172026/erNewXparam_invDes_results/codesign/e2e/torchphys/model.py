"""torchphys/model.py -- the full differentiable gate-infidelity chain of the e2e objective (replaces ggi_bridge2 + noise_models in
the optimisation loop; GGI stays the certification reference).  E2E5, 2026-10-02.

    out = gate_infidelity(a, ez11, V11, zeta, Q_si, T, noise, gate_cfg, core)
inputs are torch tensors (a: [a1..a4] V/um^k; ez11: Ez per volt of the 11 electrodes, V/m/V; V11: volts; Q_si: 4x4 SI; T: s);
noise = the calibration dict of e2e_objective2.noise_cfg (heat, cool, se, rwa); gate_cfg = the GGI gate_config dict.
Every output is a torch function of the inputs: one forward, one backward (autograd) -- no finite differences.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import gate as G
from . import trap as TR

RT, CT = G.RT, G.CT
_RWA = None


def _rwa():
    global _RWA
    if _RWA is None:
        _RWA = TR.RWA()
    return _RWA


def shared_sources(a, c_a, V11, zeta, md=None):
    """(Sig (2, 2) covariance of (da1, da2) from independent electrode voltage noise zeta |V_e|, Jf (M, 2), Jz (2, 2)) -- E2E7."""
    c_a = torch.as_tensor(c_a, dtype=RT)
    Sig = zeta ** 2 * (c_a * torch.as_tensor(V11, dtype=RT)[None, :] ** 2) @ c_a.T
    if md is None:
        md = TR.chain_modes(a)
    Jf, Jz = TR.chain_response(md, a)
    return Sig, Jf, Jz


def shared_rank1(Jf, Jz, Sig):
    """GGI-certifiable rank-1 form of the shared DC-noise sources: whitened (Cholesky) sources rotated onto the principal direction
    of the frequency response; xi1 (shared: frequency + correlated position responses), xi2 (residual position response; its
    frequency response Rf_res is the only part dropped).  Returns Rf (M,) Hz, Rz (2,) m, Rz_res (2,) m, Rf_res (M,) Hz."""
    Lc = torch.linalg.cholesky(Sig)
    Rf_w, Rz_w = Jf @ Lc, Jz @ Lc
    ev, V = torch.linalg.eigh(Rf_w.T @ Rf_w)                                                     # ascending
    v1, v2 = V[:, 1], V[:, 0]
    return dict(Rf=Rf_w @ v1, Rz=Rz_w @ v1, Rz_res=Rz_w @ v2, Rf_res=Rf_w @ v2)


def gate_infidelity(a, ez11, V11, zeta, Q_si, T, noise, gate_cfg, core, masks=None, scales=None, spectator='effective', exact_linear=True,
                    tau_r=None, raman=None, confinement=None):
    """scales: optional unit multipliers (torch scalars = 1) on the in-gate heating, the position-noise variance, the laser phase
    mean, the spectator proxy and the Debye-Waller residual series: d r / d scale at 1 = the linearised per-source budget (same backward).
    spectator: 'effective' (GGI effective route: only the gate mode driven, nominal spectator XX phase + the fixed proxy depolariser) or
    'direct' (E2E6: every mode driven by the common beat note -- GGI pino_semianalytic with 'spectator_mode_coupling' in the mask; the
    spectator open loops, their heating and their Debye-Waller cross terms are propagated, no proxy).  In 'direct' the 'spec' scale
    multiplies the spectator force amplitudes by sqrt(scale) (error ~ scale to first order; the phase miscalibration is 2nd order).
    exact_linear (direct only): the order-0 kernel Z(T) from the closed-form Appendix-A integrals (gate.linear_blocks) instead of RK4.
    E2E7 options (defaults reproduce E2E6):
      tau_r       ramp duration (s; tensor = design variable); default noise['se']['tau_r'].
      core        a GateCore, or a callable steps -> GateCore (steps sized to the fastest spectator oscillation, gate.adaptive_steps).
      raman       dict(rho_max, rho_min, margin): Raman detuning Delta = rho Delta0 at FIXED laser power (kappa = kappa0 / rho, drive
                  cap = cap0 / rho): p_SE decreases with rho, so rho = min(rho_max, cap0 / (margin s D)) (the largest detuning the power
                  allows); infeasible if that is below rho_min.
      confinement dict(c_a=(2, 11) per-volt a1/a2 of each electrode, order): quasi-static electrode voltage noise (zeta |V_e|) as TWO
                  shared sources (da1, da2; the a3/a4 noise directions carry < 1e-8 of the phase-weighted response variance) driving
                  BOTH the qubit positions (position_fluctuations) and the mode frequencies (trap_frequency_fluctuations), averaged by
                  the same tensor Gauss-Hermite rule as GGI (whitened sources, order^2 nodes); frozen controls; per node the exact
                  closed-form linear kernel, the order-1/2 residual series scaled with it (c_k(xi) = Z(xi) c_k / Z_nom).  Replaces the
                  independent uniform-Ez position average.  Scales 'pos' / 'freq' multiply the position / frequency responses by
                  sqrt(scale) (error ~ scale to first order)."""
    one = torch.ones((), dtype=RT)
    sc = {**dict(heat=one, pos=one, laser=one, spec=one, dw=one, freq=one), **(scales or {})}
    ids = list(gate_cfg['mode_ids'])
    gi = ids.index(gate_cfg['gate_mode_id'])
    if tau_r is None:
        tau_r = float(noise['se'].get('tau_r', gate_cfg['ramp_duration_s']))
    T = torch.as_tensor(T, dtype=RT)
    tau_r = torch.as_tensor(tau_r, dtype=RT)
    # ---- chain, modes, Lamb-Dicke factors
    md = TR.chain_modes(a)
    omega, zpf, z, K = md['omega'], md['zpf'], md['z'], md['K']
    f_hz = omega / (2 * math.pi)
    dk = torch.as_tensor([row[2] for row in gate_cfg['delta_k_ms_per_m']], dtype=RT)          # z components (qubit 1, 2)
    dkp = [row[2] for row in gate_cfg['delta_k_position_per_m']]
    eta = dk[:, None] * zpf[[1, 2], :]                                                       # (2, M)
    # ---- surface-noise heating and sideband-cooled occupations
    v = TR.mode_vectors(zpf, z)
    gamma = TR.heating_rates(Q_si, v, omega, noise['heat'])
    nbar, W = TR.thermal_occupation(omega, gamma, zpf, noise['cool'])
    # ---- controls (closed form)
    ctl = G.controls(f_hz, eta, gi, T, tau_r, gate_cfg.get('detuning_convention', 'mode_minus_beatnote'))
    D = ctl['drive']
    scales = torch.as_tensor(gate_cfg.get('ion_force_amplitude_scales', (1.0, 1.0)), dtype=RT)
    if spectator not in ('effective', 'direct'):
        raise ValueError(f'unknown spectator treatment {spectator!r}')
    direct = spectator == 'direct' and 'spectator_mode_coupling' in (set(masks) if masks is not None else {'spectator_mode_coupling'})
    onehot = torch.nn.functional.one_hot(torch.tensor(gi), len(ids)).to(RT)
    if direct:
        amp = onehot + (1.0 - onehot) * torch.sqrt(sc['spec'])                                  # all modes driven
    else:
        amp = onehot                                                                            # only the gate mode driven
    cpl = (D * eta * scales[:, None] * T * amp[None, :]).to(CT)
    detun = 2 * math.pi * ctl['det_hz'] * T
    use = set(masks) if masks is not None else {'debye_waller', 'heating', 'position_fluctuations', 'laser_phase_noise', 'spectator_mode_coupling',
                                                 'trap_frequency_fluctuations'}
    if callable(core):
        core = core(G.adaptive_steps(ctl['det_hz'].abs().max(), T, tau_r))
    heat_m = gamma * T * sc['heat'] if 'heating' in use else torch.zeros_like(gamma)
    if 'debye_waller' not in use:
        raise NotImplementedError('the GGI effective route always propagates the order-2 Debye-Waller residuals for the joint mask')
    Zx = None
    if direct and exact_linear:
        Zx = G.linear_blocks(D, eta * scales[:, None] * amp[None, :], ctl['det_hz'], nbar, heat_m / T, T, tau_r, range(len(ids)))
    exact_shared = (confinement is not None and bool(confinement.get('exact_nodes')) and direct and exact_linear
                    and bool({'position_fluctuations', 'trap_frequency_fluctuations'} & use))
    if exact_shared:                                                   # every node propagates its own full core: no nominal core needed
        Z, c1, c2 = Zx, torch.zeros_like(Zx), torch.zeros_like(Zx)
    else:
        Z, c1, c2 = core.blocks(cpl, detun, eta, nbar, heat_m, tau_r / T, gi, driven=list(range(len(ids))) if direct else None, Z_exact=Zx)
    lm = gate_cfg.get('laser_phase_mean_rad') or [0.0, 0.0]
    lc = gate_cfg.get('laser_phase_covariance_rad2') or [[0.0, 0.0], [0.0, 0.0]]
    if 'laser_phase_noise' not in use:
        lm, lc = [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]
    lm = torch.as_tensor(lm, dtype=RT) * sc['laser']; lc = torch.as_tensor(lc, dtype=RT) * sc['laser'] ** 2
    shared = None
    if confinement is not None and ({'position_fluctuations', 'trap_frequency_fluctuations'} & use):
        if not (direct and exact_linear):
            raise NotImplementedError('shared confinement noise is implemented for the direct-spectator route with the exact linear kernel')
        Sig, Jf, Jz = shared_sources(a, confinement['c_a'], V11, zeta, md)                     # (2,2) cov of (da1, da2); responses
        on_f = 1.0 if 'trap_frequency_fluctuations' in use else 0.0
        on_z = 1.0 if 'position_fluctuations' in use else 0.0
        order = int(confinement.get('order', 5))
        r_, w_ = np.polynomial.hermite.hermgauss(order)
        dkz = torch.as_tensor(dkp, dtype=RT)
        rank = int(confinement.get('rank', 1))
        if rank == 2:                                                                           # both whitened sources at the nodes
            Lc = torch.linalg.cholesky(Sig)
            Rf, Rz = (Jf @ Lc) * torch.sqrt(sc['freq']) * on_f, (Jz @ Lc) * torch.sqrt(sc['pos']) * on_z
            nodes = torch.as_tensor([[math.sqrt(2) * r_[i], math.sqrt(2) * r_[j]] for i in range(order) for j in range(order)], dtype=RT)
            wts = torch.as_tensor([w_[i] * w_[j] / math.pi for i in range(order) for j in range(order)], dtype=RT)
            cov_extra = torch.zeros(2, 2, dtype=RT)
            Rf_res = torch.zeros(Jf.shape[0], dtype=RT)
        else:
            # rank 1 (the GGI-certifiable form): whitened sources rotated onto the principal direction of the frequency response
            # (top eigenvector of Rf_w^T Rf_w): xi1 carries the frequency noise + its correlated position part (shared, at the nodes);
            # xi2 (orthogonal, still unit variance) moves the qubits -> independent residual Gaussian phase; its frequency response
            # (sqrt of the 2nd eigenvalue, Rf_res, reported) is the only thing dropped
            s1 = shared_rank1(Jf, Jz, Sig)
            Rf = s1['Rf'][:, None] * torch.sqrt(sc['freq']) * on_f
            Rz = s1['Rz'][:, None] * torch.sqrt(sc['pos']) * on_z
            Rz_res = s1['Rz_res'] * torch.sqrt(sc['pos']) * on_z
            Rf_res = s1['Rf_res']
            ph = dkz * Rz_res
            cov_extra = torch.outer(ph, ph)
            nodes = torch.as_tensor([[math.sqrt(2) * x] for x in r_], dtype=RT)
            wts = torch.as_tensor(w_ / math.sqrt(math.pi), dtype=RT)
        sign = 1.0 if gate_cfg.get('detuning_convention', 'mode_minus_beatnote') == 'beatnote_minus_mode' else -1.0
        det_n = sign * (ctl['beatnote'] - (f_hz[None, :] + nodes @ Rf.T))                        # (nodes, M), frozen beat note
        drv = eta * scales[:, None] * amp[None, :]
        Zn = G.linear_blocks_b(D, drv, det_n, nbar, heat_m / T, T, tau_r)                       # (nodes, 4)
        I = (sc['dw'] * c1 + sc['dw'] ** 2 * c2) / Z                                            # residual series per unit Z
        Cs = 0
        for k in range(nodes.shape[0]):
            if confinement.get('exact_nodes'):                                                  # validation: full DW core per node
                Zk, c1k, c2k = core.blocks(cpl, 2 * math.pi * det_n[k] * T, eta, nbar, heat_m, tau_r / T, gi,
                                           driven=list(range(len(ids))), Z_exact=Zn[k])
                Ck_ = G.channel_from_kernel(G.kernel_from_blocks(Zk + sc['dw'] * c1k + sc['dw'] ** 2 * c2k))
            else:
                Ck_ = G.channel_from_kernel(G.kernel_from_blocks(Zn[k] * (1 + I)))
            if confinement.get('exact_nodes'):
                Cs = Cs + wts[k] * G.gaussian_phase_average(Ck_, dkz * (Rz @ nodes[k]), torch.zeros(2, 2, dtype=RT))
                continue
            Cs = Cs + wts[k] * G.gaussian_phase_average(Ck_, dkz * (Rz @ nodes[k]), torch.zeros(2, 2, dtype=RT))
        C = Cs
        shared = dict(Sig=Sig, Rf=Rf, Rz=Rz, rank=rank, cov_extra=cov_extra, Rf_res=Rf_res, Jf=Jf, Jz=Jz,
                      sigma_f_gate_Hz=torch.sqrt((Rf[gi] ** 2).sum()), sigma_z_m=torch.sqrt((Rz ** 2).sum(1) + torch.diag(cov_extra) / dkz ** 2))
    else:
        C = G.channel_from_kernel(G.kernel_from_blocks(Z + sc['dw'] * c1 + sc['dw'] ** 2 * c2))
    phi_spec = sum(ctl['pair_phases'][n] for n in range(len(ids)) if n != gi)
    if not direct:
        C = G.compose(G.xx_phase_unitary_channel(phi_spec), C)
    else:
        # attribution only: the sqrt(spec) force scale also rescales the spectator XX phase (s * phi_spec); undo that first-order phase
        # change so d r / d spec is the spectator error alone (identity at spec = 1: the value and every other gradient are unchanged)
        C = G.compose(G.xx_phase_unitary_channel((1.0 - sc['spec']) * phi_spec), C)
    # ---- quasi-static position noise (uniform Ez from the electrode voltage noise) and laser phase
    sigE2 = zeta ** 2 * torch.sum((V11 * ez11) ** 2)
    sigE2_g = sigE2 * sc['pos']
    indep_pos = 'position_fluctuations' in use and shared is None                               # shared route: positions are in the nodes
    mean, cov, pos_cov = TR.qubit_phase_stats(K, sigE2_g if indep_pos else 0.0 * sigE2, dkp, lm, lc)
    if shared is not None:
        cov = cov + shared['cov_extra']                                                         # rank-1 route: residual field noise
    C = G.gaussian_phase_average(C, mean, cov)
    C = G.xx_to_zz(C)
    es = gate_cfg.get('effective_spectator')
    p_spec = torch.as_tensor(4.0 * es['average_infidelity'] / 3.0 if (es and 'spectator_mode_coupling' in use and spectator == 'effective') else 0.0, dtype=RT)
    C = G.compose(G.depolarizer(p_spec * sc['spec']), C)
    r0 = G.average_infidelity(C)
    # ---- RWA breakdown, physical drive, spontaneous emission, composition
    eta_g = torch.sqrt(torch.mean(eta[:, gi] ** 2))
    rw = _rwa()
    cal = noise['rwa'].get('calib', 'amp_det')
    # the RWA table is calibrated at tau_r = 1.5 us only (calib/RWA_CALIB.md): evaluated at the calibration ramp for every tau_r
    # (E2E7 limitation, documented: r_rwa ~ 1e-7..1e-6 in the long-gate / small D/omega_g regime of the designs)
    tau_cal = float(rw.tb.get('tau_r', 1.5e-6))
    r_rwa = rw.error(D, omega[gi], T, tau_cal, eta_g, nbar[gi], G.magnus_area, calib=cal) if noise['rwa'].get('enabled', True) else 0.0 * r0
    s_drive = rw.drive_scale(D, omega[gi], T, calib=cal) if noise['rwa'].get('enabled', True) else torch.ones((), dtype=RT)
    cap = float(gate_cfg['drive_cap_rad_s'])
    rho = torch.ones((), dtype=RT)
    if raman is not None:
        rho = torch.clamp(cap / (float(raman.get('margin', 1.05)) * s_drive * D), max=float(raman.get('rho_max', 10.0)))
        infeasible = bool(float(rho) < float(raman.get('rho_min', 0.5)))
    else:
        infeasible = bool(float(s_drive * D) > cap)
    p_se = noise['se']['kappa'] / rho * s_drive * D * (T - tau_r)
    r, p_tot = TR.compose(r0, p_se, r_rwa)
    return dict(r=r, r0=r0, p_se=p_se, r_rwa=r_rwa, s_drive=s_drive, D=D, omega=omega, f_hz=f_hz, gamma=gamma, nbar=nbar, W=W,
                eta=eta, eta_g=eta_g, zpf=zpf, z=z, K=K, v_modes=v, sigE=torch.sqrt(sigE2), pos_cov=pos_cov, phase_mean=mean,
                phase_cov=cov, controls=ctl, gi=gi, infeasible=infeasible, D_over_wg=D / omega[gi], p_tot=p_tot, spectator=spectator, Z=Z, c1=c1, c2=c2,
                tau_r=tau_r, rho=rho, kappa_eff=noise['se']['kappa'] / rho, shared=shared, md=md, core_steps=core.steps)
