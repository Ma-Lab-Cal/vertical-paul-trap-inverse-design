"""objective_lin.py -- E2E10 objective: LINEAR ADDITIVE infidelity with the full anharmonic trap (2026-10-08, user request).

    r_lin = r_spec + sum_c r_c + r_SE + r_RWA,        J = ln r_lin + kappa_c hinge^2        (floors / rows / scalars as E2E8)

  r_spec   coherent spectator error: the MS gate as driven (the beat note acts on all four axial modes), no noise
  r_c      noise channel c alone ON TOP OF the driven gate: r_c = r(driven gate + c) - r_spec, c in
             pos    qubit-position (laser-phase) noise: the qubits' axial displacement covariance from TWO independent quasi-static
                    sources, the electrode-voltage noise (zeta |V_e|) and the stray field (v3, 10/09, user: one term per mechanism):
                    C_z = C_z^V + sigma_s^2 Z Z^T, Z = d z_qubits / d E from the 3-D equilibrium (trap3d); split reported
             laser  fixed laser-phase offset
             freq   trap-frequency noise from the same electrode-voltage noise (curvature + field through the residual cubic)
             heat   in-gate heating of all four axial modes (surface-noise tensor Q, heating anchor), INCLUDING the Debye-Waller
                    penalty of the heating-induced occupation: r_heat = r(gate + heating + DW) - r(gate + DW)  (v2, 10/09)
             dw     Debye-Waller (thermal occupations reduce the coupling: order-2 residual series)
             kerr   thermal Kerr frequency jitter (cross-Kerr of all 12 modes; trap3d: Coulomb + DC + exact RF pseudopotential)
             stray  quasi-static stray field (sigma per Cartesian component) in the ANHARMONIC well: axial-frequency jitter through
                    the 3-D displaced equilibrium (trap3d; the same field's laser-phase effect is in r_pos since v3; in v2 it was
                    a diagnostic only -- cfg pos_stray=False reproduces v2)
  r_SE     3/4 p_SE (Raman spontaneous emission, depolarising)            r_RWA   the calibrated RWA-breakdown error
Frequency channels: quasi-static Gaussian jitter of the axial-mode frequencies with covariance C_f (Hz^2); the gate integration
averages the channel over a single Gauss-Hermite source aligned with the gate mode (Rf = C_f[:, g] / sqrt(C_f[g, g]): the gate-mode
variance exactly).  In a channel-alone run there is no Debye-Waller residual, so the cheap node path is exact (no exact-node cores).
Cross terms r_joint - r_lin (r_joint: every source on, one channel) are reported, not optimised.

The frozen torchphys.objective3.build3 / model.gate_infidelity are copied with asserted source replacements (runtime only).
Configuration (spec['e2e'] or the module defaults set by the driver): kerr = dict(nbar_radial=0.05), stray_sigma (V/m), anchor
(heating: 'A' = 100 /s, 'Ax10' = 1000 /s at the seed's gate mode).
"""
from __future__ import annotations

import inspect
import math
import os
import sys
import textwrap
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import trap3d as T3D                                                             # noqa: E402
from torchphys import objective3 as O3                                           # noqa: E402
from torchphys import model as MD                                                # noqa: E402
from torchphys import trap as TR                                                 # noqa: E402

RT = torch.float64
DEFAULTS = dict(kerr=dict(nbar_radial=0.05), stray_sigma=0.05, pos_stray=True, version=4, electrode_noise=1e-9)
CHANNELS = ('pos', 'laser', 'freq', 'heat', 'dw', 'kerr', 'stray')
VERSIONS = {True: 'E2E10 v3 (r_pos = voltage + stray displacement; heat incl. DW)', False: 'E2E10 v2 (heat incl. DW interplay)',
            4: 'E2E11 v4 (v3 + voltage/stray noise to a4 + stray gradients + electrode heating + two-phonon sidebands in r_spec)'}


def stray_position(model, R=None):
    """Z = d z_qubits / d E (2 x 3, m per V/m): the static displacement of the two qubits (ions 1, 2) under a uniform field, from the
    3-D equilibrium (H^-1 q per Cartesian component; differentiable: the equilibrium's last Newton steps are on the tape)."""
    R = model.equilibrium() if R is None else R
    _, H = model.grad_hess(R)
    F = torch.zeros(3 * model.N, 3, dtype=RT)
    for c in range(3):
        F[c::3, c] = T3D.QE
    dR = torch.linalg.solve(H, F)
    return dR[[3 * 1 + 2, 3 * 2 + 2], :]


def electrode_heating(v, c_el, S_V):
    """v4: heating rates (1/s) of the axial modes from independent white technical noise S_V (V^2/Hz) on every electrode,
    Gamma_m = e^2/(2 hbar^2) S_V sum_e (sum_l v_ml c_le)^2;  v (modes x 4) in m^l, c_el (4 x electrodes) in V/m^l per V."""
    return TR.QE ** 2 / (2 * TR.HBAR ** 2) * S_V * ((v @ c_el) ** 2).sum(1)


def chain_response4(md, a, qubits=(1, 2)):
    """v4: d(mode frequencies [Hz], qubit z [m]) / d(a1..a4) -- torchphys.trap.chain_response without the truncation to (a1, a2)."""
    graph = bool(a.requires_grad) and torch.is_grad_enabled()
    with torch.enable_grad():
        if not graph:
            a = a.detach().clone().requires_grad_(True)
            md = TR.chain_modes(a)
        f = md['omega'] / (2 * math.pi)
        zq = md['z'][list(qubits)]
        rows = []
        for y in list(f) + list(zq):
            g = torch.autograd.grad(y, a, retain_graph=True, create_graph=graph, allow_unused=True)[0]
            rows.append(torch.zeros(4, dtype=RT) if g is None else g)
        J = torch.stack(rows)
        if not graph:
            J = J.detach()
    return J[:f.shape[0]], J[f.shape[0]:]


def env_int(Om, T, tau):
    """int_0^T f(t) exp(i Om t) dt for the sin^2-ramped envelope: closed form (the pieces of torchphys.gate.magnus_area), torch."""
    pi = math.pi
    Om = torch.as_tensor(Om, dtype=RT)
    T = torch.as_tensor(T, dtype=RT)
    tau = torch.as_tensor(tau, dtype=RT)
    w_r = pi / tau
    pieces = [(0.0 * T, tau, [(0.5, Om), (-0.25, Om + w_r), (-0.25, Om - w_r)]),
              (tau, T - tau, [(1.0, Om)]),
              (T - tau, T, [(0.5, Om), (-0.25 * torch.exp(-1j * pi * T / tau), Om + w_r), (-0.25 * torch.exp(1j * pi * T / tau), Om - w_r)])]
    acc = torch.zeros((), dtype=torch.complex128)
    for lo, hi, terms in pieces:
        L = hi - lo
        for amp, w in terms:
            acc = acc + amp * torch.exp(1j * w * lo) * L * torch.sinc(w * L / (2 * pi)) * torch.exp(1j * w * L / 2)
    return acc


def sideband2(D, eta, omega, beat_hz, nbar, T, tau):
    """v4 subterm of r_spec: second-order (two-phonon) Raman sidebands of the bichromatic drive, leading order.  The term
    -(sum_m eta_m Q_m)^2 / 2 of exp(i dk z) creates (destroys) phonon pairs with a spin flip: b_{j,mn} = D c_mn eta_jm eta_jn
    int f exp(i(w_m + w_n - w_b) t) dt (c = 1/2 for m = n); thermal weights 2(n+1)^2 / 2n^2 (m = n), (n_m+1)(n_n+1) / n_m n_n;
    difference terms a_p^+ a_q at w_p - w_q - w_b with n_q (n_p + 1).  r = 4/5 sum_j p_j (spin-flip errors)."""
    wb = 2 * math.pi * beat_hz
    M = omega.shape[0]
    p = torch.zeros((), dtype=RT)
    for m in range(M):
        for n in range(m, M):
            c = 0.5 if m == n else 1.0
            wc = 2 * (nbar[m] + 1) ** 2 if m == n else (nbar[m] + 1) * (nbar[n] + 1)
            wd = 2 * nbar[m] ** 2 if m == n else nbar[m] * nbar[n]
            e2 = ((eta[:, m] * eta[:, n]) ** 2).sum()
            Fc = env_int(omega[m] + omega[n] - wb, T, tau)
            Fd = env_int(wb - omega[m] - omega[n], T, tau)
            p = p + (D * c) ** 2 * e2 * (Fc.abs() ** 2 * wc + Fd.abs() ** 2 * wd)
            if m != n:
                for pp, qq in ((m, n), (n, m)):
                    F = env_int(omega[pp] - omega[qq] - wb, T, tau)
                    p = p + D ** 2 * e2 * F.abs() ** 2 * nbar[qq] * (nbar[pp] + 1)
    return 0.8 * p


def _patch(src, reps, what):
    for a_, b_ in reps:
        if src.count(a_) != 1:
            raise RuntimeError(f'{what} source changed: cannot patch {a_[:80]!r}')
        src = src.replace(a_, b_)
    return src


# ------------------------------------------------------------------- gate_infidelity with an explicit (Rf, Rz, cov) source and a DW skip
_MD_REP = [
    ("        Sig, Jf, Jz = shared_sources(a, confinement['c_a'], V11, zeta, md)                     # (2,2) cov of (da1, da2); responses\n",
     "        _ov = confinement.get('override')\n"
     "        Sig, Jf, Jz = (None, None, None) if _ov is not None else shared_sources(a, confinement['c_a'], V11, zeta, md)\n"),
    ("            s1 = shared_rank1(Jf, Jz, Sig)\n"
     "            Rf = s1['Rf'][:, None] * torch.sqrt(sc['freq']) * on_f\n"
     "            Rz = s1['Rz'][:, None] * torch.sqrt(sc['pos']) * on_z\n"
     "            Rz_res = s1['Rz_res'] * torch.sqrt(sc['pos']) * on_z\n"
     "            Rf_res = s1['Rf_res']\n"
     "            ph = dkz * Rz_res\n"
     "            cov_extra = torch.outer(ph, ph)\n",
     "            if _ov is not None:                      # E2E10: an explicit single source (Rf (M,), Rz (2,), residual phase cov (2,2))\n"
     "                Rf = _ov['Rf'][:, None]\n"
     "                Rz = _ov['Rz'][:, None]\n"
     "                Rf_res = torch.zeros_like(_ov['Rf'])\n"
     "                cov_extra = _ov['cov_extra']\n"
     "            else:\n"
     "                s1 = shared_rank1(Jf, Jz, Sig)\n"
     "                Rf = s1['Rf'][:, None] * torch.sqrt(sc['freq']) * on_f\n"
     "                Rz = s1['Rz'][:, None] * torch.sqrt(sc['pos']) * on_z\n"
     "                Rz_res = s1['Rz_res'] * torch.sqrt(sc['pos']) * on_z\n"
     "                Rf_res = s1['Rf_res']\n"
     "                ph = dkz * Rz_res\n"
     "                cov_extra = torch.outer(ph, ph)\n"),
    ("        Z, c1, c2 = core.blocks(cpl, detun, eta, nbar, heat_m, tau_r / T, gi, driven=list(range(len(ids))) if direct else None, Z_exact=Zx)\n",
     "        if Zx is not None and float(sc['dw']) == 0.0:          # E2E10 channel run without Debye-Waller: the exact linear kernel\n"
     "            Z, c1, c2 = Zx, torch.zeros_like(Zx), torch.zeros_like(Zx)\n"
     "        else:\n"
     "            Z, c1, c2 = core.blocks(cpl, detun, eta, nbar, heat_m, tau_r / T, gi, driven=list(range(len(ids))) if direct else None, Z_exact=Zx)\n"),
    ("    gamma = TR.heating_rates(Q_si, v, omega, noise['heat'])\n",
     "    gamma = TR.heating_rates(Q_si, v, omega, noise['heat'])\n"
     "    if confinement is not None and confinement.get('c_el') is not None:                   # E2E11 v4: electrode technical noise\n"
     "        gamma = gamma + electrode_heating(v, confinement['c_el'], confinement['S_V'])\n"),
]
_md_src = _patch(textwrap.dedent(inspect.getsource(MD.gate_infidelity)), _MD_REP, 'torchphys.model.gate_infidelity')
_md_ns = dict(MD.__dict__, electrode_heating=electrode_heating)
exec(compile(_md_src, MD.__file__ + ' [E2E10 patch]', 'exec'), _md_ns)
gate_infidelity_x = _md_ns['gate_infidelity']


def bias_shims(Ct, bias):
    """E2E16 (2026-10-16, user): the bias-cancellation voltages that enter the electrode-noise amplitude.  The DC electrodes must also
    cancel a static bias field (E_x, E_z) = bias (V/m; a number means the same value on both axes), so each electrode carries
    V_e + s_x Vx_e + s_z Vz_e with unknown signs s = +-1.  Vx (Vz): minimum-norm voltages (11 channels, BASE included) that give
    dphi/dx (dphi/dz) = bias at the ion while holding the other dipole components, all five quadrupoles and (3, 0) at zero, i.e. the
    least-squares shim set of the same multipole convention as the shim headroom (Hx, Hz).  Averaged over the four sign pairs, the
    independent relative noise zeta |V| has variance zeta^2 (V_e^2 + Vx_e^2 + Vz_e^2) per channel.  Returns (Vx, Vz) (11,) torch."""
    bx, bz = (float(bias), float(bias)) if not isinstance(bias, (list, tuple)) else (float(bias[0]), float(bias[1]))
    H = O3.P.H
    C11 = O3.P.c11(Ct)
    rows = [H.index_of(1, 0), H.index_of(1, 1), H.index_of(1, -1)] + [H.index_of(2, m) for m in range(-2, 3)] + [H.index_of(3, 0)]
    A = C11[rows]
    nr = torch.linalg.norm(A, dim=1)
    An = A / nr[:, None]
    M = An @ An.T
    out = []
    for j, b in ((1, bx), (0, bz)):
        rhs = torch.zeros(len(rows), dtype=RT)
        rhs[j] = b * 1e-6 / nr[j]
        out.append(An.T @ torch.linalg.solve(M, rhs))
    return out[0], out[1]


def gate_aligned(Cf, gi):
    """single-source frequency responses carrying the gate mode's full variance (zero when the channel has no gate-mode variance)."""
    return Cf[:, gi] / torch.sqrt(torch.clamp(Cf[gi, gi], min=1e-300))


def linear_channels(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core_, spectator, taut, raman, conf, Ct, rfc, cfg, joint=True):
    """the additive channel values (torch, differentiable) + an 'out' dict shaped like gate_infidelity's (for build3's bookkeeping)."""
    M = len(gcfg['mode_ids'])
    gi = list(gcfg['mode_ids']).index(gcfg['gate_mode_id'])
    zero = torch.zeros((), dtype=RT)
    one = torch.ones((), dtype=RT)
    version = int(cfg.get('objective_version', DEFAULTS['version']))
    v4 = version >= 4
    conf0 = conf
    bias_info = {}
    # ---- the voltage-noise sources: v3 as E2E7 (whitened (da1, da2) of zeta |V_e|); v4 all four axial multipoles a1..a4
    md = TR.chain_modes(a)
    if v4:
        C11 = O3.P.c11(Ct)
        c_a4 = torch.stack([C11[O3.P.I10], C11[O3.P.I20], C11[O3.P.I30], C11[O3.P.I40]])          # (4, 11) V/um^l per volt
        V11t = torch.as_tensor(V11, dtype=RT)
        Sig = zeta ** 2 * (c_a4 * V11t[None, :] ** 2) @ c_a4.T
        if cfg.get('bias_cancel_Vpm'):                                                          # E2E16: bias-cancellation voltages
            Vbx, Vbz = bias_shims(Ct, cfg['bias_cancel_Vpm'])
            Sig = Sig + zeta ** 2 * (c_a4 * (Vbx ** 2 + Vbz ** 2)[None, :]) @ c_a4.T
            bias_info = dict(bias_Vx=Vbx.detach().numpy().tolist(), bias_Vz=Vbz.detach().numpy().tolist())
        Jf, Jz = chain_response4(md, a)
        c_el = c_a4 * torch.tensor([1e6 ** l for l in range(1, 5)], dtype=RT)[:, None]            # V/m^l per volt
        S_V = float(cfg.get('electrode_noise_V_rtHz', DEFAULTS['electrode_noise'])) ** 2
        conf = dict(conf, c_el=c_el, S_V=S_V)
    else:
        Sig, Jf, Jz = MD.shared_sources(a, conf['c_a'], V11, zeta, md)
    CfV = Jf @ Sig @ Jf.T                                                  # (M, M) Hz^2
    CzV = Jz @ Sig @ Jz.T                                                  # (2, 2) m^2 (qubit positions)
    CzfV = Jz @ Sig @ Jf.T
    dkz = torch.as_tensor([row[2] for row in gcfg['delta_k_position_per_m']], dtype=RT)
    # ---- occupations (the model's cooling: needed by the Kerr channel)
    vm = TR.mode_vectors(md['zpf'], md['z'])
    gam = TR.heating_rates(Q_si, vm, md['omega'], noise['heat'])
    gam_el = electrode_heating(vm, c_el, S_V) if v4 else torch.zeros_like(gam)
    gam = gam + gam_el
    nbar, _ = TR.thermal_occupation(md['omega'], gam, md['zpf'], noise['cool'])
    # ---- full 3-D anharmonic model: Kerr and stray-field covariances
    c22 = O3.P.rf_coeffs(Ct)['C22'].abs() / O3.KAPPA2
    Om = float(rfc['Omega'])
    Vq = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)
    Vs = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), Vq)
    model = T3D.Model(Ct, V11, Vs, Om, z0_guess=md['z'].detach())
    kc = dict(DEFAULTS['kerr'], **(cfg.get('kerr') or {}))
    kk = model.kerr(nbar, kc['nbar_radial'])
    sigma_s = float(cfg.get('stray_sigma', DEFAULTS['stray_sigma']))
    st = model.stray_cov(sigma_s)
    # ---- v3: the stray field's displacement of the qubits joins the voltage-noise displacement in one position-noise source
    #      (independent sources: covariances add); its correlation with the stray frequency shift enters the joint diagnostic only
    pos_stray = bool(cfg.get('pos_stray', DEFAULTS['pos_stray']))
    Zq = stray_position(model)                                             # (2, 3) m per V/m
    CzS = sigma_s ** 2 * Zq @ Zq.T                                         # (2, 2) m^2
    CzfS = sigma_s ** 2 * Zq @ st['G'].T                                   # (2, M) m Hz
    Cf_stray = st['cov']
    if v4:
        # v4: the stray field's GRADIENTS (a2..a4) -- patch-noise spatial structure of the BEM surface-noise tensor Q, scaled to
        # sigma(E_z) = sigma_s.  The uniform part (a1) is the 3-D model above; the increment (incl. its a1 cross terms) is added to
        # the frequency (r_stray) and position (r_pos) covariances and to their cross covariance (joint diagnostic).
        sc_l = torch.tensor([1e-6 ** l for l in range(1, 5)], dtype=RT)
        Qu = Q_si * sc_l[:, None] * sc_l[None, :]                          # per um^l
        mask = torch.ones(4, 4, dtype=RT)
        mask[0, 0] = 0.0
        dSig = (sigma_s * 1e-6) ** 2 * Qu / Qu[0, 0] * mask
        Cf_stray = Cf_stray + Jf @ dSig @ Jf.T
        CzS = CzS + Jz @ dSig @ Jz.T
        CzfS = CzfS + Jz @ dSig @ Jf.T
    Cz = CzV + CzS if pos_stray else CzV
    Czf = CzfV + CzfS if pos_stray else CzfV
    # ---- channel runs
    zM, z2 = torch.zeros(M, dtype=RT), torch.zeros(2, dtype=RT)
    z22 = torch.zeros(2, 2, dtype=RT)

    def run(scales, Rf=zM, Rz=z2, cov=z22, conf_=None):
        s = dict(heat=zero, pos=zero, laser=zero, spec=one, dw=zero, freq=zero)
        s.update({k: one for k in scales})
        cf = dict(conf if conf_ is None else conf_, exact_nodes=False, rank=1, override=dict(Rf=Rf, Rz=Rz, cov_extra=cov))
        return gate_infidelity_x(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core_, scales=s, spectator=spectator, tau_r=taut,
                                 raman=raman, confinement=cf)
    o_spec = run(())
    r_spec = o_spec['r0']                                                  # the driven gate: baseline of every channel
    res = {}
    res['pos'] = run((), cov=torch.outer(dkz, dkz) * Cz)['r0'] - r_spec
    res['laser'] = run(('laser',))['r0'] - r_spec
    res['freq'] = run((), Rf=gate_aligned(CfV, gi))['r0'] - r_spec
    o_dw = run(('dw',))
    res['dw'] = o_dw['r0'] - r_spec
    # v2 (2026-10-09): heating INCLUDING the Debye-Waller penalty of the heating-induced occupation.  The heat x DW interplay is the
    # only large cross term (seed: +7e-5 nominal, +4.1e-3 in the hot environment, larger than heating alone; every other pair
    # <= 8e-5): r_heat + r_dw = r(driven gate + heating + DW) - r_spec exactly.  v4: surface + electrode technical-noise heating.
    res['heat'] = run(('heat', 'dw'))['r0'] - o_dw['r0']
    res['kerr'] = run((), Rf=gate_aligned(kk['cov'], gi))['r0'] - r_spec
    res['stray'] = run((), Rf=gate_aligned(Cf_stray, gi))['r0'] - r_spec
    r_se = 0.75 * o_spec['p_se']
    r_rwa = o_spec['r_rwa']
    # v4: two-phonon Raman sidebands as a subterm of r_spec (coherent error of the gate as driven)
    r_sb2 = sideband2(o_spec['D'], o_spec['eta'], o_spec['omega'], o_spec['controls']['beatnote'], o_spec['nbar'], Tt, taut) if v4 \
        else torch.zeros((), dtype=RT)
    r_spec_tot = r_spec + r_sb2
    r_lin = r_spec_tot + sum(res.values()) + r_se + r_rwa
    # ---- diagnostics (no gradient): the joint channel (every source on, voltage + Kerr + stray frequency jitter in one gate-aligned
    #      source with the correlated position part), and the position channel's split by source (voltage alone, stray alone)
    diag = {}
    with torch.no_grad():
        diag['r_heat_alone'] = float(run(('heat',))['r0'] - r_spec)
        if joint:
            Cf = CfV + kk['cov'] + Cf_stray
            sg = torch.sqrt(Cf[gi, gi])
            rz = Czf[:, gi] / sg
            covj = torch.outer(dkz, dkz) * (Cz - torch.outer(rz, rz))
            oj = run(('heat', 'laser', 'dw'), Rf=Cf[:, gi] / sg, Rz=rz, cov=covj)
            diag['r_joint'] = float(oj['r']) + float(r_sb2)
        diag['r_pos_volt'] = float(run((), cov=torch.outer(dkz, dkz) * CzV)['r0'] - r_spec)
        diag['r_pos_stray'] = float(run((), cov=torch.outer(dkz, dkz) * CzS)['r0'] - r_spec)
        diag['r_stray_pos_diag'] = diag['r_pos_stray']                    # v2 name (in r_pos since v3)
        diag['stray_dz_nm_per_Vpm'] = float(Zq[0, 2]) * 1e9
        if bias_info:
            diag['d4_bias_Vx'], diag['d4_bias_Vz'] = bias_info['bias_Vx'], bias_info['bias_Vz']
            diag['d4_sigE_bias_Vpm'] = float(torch.sqrt(Sig[0, 0])) * 1e6
        if v4:
            diag['d4_r_heat_surface_only'] = float(run(('heat', 'dw'), conf_=conf0)['r0'] - run(('dw',), conf_=conf0)['r0'])
            diag['d4_r_heat_electrode'] = float(res['heat']) - diag['d4_r_heat_surface_only']
            diag['d4_gamma_electrode'] = gam_el.detach().numpy().tolist()
            diag['d4_r_stray_uniform'] = float(run((), Rf=gate_aligned(st['cov'], gi))['r0'] - r_spec)
            diag['d4_r_stray_gradient'] = float(res['stray']) - diag['d4_r_stray_uniform']
    lin = dict(r_spec=r_spec_tot, r_se=r_se, r_rwa=r_rwa, r_lin=r_lin, **{f'r_{k}': v for k, v in res.items()})
    if v4:
        lin.update(r_spec_gate=r_spec, r_spec_sb2=r_sb2)
    info = dict(kerr=kk, stray=st, sigma_s=sigma_s, CfV=CfV, CzV=CzV, CzS=CzS, model=model, nbar=nbar, gamma=gam, Vs=Vs, diag=diag,
                kerr_cfg=kc, gi=gi, version=VERSIONS[4] if v4 else VERSIONS[pos_stray])
    # ---- 'out' for build3's bookkeeping: structure from the spectator run, position noise from the position-channel sources
    out = dict(o_spec)
    out['pos_cov'] = torch.zeros(4, 4, dtype=RT).index_put((torch.tensor([1, 2])[:, None], torch.tensor([1, 2])[None, :]), Cz)
    out['shared'] = dict(sigma_f_gate_Hz=torch.sqrt(CfV[gi, gi]), sigma_z_m=torch.sqrt(torch.diag(Cz)), rank=1,
                         Rf_res=torch.zeros(M, dtype=RT))
    out['r'] = r_lin
    out['r0'] = r_lin - r_se - r_rwa
    out['p_se'] = o_spec['p_se']
    return out, lin, info


# ------------------------------------------------------------------- build3 with the linear additive objective
_O3_REP = [
    ("    out = MD.gate_infidelity(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core if steps is None else core(steps), scales=sc,\n"
     "                             spectator=spectator, tau_r=taut, raman=raman, confinement=conf)\n",
     "    out, LIN, LINFO = linear_channels(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core if steps is None else core(steps), spectator,\n"
     "                                      taut, raman, conf, Ct, rfc, cfg)\n"),
    ("    r = out['r']\n", "    r = LIN['r_lin']\n"),
    ("    if out['shared'] is not None:\n",
     "    _k, _s = LINFO['kerr'], LINFO['stray']\n"
     "    _om = _k['omega'].detach().numpy() / (2 * math.pi * 1e6)\n"
     "    _gi = LINFO['gi']\n"
     "    vals.update({k: float(v) for k, v in LIN.items()})\n"
     "    vals.update(objective='E2E10 linear additive', r_cross=LINFO['diag'].get('r_joint', float('nan')) - float(LIN['r_lin']),\n"
     "                r_joint=LINFO['diag'].get('r_joint', float('nan')), r_stray_pos_diag=LINFO['diag']['r_stray_pos_diag'],\n"
     "                stray_dz_nm_per_Vpm=LINFO['diag']['stray_dz_nm_per_Vpm'], stray_sigma_Vpm=LINFO['sigma_s'],\n"
     "                r_heat_alone=LINFO['diag']['r_heat_alone'], objective_version=LINFO['version'],\n"
     "                r_pos_volt=LINFO['diag']['r_pos_volt'], r_pos_stray=LINFO['diag']['r_pos_stray'],\n"
     "                sigma_f_kerr_gate_Hz=float(torch.sqrt(_k['cov'][_gi, _gi])), kerr_mean_gate_Hz=float(_k['mean'][_gi]),\n"
     "                sigma_f_stray_gate_Hz=float(torch.sqrt(_s['cov'][_gi, _gi])), stray_mean_gate_Hz=float(_s['mean'][_gi]),\n"
     "                dfdEz_gate_Hz_per_Vpm=float(_s['G'][_gi, 2]), chi_gate=_k['chi'][_gi].detach().numpy().tolist(),\n"
     "                chi_gate_zz_Hz=float(_k['chi'][_gi, 4]), f_zz_op_MHz=float(_om[4]), zz_gap_MHz=float(2 * _om[4] - _om[_gi]),\n"
     "                f_rad_MHz=_om[4:8].tolist(), nbar_rad=_k['nbar'][4:8].detach().numpy().tolist(),\n"
     "                kerr_nbar_radial=str(LINFO['kerr_cfg']['nbar_radial']))\n"
     "    vals.update({k: v for k, v in LINFO['diag'].items() if k.startswith('d4_')})\n"
     "    if out['shared'] is not None:\n"),
    ("    vals.update(r_heat=rv * float(zero(gh, sc['heat'])), r_pos=rv * float(zero(gp, sc['pos'])), r_laser=0.5 * rv * float(zero(gl, sc['laser'])),\n"
     "                r_spec=rv * float(zero(gs, sc['spec'])), r_dw=rv * float(zero(gd, sc['dw'])), r_freq=rv * float(zero(gf, sc['freq'])),\n"
     "                budget='linearised (d r / d source scale)', dJ_dlna2=float(ga2) * a2v, dJ_dlnT=float(gT) * Tv, dJ_dlntau=float(gtau) * tauv)\n",
     "    vals.update(budget='linear additive (each channel alone on the driven gate)', dJ_dlna2=float(ga2) * a2v, dJ_dlnT=float(gT) * Tv,\n"
     "                dJ_dlntau=float(gtau) * tauv)\n"),
]
_o3_src = _patch(textwrap.dedent(inspect.getsource(O3.build3)), _O3_REP, 'torchphys.objective3.build3')
_o3_ns = dict(O3.__dict__, linear_channels=linear_channels, DEFAULTS=DEFAULTS)
exec(compile(_o3_src, O3.__file__ + ' [E2E10 patch]', 'exec'), _o3_ns)
build3L = _o3_ns['build3']


def set_default(kerr=None, stray_sigma=None, pos_stray=None, version=None, electrode_noise=None):
    if version is not None:
        DEFAULTS['version'] = int(version)
    if electrode_noise is not None:
        DEFAULTS['electrode_noise'] = float(electrode_noise)
    if kerr is not None:
        DEFAULTS['kerr'] = dict(kerr)
    if stray_sigma is not None:
        DEFAULTS['stray_sigma'] = float(stray_sigma)
    if pos_stray is not None:
        DEFAULTS['pos_stray'] = bool(pos_stray)
