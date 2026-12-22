"""ggi_k10.py -- GGI cross-check of the E2E10 joint channel (2026-10-08): ggi_k with the frequency covariance of objective_lin's joint
diagnostic -- electrode-voltage noise + thermal Kerr (trap3d: Coulomb + DC + exact RF pseudopotential) + stray-field frequency
noise (trap3d, sigma = spec['e2e']['stray_sigma']) -- in one gate-aligned source with the correlated position part, and the 2 x 2
residual position covariance (ggi_bridge_k).  v3 (10/09): the position covariance includes the stray field's displacement of the
qubits (objective_lin.stray_position) and its cross covariance with the stray frequency shift (cfg pos_stray, default on).
Runtime swaps only (install())."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import ggi_k as GK                                                              # noqa: E402
import trap3d as T3D                                                            # noqa: E402
import objective_lin as OL                                                      # noqa: E402
import e2e_objective2 as O2                                                     # noqa: E402
from torchphys import model as MD, policy as P, trap as TR, objective3 as O3   # noqa: E402

RT = torch.float64


def gate_aligned_source(C, a, v, cfg, Q_si, noise, gi):
    Ct = torch.tensor(np.asarray(C, float), dtype=RT)
    at = torch.tensor(np.asarray(a, float), dtype=RT)
    V11 = P.v11_of(torch.tensor(np.asarray(v, float), dtype=RT))
    C11 = P.c11(Ct)
    v4 = int(cfg.get('objective_version', OL.DEFAULTS['version'])) >= 4
    if v4:                                                                      # E2E11 v4: voltage noise over a1..a4
        c_a4 = torch.stack([C11[P.I10], C11[P.I20], C11[P.I30], C11[P.I40]])
        Sig = float(cfg['zeta']) ** 2 * (c_a4 * V11[None, :] ** 2) @ c_a4.T
        Jf, Jz = OL.chain_response4(TR.chain_modes(at), at)
    else:
        Sig, Jf, Jz = MD.shared_sources(at, torch.stack([C11[P.I10], C11[P.I20]]), V11, float(cfg['zeta']))
    rfc = dict(O3.RF_DEFAULT, **(cfg.get('rf') or {}))
    c22 = P.rf_coeffs(Ct)['C22'].abs() / O3.KAPPA2
    Om = float(rfc['Omega'])
    Vq = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)
    Vs = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), Vq)
    md = TR.chain_modes(at)
    vm = TR.mode_vectors(md['zpf'], md['z'])
    gam = TR.heating_rates(torch.as_tensor(np.asarray(Q_si, float), dtype=RT), vm, md['omega'], noise['heat'])
    nbar, _ = TR.thermal_occupation(md['omega'], gam, md['zpf'], noise['cool'])
    model = T3D.Model(Ct, V11, Vs, Om, z0_guess=md['z'].detach())
    kc = dict(OL.DEFAULTS['kerr'], **(cfg.get('kerr') or {}))
    kk = model.kerr(nbar, kc['nbar_radial'])
    sigma = float(cfg.get('stray_sigma', OL.DEFAULTS['stray_sigma']))
    st = model.stray_cov(sigma)
    pos_stray = bool(cfg.get('pos_stray', OL.DEFAULTS['pos_stray']))
    Zq = OL.stray_position(model)
    with torch.no_grad():
        Cf = Jf @ Sig @ Jf.T + kk['cov'] + st['cov']
        Cz = Jz @ Sig @ Jz.T + (sigma ** 2 * Zq @ Zq.T if pos_stray else 0.0)
        Czf = Jz @ Sig @ Jf.T + (sigma ** 2 * Zq @ st['G'].T if pos_stray else 0.0)
        if v4:                                                                  # stray-field gradients (patch structure of Q)
            Qs = torch.as_tensor(np.asarray(Q_si, float), dtype=RT)
            sc_l = torch.tensor([1e-6 ** l for l in range(1, 5)], dtype=RT)
            Qu = Qs * sc_l[:, None] * sc_l[None, :]
            mask = torch.ones(4, 4, dtype=RT); mask[0, 0] = 0.0
            dSig = (sigma * 1e-6) ** 2 * Qu / Qu[0, 0] * mask
            Cf = Cf + Jf @ dSig @ Jf.T
            Cz = Cz + Jz @ dSig @ Jz.T
            Czf = Czf + Jz @ dSig @ Jf.T
        sg = torch.sqrt(Cf[gi, gi])
        rf_, rz_ = Cf[:, gi] / sg, Czf[:, gi] / sg
        return (rf_.numpy(), rz_.numpy(), (Cz - torch.outer(rz_, rz_)).numpy(),
                torch.sqrt(torch.clamp(torch.diag(Cf) - rf_ ** 2, min=0.0)).numpy(), kk)


def install():
    GK.gate_aligned_source = gate_aligned_source                       # extras_k calls GK's module-level function
    GK.OK.DEFAULT_KERR_CFG.update(dict(nbar_radial=OL.DEFAULTS['kerr']['nbar_radial']))   # Kerr on in extras_k
    GK.install()
