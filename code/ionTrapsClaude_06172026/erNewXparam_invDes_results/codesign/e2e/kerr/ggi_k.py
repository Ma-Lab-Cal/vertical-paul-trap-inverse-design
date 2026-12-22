"""ggi_k.py -- GGI certification of the E2E9 anharmonic channel (2026-10-08): the driver-side half.

install() swaps, at runtime (frozen files untouched):
  e2e_objective2.e2e7_extras -> extras_k: the shared1 entry of a GGI case becomes the E2E9 gate-aligned source of objective_k
      (electrode-voltage + thermal-Kerr frequency covariance C_f; Rf = C_f[:, g] / sqrt(C_f[g, g]); Rz = C_zf[:, g] / sqrt(C_f[g, g]);
      cov_res = C_z - Rz Rz^T), with the Kerr covariance from kerr_torch at the same (a, C22 -> V*, axial occupations) as the torch model;
  e2e_objective2.build2 -> a copy that passes (Q_si, noise) to the extras (the axial occupations need the heating model);
  e2e_objective2.BRIDGE2 -> ggi_bridge_k.py (accepts cov_res).
The Kerr configuration: cfg['kerr'] if present, else objective_k.DEFAULT_KERR_CFG; off -> the E2E8 extras unchanged."""
from __future__ import annotations

import inspect
import math
import os
import sys
import textwrap

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import e2e_objective2 as O2                                                     # noqa: E402
import kerr_torch as KT                                                         # noqa: E402
import objective_k as OK                                                        # noqa: E402
from torchphys import model as MD, policy as P, trap as TR, objective3 as O3   # noqa: E402

RT = torch.float64
_ORIG = dict(extras=O2.e2e7_extras, build2=O2.build2, bridge=O2.BRIDGE2)


def gate_aligned_source(C, a, v, cfg, Q_si, noise, gi):
    """(Rf (M,), Rz (2,), cov_res (2, 2), Rf_res (M,), kerr dict) of the E2E9 shared source; the same algebra as objective_k."""
    Ct = torch.tensor(np.asarray(C, float), dtype=RT)
    at = torch.tensor(np.asarray(a, float), dtype=RT)
    C11 = P.c11(Ct)
    Sig, Jf, Jz = MD.shared_sources(at, torch.stack([C11[P.I10], C11[P.I20]]), P.v11_of(torch.tensor(np.asarray(v, float), dtype=RT)),
                                    float(cfg['zeta']))
    kc = cfg.get('kerr', OK.DEFAULT_KERR_CFG)
    kc = dict(OK.KERR_DEFAULT, **kc)
    rfc = dict(O3.RF_DEFAULT, **(cfg.get('rf') or {}))
    c22 = P.rf_coeffs(Ct)['C22'].abs() / O3.KAPPA2
    Om = float(rfc['Omega'])
    Vq = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)
    Vs = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), Vq)
    md = TR.chain_modes(at)
    vm = TR.mode_vectors(md['zpf'], md['z'])
    gam = TR.heating_rates(torch.as_tensor(np.asarray(Q_si, float), dtype=RT), vm, md['omega'], noise['heat'])
    nbar, _ = TR.thermal_occupation(md['omega'], gam, md['zpf'], noise['cool'])
    kj = KT.kerr_jitter(at, c22, Vs, Om, nbar, kc['nbar_radial'], md=md)
    Cf = Jf @ Sig @ Jf.T + kj['cov']
    Cz = Jz @ Sig @ Jz.T
    Czf = Jz @ Sig @ Jf.T
    sg = torch.sqrt(Cf[gi, gi])
    rf_, rz_ = Cf[:, gi] / sg, Czf[:, gi] / sg
    return (rf_.numpy(), rz_.numpy(), (Cz - torch.outer(rz_, rz_)).numpy(),
            torch.sqrt(torch.clamp(torch.diag(Cf) - rf_ ** 2, min=0.0)).numpy(), kj)


def extras_k(C, a, v, cfg, Q_si=None, noise=None):
    out = _ORIG['extras'](C, a, v, cfg)
    kc = cfg.get('kerr', OK.DEFAULT_KERR_CFG)
    if kc and (cfg.get('confinement') or 'none') == 'shared':
        if Q_si is None:
            raise RuntimeError('extras_k needs Q_si and noise for the Kerr channel (use the patched build2 / quick_r)')
        g = O2.gate_mode_of(cfg)[1]
        Rf, Rz, cov_res, Rf_res, kj = gate_aligned_source(C, a, v, cfg, Q_si, noise, g)
        out['shared1'] = dict(Rf=Rf.tolist(), Rz=Rz.tolist(), cov_res=cov_res.tolist(), Rf_res=Rf_res.tolist(),
                              order=int(cfg.get('ggi_conf_order', 3)), kerr_sigma_gate_Hz=float(torch.sqrt(kj['cov'][g, g])),
                              kerr_chi_gate=kj['chi'][g].detach().numpy().tolist())
    return out


_B2_REP = [("    base.update(e2e7_extras(C, a, v, cfg))\n", "    base.update(e2e7_extras(C, a, v, cfg, Q_si=Q_si, noise=noise))\n")]
_QR_REP = [("        c.update(e2e7_extras(C, st['a'], st['v'], cfg))\n", "        c.update(e2e7_extras(C, st['a'], st['v'], cfg, Q_si=Q_si, noise=noise))\n")]


def _patched(fn, reps):
    src = textwrap.dedent(inspect.getsource(fn))
    for a_, b_ in reps:
        if src.count(a_) != 1:
            raise RuntimeError(f'{fn.__name__} source changed: cannot patch {a_[:70]!r}')
        src = src.replace(a_, b_)
    ns = dict(O2.__dict__, e2e7_extras=extras_k)
    exec(compile(src, O2.__file__ + ' [kerr patch]', 'exec'), ns)
    return ns[fn.__name__]


def install():
    O2.e2e7_extras = extras_k
    O2.build2 = _patched(_ORIG['build2'], _B2_REP)
    O2.quick_r = _patched(O2.quick_r, _QR_REP)
    O2.BRIDGE2 = os.path.join(HERE, 'ggi_bridge_k.py')
