"""objective_k.py -- the E2E objective WITH anharmonicity (E2E9, 2026-10-08): build3k = torchphys.objective3.build3 + the thermal
Kerr frequency jitter of the axial modes (kerr_torch).  The frozen baseline files are imported read-only; build3 and
model.gate_infidelity are copied from their sources with asserted string replacements (the e2e7_driver pattern), so with the Kerr
channel off (spec['e2e']['kerr'] falsy) build3k is the baseline build3 operation for operation.

How the Kerr jitter enters (quasi-static per shot, like the electrode-voltage trap-frequency noise of E2E7):
  the axial-mode frequency covariance of the shared quasi-static source becomes
      C_f = s_freq Jf Sig Jf^T (electrode voltage noise)  +  s_kerr Cov_kerr (thermal occupations x cross-Kerr, kerr_torch)
  and the single Gauss-Hermite source of the exact-node average is aligned with the GATE mode: frequency responses
      Rf = C_f[:, g] / sqrt(C_f[g, g])   (exact gate-mode variance; the spectators keep their part correlated with the gate mode),
      Rz = C_zf[:, g] / sqrt(C_f[g, g])  (the qubit-position noise correlated with it: electrode noise only; Kerr moves no ion),
  and the rest of the position noise is the independent Gaussian covariance C_z - Rz Rz^T (exact second moments).  Dropped: the
  spectator-frequency jitter uncorrelated with the gate-mode jitter (reported per mode as sigma_f_res).
  The mean Kerr shift sum_j chi_mj nbar_j is absorbed by the in-situ beat-note calibration (reported).
New source multiplier 'kerr' (linearised budget r_kerr, like r_freq).  Radial occupations: spec['e2e']['kerr']['nbar_radial'] =
'doppler' (Ba Doppler limit Gamma / 2 omega per radial mode) or a number.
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
import kerr_torch as KT                                                          # noqa: E402
from torchphys import objective3 as O3                                           # noqa: E402
from torchphys import model as MD                                                # noqa: E402

KERR_DEFAULT = dict(nbar_radial='doppler')
DEFAULT_KERR_CFG = {}               # set by a driver: applied when spec['e2e'] has no 'kerr' entry


def _patch(src, reps, what):
    for a_, b_ in reps:
        if src.count(a_) != 1:
            raise RuntimeError(f'{what} source changed: cannot patch {a_[:80]!r}')
        src = src.replace(a_, b_)
    return src


# ----------------------------------------------------------------------------------------------- gate_infidelity with the Kerr source
_MD_REP = [
    ("sc = {**dict(heat=one, pos=one, laser=one, spec=one, dw=one, freq=one), **(scales or {})}",
     "sc = {**dict(heat=one, pos=one, laser=one, spec=one, dw=one, freq=one, kerr=one), **(scales or {})}"),
    ("    nbar, W = TR.thermal_occupation(omega, gamma, zpf, noise['cool'])\n",
     "    nbar, W = TR.thermal_occupation(omega, gamma, zpf, noise['cool'])\n"
     "    _KERR = {}\n"
     "    if confinement is not None and confinement.get('kerr'):\n"
     "        _kc = confinement['kerr']\n"
     "        _KERR = KT.kerr_jitter(a, _kc['c22'], _kc['V_rf'], _kc['Omega'], nbar, _kc.get('nbar_radial', 'doppler'), md=md)\n"),
    ("            s1 = shared_rank1(Jf, Jz, Sig)\n"
     "            Rf = s1['Rf'][:, None] * torch.sqrt(sc['freq']) * on_f\n"
     "            Rz = s1['Rz'][:, None] * torch.sqrt(sc['pos']) * on_z\n"
     "            Rz_res = s1['Rz_res'] * torch.sqrt(sc['pos']) * on_z\n"
     "            Rf_res = s1['Rf_res']\n"
     "            ph = dkz * Rz_res\n"
     "            cov_extra = torch.outer(ph, ph)\n",
     "            if _KERR:\n"
     "                # E2E9: electrode-voltage + thermal-Kerr frequency jitter, one GATE-ALIGNED shared source (see objective_k)\n"
     "                Cf = sc['freq'] * (Jf @ Sig @ Jf.T) + sc['kerr'] * _KERR['cov']\n"
     "                Cz = sc['pos'] * (Jz @ Sig @ Jz.T)\n"
     "                Czf = torch.sqrt(sc['pos'] * sc['freq']) * (Jz @ Sig @ Jf.T)\n"
     "                sg = torch.sqrt(Cf[gi, gi])\n"
     "                rf_, rz_ = Cf[:, gi] / sg, Czf[:, gi] / sg\n"
     "                Rf = rf_[:, None] * on_f\n"
     "                Rz = rz_[:, None] * on_z\n"
     "                Rf_res = torch.sqrt(torch.clamp(torch.diag(Cf) - rf_ ** 2, min=0.0))\n"
     "                cov_extra = torch.outer(dkz, dkz) * (Cz - torch.outer(rz_, rz_)) * on_z ** 2\n"
     "            else:\n"
     "                s1 = shared_rank1(Jf, Jz, Sig)\n"
     "                Rf = s1['Rf'][:, None] * torch.sqrt(sc['freq']) * on_f\n"
     "                Rz = s1['Rz'][:, None] * torch.sqrt(sc['pos']) * on_z\n"
     "                Rz_res = s1['Rz_res'] * torch.sqrt(sc['pos']) * on_z\n"
     "                Rf_res = s1['Rf_res']\n"
     "                ph = dkz * Rz_res\n"
     "                cov_extra = torch.outer(ph, ph)\n"),
    ("shared=shared, md=md, core_steps=core.steps)",
     "shared=shared, md=md, core_steps=core.steps, kerr=_KERR)"),
]
_md_src = _patch(textwrap.dedent(inspect.getsource(MD.gate_infidelity)), _MD_REP, 'torchphys.model.gate_infidelity')
_md_ns = dict(MD.__dict__, KT=KT)
exec(compile(_md_src, MD.__file__ + ' [kerr patch]', 'exec'), _md_ns)
gate_infidelity_k = _md_ns['gate_infidelity']
MDK = types.ModuleType('torchphys_model_kerr')
MDK.__dict__.update(MD.__dict__)
MDK.gate_infidelity = gate_infidelity_k

# ----------------------------------------------------------------------------------------------- build3 with the Kerr channel
_O3_REP = [
    ("    sc = {k: torch.tensor(1.0, dtype=RT, requires_grad=want_grad) for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')}",
     "    sc = {k: torch.tensor(1.0, dtype=RT, requires_grad=want_grad) for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq', 'kerr')}\n"
     "    kcfg = cfg.get('kerr', DEFAULT_KERR_CFG)\n"
     "    kcfg = dict(KERR_DEFAULT, **kcfg) if kcfg else None"),
    ("        conf = dict(c_a=torch.stack([C11[P.I10], C11[P.I20]]), order=int(cfg.get('conf_order', 5)), rank=int(cfg.get('conf_rank', 1)),\n"
     "                    exact_nodes=bool(cfg.get('conf_exact_nodes', False)))\n",
     "        conf = dict(c_a=torch.stack([C11[P.I10], C11[P.I20]]), order=int(cfg.get('conf_order', 5)), rank=int(cfg.get('conf_rank', 1)),\n"
     "                    exact_nodes=bool(cfg.get('conf_exact_nodes', False)))\n"
     "        if kcfg:\n"
     "            if conf['rank'] != 1:\n"
     "                raise NotImplementedError('the Kerr channel is implemented for the rank-1 shared source')\n"
     "            _c22 = P.rf_coeffs(Ct)['C22'].abs() / KAPPA2\n"
     "            _Om = float(rfc['Omega'])\n"
     "            _Vq = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * _Om ** 2 / (2 * TR.QE * math.sqrt(3) * _c22 * 1e12)\n"
     "            _Vs = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), _Vq)\n"
     "            conf['kerr'] = dict(c22=_c22, V_rf=_Vs, Omega=_Om, nbar_radial=kcfg['nbar_radial'])\n"),
    ("    if out['shared'] is not None:\n",
     "    if out.get('kerr'):\n"
     "        _k = out['kerr']\n"
     "        _om = _k['omega'].detach().numpy() / (2 * math.pi * 1e6)\n"
     "        _chi = _k['chi'].detach().numpy()\n"
     "        vals.update(kerr=True, kerr_nbar_radial=str(kcfg['nbar_radial']), sigma_f_kerr_gate_Hz=float(torch.sqrt(_k['cov'][gi, gi])),\n"
     "                    kerr_mean_gate_Hz=float(_k['mean'][gi]), chi_gate=_chi[gi].tolist(), chi_gate_zz_Hz=float(_chi[gi, 4]),\n"
     "                    f_rad_MHz=_om[4:8].tolist(), f_zz_op_MHz=float(_om[4]), nbar_rad=_k['nbar'][4:8].detach().numpy().tolist(),\n"
     "                    zz_gap_MHz=float(2 * _om[4] - _om[gi]))\n"
     "    if out['shared'] is not None:\n"),
    ("    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')]\n"
     "    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)\n",
     "    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq', 'kerr')]\n"
     "    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf, gk = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)\n"),
    ("r_freq=rv * float(zero(gf, sc['freq'])),",
     "r_freq=rv * float(zero(gf, sc['freq'])), r_kerr=rv * float(zero(gk, sc['kerr'])),"),
    ("    out = MD.gate_infidelity(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core if steps is None else core(steps), scales=sc,",
     "    out = MDK.gate_infidelity(a, ez11, V11, zeta, Q_si, Tt, noise, gcfg, core if steps is None else core(steps), scales=sc,"),
]
_o3_src = _patch(textwrap.dedent(inspect.getsource(O3.build3)), _O3_REP, 'torchphys.objective3.build3')
_o3_ns = dict(O3.__dict__, MDK=MDK, KERR_DEFAULT=KERR_DEFAULT, DEFAULT_KERR_CFG=DEFAULT_KERR_CFG)
exec(compile(_o3_src, O3.__file__ + ' [kerr patch]', 'exec'), _o3_ns)
build3k = _o3_ns['build3']


def set_default(kerr_cfg):
    """driver hook: the Kerr configuration used when spec['e2e'] carries none ({} = Kerr off)."""
    DEFAULT_KERR_CFG.clear()
    DEFAULT_KERR_CFG.update(kerr_cfg or {})
