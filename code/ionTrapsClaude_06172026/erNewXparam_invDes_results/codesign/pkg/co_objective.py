"""co_objective.py -- scalar objectives of the co-design as functions of the shared BEM
coefficient matrix C (ncoef x E, Racah real solid harmonics about the ion, r0 = 1 um, per volt
on each physical electrode; E = 10 for the DC drive [OUT0-3, IN0-3, PILA, PILB], E = 1 for the
pure RF drive PILA - PILB).  Used identically on the client (bookkeeping) and on the Modal
server (G = dF/dC for the adjoint).

RF quantities: C_l2^RF = KAPPA[l] * (C[l2, PILA] - C[l2, PILB]) -- exact unit factors between
the Racah coefficients and the RF engine's sphere functionals (verified numerically on the
polynomials B_l2(u/r0): couplings to other (l,m) are zero to 1e-9).

Joint objective (to MAXIMISE):
    F_joint = w_rf * ln(|C22| / C22_0) + w_dc * [ ln(V / V_0) - pen / V_0 ]
V = the DC bias-QP value function (adjoint.objective_and_grad), pen = the 620 V/m shim wall.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

for _p in ('/root', os.path.dirname(os.path.abspath(__file__)),
           '/home/openam/Desktop/Nate/ionTrapsDC', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dc_harmonics as H                                    # noqa: E402
from adjoint import objective_and_grad, shim_ranges, DT     # noqa: E402

KAPPA = {2: 3963.3272976060134, 3: 167481.14642266918, 4: 7385224.378772951}
LMAX = 8
_lm = H.lm_index(LMAX)
# LAYOUT frame = design frame rotated by +45 deg: cos(2 phi') -> sin(2 phi), so the RF
# (l, 2) coefficients of the design frame are the (l, -2) coefficients of the layout frame
# (B_22(u') = (sqrt3/2)(x'^2 - y'^2) = sqrt3 x y = B_{2,-2}(u) exactly; same for l = 3, 4).
I_L2 = {l: _lm.index((l, -2)) for l in (2, 3, 4)}
PILA, PILB = 8, 9
DEFAULT = dict(kappa=1e4, shim_min=620.0, w_shim=300.0, w_rf=2.0, w_dc=2.0)


def rf_col(C):
    C = np.asarray(C, float)
    return C[:, 0] if C.shape[1] == 1 else C[:, PILA] - C[:, PILB]


def rf_from_C(C):
    v = rf_col(C)
    return {f'C{l}2': KAPPA[l] * float(v[I_L2[l]]) for l in (2, 3, 4)}


def rf_G(C, l):
    """dC_l2^RF / dC (ncoef, E)."""
    C = np.asarray(C, float)
    G = np.zeros_like(C)
    if C.shape[1] == 1:
        G[I_L2[l], 0] = KAPPA[l]
    else:
        G[I_L2[l], PILA] = KAPPA[l]
        G[I_L2[l], PILB] = -KAPPA[l]
    return G


def dc_terms(C, spec):
    """DC FoMs + dV/dC, dpen/dC, dEx/dC, dEz/dC from adjoint.objective_and_grad."""
    C = np.asarray(C, float)
    d_ref = spec.get('d_ref', None)
    fo = objective_and_grad(C, None if (d_ref is None or d_ref <= 0) else float(d_ref),
                            float(spec.get('kappa', DEFAULT['kappa'])), float(spec.get('shim_min', DEFAULT['shim_min'])),
                            float(spec.get('w_shim', DEFAULT['w_shim'])))
    # split G = dV/dC - dpen/dC
    Ct = torch.as_tensor(C[:, :8], dtype=DT).requires_grad_(True)
    Ex, Ez = shim_ranges(Ct)
    sm, ws = float(spec.get('shim_min', DEFAULT['shim_min'])), float(spec.get('w_shim', DEFAULT['w_shim']))
    pen = ws * (torch.relu(1.0 - Ex / sm) ** 2 + torch.relu(1.0 - Ez / sm) ** 2)
    G_pen = np.zeros_like(C)
    if float(pen) > 0:
        pen.backward()
        G_pen[:, :8] = Ct.grad.numpy()
    G_V = fo['G'] + G_pen
    return dict(F=fo['F'], J=fo['J'], V=fo['V'], d22=fo['d22'], anh=fo['anh'], Ex=fo['Ex'], Ez=fo['Ez'],
                pen=fo['pen'], d_ref=fo['d_ref'], a_bias=fo['a'], G_F=fo['G'], G_V=G_V, G_pen=G_pen,
                G_Ex=fo['G_Ex'], G_Ez=fo['G_Ez'])


def build(C, spec):
    """spec: dict(mode='joint'|'dc'|'rf', want=[names], w_rf, w_dc, C22_0, V_0, d_ref, kappa,
    shim_min, w_shim).  Returns (values dict, [(name, G)])."""
    C = np.asarray(C, float)
    mode = spec.get('mode', 'joint')
    if mode == 'none':                       # 2026-10-02 (E2E5): forward only -- C (and Q) for a client-side objective, no server objective
        return {}, []
    if mode == 'anh':                        # anharmonicity co-design (2026-09-21 spec): pkg/anh_objective.py
        import anh_objective as AO
        return AO.build(C, spec)
    if mode == 'fp':                         # full-potential anharmonicity objective (2026-09-25): pkg/fp_objective.py
        import fp_objective as FP
        return FP.build(C, spec)
    if mode == 'chain':                      # 2026-09-28 (e2e fidelity): client-supplied dF/dC matrices, chained through the adjoint only
        objs = [(str(nm), np.asarray(g, float).reshape(C.shape)) for nm, g in spec['G_list']]
        return dict(spec.get('values', {})), objs
    vals, objs = {}, []
    if mode in ('joint', 'rf', 'dc'):
        if C.shape[1] == 1 or mode == 'rf':
            rf = rf_from_C(C)
            vals.update(rf)
        else:
            vals.update(rf_from_C(C))
    want = list(spec.get('want', []))
    if mode == 'rf':
        for l, nm in ((2, 'C22'), (3, 'C32'), (4, 'C42')):
            if nm in want or not want:
                objs.append((nm, rf_G(C, l)))
        return vals, objs
    dc = dc_terms(C, spec)
    for k in ('F', 'J', 'V', 'd22', 'anh', 'Ex', 'Ez', 'pen', 'd_ref'):
        vals[k] = float(dc[k])
    vals['a_bias'] = np.asarray(dc['a_bias'], float)
    if mode == 'dc':
        objs.append(('Fdc', dc['G_F']))
        if 'Ex' in want or not want:
            objs.append(('Ex', dc['G_Ex']))
        if 'Ez' in want or not want:
            objs.append(('Ez', dc['G_Ez']))
        return vals, objs
    # joint
    w_rf, w_dc = float(spec.get('w_rf', DEFAULT['w_rf'])), float(spec.get('w_dc', DEFAULT['w_dc']))
    C22_0, V_0 = float(spec['C22_0']), float(spec['V_0'])
    C22, V, pen = vals['C22'], vals['V'], vals['pen']
    Fj = w_rf * np.log(abs(C22) / C22_0) + w_dc * (np.log(V / V_0) - pen / V_0)
    vals['Fj'] = float(Fj)
    vals['Frf'] = float(w_rf * np.log(abs(C22) / C22_0))
    vals['Fdcn'] = float(w_dc * (np.log(V / V_0) - pen / V_0))
    Gj = w_rf * rf_G(C, 2) / C22 + w_dc * (dc['G_V'] / V - dc['G_pen'] / V_0)
    objs.append(('Fj', Gj))
    table = {'C22': lambda: rf_G(C, 2), 'C32': lambda: rf_G(C, 3), 'C42': lambda: rf_G(C, 4),
             'Ex': lambda: dc['G_Ex'], 'Ez': lambda: dc['G_Ez'], 'V': lambda: dc['G_V'], 'Fdc': lambda: dc['G_F']}
    for nm in (want or ['C32', 'C42', 'Ex', 'Ez']):
        if nm in table and nm != 'Fj':
            objs.append((nm, table[nm]()))
    return vals, objs
