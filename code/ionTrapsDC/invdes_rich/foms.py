"""foms.py -- figures of merit for the INVDES_RICH campaign.

Physical electrodes (columns of the coefficient matrix):
  0-3  OUT copies m=0..3      4-7 IN copies m=0..3
  8    PILLAR pair A (copies 0,2)   9  PILLAR pair B (copies 1,3)
  (centerbox + field + floor = ground)
Coefficients: Racah real solid harmonics about X0 = (0,0,0.180) mm, r0 = 1 um,
lmax 8 (dc_harmonics conventions, identical to dc_inverse_design.py).
Objective (dc_inverse_design.py, DC_INVERSE_PLAN.md):
  D = wrms * C  (ncoef, 10);  a* = box-QP(|a| <= 10 V) maximising
  d_t - lam * sum_{punish} d_j^2,  punish = 1 <= l <= 6, (l,m) != (2,2);
  J_clean = (d_t - lam*sum d_j^2) / d_ref,  lam = kappa / d_ref, kappa 1e4;
  anh = sqrt(sum_punish d_j^2) / d_t;  shims Ex (=Ey), Ez from the closed
  form on the pad columns (0..7).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DC = os.path.dirname(HERE)
for p in (DC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import dc_harmonics as H                       # noqa: E402
import dc_bias_opt as B                        # noqa: E402
from dc_inverse_design import shim_ranges      # noqa: E402
from rich_mesher import FAMILIES               # noqa: E402

X0 = np.array([0.0, 0.0, 0.180])
R0 = 1e-3
LMAX = 8
LMAX_PUNISH = 6
TARGET = (2, 2)
VMAX = 10.0
KAPPA = 1e4
N_ELEC = 10
RIDGE = 1e-9
ELEC_NAMES = ['OUT0', 'OUT1', 'OUT2', 'OUT3', 'IN0', 'IN1', 'IN2', 'IN3',
              'PILA', 'PILB']

_lm = H.lm_index(LMAX)
T_IDX = _lm.index(TARGET)
PUNISH = [i for i, (l, m) in enumerate(_lm)
          if 1 <= l <= LMAX_PUNISH and (l, m) != TARGET]
WRMS = H.cylinder_rms_weights(LMAX)


def drive_matrix(family, copy):
    """(N,4,10) volts on copy r of wedge panel j for each physical
    electrode: family f, physical copy m <-> (c_j + r) mod 4 == m."""
    N = len(family)
    D = np.zeros((N, 4, N_ELEC))
    fam = np.asarray(family)
    cp = np.asarray(copy)
    for r in range(4):
        m = (cp + r) % 4
        for e, f in ((0, 'OUT'), (4, 'IN')):
            fi = FAMILIES.index(f)
            for mm in range(4):
                D[(fam == fi) & (m == mm), r, e + mm] = 1.0
        fi = FAMILIES.index('PIL')
        D[(fam == fi) & (m % 2 == 0), r, 8] = 1.0
        D[(fam == fi) & (m % 2 == 1), r, 9] = 1.0
    return D


def foms_from_C(C, d_ref=None, kappa=KAPPA):
    """C (ncoef, 10) raw coefficients per volt -> dict of FoMs."""
    C = np.asarray(C, float)
    D = WRMS[:, None] * C
    if d_ref is None:
        d_ref = float(VMAX * np.abs(D[T_IDX]).sum())
    lam = kappa / d_ref
    a, info = B.solve_bias_qp(D, T_IDX, PUNISH, lam, vmax=VMAX, ridge=RIDGE)
    d = D @ a
    d_t = float(d[T_IDX])
    leak = float((d[PUNISH] ** 2).sum())
    J = (d_t - lam * leak) / d_ref
    V = J - RIDGE * float((a ** 2).sum()) / d_ref     # QP value function
    anh = float(np.sqrt(leak) / (abs(d_t) + 1e-300))
    Ex, Ez = shim_ranges(torch.as_tensor(C[:, :8]))
    return dict(J=float(J), V=float(V), d22=d_t, anh=anh, Ex=float(Ex), Ez=float(Ez),
                a=a.tolist(), d_ref=d_ref, lam=lam,
                kkt=float(info.get('kkt_residual', np.nan)),
                d=d.tolist())


def objective(f, shim_min=620.0, w_shim=300.0, bend=0.0):
    """Campaign objective (to MAXIMISE): J_clean - shim wall - bending."""
    pen = w_shim * (max(0.0, 1.0 - f['Ex'] / shim_min) ** 2
                    + max(0.0, 1.0 - f['Ez'] / shim_min) ** 2)
    return f['V'] - pen - bend, pen


def solve_local(tris, family, copy, infinity='neutral', device='cpu'):
    """CPU/GPU solve in this process (small meshes / validation)."""
    from c4gpu import C4GPU
    eng = C4GPU(np.asarray(tris, float), device=device, verbose=0)
    eng.factor()
    drv = drive_matrix(family, copy)
    sigma, c = eng.solve_multi(drv, infinity=infinity)
    C = eng.moments(sigma, X0, LMAX, R0)
    eng.free()
    return C


def payload_for(tris, family, copy, infinity='neutral'):
    from modal_solver import make_payload
    drv = drive_matrix(family, copy)
    return make_payload(tris, drv, X0, LMAX, R0, infinity=infinity)


def unpack(blob):
    from modal_solver import unpack_npz
    return unpack_npz(blob)


def fmt(f):
    return (f"J={f['J']:+.5f} d22={f['d22']:.6e} anh={f['anh']:.4e} "
            f"Ex={f['Ex']:.1f} Ez={f['Ez']:.1f} V/m")
