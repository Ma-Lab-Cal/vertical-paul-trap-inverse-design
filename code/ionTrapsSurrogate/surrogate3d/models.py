"""models.py -- surrogate networks, whitening, Sobolev losses and the exact downstream physics.

Two models (literature review, PLAN3D section 4):
  RF : z_rf -> [ln C22, C32 / CAP3, C42 / CAP4]                     (3 outputs, exact gradient labels)
  DC : [z_rf, z_dc] -> the 48 x 10 coefficient block C[l = 1..6, :] (480 outputs), whitened by a
       full-rank PCA of the training block; V, d22, anh, Ex, Ez are computed EXACTLY from the
       prediction by the campaign's own objective code (kept outside the network).
Sobolev training: for every scalar s with a gradient label g_s = ds/dz (adjoint), the network's
ds/dz is obtained by one backward pass of the scalar functional s(C_pred(z)) (RF: the output
itself; DC: vec(G_s) . vec(C_pred) with G_s = ds/dC evaluated at the label, i.e. the exact
linearisation of the downstream physics), and matched to g_s in whitened units.
Everything here is plain torch so it runs unchanged on Modal or locally.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn as nn

CAP3, CAP4 = 6.3540395829648445e-06, 9.14557753906621e-05
DC_ROWS = np.arange(1, 49)


# ------------------------------------------------------------------ nets
class MLP(nn.Module):
    def __init__(self, n_in, n_out, width=256, depth=4, act='silu'):
        super().__init__()
        A = {'silu': nn.SiLU, 'gelu': nn.GELU, 'tanh': nn.Tanh}[act]
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), A()]
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class Whitener:
    """affine map y -> (y - mu) @ W  (W = P / sqrt(lam) for PCA whitening, or 1/std diagonal)."""

    def __init__(self, mu, W, Winv):
        self.mu, self.W, self.Winv = mu, W, Winv

    @classmethod
    def diagonal(cls, Y):
        mu, sd = Y.mean(0), Y.std(0) + 1e-12
        return cls(mu, np.diag(1.0 / sd), np.diag(sd))

    @classmethod
    def pca(cls, Y, rank=None, floor=1e-12):
        mu = Y.mean(0)
        U, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
        lam = (s ** 2) / max(len(Y) - 1, 1)
        if rank is not None:
            Vt, lam = Vt[:rank], lam[:rank]
        keep = lam > floor * lam[0]
        Vt, lam = Vt[keep], lam[keep]
        W = Vt.T / np.sqrt(lam)[None, :]
        Winv = np.sqrt(lam)[:, None] * Vt
        return cls(mu, W, Winv)

    def fwd(self, Y):
        return (Y - self.mu) @ self.W

    def inv(self, T):
        return T @ self.Winv + self.mu

    def to_dict(self):
        return dict(mu=self.mu.tolist(), W=self.W.tolist(), Winv=self.Winv.tolist())

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d['mu']), np.array(d['W']), np.array(d['Winv']))


# ------------------------------------------------------------------ targets
def rf_targets(Y_rf):
    """[C22, C32, C42] (RF units) -> [ln|C22|, C32/CAP3, C42/CAP4]."""
    return np.column_stack([np.log(np.abs(Y_rf[:, 0])), Y_rf[:, 1] / CAP3, Y_rf[:, 2] / CAP4])


def rf_target_grads(Y_rf, G_rf):
    """G_rf (n, 6, d) = d[C22, C32, C42, Ex, Ez, V]/dz -> (n, 3, d) gradients of the RF targets."""
    return np.stack([G_rf[:, 0] / Y_rf[:, 0][:, None], G_rf[:, 1] / CAP3, G_rf[:, 2] / CAP4], axis=1)


def rf_from_targets(T):
    return np.column_stack([np.exp(T[:, 0]), T[:, 1] * CAP3, T[:, 2] * CAP4])


# ------------------------------------------------------------------ Sobolev loss helpers
def scalar_grads(model, x, functionals):
    """x (b, d) requires_grad; functionals: list of callables out(b, n_out) -> s(b,). Returns
    (out, list of ds/dx (b, d)) with create_graph=True so the loss can be back-propagated."""
    out = model(x)
    grads = []
    for f in functionals:
        s = f(out).sum()
        (g,) = torch.autograd.grad(s, x, create_graph=True)
        grads.append(g)
    return out, grads


class SobolevCfg:
    def __init__(self, lam_max=1.0, warmup_frac=0.3, grad_names=None, grad_w=None):
        self.lam_max, self.warmup_frac = lam_max, warmup_frac
        self.grad_names = grad_names or []
        self.grad_w = grad_w or {}

    def lam(self, step, total):
        f = min(1.0, step / max(1.0, self.warmup_frac * total))
        return self.lam_max * f


def cosine_lr(step, total, lr0, lr_min_frac=0.01, warm=200):
    if step < warm:
        return lr0 * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return lr0 * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * t)))


# ------------------------------------------------------------------ exact downstream physics on a predicted C
def dc_values_from_block(block, C_ref=None, d_ref=3.785782e-05):
    """block (48, 10) rows l = 1..6 -> full C (81, 10) (other rows from C_ref or zero) -> exact
    V, d22, anh, Ex, Ez, pen via the campaign's objective code.  Needs the DC repo on sys.path."""
    from surrogate3d.paths import CO
    C = np.zeros((81, 10)) if C_ref is None else np.array(C_ref, float)
    C[DC_ROWS] = block
    t = CO.dc_terms(C, dict(d_ref=d_ref))
    return dict(V=t['V'], d22=t['d22'], anh=t['anh'], Ex=t['Ex'], Ez=t['Ez'], pen=t['pen'], F=t['F'], C=C)
