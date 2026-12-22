"""evaluate.py -- load trained ensembles, predict, and score them against the BEM labels.

    python -m surrogate3d.evaluate --rf rf_v1 --dc dc_v1 [--split test|ood|val]

RF metrics : C22 relative error, C32 / C42 absolute error (vs the caps 6.354e-6 / 9.146e-5) and
             vs the remesh noise floor (3e-7), R^2, gradient cosine / relative norm error of the
             ensemble-mean gradient vs the adjoint labels, ensemble-spread calibration.
DC metrics : whitened block RMSE, per-row relative error of the 48 x 10 block, and the END-TO-END
             errors of V, d22, anh, Ex, Ez computed EXACTLY from the predicted block (the campaign's
             objective code) vs the labels; gradient cosine of V through the exact chain.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import torch

from surrogate3d import paths as P
from surrogate3d import models as M
from surrogate3d.paths import CO

MODELS = P.MODELS


class Ensemble:
    """ensemble of MLPs + input standardisation + output whitening; torch, differentiable."""

    def __init__(self, res):
        self.res = res
        self.block = res['block']
        self.cfg = res['cfg']
        self.xm = torch.as_tensor(res['xm'], dtype=torch.float64)
        self.xs = torch.as_tensor(res['xs'], dtype=torch.float64)
        self.wh = M.Whitener.from_dict(res['wh'])
        self.Winv = torch.as_tensor(self.wh.Winv, dtype=torch.float64)
        self.mu = torch.as_tensor(self.wh.mu, dtype=torch.float64)
        self.names = res['names']
        n_in, n_out = len(res['xm']), self.wh.W.shape[1]
        self.members = []
        for m in res['members']:
            net = M.MLP(n_in, n_out, self.cfg['width'], self.cfg['depth'], self.cfg['act']).double()
            net.load_state_dict({k: torch.as_tensor(v) for k, v in m['state'].items()})
            net.eval()
            self.members.append(net)

    @classmethod
    def load(cls, tag):
        with open(os.path.join(MODELS, tag, 'result.pkl'), 'rb') as f:
            return cls(pickle.load(f))

    def forward_members(self, z):
        """z (b, d) torch float64 raw reduced coords -> (n_members, b, n_targets) in ORIGINAL target units."""
        x = (z - self.xm) / self.xs
        outs = torch.stack([net(x) for net in self.members])            # whitened
        return outs @ self.Winv + self.mu

    def predict(self, z):
        z = torch.as_tensor(np.asarray(z, float), dtype=torch.float64)
        with torch.no_grad():
            y = self.forward_members(z)
        return y.mean(0).numpy(), y.std(0).numpy()

    def predict_with_grad(self, z, functional=None):
        """mean prediction and d(mean)/dz; functional: callable on (b, n_targets) -> (b,) scalar
        (default: each target separately -> Jacobian (b, n_targets, d))."""
        z = torch.as_tensor(np.asarray(z, float), dtype=torch.float64).requires_grad_(True)
        y = self.forward_members(z).mean(0)
        if functional is not None:
            s = functional(y)
            (g,) = torch.autograd.grad(s.sum(), z)
            return s.detach().numpy(), g.numpy()
        J = []
        for k in range(y.shape[1]):
            (g,) = torch.autograd.grad(y[:, k].sum(), z, retain_graph=True)
            J.append(g)
        return y.detach().numpy(), torch.stack(J, 1).numpy()


def inputs_for(ds, cfg):
    if cfg['inputs'] == 'rf':
        return ds['Z_rf'], ds['G_rf']
    if cfg['inputs'] == 'dc':
        return ds['Z_dc'], ds['G_dc']
    if cfg['inputs'] == 'dcrfpca':
        from surrogate3d import basis as BS
        names_rf = BS.Basis.load().names_rf
        keep = [i for i, n in enumerate(names_rf) if n.startswith('rf_pca') or n.startswith('rf_tip')]
        return np.concatenate([ds['Z_rf'][:, keep], ds['Z_dc']], axis=1), np.concatenate([ds['G_rf'][:, :, keep], ds['G_dc']], axis=2)
    return np.concatenate([ds['Z_rf'], ds['Z_dc']], axis=1), np.concatenate([ds['G_rf'], ds['G_dc']], axis=2)


def cosine_rows(A, B):
    num = (A * B).sum(-1)
    den = np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1) + 1e-30
    return num / den


def eval_rf(ens, ds, split, near=None):
    sel = ds['split'] == split
    if near:
        from surrogate3d.train import near_mask
        sel = sel & near_mask(ds, near)
    Z, G = inputs_for(ds, ens.cfg)
    Z, G = Z[sel], G[sel]
    Y = ds['Y_rf'][sel]
    T, J = ens.predict_with_grad(Z)                   # targets [lnC22, C32n, C42n], J (b, 3, d)
    _, sd = ens.predict(Z)
    cols = ens.res.get('rf_cols') or [0, 1, 2]
    if len(cols) < 3:                                   # subset model (e.g. C32 only): fill the other targets with the labels
        Tfull = M.rf_targets(Y).copy()
        Tfull[:, cols] = T
        T = Tfull
    Yp = M.rf_from_targets(T)
    out = {}
    out['C22_rel_rmse'] = float(np.sqrt(np.mean((Yp[:, 0] / Y[:, 0] - 1) ** 2)))
    out['C22_rel_median'] = float(np.median(np.abs(Yp[:, 0] / Y[:, 0] - 1)))
    for k, nm, cap in ((1, 'C32', M.CAP3), (2, 'C42', M.CAP4)):
        e = Yp[:, k] - Y[:, k]
        out[f'{nm}_abs_rmse'] = float(np.sqrt(np.mean(e ** 2)))
        out[f'{nm}_abs_median'] = float(np.median(np.abs(e)))
        out[f'{nm}_rmse_over_cap'] = float(out[f'{nm}_abs_rmse'] / cap)
        out[f'{nm}_R2'] = float(1 - np.mean(e ** 2) / np.var(Y[:, k]))
    out['lnC22_R2'] = float(1 - np.mean((T[:, 0] - np.log(np.abs(Y[:, 0]))) ** 2) / np.var(np.log(np.abs(Y[:, 0]))))
    # gradients: targets' gradients vs labels
    Gt = M.rf_target_grads(Y, G)                     # (b, 3, d)
    Gm = ds['Gmask_rf'][sel] if 'Gmask_rf' in ds else np.ones((sel.sum(), 6), bool)
    for k, nm in enumerate(('lnC22', 'C32n', 'C42n')):
        ok = Gm[:, k]
        cos = cosine_rows(J[ok, k], Gt[ok, k])
        rn = np.linalg.norm(J[ok, k] - Gt[ok, k], axis=1) / (np.linalg.norm(Gt[ok, k], axis=1) + 1e-30)
        out[f'grad_{nm}_cos_median'] = float(np.median(cos))
        out[f'grad_{nm}_cos_p10'] = float(np.percentile(cos, 10))
        out[f'grad_{nm}_relnorm_median'] = float(np.median(rn))
    # calibration of the ensemble spread on lnC22
    zsc = (T[:, 0] - np.log(np.abs(Y[:, 0]))) / (sd[:, 0] + 1e-12)
    out['lnC22_within_2sigma'] = float(np.mean(np.abs(zsc) < 2))
    out['n'] = int(sel.sum())
    return out, dict(Yp=Yp, Y=Y, sd=sd, J=J, Gt=Gt)


def eval_dc(ens, ds, split, d_ref=3.785782e-05, near=None):
    m = ds['split'] == split
    if near:
        from surrogate3d.train import near_mask
        m = m & near_mask(ds, near)
    sel = np.nonzero(m)[0]
    Z, G = inputs_for(ds, ens.cfg)
    Yb = ds['Y_dc'].reshape(len(ds['Y_dc']), -1)
    Bp, _ = ens.predict(Z[sel])                        # (b, 480) block in volts
    out = {}
    e = Bp - Yb[sel]
    row_scale = np.sqrt((Yb[ds['split'] == 'train'] ** 2).mean(0)) + 1e-30
    out['block_rel_rmse_rowscaled'] = float(np.sqrt(np.mean((e / row_scale) ** 2)))
    # per-l error
    ls = np.repeat(np.arange(1, 7), [3, 5, 7, 9, 11, 13])
    lrows = np.repeat(ls, 10)
    out['block_rel_rmse_by_l'] = {int(l): float(np.sqrt(np.mean((e[:, lrows == l] / row_scale[lrows == l]) ** 2))) for l in range(1, 7)}
    # end-to-end exact physics on the predicted block
    keys = ['V', 'd22', 'anh', 'Ex', 'Ez']
    vk = [str(s) for s in ds['val_keys']]
    true = {k: ds['V'][sel][:, vk.index(k)] for k in keys}
    pred = {k: [] for k in keys}
    rf_pred = []
    for i, j in enumerate(sel):
        r = M.dc_values_from_block(Bp[i].reshape(48, 10), C_ref=ds['C'][j], d_ref=d_ref)
        for k in keys:
            pred[k].append(r[k])
        rf_pred.append([CO.rf_from_C(r['C'])[k] for k in ('C22', 'C32', 'C42')])
    for k in keys:
        pk, tk = np.array(pred[k]), true[k]
        rel = pk / tk - 1
        out[f'{k}_rel_rmse'] = float(np.sqrt(np.mean(rel ** 2)))
        out[f'{k}_rel_median'] = float(np.median(np.abs(rel)))
        out[f'{k}_abs_rmse'] = float(np.sqrt(np.mean((pk - tk) ** 2)))
    rf_pred = np.array(rf_pred)
    Y = ds['Y_rf'][sel]
    out['dcmodel_C22_rel_rmse'] = float(np.sqrt(np.mean((rf_pred[:, 0] / Y[:, 0] - 1) ** 2)))
    out['dcmodel_C32_abs_rmse'] = float(np.sqrt(np.mean((rf_pred[:, 1] - Y[:, 1]) ** 2)))
    out['dcmodel_C42_abs_rmse'] = float(np.sqrt(np.mean((rf_pred[:, 2] - Y[:, 2]) ** 2)))
    # gradient of V through the exact linearisation at the label (dV/dC from the label, envelope theorem)
    gname = [str(s) for s in ds['grad_names']]
    iV = gname.index('V')
    if 'GsC' in ds:
        GsC = ds['GsC'][sel, iV]                        # (b, 480)
        Gm = ds['Gmask_dc'][:, iV] & ds['Gmask_rf'][:, iV] if 'Gmask_dc' in ds else np.ones(len(ds['split']), bool)
        cos, rn = [], []
        for i, j in enumerate(sel):
            if not Gm[j]:
                continue
            gvec = torch.as_tensor(GsC[i], dtype=torch.float64)
            _, g = ens.predict_with_grad(Z[j:j + 1], functional=lambda y: (y * gvec).sum(1))
            cos.append(cosine_rows(g[0], G[j, iV]))
            rn.append(np.linalg.norm(g[0] - G[j, iV]) / (np.linalg.norm(G[j, iV]) + 1e-30))
        out['grad_V_cos_median'] = float(np.median(cos))
        out['grad_V_cos_p10'] = float(np.percentile(cos, 10))
        out['grad_V_relnorm_median'] = float(np.median(rn))
    out['n'] = int(len(sel))
    return out, dict(Bp=Bp, Y=Yb[sel], pred=pred, true=true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rf', default=None)
    ap.add_argument('--dc', default=None)
    ap.add_argument('--split', default='test')
    ap.add_argument('--near', type=float, default=None)
    ap.add_argument('--dataset', default=os.path.join(P.DATA, 'dataset.npz'))
    a = ap.parse_args()
    with np.load(a.dataset, allow_pickle=False) as z:
        ds = {k: z[k] for k in z.files}
    if a.dc and 'GsC' not in ds:
        from surrogate3d.train import add_scalar_functionals
        ds['GsC'] = add_scalar_functionals(ds)
    for tag, fn in ((a.rf, eval_rf), (a.dc, eval_dc)):
        if not tag:
            continue
        ens = Ensemble.load(tag)
        out, extra = fn(ens, ds, a.split, near=a.near)
        print(f'== {tag} ({ens.block}, inputs {ens.cfg["inputs"]}, {ens.cfg["members"]} members) on {a.split}' + (f' near<{a.near}' if a.near else '') + f' n={out["n"]}')
        for k, v in out.items():
            if k != 'n':
                print(f'   {k:32s} {v}')
        sfx = a.split + (f'_near{a.near:g}' if a.near else '')
        json.dump(out, open(os.path.join(MODELS, tag, f'metrics_{sfx}.json'), 'w'), indent=1)
        np.savez(os.path.join(MODELS, tag, f'preds_{sfx}.npz'), **{k: v for k, v in extra.items() if isinstance(v, np.ndarray)})


if __name__ == '__main__':
    main()
