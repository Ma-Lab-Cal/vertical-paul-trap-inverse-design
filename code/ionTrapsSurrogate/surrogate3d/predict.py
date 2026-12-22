"""predict.py -- user-facing surrogate API.

    from surrogate3d.predict import Surrogate
    S = Surrogate()                          # loads models3d/<rf_tag>, <dc_tag> named in models3d/CURRENT.json
    out = S.evaluate(phi, spec)              # phi (13,30,2) design frame, spec = PadSpec (or path to spec .npz)
    out['C22'], out['C32'], out['C42']       # RF units (as the campaigns report them)
    out['V'], out['d22'], out['anh'], out['Ex'], out['Ez'], out['Fj']   # exact physics on the predicted C block
    out['C']                                 # (81, 10) predicted coefficient block (rows l = 1..6), l = 0, 7, 8 = 0
    out['sd_rf'], out['sd_dc']               # ensemble spread of the whitened targets (out-of-support alarm)
    z = S.coords(phi, spec)                  # reduced coordinates (z_rf, z_dc) actually fed to the networks
    g = S.gradient(phi, spec, 'Fj')          # d Fj / d z_rf, d Fj / d z_dc (torch autograd through the ensembles,
                                             #   exact envelope gradient of the QP); also 'C22', 'C32', 'C42', 'V', 'Ex', 'Ez'
    g_phi = S.gradient_phi(phi, spec, 'C22') # chained to the raw RF control points (13,30,2) via the basis

The reduced coordinates are the projections of PLAN3D's descriptors: z_rf = M_rf^T (phi - phi0),
z_dc = M_dc^T [sd_out, sd_in, CB_W a_cb] with sd the signed distance of the seed chart samples to
the pad polygons.  Anything off the span of the basis is invisible to the surrogate (the residual
norm is returned as out['resid_dc_um'] for diagnostics).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from surrogate3d import paths as P
from surrogate3d import basis as BS
from surrogate3d import models as M
from surrogate3d.evaluate import Ensemble
from surrogate3d.paths import CO, G

CURRENT = os.path.join(P.MODELS, 'CURRENT.json')


class Surrogate:
    BAND_CAPS = 300.0          # |C32| (caps) inside which the cap-band RF model, if any, supplies C32 / C42

    def __init__(self, rf_tag=None, dc_tag=None, basis_path=BS.BASIS_FILE, rf_band_tag=None, ax_tag=None):
        if rf_tag is None or dc_tag is None:
            cur = json.load(open(CURRENT))
            rf_tag, dc_tag = rf_tag or cur['rf'], dc_tag or cur['dc']
        self.rf = Ensemble.load(rf_tag)
        self.dc = Ensemble.load(dc_tag)
        self.rf_band = Ensemble.load(rf_band_tag) if rf_band_tag else None   # trained on |C32| <= BAND_CAPS only
        self.ax = Ensemble.load(ax_tag) if ax_tag else None                  # axial group entries (surrogate3d.axial), overrides the block's
        self.basis = BS.Basis.load(basis_path)
        from surrogate3d import geometry as GM
        self.dcf = GM.DCFrame()
        self.rff = GM.RFFrame()
        self.tags = dict(rf=rf_tag, dc=dc_tag, rf_band=rf_band_tag, ax=ax_tag)

    # ------------------------------------------------------------ coordinates
    def coords(self, phi, spec):
        if isinstance(spec, str):
            spec = G.PadSpec.from_npz(spec)
        z_rf = self.basis.z_rf(self.rff.v(phi))
        x = BS.dc_ambient(*self.dcf.descriptor(spec))
        z_dc = self.basis.z_dc(x)
        resid = float(np.linalg.norm(self.basis.residual_dc(x)[:-self.dcf.n_cb]) / np.sqrt(self.dcf.n['OUT'] + self.dcf.n['IN']))
        return z_rf, z_dc, resid

    def _rf_keep(self):
        return [i for i, n in enumerate(self.basis.names_rf) if n.startswith('rf_pca') or n.startswith('rf_tip')]

    def _inputs(self, z_rf, z_dc, ens):
        if ens.cfg['inputs'] == 'rf':
            return z_rf
        if ens.cfg['inputs'] == 'dc':
            return z_dc
        if ens.cfg['inputs'] == 'dcrfpca':
            return np.concatenate([np.asarray(z_rf)[self._rf_keep()], z_dc])
        return np.concatenate([z_rf, z_dc])

    # ------------------------------------------------------------ values
    def _band_cols(self):
        return list(self.rf_band.res.get('rf_cols') or [0, 1, 2])

    def evaluate_z(self, z_rf, z_dc, d_ref=P.OBJ_SPEC['d_ref'], z_desc=None):
        """z_desc: the DESCRIPTOR DC coordinates for the cap-band model (whose DC input is the descriptor, the
        pads move C32 by ~20 caps); defaults to z_dc (correct when z_dc is itself the descriptor)."""
        t_rf, sd_rf = self.rf.predict(self._inputs(z_rf, z_dc, self.rf)[None])
        if self.rf_band is not None:
            cols = self._band_cols()
            t_b, sd_b = self.rf_band.predict(self._inputs(z_rf, z_dc if z_desc is None else z_desc, self.rf_band)[None])
            k32 = cols.index(1) if 1 in cols else None
            if k32 is not None and abs(t_b[0, k32]) < self.BAND_CAPS and abs(t_rf[0, 1]) < 2 * self.BAND_CAPS:
                for k, c in enumerate(cols):
                    if c in (1, 2):
                        t_rf[0, c], sd_rf[0, c] = t_b[0, k], sd_b[0, k]
        Yrf = M.rf_from_targets(t_rf)[0]
        blk, sd_dc = self.dc.predict(self._inputs(z_rf, z_dc, self.dc)[None])
        blk = blk[0].reshape(48, 10)
        if self.ax is not None:                   # the dedicated axial model supplies the (l,0) group sums, l = 1..4
            from surrogate3d import axial as AX
            y_ax, _ = self.ax.predict(self._inputs(z_rf, z_dc, self.ax)[None])
            Cf = np.zeros((81, 10))
            Cf[M.DC_ROWS] = blk
            blk = AX.override(Cf, y_ax[0])[M.DC_ROWS]
        r = M.dc_values_from_block(blk, C_ref=None, d_ref=d_ref)
        out = dict(C22=float(Yrf[0]), C32=float(Yrf[1]), C42=float(Yrf[2]), V=r['V'], d22=r['d22'], anh=r['anh'],
                   Ex=r['Ex'], Ez=r['Ez'], pen=r['pen'], C=r['C'], sd_rf=sd_rf[0], sd_dc=float(np.mean(sd_dc)))
        w_rf, w_dc = P.OBJ_SPEC['w_rf'], P.OBJ_SPEC['w_dc']
        out['Fj'] = float(w_rf * np.log(abs(out['C22']) / P.OBJ_SPEC['C22_0']) + w_dc * (np.log(out['V'] / P.OBJ_SPEC['V_0']) - out['pen'] / P.OBJ_SPEC['V_0']))
        return out

    def evaluate(self, phi, spec):
        z_rf, z_dc, resid = self.coords(phi, spec)
        out = self.evaluate_z(z_rf, z_dc)
        out.update(z_rf=z_rf, z_dc=z_dc, resid_dc_um=resid * 1e3)
        return out

    # ------------------------------------------------------------ gradients (torch autograd)
    def gradient_z(self, z_rf, z_dc, name, d_ref=P.OBJ_SPEC['d_ref']):
        """d name / d z_rf, d name / d z_dc for name in C22, C32, C42, V, Ex, Ez, Fj (V, Ex, Ez, Fj through
        the exact dX/dC of the QP / shim problems evaluated at the PREDICTED block)."""
        zr = torch.as_tensor(np.asarray(z_rf, float), dtype=torch.float64).requires_grad_(True)
        zd = torch.as_tensor(np.asarray(z_dc, float), dtype=torch.float64).requires_grad_(True)

        keep = torch.as_tensor(self._rf_keep())

        def inp(ens):
            if ens.cfg['inputs'] == 'rf':
                return zr[None]
            if ens.cfg['inputs'] == 'dc':
                return zd[None]
            if ens.cfg['inputs'] == 'dcrfpca':
                return torch.cat([zr[keep], zd])[None]
            return torch.cat([zr, zd])[None]
        t_rf = self.rf.forward_members(inp(self.rf)).mean(0)[0]          # [lnC22, C32n, C42n]
        if name in ('C22', 'C32', 'C42'):
            s = {'C22': torch.exp(t_rf[0]), 'C32': t_rf[1] * M.CAP3, 'C42': t_rf[2] * M.CAP4}[name]
        else:
            blk = self.dc.forward_members(inp(self.dc)).mean(0)[0]        # (480,) volts
            C_np = np.zeros((81, 10))
            C_np[M.DC_ROWS] = blk.detach().numpy().reshape(48, 10)
            t = CO.dc_terms(C_np, dict(d_ref=d_ref))                       # exact QP at the prediction
            GV = torch.as_tensor(t['G_V'][M.DC_ROWS].ravel(), dtype=torch.float64)
            V = t['V'] + ((blk - blk.detach()) * GV).sum()                 # value + exact first-order chain
            if name == 'V':
                s = V
            elif name in ('Ex', 'Ez'):
                Gs = torch.as_tensor(t['G_' + name][M.DC_ROWS].ravel(), dtype=torch.float64)
                s = t[name] + ((blk - blk.detach()) * Gs).sum()
            elif name == 'Fj':
                C22 = torch.exp(t_rf[0])
                w_rf, w_dc = P.OBJ_SPEC['w_rf'], P.OBJ_SPEC['w_dc']
                Gpen = torch.as_tensor(t['G_pen'][M.DC_ROWS].ravel(), dtype=torch.float64)
                pen = t['pen'] + ((blk - blk.detach()) * Gpen).sum()
                s = w_rf * torch.log(C22 / P.OBJ_SPEC['C22_0']) + w_dc * (torch.log(V / P.OBJ_SPEC['V_0']) - pen / P.OBJ_SPEC['V_0'])
            else:
                raise ValueError(name)
        g_rf, g_dc = torch.autograd.grad(s, [zr, zd], allow_unused=True)
        return (float(s), np.zeros_like(z_rf) if g_rf is None else g_rf.numpy(),
                np.zeros_like(z_dc) if g_dc is None else g_dc.numpy())


    # ------------------------------------------------------------ all gradients in one backward
    ALL_NAMES = ('C22', 'C32', 'C42', 'V', 'Ex', 'Ez', 'pen', 'Fj')

    def gradients_z(self, z_rf, z_dc, names=ALL_NAMES, d_ref=P.OBJ_SPEC['d_ref'], norm=None, w_rf=None, w_dc=None, z_desc=None):
        """One forward of both ensembles, one batched backward: {name: (value, g_rf, g_dc)} for every
        requested name.  Fj = w_rf ln(|C22| / C22_0) + w_dc (ln(V / V_0) - pen / V_0) with the given
        normalisation (default OBJ_SPEC).  Same numbers as gradient_z, ~5x faster for 7 names."""
        norm = {**dict(C22_0=P.OBJ_SPEC['C22_0'], V_0=P.OBJ_SPEC['V_0']), **(norm or {})}
        w_rf = P.OBJ_SPEC['w_rf'] if w_rf is None else w_rf
        w_dc = P.OBJ_SPEC['w_dc'] if w_dc is None else w_dc
        zr = torch.as_tensor(np.asarray(z_rf, float), dtype=torch.float64).requires_grad_(True)
        zd = torch.as_tensor(np.asarray(z_dc, float), dtype=torch.float64).requires_grad_(True)
        keep = torch.as_tensor(self._rf_keep())

        def inp(ens):
            if ens.cfg['inputs'] == 'rf':
                return zr[None]
            if ens.cfg['inputs'] == 'dc':
                return zd[None]
            if ens.cfg['inputs'] == 'dcrfpca':
                return torch.cat([zr[keep], zd])[None]
            return torch.cat([zr, zd])[None]
        t_rf = self.rf.forward_members(inp(self.rf)).mean(0)[0]
        if self.rf_band is not None:
            cols = self._band_cols()
            if z_desc is not None and self.rf_band.cfg['inputs'] != 'rf':
                zdesc_t = torch.as_tensor(np.asarray(z_desc, float), dtype=torch.float64)      # constant: no gradient through the pads
                xb = torch.cat([zr, zdesc_t])[None] if self.rf_band.cfg['inputs'] == 'rfdc' else torch.cat([zr[keep], zdesc_t])[None]
            else:
                xb = inp(self.rf_band)
            t_b = self.rf_band.forward_members(xb).mean(0)[0]
            k32 = cols.index(1) if 1 in cols else None
            if k32 is not None and abs(float(t_b[k32])) < self.BAND_CAPS and abs(float(t_rf[1])) < 2 * self.BAND_CAPS:
                parts = [t_rf[0], t_rf[1], t_rf[2]]
                for k, c in enumerate(cols):
                    if c in (1, 2):
                        parts[c] = t_b[k]
                t_rf = torch.stack(parts)
        blk = self.dc.forward_members(inp(self.dc)).mean(0)[0]
        C_np = np.zeros((81, 10))
        C_np[M.DC_ROWS] = blk.detach().numpy().reshape(48, 10)
        t = CO.dc_terms(C_np, dict(d_ref=d_ref))
        dblk = blk - blk.detach()

        def lin(name, key):
            Gm = torch.as_tensor(t[key][M.DC_ROWS].ravel(), dtype=torch.float64)
            return t[name] + (dblk * Gm).sum()
        C22 = torch.exp(t_rf[0])
        sc = dict(C22=C22, C32=t_rf[1] * M.CAP3, C42=t_rf[2] * M.CAP4,
                  V=lin('V', 'G_V'), Ex=lin('Ex', 'G_Ex'), Ez=lin('Ez', 'G_Ez'), pen=lin('pen', 'G_pen'))
        sc['Fj'] = w_rf * torch.log(C22 / norm['C22_0']) + w_dc * (torch.log(sc['V'] / norm['V_0']) - sc['pen'] / norm['V_0'])
        s = torch.stack([sc[n] for n in names])
        eye = torch.eye(len(names), dtype=torch.float64)
        g_rf, g_dc = torch.autograd.grad(s, [zr, zd], grad_outputs=eye, is_grads_batched=True, allow_unused=True)
        g_rf = np.zeros((len(names), len(z_rf))) if g_rf is None else g_rf.numpy()
        g_dc = np.zeros((len(names), len(z_dc))) if g_dc is None else g_dc.numpy()
        return {n: (float(s[i]), g_rf[i], g_dc[i]) for i, n in enumerate(names)}

    def gradient(self, phi, spec, name):
        z_rf, z_dc, _ = self.coords(phi, spec)
        return self.gradient_z(z_rf, z_dc, name)

    def gradient_phi(self, phi, spec, name):
        """d name / d phi (13,30,2) = M_rf @ d name / d z_rf (the RF chain is linear and exact)."""
        s, g_rf, g_dc = self.gradient(phi, spec, name)
        return s, (self.basis.M_rf @ g_rf).reshape(13, 30, 2), g_dc


if __name__ == '__main__':
    import sys
    S = Surrogate()
    zs, phi0 = G.load_rf_init()
    from surrogate3d import seed as SD
    s0 = SD.seed()
    out = S.evaluate(phi0, s0['spec0'])
    print('seed prediction:', {k: (round(v, 6) if isinstance(v, float) else None) for k, v in out.items() if isinstance(v, float)})
    print('reference (gates_init): C22 0.566701 C32 -1.0766e-4 C42 -9.055e-4 V 0.427358 Ex 1644 Ez 1530')
    for nm in ('C22', 'V', 'Fj'):
        v, g_rf, g_dc = S.gradient(phi0, s0['spec0'], nm)
        print(f'  d{nm}: value {v:.6f} |g_rf| {np.linalg.norm(g_rf):.4g} |g_dc| {np.linalg.norm(g_dc):.4g}')
