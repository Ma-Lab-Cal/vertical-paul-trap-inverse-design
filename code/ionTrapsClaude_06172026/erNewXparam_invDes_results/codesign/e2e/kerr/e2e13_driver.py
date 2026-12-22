"""e2e13_driver.py -- E2E13 multi-start (2026-10-12, user: "enforce the [pad-width] rule in the multi-start runs"): the E2E10 driver
(objective v4, every flag unchanged) with the fabrication rule PAD TOP WIDTH >= W_MIN (35 um: 15-um stem + 2 x 10-um undercut of the
20/5/5 print profile) ENFORCED.

Why the existing rule did not hold (E2E12 it 139: IN pad 14.4 um; E2E12R 28.8 um; the E2E10v2 init 23 um):
  - fastgeo.constraints_np row (c) is NON-forcing (rhs = w - min(W_MIN, w): "no further narrowing") and only where a width ray hits the
    opposite side at cos >= 0.8 and w <= 60 um;
  - the narrowing is done by push_aside_fast: when the RF step grows the blade foot, the RF pedestal (foot + 10 um) carves the pads to
    keep the 10-um gap.  That carve is outside the DC projection, so no pad row can see it (E2E12: IN 60 -> 29 um between it 15 and 20).
Enforcement (runtime patches only; ionTrapsSurrogate and the frozen baseline are not edited):
  1. DC step: width rows in the DRIVER's extra rows (fastgeo.constraints_np clamps every geometric rhs to >= 0, so its row (c) can never
     force): -(B_i + B_j / cos) . a <= max(w - W_MIN, -1 um) for every outline sample whose width ray (w <= W_MIN + 25 um, cos >= 0.5)
     crosses the pad.  Pads already below W_MIN (the E2E13A/B inits) are widened by <= 1 um per iteration.
  2. RF step: for every pad outline sample within W_MIN + 25 um of the limit that the RF pedestal can carve (its nearest pedestal part is
     the foot ring, within 18 um), a row  max(w - (W_MIN + 2 um), 0) + d(dist(p, foot))/dphi . dphi >= 0  (autograd through the blade
     builder: the foot may not advance into a pad at the limit; non-forcing -- retreating the foot does not regrow a carved pad).
  3. Every iteration logs the narrowest pad widths (erosion bisection of the IN / OUT caps): metrics pad_w_in_um, pad_w_out_um, pad_w_min_um.
  4. Iterate selection (e2e13_pick.py) requires pad_w_min_um >= W_MIN - 0.5 um.
Usage: as e2e10_driver.py plus  --pad-wmin <um> [35].
"""
import inspect
import math
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2e10_driver as D10                                                # noqa: E402  (patches E2E7Campaign.row_from / fmt)

D7, AD = D10.D7, D10.AD
WM = dict(target=0.035, step=0.001, sel=0.060, cos=0.5, rf_margin=0.002, rf_reach=0.018, band=0.025)
EXTRA_KEYS = ('pad_w_in_um', 'pad_w_out_um', 'pad_w_min_um', 'pad_rows_rf', 'pad_rows_dc')


def narrowest_width(P, d1=0.040, step=0.00025):
    """narrowest top width (mm) of polygon P: the smallest 2 d at which the erosion by d splits the polygon (upward scan in 0.25-um
    steps: a bisection fails here because a split-off piece vanishes at larger d and the erosion looks connected again)."""
    d = step
    while d <= d1:
        e = P.buffer(-d)
        if len([g for g in getattr(e, 'geoms', [e]) if not g.is_empty and g.area > 1e-9]) != 1:
            return 2 * d
        d += step
    return 2 * d1


# ---------------------------------------------------------------- 1. DC rows: forcing width rule (source patch of fastgeo.constraints_np)
def _patch_fastgeo():
    from surrogate3d import fastgeo as FG
    if getattr(FG.constraints_np, '_e2e13', False):
        return FG
    src = textwrap.dedent(inspect.getsource(FG.constraints_np))
    reps = [("wsel = np.nonzero(np.isfinite(w) & (jhit >= 0) & (w <= 0.060) & (cosj >= 0.8))[0]",
             "wsel = np.nonzero(np.isfinite(w) & (jhit >= 0) & (w <= _WM['target'] + _WM['band']) & (cosj >= _WM['cos']))[0]"),
            ("rhs.append(w[sel] - np.minimum(W_MIN, w[sel]))",
             "rhs.append(np.maximum(w[sel] - _WM['target'], -_WM['step'])); _WM['n_dc'] = _WM.get('n_dc', 0) + len(sel)")]
    for a, b in reps:
        if src.count(a) != 1:
            raise RuntimeError(f'fastgeo.constraints_np changed: cannot patch {a[:60]!r}')
        src = src.replace(a, b)
    ns = dict(FG.__dict__, _WM=WM)
    exec(compile(src, FG.__file__ + ' [E2E13 width rule]', 'exec'), ns)
    fn = ns['constraints_np']
    fn._e2e13 = True
    FG.constraints_np = fn
    return FG


# ---------------------------------------------------------------- 2. RF rows: the blade foot may not carve a pad below the limit
def rf_width_rows(camp):
    import torch
    from shapely.affinity import rotate
    from shapely.geometry import Point, Polygon
    from invdes_tools import _periodic_cubic_eval_matrix
    import co_geom as G
    bld, phi = camp.bld, np.asarray(camp.phi, float)
    phi_t = torch.as_tensor(phi, dtype=torch.float64).clone().requires_grad_(True)
    lp = bld.loops(phi_t)[0]                                                        # (L, 2) foot loop, design frame
    Wm = torch.as_tensor(_periodic_cubic_eval_matrix(np.arange(bld.L) / bld.L, np.linspace(0, 1, 600, endpoint=False)), dtype=torch.float64)
    foot = Wm @ lp                                                                  # (600, 2) dense foot outline
    pods = [(camp.podium, G.ROT_DEG), (rotate(camp.podium, -90.0, origin=(0, 0)), G.ROT_DEG - 90.0)]   # = push_aside_fast's pair
    gs, Js = [], []
    for nm in ('IN', 'OUT'):
        try:
            w, jhit, cosj = camp.W.width_rays(nm)
        except Exception:
            continue
        xy = np.asarray(camp.W.samples[nm]['xy'] if 'xy' in camp.W.samples[nm] else getattr(camp.spec, f'Q_{nm}'), float)
        sel = np.nonzero(np.isfinite(w) & (w <= WM['target'] + WM['band']))[0][::2]
        for i in sel:
            p = xy[i]
            for pod, ang in pods:
                dpod = pod.exterior.distance(Point(p))
                if dpod > WM['rf_reach']:
                    continue
                c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                R = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
                fl = foot @ R.T
                d = torch.min(torch.linalg.norm(fl - torch.as_tensor(p, dtype=torch.float64), dim=1))
                if abs(float(d) - G.POD_R - dpod) > 1.5e-3:                         # nearest pedestal part is the trace strip, not the foot
                    continue
                g = torch.autograd.grad(d, phi_t, retain_graph=True)[0].numpy().ravel()
                gs.append(max(float(w[i]) - (WM['target'] + WM['rf_margin']), 0.0))
                Js.append(g)
    if not gs:
        return np.zeros(0), np.zeros((0, phi.size))
    return np.array(gs), np.vstack(Js)


_FRP = D7.E2E7Campaign.floor_rows_phi


def floor_rows_phi(self, v, gphi):
    ge, Je = _FRP(self, v, gphi)
    try:
        gw, Jw = rf_width_rows(self)
    except Exception as ex:                                                         # never break the loop on the monitor
        self._log(f'    [pad width] RF rows failed: {str(ex)[:120]}')
        self._pad_rows_rf = -1
        return ge, Je
    self._pad_rows_rf = int(len(gw))
    if len(gw):
        ge = np.concatenate([np.asarray(ge, float), gw])
        Je = np.vstack([np.asarray(Je, float).reshape(len(ge) - len(gw), -1), Jw])
        self._log(f'    [pad width] RF: {len(gw)} foot rows (tightest slack {gw.min() * 1e3:.2f} um)')
    return ge, Je


_FRA = D7.E2E7Campaign.floor_rows_a


def dc_width_rows(W):
    Gs, hs = [], []
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        B = np.asarray(S['B'], float)
        w, jhit, cosj = W.width_rays(nm)
        sel = np.nonzero(np.isfinite(w) & (jhit >= 0) & (w <= WM['target'] + WM['band']) & (cosj >= WM['cos']))[0][::2]
        if len(sel):
            Gs.append(-B[sel] - B[jhit[sel]] / cosj[sel][:, None])
            hs.append(np.maximum(w[sel] - WM['target'], -WM['step']))
    if not Gs:
        return np.zeros((0, W.n_par)), np.zeros(0)
    return np.vstack(Gs), np.concatenate(hs)


def floor_rows_a(self, v, ga, dphi_pred):
    _FRA(self, v, ga, dphi_pred)
    try:
        Gw, hw = dc_width_rows(self.W)
    except Exception as ex:
        self._log(f'    [pad width] DC rows failed: {str(ex)[:120]}')
        return
    WM['n_dc'] = int(len(hw))
    if len(hw):
        n = self.W.n_par
        G0, h0 = self.W.extra_rows if self.W.extra_rows is not None else (np.zeros((0, n)), np.zeros(0))
        self.W.extra_rows = (np.vstack([np.atleast_2d(G0).reshape(-1, n), Gw]), np.concatenate([np.atleast_1d(h0).astype(float), hw]))
        nf = int((hw < 0).sum())
        self._log(f'    [pad width] DC: {len(hw)} width rows ({nf} forcing; narrowest ray width {(min(hw) + WM["target"]) * 1e3:.1f} um)')


# ---------------------------------------------------------------- 3. monitor
_ROW = D7.E2E7Campaign.row_from


def row_from(self, it, mode, v, **kw):
    row = _ROW(self, it, mode, v, **kw)
    try:
        from shapely.geometry import Polygon
        wi = narrowest_width(Polygon(np.asarray(self.spec.Q_IN)).buffer(0)) * 1e3
        wo = narrowest_width(Polygon(np.asarray(self.spec.Q_OUT)).buffer(0)) * 1e3
    except Exception:
        wi = wo = float('nan')
    row.update(pad_w_in_um=wi, pad_w_out_um=wo, pad_w_min_um=min(wi, wo), pad_rows_rf=getattr(self, '_pad_rows_rf', 0),
               pad_rows_dc=WM.pop('n_dc', 0))
    if np.isfinite(wi) and min(wi, wo) < WM['target'] * 1e3 - 0.5:
        self._log(f'    [pad width] narrowest pad {min(wi, wo):.1f} um < {WM["target"] * 1e3:.0f} um (IN {wi:.1f}, OUT {wo:.1f})')
    return row


def main():
    argv = sys.argv[1:]
    if '--pad-wmin' in argv:
        i = argv.index('--pad-wmin')
        WM['target'] = float(argv[i + 1]) * 1e-3
        argv = argv[:i] + argv[i + 2:]
    D7.E2E7Campaign.floor_rows_phi = floor_rows_phi
    D7.E2E7Campaign.floor_rows_a = floor_rows_a
    D7.E2E7Campaign.row_from = row_from
    for k in EXTRA_KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    print(f'[E2E13] pad-width rule ENFORCED: top width >= {WM["target"] * 1e3:.0f} um (DC rows forcing <= {WM["step"] * 1e3:.0f} um/it; '
          f'RF foot rows at +{WM["rf_margin"] * 1e3:.0f} um; band {WM["band"] * 1e3:.0f} um)', flush=True)
    sys.argv = [D10.__file__] + argv
    D10.main()


if __name__ == '__main__':
    main()
