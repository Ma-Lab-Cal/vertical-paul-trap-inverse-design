"""invdes_api.py -- the surrogate as a drop-in replacement for the BEM inside the invDes loop.

    from surrogate3d.invdes_api import SurrogateEvaluator, LightWedge

    SE = SurrogateEvaluator()                        # models named in models3d/CURRENT.json
    st = SE.start(phi, spec)                         # iteration 0: podium + mesh-free wedge (0.1 s)
    r  = SE.evaluate(st.phi, st.spec, st.W)          # ~0.1 s: values, g_phi[name], g_a[name], support
    ...                                              # your RF / DC steppers, unchanged
    st = SE.rebuild(phi_new, spec_new, st)           # podium follows the foot, push-aside, LightWedge (0.15 s)
    cert = SE.certify(st.phi, st.spec, st.podium)    # BEM (Modal H100, ~25 s): only at it 0 / the end

Contract of `evaluate` (same keys the invDes driver reads from co_eval.Evaluator.evaluate):
    values : C22, C32, C42 (RF units), V, d22, anh, Ex, Ez, pen, F, Fj, d_ref
    g_phi  : {name: (13, 30, 2)} for name in Fj, C22, C32, C42, V, Ex, Ez     (exact chain: the RF
             coordinates are a linear projection of phi)
    g_a    : {name: (n_par,)} for name in Fj, V, Ex, Ez  (chain through the analytic Jacobian of the
             DC descriptor with respect to the wedge's knot displacements a; cos > 0.99 against finite
             differences for smooth knot fields >= 2 um, see HANDOFF_INVDES.md)
    z_rf, z_dc, resid_dc_um, support (out-of-support alarms), sd_rf, sd_dc, t

The surrogate never needs the BEM panel mesh: the DC coordinates are read from the pad POLYGONS
(12 ms), so the 2.5 s CoPadWedge mesh is replaced by LightWedge (same chart, constraints, project,
new_spec; no panels).  The mesh is built only inside `certify` (JointMeshV2, the 2026-09-18
electrode conventions the surrogate was trained on).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from surrogate3d import paths as P
from surrogate3d import basis as BS
from surrogate3d import models as M
from surrogate3d.paths import CO, G
from surrogate3d.predict import Surrogate, CURRENT

GRAD_PHI = ('Fj', 'C22', 'C32', 'C42', 'V', 'Ex', 'Ez')
GRAD_A = ('Fj', 'V', 'Ex', 'Ez')


# ------------------------------------------------------------------ mesh-free wedge
class LightWedge(G.CoPadWedge):
    """co_geom.CoPadWedge without the BEM panels (0.1 s instead of 2.5 s).  Chart samples, knot
    basis, constraints(), project(), new_spec(), phi_at(), extra_rows: identical to the full wedge
    (checked: samples, constraint rows and projected steps equal to machine precision).  Anything
    that needs panels (tris, N, Phi, mesh_health, wall_fraction) is unavailable."""

    def _build_mesh(self, verbose):
        self.tris0 = np.zeros((0, 3, 3))
        self.family = np.zeros(0, int)
        self.copy = np.zeros(0, int)
        self.tag = np.zeros(0, dtype='<U8')
        self.N = 0
        self.movable = np.zeros(0, bool)

    def _build_field(self):
        self.Phi = np.zeros((0, 3, self.n_par))

    def remesh(self, a, podium=None):
        return LightWedge(podium if podium is not None else self.podium, self.new_spec(a), **self.opts)


try:                                                   # stage-1 fast geometry (fastgeo.py): same numbers, 20x faster
    from surrogate3d import fastgeo as FG
    FastWedge = FG.FastWedge
    _push_aside = FG.push_aside_fast
    _dsd_da = FG.dsd_da_fast
except Exception:                                      # pragma: no cover
    FG = None
    FastWedge = LightWedge
    _push_aside = G.push_aside
    _dsd_da = None


class State:
    """What the loop carries: phi (13,30,2), spec (PadSpec), podium (Polygon), W (LightWedge)."""

    def __init__(self, phi, spec, podium, W, push=None):
        self.phi, self.spec, self.podium, self.W, self.push = np.array(phi, float), spec, podium, W, push or {}


# ------------------------------------------------------------------ descriptor Jacobian
def _ring_info(Q):
    poly = Polygon(np.asarray(Q, float)).buffer(0)
    parts = G._poly_parts(poly)
    poly = max(parts, key=lambda g: g.area) if parts else poly
    ring = poly.exterior
    R = np.asarray(ring.coords)
    if not ring.is_ccw:
        R = R[::-1]
        ring = LineString(R)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
    return ring, R, cum


def dsd_da(W, dcf):
    """(n_sd, n_par) Jacobian of the full descriptor x = [sd_OUT, sd_IN, CB_W a_cb] with respect to
    the wedge's knot displacements a (see dz_da for the geometry)."""
    n_sd = sum(len(dcf.samples[nm]['xy']) for nm in ('OUT', 'IN'))
    D = np.zeros((n_sd + dcf.n_cb, W.n_par))
    row0 = 0
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        Q, n, Bm = S['xy'], S['n'], S['B'][:, W.sl[nm]]
        ring, R, cum = _ring_info(Q)
        idx = cKDTree(Q).query(R)[1]
        seg = np.diff(R, axis=0)
        seg = seg / np.maximum(np.linalg.norm(seg, axis=1), 1e-12)[:, None]
        out_n = np.column_stack([seg[:, 1], -seg[:, 0]])
        seeds = dcf.samples[nm]['xy']
        for i, q in enumerate(seeds):
            d = ring.project(Point(q))
            k = int(min(max(np.searchsorted(cum, d, side='right') - 1, 0), len(R) - 2))
            tpar = (d - cum[k]) / max(cum[k + 1] - cum[k], 1e-12)
            for kk, wt in ((idx[k], 1.0 - tpar), (idx[k + 1], tpar)):
                D[row0 + i, W.sl[nm]] += wt * (n[kk] @ out_n[k]) * Bm[kk]
        row0 += len(seeds)
    # the CB block of the ambient vector is CB_W * a_cb (basis.dc_ambient); the wedge's CB knots are a_cb
    x_unit = BS.dc_ambient(np.zeros(len(dcf.samples['OUT']['xy'])), np.zeros(len(dcf.samples['IN']['xy'])), np.ones(dcf.n_cb))
    D[n_sd:, W.sl['CB']] = np.diag(x_unit[n_sd:])
    return D


def dz_da(W, dcf, basis):
    """(d_dc, n_par) analytic Jacobian of the reduced DC coordinates with respect to the wedge's
    knot displacements a:  J = M_dc^T D  (D = dsd_da).  The chart re-mapping / one-sample smoothing
    of new_spec is not differentiated: for smooth knot fields (>= 2 um) J matches finite differences
    to cos 0.996-0.998; for knot-scale white noise the smoothing removes part of the motion."""
    return basis.M_dc.T @ dsd_da(W, dcf)


# ------------------------------------------------------------------ the evaluator
class SurrogateEvaluator:
    def __init__(self, rf_tag=None, dc_tag=None, local=False, norm=None, w_rf=None, w_dc=None, h_pad=P.H_PAD):
        cur = json.load(open(CURRENT))
        if local:
            rf_tag, dc_tag = rf_tag or cur['rf_local'], dc_tag or cur['dc_local']
        self.sur = Surrogate(rf_tag, dc_tag)
        self.basis, self.dcf, self.rff = self.sur.basis, self.sur.dcf, self.sur.rff
        self.h_pad = h_pad
        self.norm = dict(C22_0=P.OBJ_SPEC['C22_0'], V_0=P.OBJ_SPEC['V_0'], d_ref=P.OBJ_SPEC['d_ref'])
        if norm:
            self.norm.update(norm)
        self.w_rf = P.OBJ_SPEC['w_rf'] if w_rf is None else w_rf
        self.w_dc = P.OBJ_SPEC['w_dc'] if w_dc is None else w_dc
        self._J = {}
        self._support = None
        self._bld = None
        self.n_eval = 0
        self.correction = None                 # from set_correction: multiplicative C22 / V / d22, additive Ex / Ez

    # ---------------------------------------------------------- geometry bookkeeping (no mesh)
    @property
    def bld(self):
        if self._bld is None:
            from surrogate3d import seed as SD
            self._bld = SD.builder()
        return self._bld

    def start(self, phi, spec, podium=None):
        """Iteration 0 from any (phi, PadSpec): podium of the foot, wedge chart (mesh-free)."""
        if isinstance(spec, str):
            spec = G.PadSpec.from_npz(spec)
        pod = G.podium_polygon(self.bld, phi) if podium is None else podium
        return State(phi, spec, pod, FastWedge(pod, spec, h_pad=self.h_pad))

    def rebuild(self, phi_new, spec_new, st):
        """co_driver.Campaign.rebuild without the mesh: podium follows the foot, pads pushed aside,
        new chart generation."""
        pod_new = G.podium_polygon(self.bld, phi_new)
        spec_p, pinfo = _push_aside(st.W, spec_new, pod_new, st.podium)
        return State(phi_new, spec_p, pod_new, FastWedge(pod_new, spec_p, h_pad=self.h_pad), pinfo)

    def coords(self, phi, spec):
        return self.sur.coords(phi, spec)

    # ---------------------------------------------------------- values + gradients
    def fj(self, v):
        n = self.norm
        return float(self.w_rf * np.log(abs(v['C22']) / n['C22_0']) + self.w_dc * (np.log(v['V'] / n['V_0']) - v['pen'] / n['V_0']))

    def evaluate(self, phi, spec, W=None, want_grad=True, names_phi=GRAD_PHI, names_a=GRAD_A):
        t0 = time.time()
        z_rf, z_dc, resid = self.coords(phi, spec)
        d_ref = self.norm['d_ref']
        out = self.sur.evaluate_z(z_rf, z_dc, d_ref=d_ref)
        v = {k: float(out[k]) for k in ('C22', 'C32', 'C42', 'V', 'd22', 'anh', 'Ex', 'Ez', 'pen')}
        v['d_ref'] = d_ref
        v['F'] = float(CO.dc_terms(out['C'], dict(d_ref=d_ref))['F'])
        v['raw'] = dict(v)
        if self.correction:
            c = self.correction
            for k in ('C22', 'V', 'd22'):
                v[k] *= c[k]
            for k in ('Ex', 'Ez'):
                v[k] += c[k]
        v['Fj'] = self.fj(v)
        r = dict(values=v, g_phi={}, g_a={}, g_z={}, z_rf=z_rf, z_dc=z_dc, resid_dc_um=resid * 1e3,
                 sd_rf=out['sd_rf'], sd_dc=out['sd_dc'], C=out['C'], support=self.support(z_rf, z_dc))
        if want_grad:
            J = self._jac(W) if (W is not None and names_a) else None
            names = tuple(dict.fromkeys(list(names_phi) + list(names_a)))
            Gz = self.sur.gradients_z(z_rf, z_dc, names=names, d_ref=d_ref, norm=self.norm, w_rf=self.w_rf, w_dc=self.w_dc)
            for nm in names:                                  # one forward + one batched backward for all names
                _, g_rf, g_dc = Gz[nm]
                r['g_z'][nm] = (g_rf, g_dc)
                if nm in names_phi:
                    r['g_phi'][nm] = (self.basis.M_rf @ g_rf).reshape(13, 30, 2)
                if nm in names_a and J is not None:
                    r['g_a'][nm] = J.T @ g_dc
        self.n_eval += 1
        r['t'] = time.time() - t0
        return r

    def _grad_z(self, z_rf, z_dc, name):
        """gradient_z with the campaign's normalisation for Fj (the surrogate's own Fj uses OBJ_SPEC)."""
        if name != 'Fj':
            return self.sur.gradient_z(z_rf, z_dc, name, d_ref=self.norm['d_ref'])
        # Fj = w_rf ln C22 + w_dc (ln V - pen / V_0): chain from C22, V, pen gradients (all exact through the QP)
        c22, g22_rf, g22_dc = self.sur.gradient_z(z_rf, z_dc, 'C22', d_ref=self.norm['d_ref'])
        V, gV_rf, gV_dc = self.sur.gradient_z(z_rf, z_dc, 'V', d_ref=self.norm['d_ref'])
        pen, gp_rf, gp_dc = self._pen_grad(z_rf, z_dc)
        g_rf = self.w_rf * g22_rf / c22 + self.w_dc * (gV_rf / V - gp_rf / self.norm['V_0'])
        g_dc = self.w_rf * g22_dc / c22 + self.w_dc * (gV_dc / V - gp_dc / self.norm['V_0'])
        val = self.w_rf * np.log(abs(c22) / self.norm['C22_0']) + self.w_dc * (np.log(V / self.norm['V_0']) - pen / self.norm['V_0'])
        return float(val), g_rf, g_dc

    def _pen_grad(self, z_rf, z_dc):
        import torch
        S = self.sur
        zr = torch.as_tensor(np.asarray(z_rf, float)).requires_grad_(True)
        zd = torch.as_tensor(np.asarray(z_dc, float)).requires_grad_(True)
        keep = torch.as_tensor(S._rf_keep())
        inp = {'rf': lambda: zr[None], 'dc': lambda: zd[None], 'dcrfpca': lambda: torch.cat([zr[keep], zd])[None]}.get(S.dc.cfg['inputs'], lambda: torch.cat([zr, zd])[None])()
        blk = S.dc.forward_members(inp).mean(0)[0]
        C_np = np.zeros((81, 10))
        C_np[M.DC_ROWS] = blk.detach().numpy().reshape(48, 10)
        t = CO.dc_terms(C_np, dict(d_ref=self.norm['d_ref']))
        if t['pen'] <= 0:
            return 0.0, np.zeros_like(z_rf), np.zeros_like(z_dc)
        Gp = torch.as_tensor(t['G_pen'][M.DC_ROWS].ravel())
        s = ((blk - blk.detach()) * Gp).sum()
        g_rf, g_dc = torch.autograd.grad(s, [zr, zd], allow_unused=True)
        return float(t['pen']), (np.zeros_like(z_rf) if g_rf is None else g_rf.numpy()), (np.zeros_like(z_dc) if g_dc is None else g_dc.numpy())

    def _D(self, W):
        if self._J.get('id') != id(W):
            self._J = dict(id=id(W), D=(_dsd_da or dsd_da)(W, self.dcf))      # one wedge generation at a time
        return self._J['D']

    def _jac(self, W):
        return self.basis.M_dc.T @ self._D(W)

    # ---------------------------------------------------------- DC step in z, realised by knots
    def dc_step(self, dz, W, mu=1.0, eps=1e-6):
        """Knot displacement a that realises the reduced step dz while keeping the descriptor change
        INSIDE the span of the basis:  min |M^T D a - dz|^2 + mu |(I - M M^T) D a|^2 + eps |a|^2.
        The least-norm solution J^+ dz alone puts most of its polygon change outside the span
        (invisible to the surrogate; measured: V drifted 4 % from the BEM in 40 iterations), this
        one keeps resid_dc small.  Returns (a, predicted dz, invisible descriptor rms in mm)."""
        D = self._D(W)
        Mt = self.basis.M_dc.T
        A_vis = Mt @ D                                   # (d_dc, n_par)
        A_inv = D - self.basis.M_dc @ A_vis              # (n_x, n_par)
        H = A_vis.T @ A_vis + mu * (A_inv.T @ A_inv)
        H += eps * np.trace(H) / len(H) * np.eye(len(H))
        a = np.linalg.solve(H, A_vis.T @ np.asarray(dz, float))
        return a, A_vis @ a, float(np.sqrt(np.mean((A_inv @ a) ** 2)))

    # ---------------------------------------------------------- out-of-support alarms
    def support(self, z_rf, z_dc):
        """Nearest-neighbour distance (standardised z, all coordinates) to the TRAINING set and the
        fraction of the surrogate's TEST set that is farther away (q ~ 1 = farther than every test
        point = do not trust).  Test-set quantiles: 6.7 (median), 10.2 (p90), 17.8 (p99)."""
        if self._support is None:
            ds = np.load(os.path.join(P.DATA, 'dataset_v2.npz'), allow_pickle=True)
            Z = np.concatenate([ds['Z_rf'], ds['Z_dc']], 1)
            split = ds['split'].astype(str)
            tr = Z[split == 'train']
            mu, sd = tr.mean(0), tr.std(0) + 1e-12
            tree = cKDTree((tr - mu) / sd)
            d_test = np.sort(tree.query((Z[split == 'test'] - mu) / sd)[0])
            self._support = (mu, sd, tree, d_test)
        mu, sd, tree, d_test = self._support
        d = float(tree.query((np.concatenate([z_rf, z_dc]) - mu) / sd)[0])
        q = float(np.searchsorted(d_test, d) / len(d_test))
        return dict(nn=d, q=q, ok=d < d_test[int(0.9 * len(d_test))])

    # ---------------------------------------------------------- BEM certification (Modal)
    def certify(self, phi, spec, podium, res='fine', want_grad=False, want=(), ev=None, local=False):
        """BEM of the actual geometry under the conventions the surrogate was trained on
        (mesh_v2; 'fine' = the label resolution, 'prod' = production).  Returns dict(bem=values,
        sur=values, diff, N, t, r_bem) with Fj under the same normalisation."""
        from surrogate3d import mesh_v2 as MV, seed as SD
        from surrogate3d.evalclient import Evaluator
        t0 = time.time()
        W = FastWedge(podium, spec, h_pad=MV.RES[res]['h_pad'])
        bld = SD.builder_fine() if res == 'fine' else SD.builder()
        jm = MV.JointMeshV2(W, bld, phi, podium, MV.RES[res]['h_pad'])
        ev = ev or Evaluator(local=local, verbose=False)
        spec_obj = dict(self.norm, w_rf=self.w_rf, w_dc=self.w_dc)
        r = ev.evaluate(jm, 'joint', spec_obj, want=list(want), want_grad=want_grad)
        v = dict(r['values'])
        v['Fj'] = self.fj(v)
        s = self.evaluate(phi, spec, None, want_grad=False)['values']
        diff = {k: (v[k] - s[k]) for k in ('C22', 'C32', 'C42', 'V', 'd22', 'Ex', 'Ez', 'Fj')}
        out = dict(bem=v, sur=s, diff=diff, N=jm.N, t=time.time() - t0, r_bem=r)
        if want_grad:
            z_rf, z_dc, _ = self.coords(phi, spec)
            out['z_rf'], out['z_dc'] = z_rf, z_dc
            out['g_z_rf'] = {k: self.basis.M_rf.T @ np.asarray(g, float).ravel() for k, g in r['g_phi'].items()}
            out['g_phi'] = r['g_phi']
            out['g_a'] = r['g_a']
        return out

    def set_correction(self, cert):
        """Anchor the surrogate to the last BEM checkpoint (multiplicative for C22 / V / d22, additive
        for Ex / Ez).  The Fj gradient is unchanged by a multiplicative factor (log terms), so the
        step directions are untouched; the acceptance test and the shim slacks use corrected values."""
        b, s = cert['bem'], cert['sur'].get('raw', cert['sur'])
        self.correction = dict(C22=b['C22'] / s['C22'], V=b['V'] / s['V'], d22=b['d22'] / s['d22'], Ex=b['Ex'] - s['Ex'], Ez=b['Ez'] - s['Ez'])
        return self.correction

    def set_norm_from(self, values):
        """co_driver semantics: normalise Fj by the iteration-0 BEM values."""
        self.norm = dict(C22_0=abs(float(values['C22'])), V_0=float(values['V']), d_ref=float(values.get('d_ref', self.norm['d_ref'])))
        return self.norm
