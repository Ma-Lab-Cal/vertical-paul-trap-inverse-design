"""co_driver.py -- RF/DC co-design campaigns on the shared C4 BEM (Modal H200).

Method A (coupled):   one evaluation per iteration (all sectors, DC drive) -> joint objective
    F_joint = w_rf ln(|C22|/C22_0) + w_dc [ln(V/V_0) - pen/V_0] and its gradients w.r.t. BOTH
    blocks; the RF active-set step (cad_protocol2 semantics: wall rows, band controller on
    C32/C42, retraction, normal-only, cone/plane/curvature) and the DC step (Adam + OSQP
    projection incl. shim rows, campaign_pads semantics) are applied SIMULTANEOUSLY; the podium
    follows the new foot and pushes the DC pads aside; the fresh-mesh acceptance test of the DC
    block compares F_joint with the linear RF prediction (scales 1, 0.5, 0.25, then 0).
Method B (interleaved): even iterations DC-only (DC solve, DC objective F_dc, a only; the RF
    tower frozen), odd iterations RF-only (k=2 sector solve, RF objective -(C22/C22_0)^2 with the
    C32/C42 caps, phi only; DC pads frozen except for the podium push-aside).  After each RF
    iteration a values-only joint evaluation logs the DC metrics (diagnostic, not used).
Every iteration writes phi_it*.txt, spec_gen*.npz, podium_it*.wkt, metrics.csv, history.json and
a resumable checkpoint into runs/<tag>/ (persistent results tree).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# RF active-set protocol constants of the CAD campaign (read at import by cad_protocol2)
for k, v in dict(CAD_LR='3e-4', CAD_WALL_MODE='activeset', CAD_WALL_TOL_NM='5', CAD_NORMAL_ONLY='1',
                 CAD_MIN_SPACING_UM='0.8', CAD_STEP_PROJECT='1', CAD_R_REQ_MM='0.0750').items():
    os.environ.setdefault(k, v)
import co_geom as G                                              # noqa: E402
import co_objective as CO                                        # noqa: E402
from co_eval import Evaluator                                    # noqa: E402
CAD_PKG = G.CAD_PKG
sys.path.insert(0, CAD_PKG)
import cad_protocol2 as P                                        # noqa: E402
from objective_tools import a2a3                                 # noqa: E402

CAP3, CAP4 = 6.3540395829648445e-06, 9.14557753906621e-05         # RF caps of the CAD campaign (RF units)
METRIC_KEYS = ['it', 'mode', 'C22', 'C32', 'C42', 'a2', 'a3', 'F', 'V', 'd22', 'anh', 'Ex', 'Ez', 'pen', 'Fj',
               'dmin_um', 'accepted', 'dc_scale', 'n_eval', 't_iter', 'N', 'rf_step_max_um', 'dc_step_max_um',
               'OUT_um2', 'IN_um2', 'CB_half_um', 'push_cut_um2']


# =============================================================== RF stepper
class RFStepper:
    """One cad_protocol2 active-set iteration (the loop body of cad_protocol2.run, activeset branch)."""

    def __init__(self, zs, cap3=CAP3, cap4=CAP4, lr=None):
        self.zs = np.asarray(zs, float)
        self.cap3, self.cap4 = float(cap3), float(cap4)
        self.lr0 = float(lr if lr is not None else P.HP['lr'])
        self.adam_m = self.adam_v = None
        self.adam_t = 0
        self.consec_rej = 0
        self.lr_backoff = 1.0
        self.n_rej_total = 0

    def state(self):
        return dict(adam_m=self.adam_m, adam_v=self.adam_v, adam_t=self.adam_t, consec_rej=self.consec_rej,
                    lr_backoff=self.lr_backoff, n_rej_total=self.n_rej_total)

    def load(self, s):
        for k, v in s.items():
            setattr(self, k, v)

    def step(self, phi, r, lr_scale=1.0, extra_rows=None):
        """extra_rows: (g (m,), J (m, n)) linearised constraints g + J.dphi >= 0 (e.g. the DC shim ranges
        E - (620 + margin) + dE/dphi . dphi >= 0) carried in the step projections like the wall rows."""
        zs, HP = self.zs, P.HP
        phi = np.array(phi, float)
        if self.adam_m is None:
            self.adam_m, self.adam_v, self.adam_t = np.zeros_like(phi), np.zeros_like(phi), 0
        C32, C42 = float(r['C32']), float(r['C42'])
        cap3, cap4 = self.cap3, self.cap4
        g_clean, n_c = P.clip_part(np.asarray(r['g_clean'], float), HP['budget_clean'])
        g32, g42 = np.asarray(r['g32'], float), np.asarray(r['g42'], float)
        Bm = None
        pen, g_pen = 0.0, np.zeros_like(phi)
        gw, Jw, ddense = P.wall_rows(phi, zs, P.WALL_BAND_S)
        act = gw <= P.WALL_BAND_G
        if extra_rows is not None and len(extra_rows[0]):
            ge, Je = np.asarray(extra_rows[0], float), np.asarray(extra_rows[1], float).reshape(len(extra_rows[0]), -1)
            gw, Jw = np.concatenate([gw, ge]), np.vstack([Jw, Je])
            act = np.concatenate([act, ge <= 0.0])
        if P.WALL_SIGMA_B > 0:
            Bm = P.wall_modes(phi, zs)
        _, g_cone, _ = P.cone_penalty_grad(phi, zs, weight=HP['cone_weight'], freeze_bottom=False)
        _, g_plane, _ = P.plane_penalty_grad(phi, zs, weight=HP['plane_weight'], margin_foot=HP['margin_foot'], freeze_bottom=False)
        _, g_curv, _ = P.curvature_penalty_grad(phi, zs, weight=HP['curv_weight'], freeze_bottom=False)
        g_obj = P.project_feasible_grad(g_clean, [g_pen, g_cone, g_plane])
        g_rest = g_obj + g_pen + g_cone + g_plane + g_curv
        n_act = int(act.sum())
        if n_act:
            g_rest, _, _ = P.enforce_halfspaces(g_rest, -Jw[act], np.zeros(n_act))
            g_rest = g_rest.reshape(phi.shape)
        lr = self.lr0 * self.lr_backoff * lr_scale
        if self.consec_rej >= 3:
            self.adam_m[:] = 0.0
            self.adam_v[:] = 0.0
            self.adam_t = 0
        Gsp = np.stack([g32.ravel(), g42.ravel()])
        Msp = Gsp @ Gsp.T
        cf = np.linalg.lstsq(Msp, Gsp @ g_rest.ravel(), rcond=1e-10)[0]
        g_rest = g_rest - (cf[0] * g32 + cf[1] * g42)
        if self.consec_rej < 3:
            mc = 0.9 * self.adam_m + 0.1 * g_rest
            vc = 0.999 * self.adam_v + 0.001 * g_rest * g_rest
            tc = self.adam_t + 1
            mh = mc / (1 - 0.9 ** tc)
            vh = vc / (1 - 0.999 ** tc)
            dphi_rest = -lr * mh / (np.sqrt(vh) + 1e-8)
            adam_cand = (mc, vc, tc)
        else:
            dphi_rest = -lr * g_rest
            adam_cand = None
        if len(gw):
            dphi_rest, _, _ = P.enforce_halfspaces(dphi_rest, Jw, -gw)
            dphi_rest = dphi_rest.reshape(phi.shape)
        v32, v42 = g32.ravel(), g42.ravel()
        d = []
        for val, cap_l, gv in ((C32, cap3, v32), (C42, cap4, v42)):
            pred = val + float(gv @ dphi_rest.ravel())
            if abs(val) > cap_l:
                tgt = HP['kappa'] * val
            elif abs(pred) > 0.7 * cap_l:
                tgt = np.sign(pred) * 0.5 * cap_l
            else:
                tgt = pred
            d.append(tgt - pred)
        corr_cap = 0.6 * np.linalg.norm(dphi_rest.ravel())
        tgt32 = C32 + float(v32 @ dphi_rest.ravel()) + d[0]
        tgt42 = C42 + float(v42 @ dphi_rest.ravel()) + d[1]

        def apply_proj(dv):
            dv = np.array(dv, dtype=float)
            if P.NORMAL_ONLY:
                dv = P.project_normal(dv, phi, zs)
            if P.STEP_PROJECT:
                dv = P.project_step_feasible(dv, [g_pen, g_cone, g_plane])
            if len(gw):
                dv = P.enforce_halfspaces(dv, Jw, -gw)[0].reshape(phi.shape)
            return dv
        Ja = Jw[act] if n_act else np.zeros((0, phi.size))
        g32a, g42a = apply_proj(P.project_tangent(g32, Ja)), apply_proj(P.project_tangent(g42, Ja))
        A32, A42 = g32a.ravel(), g42a.ravel()
        M = np.array([[v32 @ A32, v32 @ A42], [v42 @ A32, v42 @ A42]])
        sv = np.linalg.svd(M, compute_uv=False)
        Minv = np.linalg.inv(M) if sv.min() > 1e-6 * sv.max() else np.linalg.pinv(M, rcond=0.05)
        dphi_lin = apply_proj(dphi_rest)
        corr = np.zeros_like(phi)
        phi_new, rinfo = P.retract_wall(phi + dphi_lin, zs, Bm=Bm)
        dphi = phi_new - phi
        n_ctrl = 0
        for n_ctrl in range(1, 6):
            miss = np.array([tgt32 - (C32 + float(v32 @ dphi.ravel())), tgt42 - (C42 + float(v42 @ dphi.ravel()))])
            if abs(miss[0]) < 0.02 * cap3 and abs(miss[1]) < 0.02 * cap4:
                break
            ab = Minv @ miss
            step_c = ab[0] * g32a + ab[1] * g42a
            room = corr_cap - float(np.linalg.norm(corr.ravel()))
            ns = float(np.linalg.norm(step_c.ravel()))
            if room <= 0:
                break
            if ns > room:
                step_c = step_c * (room / ns)
            corr = corr + step_c
            dphi_lin = apply_proj(dphi_rest + corr)
            phi_new, rinfo = P.retract_wall(phi + dphi_lin, zs, Bm=Bm)
            dphi = phi_new - phi
        ncorr = float(np.linalg.norm(corr.ravel()))
        pred32, pred42 = C32 + float(v32 @ dphi.ravel()), C42 + float(v42 @ dphi.ravel())
        d_new = P.min_ion_distance(phi_new, zs, z_window=None)
        d_cur = P.min_ion_distance(phi, zs, z_window=None)
        sp_new = P.min_spacing(phi_new, zs) if P.MIN_SPACING > 0 else 1.0
        r_hard = P.R_REQ - P.WALL_TOL
        feas = (d_new >= r_hard and P.cone_clearance(phi_new, zs) > 0
                and P.plane_clearance(phi_new, zs, margin_foot=HP['margin_foot']) > 0 and sp_new >= P.MIN_SPACING)
        accepted = False
        why = ''
        if not feas and d_cur < r_hard and d_new > d_cur:
            accepted = True
            why = 'infeasible-state escape'
        elif not feas:
            self.consec_rej += 1
            self.n_rej_total += 1
            self.lr_backoff = max(self.lr_backoff * 0.5, 1.0 / 64)
            why = (f'REJECTED dmin {d_new*1e3:.4f} um, spacing {sp_new*1e3:.2f} um, cone {P.cone_clearance(phi_new, zs)*1e3:+.2f} um, '
                   f'plane {P.plane_clearance(phi_new, zs, margin_foot=HP["margin_foot"])*1e3:+.2f} um -> lr backoff {self.lr_backoff:.3f}')
        else:
            accepted = True
        if accepted:
            self.consec_rej = 0
            self.lr_backoff = min(1.0, self.lr_backoff * 1.4)
            if adam_cand is not None:
                self.adam_m, self.adam_v, self.adam_t = adam_cand
        info = dict(accepted=accepted, why=why, dmin_um=float(ddense) * 1e3, dmin_new_um=float(d_new) * 1e3, ncorr=ncorr,
                    g_clean_norm=float(n_c), lr=lr, step_max_um=float(np.abs(dphi).max()) * 1e3, wall_rows=int(len(gw)),
                    wall_active=n_act, ctrl_passes=n_ctrl, tgt32=tgt32, tgt42=tgt42, pred32=pred32, pred42=pred42,
                    retract=rinfo, n_rej_total=self.n_rej_total)
        return (phi_new if accepted else phi), info


# =============================================================== DC stepper
class DCStepper:
    """campaign_pads semantics: cosine lr, Adam, OSQP projection incl. linearised shim rows."""

    def __init__(self, n_par, lr=150e-3, lr_min=20e-3, n_sched=30, beta1=0.9, beta2=0.999, shim_min=620.0, shim_margin=10.0):
        self.n_par = n_par
        self.lr, self.lr_min, self.n_sched = float(lr), float(lr_min), int(n_sched)
        self.beta1, self.beta2 = beta1, beta2
        self.shim_min, self.shim_margin = float(shim_min), float(shim_margin)
        self.m = np.zeros(n_par)
        self.v = np.zeros(n_par)
        self.t = 0
        self.k = 0
        self.n_rejected = 0
        self._prev = None

    def state(self):
        return dict(lr=self.lr, lr_min=self.lr_min, m=self.m, v=self.v, t=self.t, k=self.k, n_rejected=self.n_rejected)

    def load(self, s):
        for kk, vv in s.items():
            setattr(self, kk, vv)

    def lr_now(self):
        return self.lr_min + 0.5 * (self.lr - self.lr_min) * (1.0 + np.cos(np.pi * min(self.k, self.n_sched - 1) / max(self.n_sched - 1, 1)))

    def set_shim_rows(self, W, gEx, gEz, Ex, Ez):
        tgt = self.shim_min + self.shim_margin
        rows, rhs = [], []
        for g, E in ((gEx, Ex), (gEz, Ez)):
            if g is not None:
                rows.append(-np.asarray(g, float))
                rhs.append(float(E) - tgt)
        W.extra_rows = (np.array(rows), np.array(rhs)) if rows else None

    def propose(self, g):
        """Adam step from the (ascent) gradient g; the previous moments are kept for a rejection."""
        g = np.asarray(g, float)
        self._prev = (self.m.copy(), self.v.copy(), self.t)
        lr = self.lr_now()
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * g * g
        return lr * (self.m / (1 - self.beta1 ** self.t)) / (np.sqrt(self.v / (1 - self.beta2 ** self.t)) + 1e-12), lr

    def accept(self):
        self.k += 1
        self._prev = None

    def reject(self, lr_floor=10e-3):
        if self._prev is not None and not getattr(self, 'keep_on_reject', False):   # FP2 (2026-09-26): optionally keep the updated
            self.m, self.v, self.t = self._prev                                      # moments so the momentum can turn after a stall
        self._prev = None
        self.lr = max(0.5 * self.lr, lr_floor)
        self.lr_min = min(self.lr_min, self.lr)
        self.n_rejected += 1
        self.k += 1


# =============================================================== campaign
class Campaign:
    def __init__(self, args):
        self.args = args
        self.outdir = os.path.join(os.path.dirname(HERE), 'runs', args.tag)
        os.makedirs(self.outdir, exist_ok=True)
        self.zs, phi0 = G.load_rf_init()
        self.bld = G.BladeBuilder(self.zs, phi0, n_u=args.nu, n_v=args.nv)
        self.ev = Evaluator(local=args.local, verbose=True)
        self.rf = RFStepper(self.zs, lr=args.rf_lr)
        self.h = args.h_pad
        self.rows = []
        self.hist = []
        self.n_eval = 0
        self.it0 = 0
        ck = os.path.join(self.outdir, 'checkpoint.pkl')
        if args.resume and os.path.exists(ck):
            self._load(ck)
        else:
            self.phi = phi0
            self.spec = G.initial_spec()
            self.podium = G.podium_polygon(self.bld, self.phi)
            self.W = G.CoPadWedge(self.podium, self.spec, h_pad=self.h)
            self.dc = DCStepper(self.W.n_par, lr=args.dc_lr, lr_min=args.dc_lr_min, n_sched=args.dc_sched)
            self.norm = None
            self.jm = G.JointMesh(self.W, self.bld, self.phi)
            self._log(f'[{args.tag}] method {args.method}: N={self.jm.N} {self.jm.counts} n_par={self.W.n_par} '
                      f'h_pad={self.h*1e3:.1f} um blade {args.nu}x{args.nv}; w_rf={args.w_rf} w_dc={args.w_dc}')

    # ---------------------------------------------------------------- io
    def _log(self, msg):
        print(msg, flush=True)
        with open(os.path.join(self.outdir, 'log.txt'), 'a') as f:
            f.write(msg + '\n')

    def _save_iter(self, it, row, extra):
        np.savetxt(os.path.join(self.outdir, f'phi_it{it}.txt'), self.phi.reshape(-1, 2))
        self.spec.to_npz(os.path.join(self.outdir, f'spec_gen{it}.npz'))
        with open(os.path.join(self.outdir, f'podium_it{it}.wkt'), 'w') as f:
            f.write(self.podium.wkt)
        self.rows.append(row)
        self.hist.append(dict(row=row, **extra))
        with open(os.path.join(self.outdir, 'metrics.csv'), 'w', newline='') as f:
            cw = csv.writer(f)
            cw.writerow(METRIC_KEYS)
            for r in self.rows:
                cw.writerow([r.get(k, '') for k in METRIC_KEYS])
        json.dump(dict(args=vars(self.args), norm=self.norm, history=self.hist, n_eval=self.n_eval),
                  open(os.path.join(self.outdir, 'history.json'), 'w'), indent=1, default=float)
        pickle.dump(dict(it=it, phi=self.phi, spec_path=os.path.join(self.outdir, f'spec_gen{it}.npz'), podium=self.podium.wkt,
                         rf=self.rf.state(), dc=self.dc.state(), norm=self.norm, rows=self.rows, hist=self.hist, n_eval=self.n_eval),
                    open(os.path.join(self.outdir, 'checkpoint.pkl'), 'wb'))

    def _load(self, ck):
        from shapely import wkt as _wkt
        s = pickle.load(open(ck, 'rb'))
        self.phi = s['phi']
        self.spec = G.PadSpec.from_npz(s['spec_path'])
        self.podium = _wkt.loads(s['podium'])
        self.W = G.CoPadWedge(self.podium, self.spec, h_pad=self.h)
        self.dc = DCStepper(self.W.n_par, lr=self.args.dc_lr, lr_min=self.args.dc_lr_min, n_sched=self.args.dc_sched)
        self.dc.load(s['dc'])
        self.rf.load(s['rf'])
        self.norm, self.rows, self.hist, self.n_eval = s['norm'], s['rows'], s['hist'], s['n_eval']
        self.it0 = int(s['it']) + 1
        self.jm = G.JointMesh(self.W, self.bld, self.phi)
        self._log(f'[{self.args.tag}] resumed at it {self.it0} (N={self.jm.N})')

    # ---------------------------------------------------------------- helpers
    def spec_obj(self):
        n = self.norm or dict(C22_0=1.0, V_0=1.0, d_ref=-1)
        return dict(C22_0=n['C22_0'], V_0=n['V_0'], d_ref=n['d_ref'], w_rf=self.args.w_rf, w_dc=self.args.w_dc)

    def fj(self, v):
        n = self.norm
        return float(self.args.w_rf * np.log(abs(v['C22']) / n['C22_0']) + self.args.w_dc * (np.log(v['V'] / n['V_0']) - v['pen'] / n['V_0']))

    def evaluate(self, jm, mode, want=None, want_grad=True):
        try:
            r = self.ev.evaluate(jm, mode, self.spec_obj(), want=want, want_grad=want_grad)
        except RuntimeError as ex:
            # a hung / failed GPU call: rebuild the DC mesh at a slightly different h (chatter ~1e-6 on
            # C22, 3e-7 on C32) so the retry is a different matrix on a fresh container
            self._log(f'    [evaluate] {ex} -> remeshing at h x 1.03 and retrying')
            W2 = G.CoPadWedge(jm.W.podium, jm.W.spec, h_pad=jm.W.h * 1.03)
            jm2 = G.JointMesh(W2, self.bld, jm.phi, pod_mesh=jm.pod_mesh)
            jm2.W.spec.generation = jm.W.spec.generation
            r = self.ev.evaluate(jm2, mode, self.spec_obj(), want=want, want_grad=want_grad)
            jm.__dict__.update(jm2.__dict__)
        self.n_eval += 1
        if self.norm is None and 'V' in r['values']:
            v = r['values']
            self.norm = dict(C22_0=abs(float(v['C22'])), V_0=float(v['V']), d_ref=float(v['d_ref']))
            self._log(f'[{self.args.tag}] normalisation: C22_0={self.norm["C22_0"]:.6f} V_0={self.norm["V_0"]:.6f} d_ref={self.norm["d_ref"]:.6e}')
        if 'V' in r['values']:
            r['values']['Fj'] = self.fj(r['values'])
        return r

    def row_from(self, it, mode, v, **kw):
        a2, a3 = a2a3(v['C22'], v['C32'], v['C42']) if 'C22' in v else (np.nan, np.nan)
        row = dict(it=it, mode=mode, C22=v.get('C22', np.nan), C32=v.get('C32', np.nan), C42=v.get('C42', np.nan), a2=a2, a3=a3,
                   F=v.get('F', np.nan), V=v.get('V', np.nan), d22=v.get('d22', np.nan), anh=v.get('anh', np.nan),
                   Ex=v.get('Ex', np.nan), Ez=v.get('Ez', np.nan), pen=v.get('pen', np.nan), Fj=v.get('Fj', np.nan),
                   dmin_um=P.min_ion_distance(self.phi, self.zs, z_window=None) * 1e3, n_eval=self.n_eval, N=self.jm.N,
                   OUT_um2=self.W.cap['OUT'].area * 1e6, IN_um2=self.W.cap['IN'].area * 1e6, CB_half_um=self.spec.c * 1e3)
        row.update(kw)
        return row

    def fmt(self, v):
        return ' '.join(f'{k}={v[k]:.5g}' for k in ('C22', 'C32', 'C42', 'F', 'V', 'd22', 'Ex', 'Ez', 'Fj') if k in v)

    def rf_grad_pack(self, v, gphi, key):
        """cad_protocol2 engine interface from an evaluation: g_clean = descent gradient of the RF part."""
        if key == 'Fj':
            g_clean = -np.asarray(gphi['Fj'], float)
        else:   # RF-only: -(C22/C22_0)^2
            g_clean = -2.0 * v['C22'] / self.norm['C22_0'] ** 2 * np.asarray(gphi['C22'], float)
        return dict(C22=v['C22'], C32=v['C32'], C42=v['C42'], g_clean=g_clean, g32=gphi['C32'], g42=gphi['C42'])

    def rebuild(self, phi_new, spec_new, podium_prev):
        """Podium follows the foot; pads pushed aside; wedge + joint mesh rebuilt."""
        pod_new = G.podium_polygon(self.bld, phi_new)
        spec_p, pinfo = G.push_aside(self.W, spec_new, pod_new, podium_prev)
        W_new = G.CoPadWedge(pod_new, spec_p, h_pad=self.h)
        jm_new = G.JointMesh(W_new, self.bld, phi_new)
        return pod_new, spec_p, W_new, jm_new, pinfo

    # ---------------------------------------------------------------- method A
    def run_A(self):
        args = self.args
        r = self.evaluate(self.jm, 'joint', want=['C32', 'C42', 'Ex', 'Ez'])
        if self.it0 == 0:
            self._save_iter(-1, self.row_from(-1, 'init', r['values'], accepted=True, dc_scale=0, t_iter=r['t'], rf_step_max_um=0, dc_step_max_um=0, push_cut_um2=0), dict())
        for it in range(self.it0, args.iters):
            t0 = time.time()
            v, gphi, ga = r['values'], r['g_phi'], r['g_a']
            # RF block (with the linearised DC shim rows E + dE/dphi.dphi >= 620 + margin + buffer, so the blade
            # step cannot push the DC design through the Ez / Ex wall that the DC block rides)
            tgt = self.dc.shim_min + self.dc.shim_margin
            ge = np.array([v['Ex'] - tgt - args.rf_shim_buffer, v['Ez'] - tgt - args.rf_shim_buffer])
            Je = np.stack([np.asarray(gphi['Ex']).ravel(), np.asarray(gphi['Ez']).ravel()])
            keep = ge < 200.0
            phi_new, rinfo = self.rf.step(self.phi, self.rf_grad_pack(v, gphi, 'Fj'), extra_rows=(ge[keep], Je[keep]))
            if not rinfo['accepted']:
                self._log(f'    [rf] {rinfo["why"]}')
            dphi = (phi_new - self.phi).ravel()
            # DC block (simultaneous): its shim rows see the slack that remains after the RF step's linear effect
            Ex_rf = v['Ex'] + float(Je[0] @ dphi)
            Ez_rf = v['Ez'] + float(Je[1] @ dphi)
            self.dc.set_shim_rows(self.W, ga['Ex'], ga['Ez'], Ex_rf, Ez_rf)
            step, lr_dc = self.dc.propose(ga['Fj'])
            # Adam's per-coordinate scaling + the projection onto the active gap / shim rows can turn the step
            # against the gradient (measured at the Ez wall: V down, Ez up); take the projected plain-gradient
            # step instead whenever its linear prediction is better (the RF protocol's wedge-escape idea)
            gj = np.asarray(ga['Fj'], float)
            a_adam = self.W.project(step)
            g_step = gj / (np.abs(gj).max() + 1e-30) * 6e-3
            a_grad = self.W.project(g_step)
            pred_adam, pred_grad = float(gj @ a_adam), float(gj @ a_grad)
            if pred_grad > pred_adam:
                step = g_step
                self._log(f'    [dc step] projected Adam step predicts dFj {pred_adam:+.2e} < gradient step {pred_grad:+.2e}: using the gradient step')
            else:
                self._log(f'    [dc step] projected Adam step predicts dFj {pred_adam:+.2e} (gradient step {pred_grad:+.2e})')
            # reference for the DC acceptance: the RF-only candidate (a = 0), evaluated first
            pod0, spec0, W0, jm0, pinfo0 = self.rebuild(phi_new, self.W.new_spec(np.zeros(self.W.n_par)), self.podium)
            r0 = self.evaluate(jm0, 'joint', want=['C32', 'C42', 'Ex', 'Ez'])
            F_ref = r0['values']['Fj']
            accepted, chosen = False, (0.0, np.zeros(self.W.n_par), pod0, spec0, W0, jm0, pinfo0, r0)
            for scale in (1.0, 0.5, 0.25):
                a = self.W.project(scale * step)
                try:
                    pod_new, spec_p, W_new, jm_new, pinfo = self.rebuild(phi_new, self.W.new_spec(a), self.podium)
                except Exception as ex:
                    self._log(f'    [rebuild failed at scale {scale}] {ex}')
                    continue
                r_new = self.evaluate(jm_new, 'joint', want=['C32', 'C42', 'Ex', 'Ez'])
                Fn = r_new['values']['Fj']
                if Fn >= F_ref - args.tol_a:
                    accepted, chosen = True, (scale, a, pod_new, spec_p, W_new, jm_new, pinfo, r_new)
                    break
                self._log(f'    [backtrack] it {it} x{scale}: Fj {Fn:+.5f} < RF-only {F_ref:+.5f} (linear pred {float(gj @ a):+.2e}; Ez {r_new["values"]["Ez"]:.0f} vs {r0["values"]["Ez"]:.0f}; V {r_new["values"]["V"]:.4f} vs {r0["values"]["V"]:.4f})')
            scale, a, pod_new, spec_p, W_new, jm_new, pinfo, r_new = chosen
            if accepted:
                self.dc.accept()
            else:
                self.dc.reject()
                self._log(f'    [dc rejected] it {it}: lr halved to {self.dc.lr*1e3:.2f} um')
            self.phi, self.podium, self.spec, self.W, self.jm, r = phi_new, pod_new, spec_p, W_new, jm_new, r_new
            vn = r['values']
            row = self.row_from(it, 'A', vn, accepted=accepted, dc_scale=scale, t_iter=time.time() - t0,
                                rf_step_max_um=rinfo['step_max_um'], dc_step_max_um=float(np.abs(a).max() * 1e3),
                                push_cut_um2=pinfo.get('cut_OUT_um2', 0) + pinfo.get('cut_IN_um2', 0))
            self._log(f'[{args.tag}] it {it:3d} A  {self.fmt(vn)}  dmin={row["dmin_um"]:.3f}um  rf_step={rinfo["step_max_um"]:.2f}um '
                      f'dc_step={row["dc_step_max_um"]:.2f}um(x{scale}) lr_dc={lr_dc*1e3:.0f}um wall[{rinfo["wall_rows"]}/{rinfo["wall_active"]}] '
                      f'ctrl[{rinfo["ctrl_passes"]} tgt32 {rinfo["tgt32"]:+.2e} tgt42 {rinfo["tgt42"]:+.2e}] push {pinfo}  ({row["t_iter"]:.0f}s, evals {self.n_eval})')
            self._save_iter(it, row, dict(rf=rinfo, push=pinfo, lr_dc=lr_dc, N=jm_new.N))
        self._log(f'[{args.tag}] DONE method A: {self.n_eval} evaluations, DC rejections {self.dc.n_rejected}, RF rejections {self.rf.n_rej_total}')

    # ---------------------------------------------------------------- settle phase (method A state)
    def run_settle(self, max_its=30, halve_every=5):
        """RF-only steps (DC block frozen) with the lr halved every `halve_every` iterations until the
        evaluated state meets both RF caps; the joint gradient (with the DC terms and shim rows) is kept."""
        args = self.args
        r = self.evaluate(self.jm, 'joint', want=['C32', 'C42', 'Ex', 'Ez'])
        for k in range(max_its):
            it = self.it0 + k
            t0 = time.time()
            v, gphi = r['values'], r['g_phi']
            ok = abs(v['C32']) <= self.rf.cap3 and abs(v['C42']) <= self.rf.cap4
            self._log(f'[{args.tag}] settle {k}: it {it-1} state C32 {v["C32"]:+.3e} C42 {v["C42"]:+.3e} (caps {self.rf.cap3:.2e}, {self.rf.cap4:.2e}) -> {"COMPLIANT" if ok else "not compliant"}')
            if ok:
                np.savetxt(os.path.join(self.outdir, 'phi_settled.txt'), self.phi.reshape(-1, 2))
                self.spec.to_npz(os.path.join(self.outdir, 'spec_settled.npz'))
                open(os.path.join(self.outdir, 'podium_settled.wkt'), 'w').write(self.podium.wkt)
                json.dump(dict(it=it - 1, values={kk: vv for kk, vv in v.items() if kk != 'a_bias'}), open(os.path.join(self.outdir, 'settled.json'), 'w'), indent=1)
                self._log(f'[{args.tag}] SETTLED at it {it-1}: {self.fmt(v)}')
                return
            scale = 0.5 ** (k // halve_every + 1)
            tgt = self.dc.shim_min + self.dc.shim_margin
            ge = np.array([v['Ex'] - tgt - args.rf_shim_buffer, v['Ez'] - tgt - args.rf_shim_buffer])
            Je = np.stack([np.asarray(gphi['Ex']).ravel(), np.asarray(gphi['Ez']).ravel()])
            keep = ge < 200.0
            phi_new, rinfo = self.rf.step(self.phi, self.rf_grad_pack(v, gphi, 'Fj'), lr_scale=scale, extra_rows=(ge[keep], Je[keep]))
            pod_new, spec_p, W_new, jm_new, pinfo = self.rebuild(phi_new, self.W.new_spec(np.zeros(self.W.n_par)), self.podium)
            r_new = self.evaluate(jm_new, 'joint', want=['C32', 'C42', 'Ex', 'Ez'])
            self.phi, self.podium, self.spec, self.W, self.jm, r = phi_new, pod_new, spec_p, W_new, jm_new, r_new
            vn = r['values']
            row = self.row_from(it, 'A-settle', vn, accepted=rinfo['accepted'], dc_scale=0.0, t_iter=time.time() - t0,
                                rf_step_max_um=rinfo['step_max_um'], dc_step_max_um=0.0, push_cut_um2=pinfo.get('cut_OUT_um2', 0) + pinfo.get('cut_IN_um2', 0))
            self._log(f'[{args.tag}] it {it:3d} settle(lr x{scale:.3f}) {self.fmt(vn)}  rf_step={rinfo["step_max_um"]:.2f}um ctrl[{rinfo["ctrl_passes"]} tgt32 {rinfo["tgt32"]:+.2e} tgt42 {rinfo["tgt42"]:+.2e}]  ({row["t_iter"]:.0f}s, evals {self.n_eval})')
            self._save_iter(it, row, dict(rf=rinfo, push=pinfo, settle_scale=scale, N=jm_new.N))
        self._log(f'[{args.tag}] settle phase ended after {max_its} iterations WITHOUT compliance')

    # ---------------------------------------------------------------- method B
    def run_B(self):
        args = self.args
        if self.it0 == 0:
            r = self.evaluate(self.jm, 'joint', want=[], want_grad=False)
            self._save_iter(-1, self.row_from(-1, 'init', r['values'], accepted=True, dc_scale=0, t_iter=r['t'], rf_step_max_um=0, dc_step_max_um=0, push_cut_um2=0), dict())
        for it in range(self.it0, args.iters):
            t0 = time.time()
            if it % 2 == 0:
                # ---- DC-only iteration
                r = self.evaluate(self.jm, 'dc', want=['Ex', 'Ez'])
                v, ga = r['values'], r['g_a']
                self.dc.set_shim_rows(self.W, ga['Ex'], ga['Ez'], v['Ex'], v['Ez'])
                step, lr_dc = self.dc.propose(ga['Fdc'])
                accepted, chosen = False, None
                for scale in (1.0, 0.5, 0.25):
                    a = self.W.project(scale * step)
                    spec_new = self.W.new_spec(a)
                    try:
                        W_new = G.CoPadWedge(self.podium, spec_new, h_pad=self.h)
                        jm_new = G.JointMesh(W_new, self.bld, self.phi, pod_mesh=self.jm.pod_mesh)
                    except Exception as ex:
                        self._log(f'    [remesh failed] {ex}')
                        continue
                    r_new = self.evaluate(jm_new, 'dc', want=[], want_grad=False)
                    if r_new['values']['F'] >= v['F'] - args.tol_b:
                        accepted, chosen = True, (scale, a, W_new, jm_new, r_new)
                        break
                    self._log(f'    [backtrack] it {it} x{scale}: F {v["F"]:+.5f} -> {r_new["values"]["F"]:+.5f}')
                if accepted:
                    scale, a, W_new, jm_new, r_new = chosen
                    self.dc.accept()
                    self.spec, self.W, self.jm = W_new.spec, W_new, jm_new
                    vn = r_new['values']
                else:
                    self.dc.reject()
                    self._log(f'    [dc rejected] it {it}: lr halved to {self.dc.lr*1e3:.2f} um')
                    scale, a, vn = 0.0, np.zeros(self.W.n_par), v
                row = self.row_from(it, 'B-dc', vn, accepted=accepted, dc_scale=scale, t_iter=time.time() - t0, rf_step_max_um=0,
                                    dc_step_max_um=float(np.abs(a).max() * 1e3), push_cut_um2=0)
                self._log(f'[{args.tag}] it {it:3d} B-dc {self.fmt(vn)}  dc_step={row["dc_step_max_um"]:.2f}um(x{scale}) lr_dc={lr_dc*1e3:.0f}um  ({row["t_iter"]:.0f}s, evals {self.n_eval})')
                self._save_iter(it, row, dict(lr_dc=lr_dc, N=self.jm.N))
            else:
                # ---- RF-only iteration (k=2 sector, RF objective, phi only)
                r = self.evaluate(self.jm, 'rf')
                v, gphi = r['values'], r['g_phi']
                phi_new, rinfo = self.rf.step(self.phi, self.rf_grad_pack(v, gphi, 'C22'))
                if not rinfo['accepted']:
                    self._log(f'    [rf] {rinfo["why"]}')
                pod_new, spec_p, W_new, jm_new, pinfo = self.rebuild(phi_new, self.spec, self.podium)
                self.phi, self.podium, self.spec, self.W, self.jm = phi_new, pod_new, spec_p, W_new, jm_new
                rj = self.evaluate(self.jm, 'joint', want=[], want_grad=False)      # diagnostic only
                vn = rj['values']
                row = self.row_from(it, 'B-rf', vn, accepted=rinfo['accepted'], dc_scale=0, t_iter=time.time() - t0,
                                    rf_step_max_um=rinfo['step_max_um'], dc_step_max_um=0,
                                    push_cut_um2=pinfo.get('cut_OUT_um2', 0) + pinfo.get('cut_IN_um2', 0))
                self._log(f'[{args.tag}] it {it:3d} B-rf {self.fmt(vn)}  dmin={row["dmin_um"]:.3f}um rf_step={rinfo["step_max_um"]:.2f}um '
                          f'wall[{rinfo["wall_rows"]}/{rinfo["wall_active"]}] ctrl[{rinfo["ctrl_passes"]} tgt32 {rinfo["tgt32"]:+.2e} tgt42 {rinfo["tgt42"]:+.2e}] push {pinfo}  ({row["t_iter"]:.0f}s, evals {self.n_eval})')
                self._save_iter(it, row, dict(rf=rinfo, push=pinfo, N=self.jm.N))
        self._log(f'[{args.tag}] DONE method B: {self.n_eval} evaluations, DC rejections {self.dc.n_rejected}, RF rejections {self.rf.n_rej_total}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--method', choices=['A', 'B'], required=True)
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--h-pad', type=float, default=0.006)
    ap.add_argument('--nu', type=int, default=80)
    ap.add_argument('--nv', type=int, default=40)
    ap.add_argument('--w-rf', type=float, default=2.0)
    ap.add_argument('--w-dc', type=float, default=2.0)
    ap.add_argument('--rf-lr', type=float, default=None)
    ap.add_argument('--dc-lr', type=float, default=150e-3)
    ap.add_argument('--dc-lr-min', type=float, default=20e-3)
    ap.add_argument('--dc-sched', type=int, default=30)
    ap.add_argument('--tol-a', type=float, default=1e-4, help='method A: accept the DC block if Fj >= Fj(RF-only candidate) - tol')
    ap.add_argument('--rf-shim-buffer', type=float, default=25.0, help='method A: extra V/m of Ex/Ez slack kept by the RF step')
    ap.add_argument('--tol-b', type=float, default=1e-5, help='method B: campaign_pads acceptance tolerance on F_dc')
    ap.add_argument('--settle', type=int, default=0, help='run a settle phase (RF-only, lr halving every 5 its) of at most N iterations from the resumed state')
    ap.add_argument('--local', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    c = Campaign(args)
    if args.settle:
        c.run_settle(max_its=args.settle)
    else:
        (c.run_A if args.method == 'A' else c.run_B)()


if __name__ == '__main__':
    main()
