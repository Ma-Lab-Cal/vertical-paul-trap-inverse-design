"""e2e5_driver.py -- E2E5 campaign loop (2026-10-02, user requirement): per optimizer iteration EXACTLY one forward and one backward
simulation of each type of physics, and ZERO finite-difference gradients.

Per iteration:
  1. BEM forward (server: assemble + factorise + solve, C and Q; the factorisation is cached on the server)       [bem_forward  = 1]
  2. gate physics forward in torch (torchphys: GGI port + policy QP + LP constraint layers) -> r, J, rows            [gate_forward = 1]
  3. gate physics backward (torch.autograd) -> dJ/dC, dJ/dQ, dJ/da2, dJ/dT, constraint rows dF/dC                 [gate_backward = 1]
  4. BEM backward: ONE batched adjoint solve on the cached factorisation -> geometry gradients                     [bem_backward = 1]
  5. ONE simultaneous step: scalars (Adam on ln a2, ln T with the exact gradient, bounds and the shim-headroom LP
     checked exactly), RF blades (Adam, linearised floor/head rows), DC pads (Adam, projected on the linearised floor,
     shim, head, gap and trust-region rows).  The step is taken; there are no trial evaluations, line searches,
     backtracking scales, RF-only candidates, floor retries or GGI scans.  A failed evaluation (BEM error or
     infeasible gate controls) keeps the previous state and halves the DC step for the next iteration.
The counters are logged every iteration and asserted.  GGI (unmodified) is used only by the separate certification.
Usage: as e2e3_driver.py (same flags); run from /home/openam/Desktop/Nate/ionTrapsSurrogate.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2e3_driver as D3                                                      # noqa: E402
from e2e3_driver import AD, O2                                                # noqa: E402
from torchphys import objective3 as B3                                        # noqa: E402

for _k in ('Hx', 'Hz', 'dHx_da2', 'dHz_da2', 't_obj', 'n_bem_fwd', 'n_bem_bwd', 'n_gate_fwd', 'n_gate_bwd'):
    if _k not in AD.KEYS:
        AD.KEYS.append(_k)


class E2E5Evaluator(D3.E2E3Evaluator):
    """forward BEM (cached) -> torch objective (one forward, one backward) -> ONE chain call reusing the factorisation."""

    def __init__(self, base, e2e_cfg, log, scal):
        super().__init__(base, e2e_cfg, log, scal)
        self.counters = dict(bem_forward=0, bem_backward=0)

    def evaluate(self, jm, mode, spec, want=None, want_grad=True):
        t0 = time.time()
        spec = dict(spec)
        spec['mode'] = 'fp'
        spec['e2e'] = dict(self.e2e_cfg, a2=float(self.scal['a2']), T=float(self.scal['T']))
        spec['n_eval'] = self.n_eval
        self.n_eval += 1
        drive, sectors, sel = jm.drive(), 'all', np.arange(jm.N)

        def rejected(why):
            self.log(f'    [e2e5 eval {self.n_eval-1}] {why}: state not adopted')
            last = getattr(self, 'last_values', None)
            if last is None:
                raise RuntimeError(why)
            v = dict(last); v.update(Fj=-1e9, r=1.0, e2e_failed=True)
            z = lambda d: {k: np.zeros_like(np.asarray(g_)) for k, g_ in d.items()}
            return dict(values=v, t=time.time() - t0, t_server=float('nan'), N=int(jm.N), g_phi=z(self.last_gphi), g_a=z(self.last_ga), dFdx={},
                        C=np.asarray(self.last_C, float), failed=True)
        spec1 = dict(mode='none', want=[], want_grad=False, want_Q=True, cache=bool(want_grad))
        tm = self.tm = {}
        try:
            r1 = self._run(jm.tris, drive, spec1, sectors, sel, False)
            tm['bem_fwd_call'] = time.time() - t0; tm['bem_fwd_server'] = float(r1.get('t_total', np.nan))
        except RuntimeError as ex:
            return rejected(f'BEM forward failed ({str(ex)[:80]})')
        self.counters['bem_forward'] += 1
        if int(r1.get('forward_solved', 1)) != 1:
            raise RuntimeError('BEM forward did not solve (protocol error)')
        C = np.asarray(r1['C'], float)
        Q = np.asarray(r1['Q'], float)
        t1 = time.time() - t0
        try:
            vals, objs, dFdQ = B3.build3(C, Q, spec, want_grad=want_grad)
        except (ValueError, RuntimeError) as ex:                               # infeasible controls / policy failure
            return rejected(f'gate objective failed at a2 {self.scal["a2"]:.4e} T {self.scal["T"]*1e6:.2f} us ({str(ex)[:100]})')
        if vals.get('e2e_infeasible'):
            return rejected(f'gate controls infeasible ({vals.get("e2e_error", "")})')
        t2 = time.time() - t0 - t1
        tm['torch_fwd'] = float(vals.get('t_obj_fwd', np.nan)); tm['torch_bwd'] = float(vals.get('t_obj_bwd', np.nan)); tm['torch_total'] = t2
        out = dict(values=vals, t=0.0, t_server=float(r1.get('t_total', np.nan)), N=int(r1['N']), g_phi={}, g_a={}, dFdx={}, C=C, Q=Q)
        if want_grad:
            spec2 = dict(mode='chain', G_list=[(nm, np.asarray(G, float).ravel().tolist()) for nm, G in objs], values={},
                         dF_dQ=np.asarray(dFdQ, float).tolist(), use_cache=True, geo_batch=bool(getattr(self, 'geo_batch', False)))
            tc = time.time()
            r2 = self._run(jm.tris, drive, spec2, sectors, sel, True)
            tm['bem_adj_call'] = time.time() - tc; tm['bem_adj_server'] = float(r2.get('t_total', np.nan)); tc = time.time()
            tm['bem_adj_geometry'] = float(r2.get('t_geometry', np.nan))
            self.counters['bem_backward'] += 1
            if int(r2.get('forward_reused', 0)) != 1 or int(r2.get('forward_solved', 1)) != 0:
                raise RuntimeError('BEM chain call re-solved the forward problem (protocol error)')
            names = [str(n) for n in np.atleast_1d(r2.get('obj_names', []))]
            Phi = jm.W.Phi.reshape(-1, 3, jm.W.n_par)
            for nm in names:
                dx = r2[f'dx_{nm}']
                out['g_phi'][nm] = jm.g_phi(dx[jm.tow_idx])
                out['g_a'][nm] = np.einsum('vc,vcp->p', dx[jm.dc_idx].reshape(-1, 3), Phi)
            if 'FQ' in out['g_phi']:
                vals['gQ_phi_frac'] = float(np.linalg.norm(out['g_phi']['FQ']) / max(np.linalg.norm(out['g_phi']['Fj']), 1e-300))
                vals['gQ_a_frac'] = float(np.linalg.norm(out['g_a']['FQ']) / max(np.linalg.norm(out['g_a']['Fj']), 1e-300))
                out['g_phi']['Fj'] = np.asarray(out['g_phi']['Fj']) + np.asarray(out['g_phi'].pop('FQ'))
                out['g_a']['Fj'] = np.asarray(out['g_a']['Fj']) + np.asarray(out['g_a'].pop('FQ'))
            out['t_server'] = float(r1.get('t_total', np.nan)) + float(r2.get('t_total', np.nan))
            tm['grad_chaining'] = time.time() - tc
        out['t'] = time.time() - t0
        self.n_calls += 1
        c = dict(self.counters, **B3.COUNTERS)
        vals.update(n_bem_fwd=c['bem_forward'], n_bem_bwd=c['bem_backward'], n_gate_fwd=c['gate_forward'], n_gate_bwd=c['gate_backward'])
        self.last_values, self.last_gphi, self.last_ga, self.last_C = dict(vals), dict(out['g_phi']), dict(out['g_a']), C
        self.state[id(vals)] = (vals, C, Q, spec)
        if len(self.state) > 12:
            self.state.pop(next(iter(self.state)))
        v = vals
        self.log(f"    [e2e5 eval {self.n_eval-1}] N={out['N']} r={v['r']:.4e} (r0 {v['r0']:.3e} p_SE {v['p_se']:.2e} RWA {v['r_rwa']:.2e}) "
                 f"Gg={v['Gam_gate']:.2f}/s nbar_g={v['nbar_gate']:.4f} a2={v['a2']:.4e} ({v['f_gate_MHz']:.3f} MHz {v['gate_mode']}) T={v['T_us']:.2f}us "
                 f"D/wg={v['D_over_wg']:.3f} sigE={v['sigE_Vm']:.3f} heads {v['Hx']:.0f}/{v['Hz']:.0f} Fj={v['Fj']:+.4f} "
                 f"[{t1:.0f}s bem fwd + {t2:.1f}s torch (fwd {v['t_obj_fwd']:.1f}) + {out['t']-t1-t2:.0f}s bem adjoint] "
                 f"counters bem {c['bem_forward']}/{c['bem_backward']} gate {c['gate_forward']}/{c['gate_backward']}")
        return out


class E2E5Campaign(D3.E2E3Campaign):
    def __init__(self, a):
        if getattr(a, 'z_opt', False):
            raise SystemExit('E2E5: --z-opt uses a finite-difference ion-height gradient (anh_driver); not allowed in the E2E5 loop')
        super().__init__(a)
        self.ev.e2e_cfg['spectator'] = getattr(a, 'spectator', 'effective')          # E2E6: 'direct' = all modes driven (no proxy)
        self.ev = E2E5Evaluator(self.ev, self.ev.e2e_cfg, self._log, self.scal)
        self.ev.n_eval = int(self.n_eval)
        self.ev.geo_batch = bool(getattr(a, 'geo_batch', False))
        self._log(f'[{a.tag}] E2E5 loop: one forward + one backward per physics per iteration (BEM cached factorisation; torch gate '
                  f'physics, autograd); no finite differences, no trial evaluations, no line searches; spectator treatment '
                  f'{self.ev.e2e_cfg["spectator"]}')

    # ---- timing wrappers (accumulate into the per-iteration timing dict)
    def _timed(self, key, fn, *args, **kw):
        t_ = time.time()
        try:
            return fn(*args, **kw)
        finally:
            tm = getattr(self, 'tm_it', None)
            if tm is not None:
                tm[key] = tm.get(key, 0.0) + time.time() - t_

    def gap_pairs(self):
        return self._timed('gap_pairs', super().gap_pairs)

    def trench_stats(self):
        return self._timed('trench_raster', super().trench_stats)

    def row_from(self, it, mode, v, **kw):
        t_r = time.time()
        row = super().row_from(it, mode, v, **kw)
        if getattr(self, 'tm_it', None) is not None:
            self.tm_it['row_bookkeeping'] = time.time() - t_r
        for k in ('Hx', 'Hz', 'dHx_da2', 'dHz_da2', 't_obj', 'n_bem_fwd', 'n_bem_bwd', 'n_gate_fwd', 'n_gate_bwd'):
            row[k] = v.get(k, np.nan)
        return row

    # ---------------------------------------------------------------- scalar block: exact gradient, no simulations
    def scalar_block(self, v):
        t_sb = time.time()
        try:
            return self._scalar_block(v)
        finally:
            self.tm_it['scalar_block'] = time.time() - t_sb

    def _scalar_block(self, v):
        a = self.a
        self.scal_info = dict(scal_acc=False, scal_da2_rel=0.0, scal_dT_rel=0.0)
        if a.scal_off or 'dJ_dlna2' not in v:
            return
        st = self.ev.state.get(id(v))
        if st is None or st[0] is not v:
            self._log('    [scalars] state of the current iterate not cached: block skipped')
            return
        _, C, Q, spec = st
        g = np.array([float(v['dJ_dlna2']), float(v['dJ_dlnT'])])
        b1, b2, eps = 0.9, 0.999, 1e-12
        m, s2, t = np.array(self.sadam['m'], float), np.array(self.sadam['v'], float), int(self.sadam['t']) + 1
        m = b1 * m + (1 - b1) * g
        s2 = b2 * s2 + (1 - b2) * g * g
        step = np.clip(-a.scal_lr * (m / (1 - b1 ** t)) / (np.sqrt(s2 / (1 - b2 ** t)) + eps), -a.scal_lr, a.scal_lr)
        self.sadam = dict(m=m.tolist(), v=s2.tolist(), t=t)
        u = np.log([self.scal['a2'], self.scal['T']])
        a2_hi = min(a.a2_max_rel * O2.C2_REF, float(v.get('C2max_e2e', np.inf)) / ((1.0 + a.c2_margin) * (1.0 + a.a2_reach_buffer)))
        lo = np.log([a.a2_min_rel * O2.C2_REF, a.T_cap_margin * float(v['T_cap_us']) * 1e-6])
        hi = np.log([a2_hi, a.T_max])
        un = np.clip(u + step, lo, np.maximum(hi, lo))
        a2n, Tn = float(np.exp(un[0])), float(np.exp(un[1]))
        tgt = a.head_min
        hx, hz, feas = O2.heads(C, a2n, spec)                                 # exact LP headroom at the proposed a2 (no physics)
        n_half = 0
        while a.head_min > 0 and (not feas or min(hx, hz) < tgt) and abs(np.log(a2n / self.scal['a2'])) > 1e-4 and n_half < 8:
            a2n = float(np.exp(0.5 * (np.log(a2n) + np.log(self.scal['a2']))))
            hx, hz, feas = O2.heads(C, a2n, spec)
            n_half += 1
        if a.head_min > 0 and min(hx, hz) < tgt:
            # current a2 itself head-infeasible: move a2 along the exact headroom gradient (LP duals from the same backward)
            k = 'Hx' if hx < hz else 'Hz'
            dH = float(v.get(f'd{k}_da2', 0.0))
            if dH != 0.0:
                need = (tgt + a.head_margin - min(hx, hz)) / dH
                a2n = float(np.clip(self.scal['a2'] + need, np.exp(lo[0]), np.exp(hi[0])))
                a2n = float(self.scal['a2'] * np.exp(np.clip(np.log(a2n / self.scal['a2']), -a.scal_lr, a.scal_lr)))
                hx, hz, feas = O2.heads(C, a2n, spec)
        da2, dT = a2n / self.scal['a2'] - 1, Tn / self.scal['T'] - 1
        self.scal.update(a2=a2n, T=Tn)
        self.scal_info = dict(scal_acc=bool(abs(da2) > 0 or abs(dT) > 0), scal_da2_rel=float(da2), scal_dT_rel=float(dT))
        self._dyn_floor()
        self._log(f'    [scalars] exact dJ/dln(a2, T) = ({g[0]:+.5f}, {g[1]:+.5f}) -> a2 {da2*100:+.2f} % ({a2n/O2.C2_REF:.3f} C2ref), T {dT*100:+.2f} % '
                  f'({Tn*1e6:.3f} us); heads at the new a2 {hx:.0f}/{hz:.0f} V/m{f" (step halved x{n_half} for the headroom)" if n_half else ""}')

    # ---------------------------------------------------------------- main loop: 1 forward + 1 backward per physics per iteration
    def run(self):
        a = self.a
        cnt = lambda: (self.ev.counters['bem_forward'], self.ev.counters['bem_backward'], B3.COUNTERS['gate_forward'], B3.COUNTERS['gate_backward'])
        r = self.evaluate(self.jm)
        if self.it0 == 0:
            v = r['values']
            self._log(f'[{a.tag}] init  {self.fmt(v)}')
            self._save_iter(-1, self.row_from(-1, 'init', v, accepted=True, dc_scale=0, t_iter=r['t'], rf_step_max_um=0, dc_step_max_um=0), dict(), C=r['C'])
        for it in range(self.it0, a.iters):
            t0 = time.time()
            c0 = cnt()
            self.tm_it = tmi = {}
            tk = lambda: time.time()
            v, gphi, ga = r['values'], r['g_phi'], r['g_a']
            # ---- RF block (the scalar block runs inside floor_rows_phi; head rows appended there)
            ts = tk()
            ge, Je = self.floor_rows_phi(v, gphi)
            tmi['rf_rows_incl_scalars'] = tk() - ts
            pack = self.rf_pack(v, gphi)
            if abs(v['C22']) < (1 - a.floor_tol) * self.norm['C22_0']:
                pack['g_clean'] = -np.sign(v['C22']) * np.asarray(gphi['C22'], float)
                if self.rf.adam_m is not None:
                    self.rf.adam_m[:] = 0.0; self.rf.adam_v[:] = 0.0; self.rf.adam_t = 0
                self._log(f"    [rf restore] C22 {v['C22']:.5f} below the band: C22-gradient step")
            ts = tk()
            phi_new, rinfo = self.rf.step(self.phi, pack, extra_rows=(ge, Je))
            tmi['rf_step'] = tk() - ts
            if not rinfo['accepted']:
                self._log(f'    [rf] {rinfo["why"]}')
            dphi = (phi_new - self.phi).ravel()
            keys = ('C2max', 'Ex', 'Ez11') + tuple(k for k in self.EXTRA_PRED if k in gphi and k in v)
            pred = {k: v[k if k != 'C2max' else self.FV] + float(np.asarray(gphi[k if k != 'C2max' else self.FG], float).ravel() @ dphi) for k in keys}
            # ---- DC block (simultaneous)
            ts = tk()
            self.floor_rows_a(v, ga, pred)
            tmi['dc_rows_gap_trust'] = tk() - ts; ts = tk()
            gj = np.asarray(ga['Fj'], float)
            restore_mode = self.CURV and v[self.FV] < (1 - a.floor_tol) * self.norm['C2_ref']
            if restore_mode:
                gcm = np.asarray(ga[self.FG], float)
                step = AD.smooth_step(self.W, gcm / (np.abs(gcm).max() + 1e-30) * a.dc_gstep, a.dc_smooth)
                lr_dc = a.dc_gstep
                self._log(f"    [dc restore] C2max {v[self.FV]:.4e} below the band: curvature-gradient step")
            else:
                step, lr_dc = self.dc.propose(gj)
                step = AD.smooth_step(self.W, step, a.dc_smooth)
            aa = self.W.project(step)
            tmi['dc_step_project'] = tk() - ts
            self._log(f'    [dc step] Adam (exact gradient) pred dFj {float(gj @ aa):+.3e}; |knot move| {np.abs(aa).max()*1e3:.2f} um; lr_dc {lr_dc*1e3:.2f} um')
            # ---- geometry rebuild (no physics): full step, then smaller DC parts if a mesh build fails
            built = None
            ts = tk()
            for f_phi, f_dc in ((1.0, 1.0), (1.0, 0.5), (1.0, 0.0), (0.0, 0.0)):
                ph = phi_new if f_phi > 0 else self.phi.copy()
                try:
                    built = self.rebuild(ph, self.W.new_spec(f_dc * aa) if f_dc > 0 else self.spec, self.podium)
                    used = (f_phi, f_dc, ph)
                    break
                except Exception as ex:
                    self._log(f'    [rebuild failed rf x{f_phi} dc x{f_dc}] {str(ex)[:160]}')
            pod_new, spec_p, W_new, jm_new, pinfo = built
            f_phi, f_dc, ph = used
            tmi['rebuild_mesh'] = tk() - ts
            # ---- THE evaluation of this iteration: one forward + one backward of each physics
            ts = tk()
            r_new = self.evaluate(jm_new)
            tmi['evaluate_total'] = tk() - ts
            tmi.update({'eval.' + k: x for k, x in getattr(self.ev, 'tm', {}).items()})
            c1 = cnt()
            failed = bool(r_new.get('failed', False))
            if failed:
                self.dc.reject(lr_floor=a.dc_lr_min)
                self._log(f'    [e2e5] evaluation failed: state kept, DC lr halved to {self.dc.lr*1e3:.2f} um (no re-simulation)')
            else:
                exp = (c0[0] + 1, c0[1] + 1, c0[2] + 1, c0[3] + 1)
                if c1 != exp:
                    raise RuntimeError(f'simulation count violated: counters {c0} -> {c1}, expected {exp}')
                self.dc.accept()
                self.phi, self.podium, self.spec, self.W, self.jm, r = ph, pod_new, spec_p, W_new, jm_new, r_new
            if a.obj == 'fp':
                self.v_last = list(r['values']['v_axial'])
            gc.collect()
            vn = r['values']
            row = self.row_from(it, 'E2E5', vn, accepted=not failed, dc_scale=f_dc, t_iter=time.time() - t0,
                                rf_step_max_um=rinfo['step_max_um'] * f_phi, dc_step_max_um=float(np.abs(f_dc * aa).max() * 1e3))
            self._log(f'[{a.tag}] it {it:3d}  {self.fmt(vn)}  dmin={row["dmin_um"]:.3f}um rf_step={row["rf_step_max_um"]:.2f}um dc_step={row["dc_step_max_um"]:.2f}um '
                      f'push {pinfo}  sims this it: bem {c1[0]-c0[0]}+{c1[1]-c0[1]} gate {c1[2]-c0[2]}+{c1[3]-c0[3]}  ({row["t_iter"]:.0f}s, RSS {AD.rss_gb():.1f} GB)')
            ts = tk()
            self._save_iter(it, row, dict(rf=rinfo, push=pinfo, lr_dc=lr_dc, N=self.jm.N, v_axial=vn['v_axial'], counters=list(c1), timing=tmi), C=r['C'])
            tmi['save_iter'] = tk() - ts
            tmi['iteration_total'] = time.time() - t0
            self._log('    [timing] ' + ' '.join(f'{k} {x:.1f}s' for k, x in tmi.items()))
            # convergence: no new best Fj (by more than tol) in the last n iterations, and at least stop_min_its iterations
            # (E2E5 10/02: the step-to-step rule fired at it 7 because the first Adam step had made r worse than the start)
            n_ = a.stop_flat_n
            its_done = sum(1 for rw in self.rows if int(rw['it']) >= 0)
            if n_ > 0 and its_done >= max(a.stop_min_its, n_ + 1) and len(self.rows) > n_:
                fj = [float(rw['Fj']) for rw in self.rows]
                best_before, best_recent = max(fj[:-n_]), max(fj[-n_:])
                if best_recent - best_before < a.stop_flat_tol * abs(best_before):
                    self._log(f'[{a.tag}] ASYMPTOTE at it {it}: best Fj {best_before:+.4f} before the last {n_} its, {best_recent:+.4f} within them '
                              f'(< {a.stop_flat_tol*100:.2f} % gain): stopping')
                    break
        self.finalize(r)


def main():
    import argparse, textwrap
    src = open(os.path.join(D3.CO, 'anh_run', 'anh_driver.py')).read()
    body = src[src.index('def main():'):src.index('    a = ap.parse_args()')]
    ap = argparse.ArgumentParser()
    exec(textwrap.dedent(body.split('ap = argparse.ArgumentParser()\n', 1)[1]), dict(argparse=argparse, ap=ap))
    src3 = open(D3.__file__).read()
    i0 = src3.index("    ap.add_argument('--e2e-zeta'")
    body3 = src3[i0:src3.index('\n    a = ap.parse_args()', i0)]
    exec(textwrap.dedent(body3), dict(ap=ap, O2=O2))
    ap.add_argument('--stop-min-its', type=int, default=16, help='E2E5: iterations before the convergence rule may stop the run')
    ap.add_argument('--spectator', default='effective', choices=('effective', 'direct'),
                    help="E2E6: 'direct' = GGI directly propagated spectator modes (all modes driven) instead of the fixed effective proxy")
    ap.add_argument('--geo-batch', action='store_true', help='server: geometry derivative of all objectives in one batched pass (co_adjoint geo_batch)')
    a = ap.parse_args()
    AD.Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'
    AD.Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'
    AD.Campaign.CURV = not a.no_curv_row
    E2E5Campaign(a).run()


if __name__ == '__main__':
    main()
