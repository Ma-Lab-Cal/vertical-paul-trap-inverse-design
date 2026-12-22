"""e2e3_driver.py -- E2E3 campaign (2026-09-30): the E2E2 apparatus (e2e_gap_driver.E2EGapCampaign = KR3 gap rule + flush pedestals +
two-call BEM protocol) with the REVISED end-to-end objective e2e_objective2.build2 and two new design scalars:
    a2 = axial curvature (V/um^2, the policy's d20) in [a2_min_rel, a2_max_rel] x C2_ref and <= C2max / (1 + c2_margin)
    T  = effective MS duration in [T_cap x T_cap_margin, T_max]                              (T_cap: GGI drive cap 2 pi 2 MHz)
Scalar block (once per iteration, before the RF block -- the hook is floor_rows_phi): Adam on u = (ln a2, ln T) with the stencil gradient
of the current state; model line search at the CURRENT geometry (C, Q fixed: GGI only, no BEM) over the Adam full / half step and the
normalised-gradient full / half step in one bridge call; the best improving candidate is adopted, otherwise the scalars stay; the Adam
momentum is reset when the gradient candidate wins or nothing improves (v2, 09/30 20:45: a sign flip of dJ/dln a2 had left the stale
momentum pushing a2 up for 3 iterations).  The C2max floor rows of the RF and DC blocks
follow a2: norm['C2_ref'] = max(--c2-floor, a2 (1 + c2_margin)).
Evaluator: call 1 forward + want_Q -> (C, Q); build2 -> (values, [(name, dF/dC)], dF/dQ); call 2 'chain' with dF_dQ -> the FQ
pseudo-objective is merged into Fj (dFj/dx = dFj/dC . dC/dx + dFj/dQ . dQ/dx).  Every iterate's a2 / T in metrics.csv and
scalars_it<it>.json (persistence rule).  Fine-mesh certification is a separate step (e2e3_certify.py; the flush fine mesh needs the CPU server).
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run'))
sys.path.insert(0, HERE)
import kr3_driver as K                                   # noqa: E402  (flush pedestals, gap rows)
import e2e_driver as E                                   # noqa: E402
import e2e_gap_driver as EG                              # noqa: E402
import anh_driver as AD                                  # noqa: E402
import e2e_objective2 as O2                              # noqa: E402

for _k in O2.E2E3_KEYS + ['scal_acc', 'scal_da2_rel', 'scal_dT_rel', 'C2_floor_dyn', 'T_cap_us']:
    if _k not in AD.KEYS:
        AD.KEYS.append(_k)


class E2E3Evaluator(E.E2EEvaluator):
    """two-call protocol with the surface-noise tensor; scalars read from the campaign's shared dict at call time."""

    def __init__(self, base, e2e_cfg, log, scal):
        self.local, self.near_kfac, self.verbose, self.fn, self.n_calls = base.local, base.near_kfac, False, base.fn, 0
        self.e2e_cfg, self.log, self.n_eval, self.scal = e2e_cfg, log, 0, scal
        self.state = {}                                      # id(values) -> (C, Q, spec) for the scalar block

    def evaluate(self, jm, mode, spec, want=None, want_grad=True):
        t0 = time.time()
        spec = dict(spec)
        spec['mode'] = 'fp'
        spec['e2e'] = dict(self.e2e_cfg, a2=float(self.scal['a2']), T=float(self.scal['T']))
        spec['n_eval'] = self.n_eval
        self.n_eval += 1
        drive, sectors = jm.drive(), 'all'
        sel = np.arange(jm.N)
        spec1 = dict(spec); spec1.pop('e2e'); spec1['want'] = []; spec1['want_grad'] = False; spec1['want_Q'] = True

        def rejected(why):
            self.log(f'    [e2e3 eval {self.n_eval-1}] {why}: candidate treated as rejected')
            last = getattr(self, 'last_values', None)
            if last is None:
                raise RuntimeError(why)
            v = dict(last); v.update(Fj=-1e9, J_dc=1e9, J_dctot=1e9, r=1.0, C22=0.0, C2dc_max=0.0, Ex=0.0, Ez11=0.0, all_met=False)
            z = lambda d: {k: np.zeros_like(np.asarray(g_)) for k, g_ in d.items()}
            return dict(values=v, t=time.time() - t0, t_server=float('nan'), N=int(jm.N), g_phi=z(getattr(self, 'last_gphi', {})),
                        g_a=z(getattr(self, 'last_ga', {})), dFdx={}, C=np.asarray(getattr(self, 'last_C', np.zeros((81, 10))), float))
        try:
            r1 = self._run(jm.tris, drive, spec1, sectors, sel, False)
        except RuntimeError as ex:
            return rejected(f'BEM solve failed ({str(ex)[:60]})')
        C = np.asarray(r1['C'], float)
        Q = np.asarray(r1['Q'], float)
        t1 = time.time() - t0
        vals, objs, dFdQ = O2.build2(C, Q, spec, want_grad=want_grad)
        if vals.get('e2e_infeasible'):
            return rejected(f"GGI controls infeasible at a2 {self.scal['a2']:.4e} T {self.scal['T']*1e6:.2f} us ({vals.get('e2e_error', '')[:80]})")
        t2 = time.time() - t0 - t1
        out = dict(values=vals, t=0.0, t_server=float(r1.get('t_total', np.nan)), N=int(r1['N']), g_phi={}, g_a={}, dFdx={}, C=C, Q=Q)
        if want_grad and objs:
            spec2 = dict(mode='chain', G_list=[(nm, np.asarray(G, float).ravel().tolist()) for nm, G in objs], values={},
                         dF_dQ=np.asarray(dFdQ, float).tolist())
            r2 = self._run(jm.tris, drive, spec2, sectors, sel, True)
            names = [str(n) for n in np.atleast_1d(r2.get('obj_names', []))]
            Phi = jm.W.Phi.reshape(-1, 3, jm.W.n_par)
            for nm in names:
                dx = r2[f'dx_{nm}']
                out['g_phi'][nm] = jm.g_phi(dx[jm.tow_idx])
                out['g_a'][nm] = np.einsum('vc,vcp->p', dx[jm.dc_idx].reshape(-1, 3), Phi)
            if 'FQ' in out['g_phi']:                                         # dFj/dQ . dQ/dx merged into the objective's gradient
                vals['gQ_phi_frac'] = float(np.linalg.norm(out['g_phi']['FQ']) / max(np.linalg.norm(out['g_phi']['Fj']), 1e-300))
                vals['gQ_a_frac'] = float(np.linalg.norm(out['g_a']['FQ']) / max(np.linalg.norm(out['g_a']['Fj']), 1e-300))
                out['g_phi']['Fj'] = np.asarray(out['g_phi']['Fj']) + np.asarray(out['g_phi'].pop('FQ'))
                out['g_a']['Fj'] = np.asarray(out['g_a']['Fj']) + np.asarray(out['g_a'].pop('FQ'))
            out['t_server'] = float(r1.get('t_total', np.nan)) + float(r2.get('t_total', np.nan))
        out['t'] = time.time() - t0
        self.n_calls += 1
        self.last_values, self.last_gphi, self.last_ga, self.last_C = dict(vals), dict(out['g_phi']), dict(out['g_a']), C
        self.state[id(vals)] = (vals, C, Q, spec)
        if len(self.state) > 12:
            self.state.pop(next(iter(self.state)))
        v = vals
        self.log(f"    [e2e3 eval {self.n_eval-1}] N={out['N']} r={v['r']:.4e} (r0 {v['r0']:.3e} SE {v['p_se']:.2e} RWA {v['r_rwa']:.2e} pos {v['r_pos']:.2e} "
                 f"heat {v['r_heat']:.2e}) Gg={v.get('Gam_gate', v['Gam2']):.2f}/s nbar_g={v.get('nbar_gate', v['nbar2']):.4f} a2={v['a2']:.4e} ({v.get('f_gate_MHz', v['f2_MHz']):.3f} MHz) T={v['T_us']:.2f}us "
                 f"D/wg={v['D_over_wg']:.3f} sigE={v['sigE_Vm']:.3f} Fj={v['Fj']:+.4f}" + (f" |gQ|/|g| phi {v.get('gQ_phi_frac', 0):.2f} a {v.get('gQ_a_frac', 0):.2f}" if want_grad else '')
                 + f" [{t1:.0f}s bem + {t2:.0f}s obj (ggi {v['t_ggi']:.0f}s) + {out['t']-t1-t2:.0f}s adjoint]")
        return out


class E2E3Campaign(EG.E2EGapCampaign):
    # 10/01: hold rows for every compliant pair the largest knot step can reach (KR3/E2E2 default 2 um): a forced 6 um DC move
    # (C2max floor restoration) had opened 10 um gaps to > 12 um in one step (E2E3 it 41-47, E2E3b it 16-28)
    HOLD_BAND = 6.5e-3
    EXTRA_PRED = ('Hx', 'Hz')                    # E2E4b: the RF step's linear effect on the e2e shim headroom enters the DC rows (anh_driver pred)

    def __init__(self, a):
        self.HOLD_BAND = float(a.hold_band) * 1e-3
        self.scal = dict(a2=float(a.a2_init), T=float(a.T_init))
        self.sadam = dict(m=[0.0, 0.0], v=[0.0, 0.0], t=0)
        self.scal_info = dict(scal_acc=False, scal_da2_rel=0.0, scal_dT_rel=0.0)
        super().__init__(a)
        cfg3 = dict(O2.E2E3_DEFAULT, tag=a.tag, zeta=a.e2e_zeta, keep_null=not a.e2e_free_cubic, refine=not a.e2e_norefine, workers=a.e2e_workers,
                    gate_config=a.e2e_gate_config, log_dir=os.path.join(self.outdir, 'e2e_evals'), anchor=a.anchor, rwa=not a.no_rwa, calib=a.calib,
                    head_grads=bool(a.head_rows and a.head_min > 0))
        self.ev = E2E3Evaluator(self.ev, cfg3, self._log, self.scal)
        self.ev.n_eval = int(self.n_eval)
        st = os.path.join(self.outdir, 'scalars_state.json')
        if a.resume and os.path.exists(st):
            s = json.load(open(st))
            self.scal.update(a2=float(s['a2']), T=float(s['T']))
            self.sadam = s['adam']
        self._dyn_floor()
        self._log(f'[{a.tag}] E2E3 objective (anchor {a.anchor}, RWA {"on" if not a.no_rwa else "off"}, calib {a.calib}); design scalars a2 = {self.scal["a2"]:.4e} V/um^2, '
                  f'T = {self.scal["T"]*1e6:.3f} us; bounds a2 [{a.a2_min_rel}, {a.a2_max_rel}] x C2_ref, T [cap x {a.T_cap_margin}, {a.T_max*1e6:.0f} us]; '
                  f'scalar Adam lr {a.scal_lr} {"(FROZEN)" if a.scal_off else ""}')

    # ---------------------------------------------------------------- scalars
    def _dyn_floor(self):
        if self.norm is not None:
            self.norm['C2_ref'] = max(float(self.a.c2_floor), self.scal['a2'] * (1.0 + self.a.c2_margin))

    def _load(self, ck):
        super()._load(ck)
        self._dyn_floor()

    def _save_iter(self, it, row, extra, C=None):
        super()._save_iter(it, row, extra, C=C)
        s = dict(it=it, a2=self.scal['a2'], T=self.scal['T'], adam=self.sadam, info=self.scal_info)
        json.dump(s, open(os.path.join(self.outdir, f'scalars_it{it}.json'), 'w'), indent=1)
        json.dump(s, open(os.path.join(self.outdir, 'scalars_state.json'), 'w'), indent=1)

    def scalar_block(self, v):
        a = self.a
        self.scal_info = dict(scal_acc=False, scal_da2_rel=0.0, scal_dT_rel=0.0)
        if a.scal_off or 'dJ_dlna2' not in v:
            return
        st = self.ev.state.get(id(v))
        if st is None or st[0] is not v:
            self._log('    [scalars] state (C, Q) of the current iterate not cached: block skipped')
            return
        _, C, Q, spec = st
        g = np.array([float(v['dJ_dlna2']), float(v['dJ_dlnT'])])                  # J = ln r: descend
        b1, b2, eps = 0.9, 0.999, 1e-12
        m, s2, t = np.array(self.sadam['m'], float), np.array(self.sadam['v'], float), int(self.sadam['t']) + 1
        m = b1 * m + (1 - b1) * g
        s2 = b2 * s2 + (1 - b2) * g * g
        step = -a.scal_lr * (m / (1 - b1 ** t)) / (np.sqrt(s2 / (1 - b2 ** t)) + eps)
        step = np.clip(step, -a.scal_lr, a.scal_lr)
        u = np.log([self.scal['a2'], self.scal['T']])
        a2_hi = min(a.a2_max_rel * O2.C2_REF, float(v.get('C2max_e2e', np.inf)) / ((1.0 + a.c2_margin) * (1.0 + a.a2_reach_buffer)))   # floor stays inactive
        hok = lambda a2_: (lambda h: h[2] and min(h[0], h[1]) >= a.head_min)(O2.heads(C, a2_, spec)) if a.head_min > 0 else True
        if a.head_min > 0 and not hok(self.scal['a2']):
            # 10/01 HEADROOM RESTORE: the shim headroom at the e2e bias is NOT monotonic in a2 (policy switches), so scan a2 below the
            # current value, keep the head-feasible points and take the best r among them (accepted whatever J0: the current point is out)
            old_a2 = self.scal['a2']
            grid = [float(x) for x in np.geomspace(max(0.5 * O2.C2_REF, a.a2_min_rel * O2.C2_REF), old_a2, 16)[:-1]]
            feas = [x for x in grid if hok(x)]
            if not feas:
                self._log(f'    [scalars] HEADROOM: no head-feasible a2 in [{grid[0]/O2.C2_REF:.3f}, {old_a2/O2.C2_REF:.3f}] C2ref; scalars unchanged')
                self.sadam = dict(m=m.tolist(), v=s2.tolist(), t=t)
                return
            pick = feas[::max(1, len(feas) // 8)][-8:]
            T_ = self.scal['T']
            wd = os.path.join(self.outdir, 'e2e_evals', f'scal_{self.ev.n_eval:04d}_head')
            qh = O2.quick_r(C, Q, pick[0], T_, spec, extra=[(x, T_) for x in pick[1:]], workdir=wd)
            okq = [x for x in qh if x['ok'] and x['feasible_policy']]
            if not okq:
                self._log('    [scalars] HEADROOM: no feasible GGI point among the head-feasible a2; scalars unchanged')
                return
            best = min(okq, key=lambda x: x['J'])
            self.scal['a2'] = float(best['a2'])
            self.sadam = dict(m=[0.0, 0.0], v=[0.0, 0.0], t=0)
            self.scal_info = dict(scal_acc=True, scal_da2_rel=float(best['a2'] / old_a2 - 1), scal_dT_rel=0.0)
            self._dyn_floor()
            if a.stop_flat_n > 0 and getattr(self, '_flat_saved', None) is None:        # the restore raises r: hold the asymptote rule 9 its
                self._flat_saved = a.stop_flat_n                                        # E2E4b: NOT re-extended by later restores (E2E4 its 12-15
                a.stop_flat_n = 0                                                       # restored every iteration and so held the rule forever)
                self._flat_resume_at = len(self.rows) + a.flat_hold
            hx, hz, _ = O2.heads(C, best['a2'], spec)
            self._log(f'    [scalars] HEADROOM RESTORE: heads {v.get("Ex_head_e2e", float("nan")):.0f}/{v.get("Ez_head_e2e", float("nan")):.0f} V/m < {a.head_min:.0f} at a2 '
                      f'{old_a2/O2.C2_REF:.3f} C2ref -> a2 {best["a2"]/O2.C2_REF:.3f} C2ref (heads {hx:.0f}/{hz:.0f}, J {(-float(v["Fj"])):+.5f} -> {best["J"]:+.5f}); '
                      + ' '.join(f"[{x['a2']/O2.C2_REF:.3f} J {x['J']:+.4f}]" for x in qh))
            return
        lo = np.log([a.a2_min_rel * O2.C2_REF, a.T_cap_margin * float(v['T_cap_us']) * 1e-6])
        hi = np.log([a2_hi, a.T_max])
        gstep = -a.scal_lr * g / max(float(np.abs(g).max()), 1e-30)            # plain gradient direction (largest component = lr)
        cands, kinds = [], []
        for kind, stp, f in (('adam', step, 1.0), ('adam', step, 0.5), ('grad', gstep, 1.0), ('grad', gstep, 0.5)):
            un = np.clip(u + f * stp, lo, np.maximum(hi, lo))
            cands.append((float(np.exp(un[0])), float(np.exp(un[1]))))
            kinds.append(kind)
        J0 = -float(v['Fj'])
        wd = os.path.join(self.outdir, 'e2e_evals', f'scal_{self.ev.n_eval:04d}')
        try:
            q = O2.quick_r(C, Q, cands[0][0], cands[0][1], spec, extra=cands[1:], workdir=wd)
        except Exception as ex:
            self._log(f'    [scalars] line search failed ({str(ex)[-200:]}): scalars unchanged')
            self.sadam = dict(m=m.tolist(), v=s2.tolist(), t=t)
            return
        for x, kind in zip(q, kinds):
            x['kind'] = kind
        best = min((x for x in q if x['ok'] and x['feasible_policy'] and hok(x['a2'])), key=lambda x: x['J'], default=None)
        msg = ' '.join(f"[{x['kind']} {x['a2']/O2.C2_REF:.3f}C2ref {x['T']*1e6:.2f}us J {x['J']:+.5f}{' INF' if x['infeasible'] else ''}]" for x in q)
        if best is None or best['J'] >= J0 - a.scal_tol or best['kind'] == 'grad':
            m, s2, t = np.zeros(2), np.zeros(2), 0                            # stale momentum (gradient flipped): restart Adam (moments + bias correction)
        self.sadam = dict(m=m.tolist(), v=s2.tolist(), t=t)
        if best is not None and best['J'] < J0 - a.scal_tol:
            da2, dT = best['a2'] / self.scal['a2'] - 1, best['T'] / self.scal['T'] - 1
            self.scal.update(a2=best['a2'], T=best['T'])
            self.scal_info = dict(scal_acc=True, scal_da2_rel=float(da2), scal_dT_rel=float(dT))
            self._dyn_floor()
            self._log(f'    [scalars] dJ/dln(a2, T) = ({g[0]:+.4f}, {g[1]:+.4f}); J {J0:+.5f} -> {best["J"]:+.5f}: a2 {da2*100:+.2f} % -> {self.scal["a2"]:.4e} '
                      f'({self.scal["a2"]/O2.C2_REF:.3f} C2ref), T {dT*100:+.2f} % -> {self.scal["T"]*1e6:.3f} us; C2max floor {self.norm["C2_ref"]:.4e}  {msg}')
        else:
            self._log(f'    [scalars] dJ/dln(a2, T) = ({g[0]:+.4f}, {g[1]:+.4f}); no improving step (J {J0:+.5f}): {msg}')

    def floor_rows_phi(self, v, gphi):
        if getattr(self, '_flat_saved', None) is not None and len(self.rows) >= getattr(self, '_flat_resume_at', 0):
            self.a.stop_flat_n, self._flat_saved = self._flat_saved, None
            self._log(f'    [scalars] asymptote rule re-armed (stop-flat-n {self.a.stop_flat_n})')
        self.scalar_block(v)
        ge, Je = super().floor_rows_phi(v, gphi)
        if 'Hx' in v and 'Hx' in gphi:
            st = self.ev.state.get(id(v))
            if st is not None and abs(self.scal['a2'] - float(v['a2'])) > 1e-12 * max(abs(self.scal['a2']), 1e-30):
                v['Hx'], v['Hz'], _ = O2.heads(st[1], self.scal['a2'], st[3])          # scalars moved: slacks at the new a2 (gradients at the old)
            tgt = self.a.head_min + self.a.head_margin
            add = [(k, v[k] - tgt) for k in ('Hx', 'Hz') if v[k] - tgt < self.a.head_band]
            if add:                                                               # non-forcing: the RF step may not LOWER a head below the target
                ge = np.concatenate([ge, [max(sl, 0.0) for _, sl in add]])
                Je = np.vstack([Je] + [np.asarray(gphi[k], float).ravel() for k, _ in add])
            self._log(f"    [head rows] RF: Hx {v['Hx']:.0f} Hz {v['Hz']:.0f} V/m (target {tgt:.0f}, band {self.a.head_band:.0f}): {len(add)} row(s)")
        return ge, Je

    def floor_rows_a(self, v, ga, dphi_pred):
        """KR3 gap rows + a per-iteration trust region on every pad knot (10/01): the L2 projection of a ~1 um Adam step could concentrate
        into single 6 um knot moves (the FastWedge box), which the linearised gap rows do not control (wide AND narrow trenches grew);
        E2E2's rule-compliant trajectory had ~1 um moves throughout.  |a_i| <= max(dc_trust, 1.1 x (move forced by the rows alone) + 0.5 um)."""
        n = self.W.n_par
        AD.Campaign.floor_rows_a(self, v, ga, dphi_pred)                       # the anh_driver floor/shim rows alone (diagnostic + row count)
        er = self.W.extra_rows
        m_ad = 0 if er is None else np.atleast_2d(er[0]).shape[0]
        try:
            base_ad = float(np.abs(self.W.project(np.zeros(n))).max())
        except Exception:
            base_ad = float('nan')
        super().floor_rows_a(v, ga, dphi_pred)                                 # AD rows (first m_ad) + KR3 gap rows
        if 'Hx' in dphi_pred and 'Hx' in ga:                                   # E2E4b: e2e shim-headroom rows, pred + g.a >= head_min + margin
            tgt = self.a.head_min + self.a.head_margin
            hr = [(k, -np.asarray(ga[k], float).ravel(), float(dphi_pred[k]) - tgt) for k in ('Hx', 'Hz') if float(dphi_pred[k]) - tgt < self.a.head_band]
            if hr:
                G0, h0 = self.W.extra_rows if self.W.extra_rows is not None else (np.zeros((0, n)), np.zeros(0))
                G0, h0 = np.atleast_2d(G0).reshape(-1, n), np.atleast_1d(h0).astype(float)
                self.W.extra_rows = (np.vstack([G0[:m_ad]] + [g_[None, :] for _, g_, _ in hr] + [G0[m_ad:]]),
                                     np.concatenate([h0[:m_ad], [h_ for _, _, h_ in hr], h0[m_ad:]]))
                m_ad += len(hr)
            self._log(f"    [head rows] DC: pred Hx {dphi_pred['Hx']:.0f} Hz {dphi_pred['Hz']:.0f} V/m after the RF step (target {tgt:.0f}): "
                      + (', '.join(f'{k} slack {h_:+.0f}' for k, _, h_ in hr) if hr else 'inactive'))
        n_cap = 0
        if m_ad and self.W.extra_rows is not None and self.a.dc_restore_cap > 0:
            G, h = np.atleast_2d(self.W.extra_rows[0]).copy(), np.atleast_1d(self.W.extra_rows[1]).astype(float).copy()
            for i in range(m_ad):                                               # restore a violated floor at most ~cap (L2) per iteration
                lim = -self.a.dc_restore_cap * 1e-3 * float(np.linalg.norm(G[i]))
                if h[i] < lim:
                    h[i] = lim; n_cap += 1
            self.W.extra_rows = (G, h)
        tgtC = (1.0 - 0.5 * self.a.floor_tol) * self.norm['C2_ref']
        self._log(f"    [dc rows] pred C2max {dphi_pred['C2max']:.4e} (floor {tgtC:.4e}) Ex {dphi_pred['Ex']:.0f} Ez11 {dphi_pred['Ez11']:.0f} (shim tgt "
                  f"{self.dc.shim_min + self.dc.shim_margin:.0f}); {m_ad} floor/shim rows force {base_ad*1e3:.2f} um alone; {n_cap} violated rows capped "
                  f"at {self.a.dc_restore_cap:.1f} um")
        if self.a.dc_trust <= 0:
            return
        try:
            base = float(np.abs(self.W.project(np.zeros(n))).max())
        except Exception:
            base = 0.0
        if base > self.a.dc_force_cap * 1e-3 and self.W.extra_rows is not None:
            # the KR3 rows with a negative rhs (pairs just above the bound shrink 0.2 um/it) can force a large knot move when the row's
            # knot sensitivity is small (E2E3b it 16: 6 um).  Scale those forced shrinks down until the rows alone force <= dc_force_cap.
            G, h = np.atleast_2d(self.W.extra_rows[0]).copy(), np.atleast_1d(self.W.extra_rows[1]).astype(float).copy()
            neg = np.zeros(len(h), bool); neg[m_ad:] = h[m_ad:] < 0
            h0 = h.copy()
            for f in (0.5, 0.25, 0.1, 0.0):
                h[neg] = f * h0[neg]
                self.W.extra_rows = (G, h)
                try:
                    b2 = float(np.abs(self.W.project(np.zeros(n))).max())
                except Exception:
                    b2 = float('inf')
                if b2 <= self.a.dc_force_cap * 1e-3 or f == 0.0:
                    self._log(f'    [dc rows] gap rows forced {base*1e3:.2f} um: {int(neg.sum())} forced-shrink rows scaled x{f} -> {b2*1e3:.2f} um')
                    base = b2
                    break
        delta = max(self.a.dc_trust * 1e-3, 1.1 * base + 0.5e-3)
        G0, h0 = self.W.extra_rows if self.W.extra_rows is not None else (np.zeros((0, n)), np.zeros(0))
        I = np.eye(n)
        self.W.extra_rows = (np.vstack([np.atleast_2d(G0).reshape(-1, n), I, -I]), np.concatenate([np.atleast_1d(h0), np.full(2 * n, delta)]))
        self._log(f'    [dc trust] |knot move| <= {delta*1e3:.2f} um (rows alone force {base*1e3:.2f} um)')

    # ---------------------------------------------------------------- bookkeeping
    def fmt(self, v):
        if 'r0' not in v:
            return super().fmt(v)
        return (f"r={v['r']:.4e} (r0 {v['r0']:.3e} SE {v['p_se']:.2e} RWA {v['r_rwa']:.2e} | pos {v['r_pos']:.2e} heat {v['r_heat']:.2e} dw {v['r_dw']:.1e} spec {v.get('r_spec', 0.0):.2e}) "
                f"Gam={np.round([v['Gam1'], v['Gam2'], v['Gam3'], v['Gam4']], 1).tolist()} nbar={np.round([v['nbar1'], v['nbar2'], v['nbar3'], v['nbar4']], 3).tolist()} | "
                f"a2={v['a2']:.4e} ({v['a2']/O2.C2_REF:.3f} C2ref, f_g {v.get('f_gate_MHz', v['f2_MHz']):.3f} MHz {v.get('gate_mode', 'axial_2')}) T={v['T_us']:.2f}us (cap {v.get('T_cap_us', 0):.2f}) D/wg={v['D_over_wg']:.3f} "
                f"eta_g={v['eta_g']:.4f} | sigE={v['sigE_Vm']:.3f} a3={v['a3']:+.2e} a4={v['a4']:+.2e} | C22={v['C22']:.5f} C2max={v['C2max_e2e']:.4e} "
                f"Q11={v['Q11_code']:.3e} Q22={v['Q22_code']:.3e} | v_e2e={np.round(v['v_axial'], 2).tolist()} heads {v['Ex_head_e2e']:.0f}/{v['Ez_head_e2e']:.0f} | Fj=-ln r={v['Fj']:+.4f}")

    def row_from(self, it, mode, v, **kw):
        row = super().row_from(it, mode, v, **kw)
        for k in O2.E2E3_KEYS + ['T_cap_us']:
            row[k] = v.get(k, np.nan)
        row.update(self.scal_info)
        row['C2_floor_dyn'] = self.norm['C2_ref'] if self.norm else np.nan
        return row

    def finalize(self, r):
        a = self.a
        v = r['values']
        json.dump(dict(it=self.rows[-1]['it'], values={k: vv for k, vv in v.items()}, norm=self.norm, scalars=self.scal, n_eval=self.n_eval, z_ion=self.z),
                  open(os.path.join(self.outdir, 'final.json'), 'w'), indent=1, default=AD.jdef)
        np.savetxt(os.path.join(self.outdir, 'phi_final.txt'), self.phi.reshape(-1, 2))
        self.spec.to_npz(os.path.join(self.outdir, 'spec_final.npz'))
        open(os.path.join(self.outdir, 'podium_final.wkt'), 'w').write(self.podium.wkt)
        json.dump(dict(a2=self.scal['a2'], T=self.scal['T']), open(os.path.join(self.outdir, 'scalars_final.json'), 'w'), indent=1)
        self._log(f'[{a.tag}] DONE: {self.n_eval} evaluations (fine-mesh certification: e2e3_certify.py)')


def main():
    import argparse, textwrap
    src = open(os.path.join(CO, 'anh_run', 'anh_driver.py')).read()
    body = src[src.index('def main():'):src.index('    a = ap.parse_args()')]
    ap = argparse.ArgumentParser()
    exec(textwrap.dedent(body.split('ap = argparse.ArgumentParser()\n', 1)[1]), dict(argparse=argparse, ap=ap))
    ap.add_argument('--e2e-zeta', type=float, default=1e-4)
    ap.add_argument('--e2e-free-cubic', action='store_true')
    ap.add_argument('--e2e-norefine', action='store_true')
    ap.add_argument('--e2e-workers', type=int, default=19)
    ap.add_argument('--e2e-fd-rel', type=float, default=0.10)
    ap.add_argument('--e2e-fd-rel-sig', type=float, default=0.05)
    ap.add_argument('--e2e-gate-config', default=None)
    ap.add_argument('--gap-target', type=float, default=12.0)
    ap.add_argument('--gap-rate', type=float, default=0.3)
    ap.add_argument('--gap-max-start', type=float, default=12.0)
    ap.add_argument('--gap-reach', type=float, default=35.3)
    # E2E3
    ap.add_argument('--anchor', default='A', help="heating amplitude anchor: A (Gamma_gate(seed) = 100/s), Ax0.1, Ax10, Ax0.01")
    ap.add_argument('--calib', default='heat_anchor.json')
    ap.add_argument('--no-rwa', action='store_true')
    ap.add_argument('--a2-init', type=float, default=O2.C2_REF)
    ap.add_argument('--T-init', type=float, default=O2.T0)
    ap.add_argument('--a2-min-rel', type=float, default=0.25)
    ap.add_argument('--a2-max-rel', type=float, default=2.3)
    ap.add_argument('--T-max', type=float, default=40e-6)
    ap.add_argument('--T-cap-margin', type=float, default=1.05)
    ap.add_argument('--c2-margin', type=float, default=0.02)
    ap.add_argument('--scal-lr', type=float, default=0.04, help='Adam lr on ln a2 and ln T (max relative step per iteration)')
    ap.add_argument('--scal-tol', type=float, default=1e-4, help='minimum decrease of ln r for a scalar step')
    ap.add_argument('--scal-off', action='store_true')
    ap.add_argument('--head-min', type=float, default=600.0, help='V/m: minimum x and z shim headroom at the e2e bias (scalar block; 0 = off)')
    ap.add_argument('--a2-reach-buffer', type=float, default=0.02, help='a2 <= C2max / ((1 + c2_margin)(1 + buffer)): the dynamic C2max floor stays slack')
    ap.add_argument('--dc-restore-cap', type=float, default=1.0, help='um (L2): max forced move per iteration to restore a violated floor/shim row (0 = off)')
    ap.add_argument('--dc-force-cap', type=float, default=1.0, help='um: max knot move the gap rows alone may force (forced shrinks scaled down beyond)')
    ap.add_argument('--dc-trust', type=float, default=2.5, help='um: per-iteration bound on every pad-knot move (0 = off)')
    ap.add_argument('--hold-band', type=float, default=6.5, help='um below the gap bound within which compliant pairs get hold rows')
    ap.add_argument('--head-rows', type=int, default=1, help='E2E4b: linearised e2e shim-headroom rows in the RF and DC steps (adjoint of the head LPs; 0 = off)')
    ap.add_argument('--head-margin', type=float, default=40.0, help='V/m above --head-min that the head rows aim for (linearisation error ~40 V/m/it)')
    ap.add_argument('--head-band', type=float, default=300.0, help='V/m: head rows only when the (predicted) head is within this of the target')
    ap.add_argument('--flat-hold', type=int, default=9, help='its the asymptote rule is held after a headroom restore (never re-extended)')
    a = ap.parse_args()
    if a.floor_on == 'c2c' and a.dc_obj not in ('cancel', 'both'):
        ap.error('--floor-on c2c needs --dc-obj cancel')
    AD.Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'
    AD.Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'
    AD.Campaign.CURV = not a.no_curv_row
    E2E3Campaign(a).run()


if __name__ == '__main__':
    main()
