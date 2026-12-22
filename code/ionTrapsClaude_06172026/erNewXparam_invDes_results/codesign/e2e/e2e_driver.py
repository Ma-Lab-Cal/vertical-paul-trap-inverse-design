"""e2e_driver.py -- the anharmonicity co-design driver (anh_run/anh_driver.py, KR2 apparatus) with the end-to-end gate-infidelity
objective (e2e_objective.py) in place of the KR2 penalty.  Two calls to the BEM server per evaluation:
    1. forward solve (no gradient)            -> C (81 x 10)
    2. local: e2e_objective.build(C)          -> values, [(name, dF/dC)]   (GGI backend in its own venv, 7 evaluations in parallel)
    3. 'chain' call (adjoint only)            -> dF/dx for every supplied matrix, chained to phi / a on the client as usual
Run from the ionTrapsSurrogate folder with CODESIGN_LAMBDA_URL set (see e2e_fidelity/runs/<tag>/launch.sh).  Results are written to
codesign/runs_anh/<tag> (a symlink into erNewXparam_invDes_results/e2e_fidelity/runs/<tag>): every iteration's control points,
metrics.csv (KR2 columns + the e2e columns), history.json, and e2e_evals/eval_<n>_<hash>/ with the GGI job/out/summary of every evaluation.
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run'))
sys.path.insert(0, HERE)
import anh_driver as AD                                  # noqa: E402
import e2e_objective as E2E                              # noqa: E402
import co_eval                                           # noqa: E402

AD.KEYS.extend(E2E.E2E_KEYS)


class E2EEvaluator(co_eval.Evaluator):
    """co_eval.Evaluator with the two-call protocol; `base` supplies the transport (Lambda http or Modal)."""

    def __init__(self, base, e2e_cfg, log):
        self.local, self.near_kfac, self.verbose, self.fn, self.n_calls = base.local, base.near_kfac, False, base.fn, 0
        self.e2e_cfg, self.log, self.n_eval = e2e_cfg, log, 0

    def evaluate(self, jm, mode, spec, want=None, want_grad=True):
        t0 = time.time()
        spec = dict(spec)
        spec['mode'] = 'fp'
        spec['e2e'] = dict(self.e2e_cfg)
        spec['n_eval'] = self.n_eval
        self.n_eval += 1
        drive, sectors = jm.drive(), 'all'
        sel = np.arange(jm.N)
        spec1 = dict(spec); spec1.pop('e2e'); spec1['want'] = []; spec1['want_grad'] = False
        try:
            r1 = self._run(jm.tris, drive, spec1, sectors, sel, False)
        except RuntimeError as ex:                                   # server refused the mesh (e.g. a double-covered candidate): reject it
            self.log(f'    [e2e eval {self.n_eval-1}] BEM solve failed ({str(ex)[:60]}): candidate treated as rejected')
            last = getattr(self, 'last_values', None)
            if last is None:
                raise
            v = dict(last); v.update(Fj=-1e9, J_dc=1e9, J_dctot=1e9, r=1.0, C22=0.0, C2dc_max=0.0, Ex=0.0, Ez11=0.0, all_met=False)
            return dict(values=v, t=time.time() - t0, t_server=float('nan'), N=int(jm.N), g_phi={k: np.zeros_like(np.asarray(g_)) for k, g_ in getattr(self, 'last_gphi', {}).items()},
                        g_a={k: np.zeros_like(np.asarray(g_)) for k, g_ in getattr(self, 'last_ga', {}).items()}, dFdx={}, C=np.asarray(getattr(self, 'last_C', np.zeros((81, 10))), float))
        C = np.asarray(r1['C'], float)
        t1 = time.time() - t0
        vals, objs = E2E.build(C, spec, want_grad=want_grad)
        t2 = time.time() - t0 - t1
        out = dict(values=vals, t=0.0, t_server=float(r1.get('t_total', np.nan)), N=int(r1['N']), g_phi={}, g_a={}, dFdx={}, C=C)
        if want_grad and objs:
            spec2 = dict(mode='chain', G_list=[(nm, np.asarray(G, float).ravel().tolist()) for nm, G in objs], values={})
            r2 = self._run(jm.tris, drive, spec2, sectors, sel, True)
            names = [str(n) for n in np.atleast_1d(r2.get('obj_names', []))]
            Phi = jm.W.Phi.reshape(-1, 3, jm.W.n_par)
            for nm in names:
                dx = r2[f'dx_{nm}']
                out['dFdx'][nm] = dx
                out['g_phi'][nm] = jm.g_phi(dx[jm.tow_idx])
                gx = dx[jm.dc_idx].reshape(-1, 3)
                out['g_a'][nm] = np.einsum('vc,vcp->p', gx, Phi)
            out['t_server'] = float(r1.get('t_total', np.nan)) + float(r2.get('t_total', np.nan))
        out['t'] = time.time() - t0
        self.n_calls += 1
        v = vals
        self.last_values, self.last_gphi, self.last_ga, self.last_C = dict(vals), dict(out['g_phi']), dict(out['g_a']), C
        self.log(f"    [e2e eval {self.n_eval-1}] N={out['N']} r={v['r']:.4e} (pos {v['r_pos']:.2e} heat {v['r_heat']:.2e}) sigE={v['sigE_Vm']:.3f} V/m "
                 f"a3={v['a3']:+.2e} a4={v['a4']:+.2e} v={np.round(v['v_axial'], 2).tolist()} Fj={v['Fj']:+.4f} (KR2 Fj {v['Fj_kr2']:+.3f}) "
                 f"[{t1:.0f}s bem + {t2:.0f}s obj (ggi {v['t_ggi']:.0f}s) + {out['t']-t1-t2:.0f}s adjoint]")
        return out


class E2ECampaign(AD.Campaign):
    def __init__(self, a):
        a.obj = 'fp'
        a.fp_kerr2 = True                                    # KR2 apparatus (targets, caps, fmt keys, v_last) carried along
        super().__init__(a)
        cfg = dict(E2E.E2E_DEFAULT, tag=a.tag, zeta=a.e2e_zeta, keep_null=not a.e2e_free_cubic, refine=not a.e2e_norefine, workers=a.e2e_workers,
                   fd_rel=a.e2e_fd_rel, fd_rel_sig=a.e2e_fd_rel_sig, gate_config=a.e2e_gate_config, log_dir=os.path.join(self.outdir, 'e2e_evals'))
        os.makedirs(cfg['log_dir'], exist_ok=True)
        self.ev = E2EEvaluator(self.ev, cfg, self._log)
        self.ev.n_eval = int(self.n_eval)
        self._log(f'[{a.tag}] e2e objective: J = ln r (GGI Pino gate, Ba-Yb-Yb-Ba axial chain), bias policy min sigma_E with '
                  f'{"the cubic null kept" if cfg["keep_null"] else "a free cubic"}, zeta {cfg["zeta"]:.1e}, refine {cfg["refine"]}, {cfg["workers"]} GGI workers; '
                  f'gate config {cfg["gate_config"] or "GGI preset"}')

    def fmt(self, v):
        if 'r' not in v:
            return super().fmt(v)
        return (f"r={v['r']:.4e} (pos {v['r_pos']:.2e} heat {v['r_heat']:.2e} dw {v['r_dw']:.1e}) sigE={v['sigE_Vm']:.3f} V/m pos_rms={v['pos_rms_nm']:.2f} nm | "
                f"C22={v['C22']:.5f} C42/C22={v['c42_c22']:+.2e} | C2dc={v['C2dc']:.4e} (max {v['C2dc_max']:.4e}) a3={v['a3']:+.2e} a4={v['a4']:+.2e} | "
                f"v_e2e={np.round(v['v_axial'], 2).tolist()} heads {v['Ex_head_e2e']:.0f}/{v['Ez_head_e2e']:.0f} | KR2: S_z={v['sigE']:.2e} chi_xz={v['chi_xz']:.4f} "
                f"chi_zz={v['chi_zz']:.4f} Fj_kr2={v['Fj_kr2']:+.3f} | Fj=-ln r={v['Fj']:+.4f}")

    def row_from(self, it, mode, v, **kw):
        row = super().row_from(it, mode, v, **kw)
        for k in E2E.E2E_KEYS:
            row[k] = v.get(k, np.nan)
        return row


def main():
    import argparse
    import textwrap
    src = open(os.path.join(CO, 'anh_run', 'anh_driver.py')).read()
    body = src[src.index('def main():'):src.index('    a = ap.parse_args()')]                  # the driver's argument list, verbatim
    ap = argparse.ArgumentParser()
    exec(textwrap.dedent(body.split('ap = argparse.ArgumentParser()\n', 1)[1]), dict(argparse=argparse, ap=ap))
    ap.add_argument('--e2e-zeta', type=float, default=1e-4, help='relative voltage RMS on every DC electrode (GGI preset 1e-4)')
    ap.add_argument('--e2e-free-cubic', action='store_true', help='bias policy without the cubic (d30) null bound')
    ap.add_argument('--e2e-norefine', action='store_true', help='GGI backend without the refinement pass (faster, uncertified)')
    ap.add_argument('--e2e-workers', type=int, default=7)
    ap.add_argument('--e2e-fd-rel', type=float, default=0.10, help='relative FD step on a3, a4 (absolute floors 1e-7, 5e-10)')
    ap.add_argument('--e2e-fd-rel-sig', type=float, default=0.05, help='relative FD step on sigma_E')
    ap.add_argument('--e2e-gate-config', default=None, help='gate_config.json (default: the GGI preset)')
    a = ap.parse_args()
    if a.floor_on == 'c2c' and a.dc_obj not in ('cancel', 'both'):
        ap.error('--floor-on c2c needs --dc-obj cancel')
    AD.Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'
    AD.Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'
    AD.Campaign.CURV = not a.no_curv_row
    E2ECampaign(a).run()


if __name__ == '__main__':
    main()
