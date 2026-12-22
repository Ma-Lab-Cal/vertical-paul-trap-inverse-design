"""e2e15_driver.py -- E2E15: the E2E14 campaign (e2e14_driver.py, every flag unchanged) with the in-loop fabrication homotopy of
drc15/fabclose.py (2026-10-15, user: "fix the in-loop DRCs to prevent gaps from opening in the first place ... not need the abrupt closure
at the end ... some deviations are ok early in the loop, but the loop should gradually close them by the time optimization terminates").

On top of e2e14_driver.py:
  1. every geometry the loop evaluates is closed with the certifier's own closure (gap_closure.close_gaps, 0.5-um raster) using the loop's
     flush pedestal; the closure growth of each pad outline sample is its deficit;
  2. every sample whose deficit exceeds allow(it) gets a NO-RETREAT row in the DC projection, and the DC step projects (Adam step + push),
     the push moving those samples outward by min(step(it), deficit - allow(it)) (never closer than G_MIN + 0.3 um to another non-ground
     body): the projection realises as much of the closure as the wedge's own rules allow, so the rows can never make it infeasible
     (hard forcing rows were tried first: at concave corners on the curvature limit they made every forcing infeasible together);
     allow(it) falls linearly from --fab-allow0 to --fab-allow-end by --fab-close-it;
  3. the closure convention is the flush pedestal everywhere in this process (gap_closure.close_gaps is wrapped), so the 5-iteration
     printability DRC (DRC14) checks the geometry the certification will build (e2e15_pick.py / e2e15_certify.py use the same);
  4. --fab-edge closure (default): the wedge's chip-edge rows allow pads up to the cell boundary, where the closure puts metal across ground
     strips too thin to build; --fab-edge rule keeps the 10.3-um chip-edge rule (the closure then still adds metal in that band at the end);
  5. metrics per iterate (of the saved geometry): fab_open_um2 (closure growth of OUT + IN + pedestal away from the 12-um chip-edge band,
     opened by 0.5 um), fab_open_edge_um2, fab_open_{OUT,IN,RF}_um2, fab_def_max_um (largest deficit whose closed outline point lies away
     from the band; the closure extends pads to the cell boundary at lead ends, which is reported in fab_open_edge_um2), and of the
     rows built from it in the next iteration: fab_rows, fab_dropped, fab_push_um, fab_force_um, fab_allow_um, fab_t_s.
Usage: as e2e14_driver.py plus [--fab-allow0 6] [--fab-allow-end 0.8] [--fab-close-it <0.6 x iters>] [--fab-step 1.0] [--fab-step-late 1.5]
[--fab-edge closure|rule] [--fab-off] [--no-elastic-proj] (um).  Settings appended to runs_anh/<tag>/e2e15_settings.json.
  6. (10/15 v3) an infeasible DC-step projection (rows in conflict) is replaced by the elastic L1 projection of drc15/elastic_proj.py: the
     original fallback (OSQP on an empty set + 100 cyclic row sweeps + clip) moved the knots in local bumps on the 2.5-um trust box every
     iteration and rippled the pads (E2E15R from it 30, E2E15 from it 42).  --no-elastic-proj keeps the original fallback.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'drc15'))
import e2e14_driver as E14                                                # noqa: E402
import fabclose as FC                                                     # noqa: E402
import elastic_proj as EP                                                 # noqa: E402

E13, D7, AD = E14.E13, E14.D7, E14.AD
EXTRA_KEYS = ('fab_open_um2', 'fab_open_edge_um2', 'fab_open_OUT_um2', 'fab_open_IN_um2', 'fab_open_RF_um2', 'fab_def_max_um',
              'fab_rows', 'fab_dropped', 'fab_push_um', 'fab_force_um', 'fab_allow_um', 'fab_t_s', 'fab_base_viol_um')
OPTS = dict(off=False, elastic=True)
_FRA = None
_ROW = None


def _current_it(camp):
    rows = getattr(camp, 'rows', None) or []
    try:
        return int(rows[-1]['it']) + 1
    except (IndexError, KeyError, TypeError, ValueError):
        return 0


def _targets(camp):
    """closure targets of the CURRENT geometry (cached on the wedge object: row_from and the next floor_rows_a share one closure)."""
    c = getattr(camp, '_fab_cache', None)
    if c is not None and c['W'] is camp.W and c['pod'] is camp.podium:
        return c['tg']
    tg = FC.targets(camp.W, camp.podium)
    camp._fab_cache = dict(W=camp.W, pod=camp.podium, tg=tg)
    return tg


def floor_rows_a(self, v, ga, dphi_pred):
    FC.clear_push(self.W)                                                  # a rejected iteration keeps its wedge: no stale push in the probes
    _FRA(self, v, ga, dphi_pred)                                           # E2E13 chain: AD + KR3 + e2e3 trust + pad-width rows
    self._fab_rowinfo = {}
    if OPTS['off']:
        return
    it = _current_it(self)
    try:
        tg = _targets(self)
        G, h, push, info, _ = FC.rows(self.W, self.podium, it, tg=tg)
        nk, mv, v0, rep0 = FC.install(self.W, G, h, log=self._log)
        FC.apply_push(self.W, push)                                        # this iteration's DC step projects (Adam step + push)
    except Exception as ex:                                                # never break the loop on the fabrication rows
        self._log(f'    [fab] rows failed: {str(ex)[:160]}')
        return
    pm = max(info.get('push_max_OUT_um', 0.0), info.get('push_max_IN_um', 0.0))
    self._fab_rowinfo = dict(fab_rows=nk, fab_dropped=int(len(h)) - nk, fab_push_um=pm, fab_force_um=mv * 1e3, fab_allow_um=info['allow_um'],
                             fab_base_viol_um=v0 * 1e3)
    if v0 > 1e-5:                                                          # the other modules' rows conflict on their own (see FC.install)
        self._log('    [fab] base rows in conflict (projection of 0 violates by %.2f um): ' % (v0 * 1e3) +
                  ', '.join(f'{k} {rep0[k] * 1e3:.2f} um ({rep0.get(k + "_n", 0)} rows, {rep0.get(k + "_n_forcing", 0)} forcing)'
                            for k in ('extra', 'geo') if k in rep0) + f", box {rep0.get('box', 0.0) * 1e3:.2f} um")
    self._log(f"    [fab] allow {info['allow_um']:.2f} um, step {info['step_um']:.2f} um: deficit samples OUT {info.get('n_OUT', 0)}, IN "
              f"{info.get('n_IN', 0)} (clearance-limited {info.get('clipped_OUT', 0)}/{info.get('clipped_IN', 0)}, pinned "
              f"{info.get('pinned_OUT', 0)}/{info.get('pinned_IN', 0)}); {nk} no-retreat rows ({int(len(h)) - nk} dropped), push <= {pm:.2f} um; "
              f"largest deficit {info['def_max_inner_um']:.1f} um")


def row_from(self, it, mode, v, **kw):
    row = _ROW(self, it, mode, v, **kw)
    row.update({k: float('nan') for k in EXTRA_KEYS})
    row.update(getattr(self, '_fab_rowinfo', {}))
    try:
        t0 = time.time()
        tg = _targets(self)
        m = FC.open_metrics(self.W, tg)
        dmax = FC.inner_deficit_max(self.W, tg['cl'])
        row.update(m)
        row.update(fab_def_max_um=dmax * 1e3, fab_t_s=tg['t_s'] + time.time() - t0)
        self._log(f"    [fab] iterate {it}: closure would add {m['fab_open_um2']:.0f} um2 (OUT {m['fab_open_OUT_um2']:.0f}, IN "
                  f"{m['fab_open_IN_um2']:.0f}, pedestal {m['fab_open_RF_um2']:.0f}) + {m['fab_open_edge_um2']:.0f} um2 in the chip-edge band; "
                  f"largest deficit {dmax * 1e3:.1f} um ({row['fab_t_s']:.0f}s)")
    except Exception as ex:
        self._log(f'    [fab] metrics failed: {str(ex)[:160]}')
    return row


def _pop(argv, flag, cast=float, default=None, has_value=True):
    if flag not in argv:
        return argv, default
    i = argv.index(flag)
    if not has_value:
        return argv[:i] + argv[i + 1:], True
    return argv[:i] + argv[i + 2:], cast(argv[i + 1])


def main():
    global _FRA, _ROW
    argv = sys.argv[1:]
    iters = int(argv[argv.index('--iters') + 1]) if '--iters' in argv else 140
    argv, a0 = _pop(argv, '--fab-allow0', default=FC.CFG['allow0'] * 1e3)
    argv, a1 = _pop(argv, '--fab-allow-end', default=FC.CFG['allow_end'] * 1e3)
    argv, ci = _pop(argv, '--fab-close-it', int, default=int(round(0.6 * iters)))
    argv, s0 = _pop(argv, '--fab-step', default=FC.CFG['step0'] * 1e3)
    argv, s1 = _pop(argv, '--fab-step-late', default=FC.CFG['step_late'] * 1e3)
    argv, edge = _pop(argv, '--fab-edge', str, default=FC.CFG['edge'])
    argv, off = _pop(argv, '--fab-off', default=False, has_value=False)
    argv, no_el = _pop(argv, '--no-elastic-proj', default=False, has_value=False)
    OPTS['elastic'] = not no_el
    FC.CFG.update(allow0=a0 * 1e-3, allow_end=a1 * 1e-3, close_it=ci, step0=s0 * 1e-3, step_late=s1 * 1e-3, edge=edge)
    OPTS['off'] = bool(off)
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E15'
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    fs = os.path.join(out, 'e2e15_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []
    starts.append(dict(fab=dict(FC.CFG), off=OPTS['off'], elastic_proj=OPTS['elastic'], elastic_rho=EP.RHO, started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=sys.argv[1:]))
    json.dump(starts, open(fs, 'w'), indent=1)
    FC.use_flush_convention()
    if edge == 'closure':
        FC.patch_chip_edge()
    for k in EXTRA_KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    inner_d10 = E13.D10.main

    def run_d10():                                                         # called by E2E14's run_d10 after the E13 / E14 patches
        global _FRA, _ROW
        _FRA = D7.E2E7Campaign.floor_rows_a                                # = E2E13's (full chain + pad-width rows)
        D7.E2E7Campaign.floor_rows_a = floor_rows_a
        _ROW = D7.E2E7Campaign.row_from                                    # = E2E14's (DRC14 monitor)
        D7.E2E7Campaign.row_from = row_from
        print(f"[E2E15] fabrication homotopy {'OFF' if OPTS['off'] else 'ON'}: closure targets (flush pedestal, {FC.CFG['pix'] * 1e3:.2f}-um raster) "
              f"every iteration; allowance {FC.CFG['allow0'] * 1e3:.1f} -> {FC.CFG['allow_end'] * 1e3:.1f} um by it {FC.CFG['close_it']}, step "
              f"{FC.CFG['step0'] * 1e3:.1f} / {FC.CFG['step_late'] * 1e3:.1f} um per it; chip edge: {edge}", flush=True)
        if OPTS['elastic']:
            EP.install(lambda m: print(m, flush=True))
        inner_d10()
    E13.D10.main = run_d10
    sys.argv = [E14.__file__] + argv
    E14.main()


if __name__ == '__main__':
    main()
