"""e2e16_driver.py -- E2E16: trench-centreline shape optimisation with narrowed junctions and the bias-cancellation noise model
(2026-10-16, user: "switch to centerline shape optimization, with junctions having narrowed gaps ... when determining technical noise
amplitude, assume we need to cancel some bias field ... RT: 20 V/m in both x and z, 12 K: 1 V/m ... keep the maximum shim headroom of
600 V/m constraint.  Please redo both campaigns with these changes.").

On top of e2e15_driver.py (E2E15 campaign: same seed, objective v4, floors, pad-width rule, DRC14 monitor, fabrication homotopy, elastic
projection; every flag unchanged):
  1. TRENCH CENTRELINES (trench16/tie16.py): every trench between two optimised outlines (OUT / IN, pad / C4 copy, IN / centre-box top)
     is tied to W_T = 10.24 +- 0.1 um by two-sided rows in the DC projection (initially wider trenches close by 1 um per iteration);
     derived trenches (ground, flush RF pedestal) are 10.24 um by construction.  So every two-body trench is fixed-width and only its
     centreline moves.  Junction zones (16 um around each three-way junction) are excluded from the ties.  Ground strips between two
     optimised outlines are held >= 36 um (no pinch-off into islands: fixed topology).  The wedge's IN / centre-box BASE min-gap row is
     replaced by IN / centre-box TOP rows (tie or >= 10.3 um).
  2. NARROWED JUNCTIONS (trench16/junction16.py): every three-way junction of the meshed layout is narrowed deterministically (trench
     9.4 um at the junction, down to 8.3 um where needed, tapering back to the plain trench by 20 um; centre-box-facing trenches >= 10.0
     um) so the largest inscribed disk is <= 11.8 um (12-um maximum-gap rule).  The loop's BEM mesh is built on the narrowed layout
     (build_jm_jn), and the certification / print closure applies the same narrowing (e2e16_certify.py).
  3. BIAS-CANCELLATION NOISE (objective_lin cfg bias_cancel_Vpm): the electrode-noise amplitude zeta |V| uses the trap voltages plus
     the shim voltages that cancel a static bias field of --bias V/m on x and z (sign-averaged: V^2 + Vx^2 + Vz^2 per channel).  The
     shim headroom constraint (>= 600 V/m) is unchanged.
  4. metrics: tie_n, tie_dev_max_um, tie_dev_rms_um, tie_n_wide, guard_n, cbmin_n, jn_n, jn_disk0_um, jn_disk_um, jn_ok, jn_added_um2,
     bias_Vpm, sigE_bias_Vpm.
Usage: as e2e15_driver.py plus  --bias <V/m> (required: 1 for K12, 20 for RT)  [--tie-off] [--jn-off] [--tie-rate um] [--tie-w um].
Settings appended to runs_anh/<tag>/e2e16_settings.json."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'trench16'))
import tie16 as TI                                                        # noqa: E402
import junction16 as JN                                                   # noqa: E402
import objective_lin as OL                                                # noqa: E402
import e2e15_driver as E15                                                # noqa: E402

E14, E13, D7, AD = E15.E14, E15.E13, E15.D7, E15.AD
EXTRA_KEYS = ('tie_n', 'tie_dev_max_um', 'tie_dev_rms_um', 'tie_n_wide', 'tie_n_narrow', 'guard_n', 'cbmin_n', 'tie_t_s', 'jn_n', 'jn_disk0_um',
              'jn_disk_um', 'jn_ok', 'jn_added_um2', 'jn_t_s', 'bias_Vpm', 'sigE_bias_Vpm')
OPTS = dict(bias=None, tie=True, jn=True)
LAST_JN = {}


# ---------------------------------------------------------------- 3. objective: bias-cancellation voltages in the noise amplitude
def _install_bias(bias):
    b0 = OL.build3L
    if getattr(b0, '_e2e16', False):
        return

    def build3L(C, Q, spec, *a, **k):
        sp = dict(spec, e2e=dict(spec.get('e2e') or {}, bias_cancel_Vpm=float(bias)))
        vals, objs, dFdQ = b0(C, Q, sp, *a, **k)
        vals['bias_Vpm'] = float(bias)
        vals['sigE_bias_Vpm'] = float(vals.get('d4_sigE_bias_Vpm', float('nan')))
        return vals, objs, dFdQ
    build3L._e2e16 = True
    OL.build3L = build3L


# ---------------------------------------------------------------- 2. loop mesh on the narrowed layout
def build_jm_jn(W, bld, phi, pod, h):
    """kr3_driver.build_jm_flush with junction16 narrowing: the mesh is built from the narrowed pads / pedestal / ground (W.cap is swapped
    for the build only; the wedge's outline samples, Phi sources and rows stay the design outlines)."""
    import kr3_driver as K3
    from shapely.geometry import Polygon
    t0 = time.time()
    lay = K3.layout_of(W, pod, with_ground=True)
    pod_f = lay['pod_flush']
    cb = Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0)
    try:
        nl = JN.narrow(W.cap['OUT'], W.cap['IN'], pod_f, lay['gnd_full'], cb)
    except Exception as ex:                                                # never break the loop: mesh the plain layout
        print(f'    [junction] narrowing failed ({str(ex)[:120]}): plain layout meshed', flush=True)
        nl = None
    cap0 = W.cap
    if nl is not None:
        W.cap = dict(cap0, OUT=nl['cap_OUT'], IN=nl['cap_IN'])
        pod_m = nl['pod']
    else:
        pod_m = pod_f
    try:
        with JN.ground_override(nl['gnd_full'] if nl is not None else None):
            jm = K3.MV.JointMeshV2(W, bld, phi, pod_m, h)
        jm, _ = AD.sanitize_ground(jm, W, h)
        if AD.CAP_REMESH:
            jm = AD.remesh_cap(jm, h)
    finally:
        W.cap = cap0
    jm.podium_flush = pod_f
    jm.podium_fill_um2 = float(lay['fill_um2'])
    if nl is not None:
        rep = nl['report']
        LAST_JN.clear()
        LAST_JN.update(jn_n=rep['n_sector'], jn_disk0_um=rep['max_disk_before_um'], jn_disk_um=rep['max_disk_um'], jn_ok=int(rep['all_ok']),
                       jn_added_um2=float(sum(rep['added_um2'].values())), jn_t_s=time.time() - t0)
        jm.junction = rep
    return jm


# ---------------------------------------------------------------- 1. tie rows (after the E2E13 chain, before the fabrication rows)
_FRA0 = None


def fra16(self, v, ga, dphi_pred):
    _FRA0(self, v, ga, dphi_pred)
    self._tie_info = {}
    if not OPTS['tie']:
        return
    import kr3_driver as K3
    t0 = time.time()
    try:
        lay = K3.layout_of(self.W, self.podium, with_ground=True)
        G, h, info = TI.rows(self.W, lay)
    except Exception as ex:
        self._log(f'    [tie] rows failed: {str(ex)[:160]}')
        return
    n = self.W.n_par
    if len(h):
        G0, h0 = self.W.extra_rows if self.W.extra_rows is not None else (np.zeros((0, n)), np.zeros(0))
        self.W.extra_rows = (np.vstack([np.atleast_2d(G0).reshape(-1, n), G]), np.concatenate([np.atleast_1d(h0).astype(float), h]))
    info['tie_t_s'] = time.time() - t0
    self._tie_info = {k: v_ for k, v_ in info.items() if k in EXTRA_KEYS}
    self._log(f"    [tie] {info['tie_n']} tied pairs ({', '.join(info['tie_targets'])}): deviation max {info['tie_dev_max_um']:.2f} / rms "
              f"{info['tie_dev_rms_um']:.2f} um, {info['tie_n_wide']} wider than {(TI.CFG['w_t'] + TI.CFG['eps']) * 1e3 + 0.4:.1f} um, "
              f"{info['tie_n_narrow']} narrower; {info['guard_n']} ground-strip guards, {info['cbmin_n']} IN/CB-top min-gap rows "
              f"({info['tie_t_s']:.1f}s)")


_ROW = None


def row_from(self, it, mode, v, **kw):
    row = _ROW(self, it, mode, v, **kw)
    row.update({k: float('nan') for k in EXTRA_KEYS})
    row.update(getattr(self, '_tie_info', {}))
    row.update(LAST_JN)
    row['bias_Vpm'] = float(v.get('bias_Vpm', OPTS['bias']))
    row['sigE_bias_Vpm'] = float(v.get('sigE_bias_Vpm', float('nan')))
    if LAST_JN:
        self._log(f"    [junction] meshed layout: {LAST_JN['jn_n']} junctions per sector, widest disk {LAST_JN['jn_disk0_um']:.2f} -> "
                  f"{LAST_JN['jn_disk_um']:.2f} um{'' if LAST_JN['jn_ok'] else ' (NOT all <= target)'}, {LAST_JN['jn_added_um2']:.0f} um2 added "
                  f"({LAST_JN['jn_t_s']:.1f}s)")
    return row


def _pop(argv, flag, cast=float, default=None, has_value=True):
    if flag not in argv:
        return argv, default
    i = argv.index(flag)
    if not has_value:
        return argv[:i] + argv[i + 1:], True
    return argv[:i] + argv[i + 2:], cast(argv[i + 1])


def main():
    global _FRA0, _ROW
    argv = sys.argv[1:]
    argv, bias = _pop(argv, '--bias')
    if bias is None:
        raise SystemExit('e2e16_driver: --bias <V/m> is required (1 for K12, 20 for RT)')
    argv, tie_off = _pop(argv, '--tie-off', default=False, has_value=False)
    argv, jn_off = _pop(argv, '--jn-off', default=False, has_value=False)
    argv, rate = _pop(argv, '--tie-rate', default=TI.CFG['rate'] * 1e3)
    argv, wt = _pop(argv, '--tie-w', default=TI.CFG['w_t'] * 1e3)
    TI.CFG.update(rate=rate * 1e-3, w_t=wt * 1e-3)
    OPTS.update(bias=float(bias), tie=not tie_off, jn=not jn_off)
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E16'
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    fs = os.path.join(out, 'e2e16_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []
    starts.append(dict(bias_cancel_Vpm=float(bias), tie=OPTS['tie'], tie_cfg=dict(TI.CFG), junction=OPTS['jn'], junction_cfg=dict(JN.CFG),
                       started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=sys.argv[1:]))
    json.dump(starts, open(fs, 'w'), indent=1, default=float)
    for k in EXTRA_KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    TI.patch_constraints()                                                 # before e2e15 calls fabclose.patch_chip_edge
    _install_bias(bias)
    JN.install_ground_override()
    d10_main = E13.D10.main

    def run_d10():                                                         # innermost: after the E13 / E14 / E15 patches
        global _FRA0, _ROW
        _FRA0 = E15._FRA                                                   # = E2E13 chain (AD + KR3 + trust + pad width)
        E15._FRA = fra16
        _ROW = D7.E2E7Campaign.row_from                                    # = E2E15's (fab metrics, DRC14, ...)
        D7.E2E7Campaign.row_from = row_from
        if OPTS['jn']:
            AD.build_jm = build_jm_jn
            JN.use_narrow_convention(log=lambda m: None)              # in-loop DRC14 checks the narrowed closure
        print(f"[E2E16] trench centrelines {'ON' if OPTS['tie'] else 'OFF'} (W_T {TI.CFG['w_t'] * 1e3:.2f} +- {TI.CFG['eps'] * 1e3:.2f} um, "
              f"rate {TI.CFG['rate'] * 1e3:.1f} um/it, junction exclusion {TI.CFG['jexcl'] * 1e3:.0f} um); junction narrowing "
              f"{'ON' if OPTS['jn'] else 'OFF'} (disk <= {JN.CFG['target'] * 1e3:.1f} um); bias-cancellation noise {bias:g} V/m on x and z",
              flush=True)
        d10_main()
    E13.D10.main = run_d10
    sys.argv = [E15.__file__] + argv
    E15.main()


if __name__ == '__main__':
    main()
