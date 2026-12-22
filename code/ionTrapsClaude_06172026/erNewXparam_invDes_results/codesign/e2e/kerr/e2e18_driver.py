"""e2e18_driver.py -- E2E18 campaigns A-E (2026-10-23): the E2E16 campaign (trench centrelines, narrowed junctions, bias-cancellation
noise, fabrication homotopy; every flag unchanged) with objective v6 (objective_v6.py: overhauled bare / wrapped MS gate, or the minimal
'C' patch of objective v4), selected by a per-campaign JSON.

Wrapped variant: the wrapper length t_w and the MS-wrapper gap t_g are loop variables like the MS pulse duration T: exact autograd
gradients (build3 leaf tensors, vals dJ_dlntw / dJ_dtgap), Adam on (ln t_w, t_g [us]) with the same clipped-step rule and lr as the
(ln a2, ln T, ln tau) block (t_g step lr_tg_us), bounds from the config (params.wrapper.t_w_bounds_us, t_gap_bounds_us), and every
iteration persisted (scalars18_it<it>.json, scalars18_state.json; resume reads the state).

Usage: as e2e16_driver.py plus  --v6-config <json>  (required).  Settings appended to runs_anh/<tag>/e2e18_settings.json."""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import objective_lin as OL                                               # noqa: E402
import objective_v6 as OV                                                # noqa: E402
import e2e16_driver as E16                                               # noqa: E402

D7, AD = E16.D7, E16.AD
STATE = dict(t_w=None, t_gap=None, adam18=dict(m=[0.0, 0.0], v=[0.0, 0.0], t=0))
EXTRA_KEYS = ('dJ_dlntw', 'dJ_dtgap', 'scal_dtw_rel', 'scal_dtgap_us')


def _install_timing_wrapper():
    """inject the campaign's (t_w, t_gap) into spec['e2e'] unless the caller set them (the certifier does)."""
    b0 = OL.build3L

    def build3L(C, Q, spec, *a, **k):
        if STATE['t_w'] is not None:
            e = dict(spec.get('e2e') or {})
            e.setdefault('t_w', STATE['t_w'])
            e.setdefault('t_gap', STATE['t_gap'])
            spec = dict(spec, e2e=e)
        return b0(C, Q, spec, *a, **k)
    build3L._v6 = True
    OL.build3L = build3L


def _wrap_bounds():
    w = OV.CFG['params'].get('wrapper', {})
    lo, hi = w.get('t_w_bounds_us', [1.0, 6.0])
    glo, ghi = w.get('t_gap_bounds_us', [0.0, 5.0])
    return lo * 1e-6, hi * 1e-6, glo * 1e-6, ghi * 1e-6


def _patch_campaign(lr_tg_us):
    init0, save0, block0 = D7.E2E7Campaign.__init__, D7.E2E7Campaign._save_iter, D7.E2E7Campaign._scalar_block

    def __init__(self, a):
        init0(self, a)
        w = OV.CFG['params'].get('wrapper', {})
        STATE['t_w'] = float(w.get('t_w_init_us', 2.0)) * 1e-6
        STATE['t_gap'] = float(w.get('t_gap_init_us', 0.0)) * 1e-6
        st = os.path.join(self.outdir, 'scalars18_state.json')
        if a.resume and os.path.exists(st):
            s = json.load(open(st))
            STATE.update(t_w=float(s['t_w']), t_gap=float(s['t_gap']), adam18=s.get('adam18', STATE['adam18']))
        lo, hi, glo, ghi = _wrap_bounds()
        self._log(f"[{a.tag}] E2E18 wrapper variables: t_w {STATE['t_w']*1e6:.2f} us [{lo*1e6:.1f}, {hi*1e6:.1f}], t_gap {STATE['t_gap']*1e6:.2f} us "
                  f"[{glo*1e6:.1f}, {ghi*1e6:.1f}]; Adam lr {a.scal_lr} (ln t_w), {lr_tg_us} us (t_gap)")

    def _save_iter(self, it, row, extra, C=None):
        save0(self, it, row, extra, C=C)
        s = dict(it=it, t_w=STATE['t_w'], t_gap=STATE['t_gap'], adam18=STATE['adam18'], info=getattr(self, 'scal18_info', {}))
        json.dump(s, open(os.path.join(self.outdir, f'scalars18_it{it}.json'), 'w'), indent=1)
        json.dump(s, open(os.path.join(self.outdir, 'scalars18_state.json'), 'w'), indent=1)

    def _scalar_block(self, v):
        block0(self, v)
        a = self.a
        self.scal18_info = dict(scal_dtw_rel=0.0, scal_dtgap_us=0.0)
        if a.scal_off or 'dJ_dlntw' not in v:
            return
        g = np.array([float(v['dJ_dlntw']), float(v['dJ_dtgap']) * 1e-6])          # per ln t_w, per us of gap
        lr = np.array([a.scal_lr, lr_tg_us])
        b1, b2, eps = 0.9, 0.999, 1e-12
        ad = STATE['adam18']
        m, s2, t = np.array(ad['m'], float), np.array(ad['v'], float), int(ad['t']) + 1
        m = b1 * m + (1 - b1) * g
        s2 = b2 * s2 + (1 - b2) * g * g
        step = np.clip(-lr * (m / (1 - b1 ** t)) / (np.sqrt(s2 / (1 - b2 ** t)) + eps), -lr, lr)
        STATE['adam18'] = dict(m=m.tolist(), v=s2.tolist(), t=t)
        lo, hi, glo, ghi = _wrap_bounds()
        twc, tgc = STATE['t_w'], STATE['t_gap']
        twn = float(np.clip(twc * math.exp(step[0]), lo, hi))
        tgn = float(np.clip(tgc + step[1] * 1e-6, glo, ghi))
        STATE.update(t_w=twn, t_gap=tgn)
        self.scal18_info = dict(scal_dtw_rel=twn / twc - 1, scal_dtgap_us=(tgn - tgc) * 1e6)
        v['scal_dtw_rel'], v['scal_dtgap_us'] = self.scal18_info['scal_dtw_rel'], self.scal18_info['scal_dtgap_us']
        self._log(f"    [wrappers] exact dJ/d(ln t_w, t_gap/us) = ({g[0]:+.4f}, {g[1]:+.5f}) -> t_w {twn*1e6:.3f} us ({(twn/twc-1)*100:+.2f} %), "
                  f"t_gap {tgn*1e6:.3f} us ({(tgn-tgc)*1e6:+.3f} us)")

    D7.E2E7Campaign.__init__ = __init__
    D7.E2E7Campaign._save_iter = _save_iter
    D7.E2E7Campaign._scalar_block = _scalar_block


def main():
    argv = sys.argv[1:]
    argv, cfgp = E16._pop(argv, '--v6-config', cast=str, default=None)
    argv, lr_tg = E16._pop(argv, '--tgap-lr-us', cast=float, default=0.1)
    if not cfgp:
        raise SystemExit('e2e18_driver: --v6-config <json> is required')
    OV.install(cfgp)                                                     # before e2e16 wraps OL.build3L with the bias model
    if OV.CFG['variant'] == 'wrap':
        _install_timing_wrapper()
        _patch_campaign(lr_tg)
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E18'
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    fs = os.path.join(out, 'e2e18_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []
    starts.append(dict(OV.settings(), started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=sys.argv[1:]))
    json.dump(starts, open(fs, 'w'), indent=1, default=str)
    D10 = E16.E13.D10
    D10.LIN_KEYS = tuple(D10.LIN_KEYS) + tuple(k for k in tuple(OV.METRIC_KEYS) + EXTRA_KEYS if k not in D10.LIN_KEYS)
    msg = f"[{tag}] objective v6: {OV.VERSION} {OV.CFG['variant']}; config {OV.CFG.get('name', OV.CFG.get('_path'))}"
    print(msg, flush=True)
    open(os.path.join(out, 'log.txt'), 'a').write(msg + '\n')
    sys.argv = [E16.__file__] + argv
    E16.main()


if __name__ == '__main__':
    main()
