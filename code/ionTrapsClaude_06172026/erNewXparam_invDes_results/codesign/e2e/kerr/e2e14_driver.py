"""e2e14_driver.py -- E2E14: the 12 K campaign rerun from the ORIGINAL seed (E2E12's start and flags) with a stricter printability DRC
(2026-10-13, user: "rerun the 12K campaign from the original seed, but with more rigorous DRC to ensure we don't end up with the narrow
14um pad or any unsupported slivers this time").

On top of e2e13_driver.py (forcing pad-width rule, W_MIN = 35 um, unchanged):
  1. closed-geometry printability DRC every DRC_EVERY accepted iterations (and at the start): the certification's own closure
     (gap_closure.close_gaps, exactly what is certified and taped out) is checked with drc14/support_drc.py for the 20/5/5 print
     profile (neck = top eroded 10 um): every neck connected, no unsupported SLIVER (overhang farther than 12 um from the neck, larger
     than 150 um2 or longer than 25 um; smaller pieces are convex-corner tips, rounded at tape-out), pads >= 34.5 um, every other
     part (pedestal, ground parts) >= 24 um.  Logged as metrics drc_ok / drc_split / drc_sliver_um2 / drc_w_pad_um / drc_w_other_um
     and printed; iterate selection (e2e14_pick.py) re-runs the check on every candidate and only certifies a PASS.
  2. guard against a centre box that splits into several pieces (E2E13B crashed at it 99 in the gap-pair rows: MultiPolygon top):
     the largest piece is used and the iterate is marked drc_cb_split = 1 (never certified).
Usage: as e2e13_driver.py plus  [--drc-every N] (default 5).
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'drc14'))
import e2e13_driver as E13                                                # noqa: E402
import support_drc as SD                                                  # noqa: E402

D7, AD = E13.D7, E13.AD
DRC_EVERY = 5
EXTRA_KEYS = ('drc_ok', 'drc_split', 'drc_sliver_um2', 'drc_w_pad_um', 'drc_w_other_um', 'drc_cb_split', 'drc_t_s')
_STATE = dict(n=0, last=None)


def _cb_guard():
    """co_geom.CoPadWedge: keep the largest piece of a split centre-box top / base polygon and flag it."""
    import co_geom as G
    if getattr(G.CoPadWedge.__init__, '_e2e14', False):
        return
    init0 = G.CoPadWedge.__init__

    def init(self, *a, **k):
        init0(self, *a, **k)
        self._cb_split = 0
        for att in ('cb_top_poly', 'cb_base_poly'):
            P = getattr(self, att, None)
            if P is not None and P.geom_type != 'Polygon':
                setattr(self, att, max(SD.pieces(P), key=lambda g: g.area))
                self._cb_split = 1
    init._e2e14 = True
    G.CoPadWedge.__init__ = init


def closed_drc(camp):
    import gap_closure as GC
    t0 = time.time()
    cl = GC.close_gaps(camp.W, camp.podium)
    res = SD.check(SD.closed_dict_parts(cl))
    vd = SD.verdict(res)
    vd['t_s'] = time.time() - t0
    vd['trench'] = {k: cl['stats'].get(k) for k in ('narrow_um2', 'wide_um2')} if 'stats' in cl else {}
    return vd


_ROW = None


def row_from(self, it, mode, v, **kw):
    row = _ROW(self, it, mode, v, **kw)
    cb_split = int(getattr(self.W, '_cb_split', 0))
    try:
        it_i = int(it)
    except (TypeError, ValueError):
        it_i = None
    # 10/13: by iteration number (row_from is called more than once per iteration; counting calls checked almost every iteration)
    due = _STATE['last'] is None or (it_i is not None and it_i % DRC_EVERY == 0 and it_i != _STATE.get('last_it'))
    if due:
        _STATE['last_it'] = it_i
    if due:
        try:
            vd = closed_drc(self)
            _STATE['last'] = vd
            msg = (f"    [DRC14] closed geometry {'PASS' if vd['ok'] and not cb_split else 'FAIL'}: neck splits {vd['neck_split']}, "
                   f"slivers {[(k, round(a), round(e)) for k, a, e, _ in vd['slivers']][:4]}, narrowest pad {vd['w_pad_um']:.1f} um, "
                   f"other {vd['w_other_um']:.1f} um{', CENTRE BOX SPLIT' if cb_split else ''} ({vd['t_s']:.0f}s)")
            self._log(msg)
        except Exception as ex:                                            # never break the loop on the monitor
            self._log(f'    [DRC14] closed-geometry check failed: {str(ex)[:150]}')
            vd = None
    else:
        vd = None
    if vd is not None:
        row.update(drc_ok=int(vd['ok'] and not cb_split), drc_split=len(vd['neck_split']), drc_sliver_um2=vd['sliver_um2'],
                   drc_w_pad_um=vd['w_pad_um'], drc_w_other_um=vd['w_other_um'], drc_t_s=vd['t_s'])
    else:
        row.update(drc_ok=-1, drc_split=-1, drc_sliver_um2=float('nan'), drc_w_pad_um=float('nan'), drc_w_other_um=float('nan'),
                   drc_t_s=float('nan'))
    row['drc_cb_split'] = cb_split
    return row


def main():
    global DRC_EVERY, _ROW
    argv = sys.argv[1:]
    if '--drc-every' in argv:
        i = argv.index('--drc-every')
        DRC_EVERY = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    _cb_guard()
    # e2e13's main installs its patches (pad-width rows + its row_from) and then runs D10.main(); wrap its row_from afterwards
    for k in EXTRA_KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    E13_main_D10 = E13.D10.main

    def run_d10():
        global _ROW
        _ROW = D7.E2E7Campaign.row_from                                    # = e2e13's row_from (pad widths)
        D7.E2E7Campaign.row_from = row_from
        print(f'[E2E14] closed-geometry printability DRC every {DRC_EVERY} iterations (support_drc: 10-um neck, slivers > '
              f'{SD.SLIVER_UM2:.0f} um2 / {SD.SLIVER_EXT_UM:.0f} um, pads >= {SD.W_PAD_UM} um, others >= {SD.W_MIN_UM} um); '
              f'centre-box split guard on', flush=True)
        E13_main_D10()
    E13.D10.main = run_d10
    sys.argv = [E13.__file__] + argv
    E13.main()


if __name__ == '__main__':
    main()
