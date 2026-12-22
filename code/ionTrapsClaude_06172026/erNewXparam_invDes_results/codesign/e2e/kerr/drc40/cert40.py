"""cert40.py (2026-11-05) -- the E2E23 closure convention for the certification, the pick and the tape-out (40-um support rule).
install(): in this process
  1. drc40.install_ground (the mesher's ground >= 40 um, unsupported ground cut) and drc40.install_check (support_drc = drc40), as the loop;
     fabclose.PED_MIN = 40 um;
  2. the E2E15 flush-pedestal closure and the E2E16 junction narrowing (fabclose.use_flush_convention, junction16.use_narrow_convention);
  3. on top, the printable closure (print_closure.print_closure: unsupported tips of the pads / pedestal fill cut, the raw podium kept,
     legal regrowth, the mesher's ground recomputed): every gap_closure.close_gaps(W, pod) result is that geometry, junction16.LAST
     points at it (so ground_variants.build_variant meshes its ground), and cl['stats']['print_closure'] holds the record and the drc40
     verdict of the returned geometry (ok, unsupported / thin-neck pieces, splits, narrowest pad / other, widest gap, trench > 15 um).
The verdict's narrowest width of the non-pad parts (pedestal, ground pieces) follows the drc40.faults cell-edge convention
(narrowest_inner, 11/06): a ground piece clipped by the cell boundary failed on its edge slivers (E2E23 it 100: 35 um, true 55 um).
The callers that run e2e16_certify / e2e16_pick afterwards are unaffected by their own use_flush_convention / use_narrow_convention calls
(the wrapper carries the _e2e15 / _e2e16 flags, so they do not re-wrap)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KERR = os.path.dirname(HERE)
E2E = os.path.dirname(KERR)
CO = os.path.dirname(E2E)
SUR = '/home/openam/Desktop/Nate/ionTrapsSurrogate'
for _p in (SUR, os.path.join(CO, 'pkg'), os.path.join(CO, 'anh_run'), E2E, os.path.join(KERR, 'trench16'), os.path.join(KERR, 'drc15'),
           os.path.join(KERR, 'drc14'), HERE, KERR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
LAST = {}


def parts_of(cl):
    import drc40 as D4
    out = {'cap_OUT': cl['cap_OUT'], 'cap_IN': cl['cap_IN'], 'pod': cl['pod']}
    for k, g in enumerate(sorted(D4.pieces(cl['gnd_full']), key=lambda g: -g.area)):
        out[f'gnd_{k}'] = g
    return out


def narrowest_inner(P, step=0.0005, top=0.030):
    """drc40.narrowest with the drc40.faults convention for the simulated-cell edge (11/06): an erosion split or an opening loss
    counts only for pieces away from the cell edge (within D4.EDGE the part is cut by the cell boundary and continues on the chip;
    the tape-out layout and the STL support check see the whole chip).  E2E23 it 100: a ground piece clipped at y = 500 um lost 5.02 %
    to its edge slivers (narrowest 35 um) while the rest of it is >= 40 um wide."""
    import numpy as np
    from shapely.geometry import box
    import drc40 as D4
    ib = box(-D4.CELL + D4.EDGE, -D4.CELL + D4.EDGE, D4.CELL - D4.EDGE, D4.CELL - D4.EDGE)
    a0 = P.area
    n0 = len([p for p in D4.pieces(P) if p.intersects(ib)])
    for d in np.arange(step, top, step):
        E = P.buffer(-d, quad_segs=8)
        ps = [p for p in D4.pieces(E) if p.area > 1e-12]
        if len([p for p in ps if p.intersects(ib)]) > n0:                  # a split that reaches into the cell (edge-band crumbs ignored)
            return 2 * d * 1e3
        lost = P.difference(E.buffer(d, quad_segs=8))
        if lost.intersection(ib).area > 0.05 * a0 or not ps:              # the loss away from the cell edge band
            return 2 * d * 1e3
    return 2 * top * 1e3


def install(log=print):
    import gap_closure as GC                                             # imported before install_ground, so they are re-pointed
    import ground_variants                                               # noqa: F401
    import kr3_driver                                                    # noqa: F401
    from surrogate3d import mesh_v2 as MV
    import drc40 as D4
    import support_drc as SD
    import fabclose as FC
    import junction16 as JN
    import print_closure as PC
    if getattr(GC.close_gaps, '_e2e23', False):
        return
    D4.install_ground(MV)
    D4.install_check(SD)
    FC.PED_MIN = D4.W_TOP
    FC.use_flush_convention()
    JN.use_narrow_convention(log=log)
    c0 = GC.close_gaps

    def close_gaps(W, pod, **kw):
        cl = c0(W, pod, **kw)
        out = PC.print_closure(W, pod, cl=cl, pod_raw=pod, log=log)
        parts = parts_of(out)
        res = D4.check(parts)
        for k_, v_ in res.items():                                           # cell-edge convention for the non-pad parts (see narrowest_inner)
            if k_ not in ('cap_OUT', 'cap_IN'):
                v_['narrowest_um'] = narrowest_inner(parts[k_])
        vd = D4.verdict(res)
        rec = dict(trim_um2=out['trim_um2'], regrow_um2=out['regrow_um2'], log=out['print_log'], bridges=out['bridges'], **out['print_stats'],
                   drc40=dict(ok=vd['ok'], unsupported=[(k, round(a, 1), round(e, 1), [round(c, 1) for c in xy]) for k, a, e, xy in vd['slivers']],
                              thin_neck=[(k, round(a, 1), round(e, 1), [round(c, 1) for c in xy]) for k, a, e, xy in vd['thin_neck']],
                              neck_split=vd['neck_split'], w_pad_um=float(vd['w_pad_um']), w_other_um=float(vd['w_other_um'])))
        out['stats'] = dict(out['stats'], print_closure=rec)
        JN.LAST.clear()
        JN.LAST.update(cap_OUT=out['cap_OUT'], cap_IN=out['cap_IN'], pod=out['pod'], gnd_full=out['gnd_full'])
        LAST.clear()
        LAST.update(rec=rec, cl=out)
        log(f"[cert40] printable closure: drc40 {'PASS' if vd['ok'] else 'FAIL'} (unsupported {len(vd['slivers'])}, thin neck "
            f"{len(vd['thin_neck'])}, splits {vd['neck_split']}, narrowest pad {vd['w_pad_um']:.1f} um, other {vd['w_other_um']:.1f} um); "
            f"widest gap {rec['max_gap_um']:.1f} um, trench > 15 um {rec['wide15_um2']:.0f} um2, min separation {rec['min_sep_um']} um")
        return out
    close_gaps._e2e15 = close_gaps._e2e16 = close_gaps._e2e23 = True
    close_gaps._orig = c0
    GC.close_gaps = close_gaps
    log('[cert40] E2E23 closure convention: drc40 ground + check, flush pedestal, junction narrowing, printable closure')
