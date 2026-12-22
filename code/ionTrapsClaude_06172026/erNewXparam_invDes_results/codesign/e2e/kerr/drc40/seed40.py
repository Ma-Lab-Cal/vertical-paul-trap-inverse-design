"""seed40.py (2026-11-05) -- the drc40-legal seed of the E2E23 campaigns (v5).
The CAD seed pads carry acute corners (OUT: the two 45-deg corners near (286, 146) and (286, -217) um; IN: the tip near (96, -53) um)
that violate the 40-um support rule (drc40: top > 10.2 um from a >= 20-um neck), and the pad wedge cannot round a sharp corner inside
the loop (rows40 v4 note), while cutting them after the loop leaves trench pockets up to 23 um wide (print_closure dry run on the seed).
So the seed's pad outlines are made legal before iteration 0: at every drc40 fault of a pad, the part of the pad outside its round
opening by R_ROUND (21 um = W_TOP/2 + 1 um margin) is removed within ZONE (30 um) of the fault, i.e. each acute tip is replaced by an arc
of radius 21 um tangent to its flanks; everything else (90-deg corners, which drc40 tolerates, strips, the cell-edge parts) is untouched.
The loop then holds the tips legal (rows40 DC_MODE 'hold': ball radius >= R_PAD at tip-type samples, zero step feasible)."""
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

import drc40 as D4

R_ROUND = 0.021
ZONE = 0.030


def legal_pad(P, cell=D4.CELL):
    """(P', removed_um2, fault_xy): P with its acute tips (drc40 faults) rounded with radius R_ROUND."""
    uns, thin, _ = D4.faults(P, cell)
    if not uns and not thin:
        return P, 0.0, []
    Z = unary_union([p.buffer(ZONE) for p in uns + thin])
    op = P.buffer(-R_ROUND, quad_segs=32).buffer(R_ROUND, quad_segs=32)
    cut = P.difference(op).intersection(Z)
    P2 = P.difference(cut.buffer(1e-6)).buffer(0)
    P2 = max(D4.pieces(P2), key=lambda g: g.area)
    return P2, (P.area - P2.area) * 1e6, [(round(p.centroid.x * 1e3), round(p.centroid.y * 1e3)) for p in uns + thin]


def legal_spec(spec, log=print):
    """PadSpec with legal Q_OUT / Q_IN (same generation, charts s_OUT / s_IN, gpads, floor, cb): the rounded outline is put back on the
    pad's chart samples by co_geom._remap_samples (the generation re-mapping of PadWedge.new_spec: proportional by arclength between the
    chip-edge landmarks, one-sample smoothing)."""
    import co_geom as G
    import rich_mesher as RM
    from pad_param import Outline
    from shapely import wkt as _wkt
    cad = RM.extract_cad()
    newQ, info = {}, {}
    for nm, Q, s0 in (('OUT', spec.Q_OUT, spec.s_OUT), ('IN', spec.Q_IN, spec.s_IN)):
        P = max(D4.pieces(Polygon(Q).buffer(0)), key=lambda g: g.area)
        P2, rem, at = legal_pad(P)
        if rem > 0:
            o0 = Outline(nm, RM._clean_poly(_wkt.loads(cad[f'cap_{nm}'])))
            S = dict(s=s0, xy=np.asarray(Q, float), fixed=o0._fixed_mask(s0))
            newQ[nm] = G._remap_samples(P2, S, o0)
        else:
            newQ[nm] = np.asarray(Q, float)
        P3 = max(D4.pieces(Polygon(newQ[nm]).buffer(0)), key=lambda g: g.area)
        uns, thin, _ = D4.faults(P3)
        info[nm] = dict(removed_um2=round(rem, 1), faults_at_um=at, faults_left_um2=round(sum(p.area for p in uns + thin) * 1e6, 1))
    sp = G.PadSpec(newQ['OUT'], newQ['IN'], spec.cb_top, spec.gpads, spec.floor_total0, spec.generation, spec.s_OUT, spec.s_IN)
    if log:
        log(f"[seed40] drc40-legal seed: acute pad tips rounded (R {R_ROUND * 1e3:.0f} um): {info}")
    return sp, info
