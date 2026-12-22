"""print_closure.py (2026-11-05) -- the printable closure of the E2E23 designs (LLNL 40-um support rule, drc40.py).
gap_closure.close_gaps (the certifier's closure: flush convention and the drc40 ground when the caller installed them) leaves the pad tips
the loop cannot round (rows40 v4 note: the pad outline is a curvature-limited displacement field, a sharp tip can be offset but not
rounded) and any pedestal-fill tip.  Here, in rounds (<= max_round):
  1. tips: for OUT, IN and the RF pedestal (q = 0 bodies, C4 copies follow) the drc40.unsupported_cut pieces that touch the remaining
     part in ONE place (tips; the RF pedestal never loses its raw podium = foot (+) 10 um + trace strip, which carries the blade) are cut;
     pieces touching it in two or more places (bridges: thin arms) are not cut and stay drc40 faults;
  2. ground: the mesher's ground (mesh_v2.ground_fill, drc40 rule: >= 40 um, unsupported ground cut) of the trimmed tops, clipped to
     TRENCH_GAP from every top (the mesher's mitre opening spikes corners into the trench) and its tips cut again, islands below
     anh_driver.GND_ISLAND_MIN dropped;
  3. regrowth: the pads / pedestals grow into the freed trench on a PIX raster (Voronoi among the 12 bodies, each barred from its own cut
     zones; the growth stays 10.24 um from every other body's outline (not only half a trench inside its cell: a cell bordering a
     banned zone reaches that body's edge, 4.7-um separations in the 11/05 seed test), the ground and the centre box, never losing metal, never within EDGE_FREEZE_UM of the cell edge; the grown body is made drc40-legal as
     the mesher ground: v1 mitre opening by W_TOP/2, then the unsupported tips of the growth cut; v2 (11/05 late, MITRE_OPEN False):
     cut_tips only = the legal maximum, then fix_narrow (no islet on a thin link), the raster eroded by half a pixel diagonal, slivers
     < SLIVER dropped, hairline slits healed (HEAL); rounds repeat until no tip is cut and a round grows < GROW_STOP_UM2: E2E23 it 21
     widest gap 20 -> 13.2 um, drc40 PASS, seam-clean), as stage B of close_gaps;
  4. junction fill (11/06, JFILL): the Voronoi growth keeps half a trench off every cell boundary, so at a cell vertex (three or four
     bodies) it grows nothing; near trench wider than GAP_MAX_UM each body in turn grows (union of 40-um disks + cut_tips, as 3.) to
     JFILL_SEP_UM (8.5 um) from the other pads / pedestals and TRENCH_GAP from ground and centre box.  The four-way pocket beside the
     centre-box corner of E2E23R (23-29 um) stays: no pad can fill it legally; cb_lobe.py / make_cb_run.py grow the centre box there;
then the final ground is the mesher's ground of the final tops (as close_gaps).  Returns the close_gaps dict with the printable bodies
(cap_OUT, cap_IN, pod, gnd_full; 'stats' trench / < 8 um / > 12 um areas and 'masks' recomputed on them) plus print_log, trim_um2 / regrow_um2 per body and trench stats (max_gap_um = diameter of the largest
disk in the trench away from the chip edge, wide15_um2 = trench area wider than 15 um, min_sep_um / min_sep_pair = the smallest distance
between two distinct bodies, C4 copies, centre box and ground included).  Pieces of a body that the cut disconnects keep
only the largest part (logged)."""
import numpy as np
from scipy import ndimage
from shapely.affinity import rotate
from shapely.geometry import box
from shapely.ops import unary_union

import drc40 as D4

PIX = 0.5e-3
EDGE_UM = 25.0
EDGE_FREEZE_UM = 25.0           # no regrowth within this distance of the cell edge (= drc40.EDGE, where nothing is cut either): the trench
                                # crossings of the cell edge stay those of the base closure, which the tape-out's straight extension
                                # continues (11/05 dry run, E2E23 it 21: regrown pads tilted two trenches at the edge -> 1.0 / 2.7 um seam jumps)
# the polygonised raster overhangs the body by up to half a pixel diagonal along every edge (RF trace half-width 35.44 -> 35.89 um at
# E2E23 it 21, which the edge freeze then cut back to a 0.35-um step; the seam builder asserts the certified trace edges straight to
# 0.01 um): the grown raster is eroded by that half diagonal, growth narrower than SLIVER (raster distance quantisation leaves
# 0.02-0.09-um slivers along edges at exactly the trench width) is dropped, and the rest united with the exact body, before legalisation
SLIVER = 0.5e-3
HEAL = 0.25e-3                  # mitre closing of body (+) growth: heals the < 0.5-um hairline slits where the eroded raster growth meets a
                                # curved body edge (they nearly cut the growth off: fix_narrow then took it for an islet and left a 2.8-um
                                # crack, E2E23 it 21 dry run); straight edges and corners are unchanged
BANS = False                    # v1 (bans: a body never regrows into its own cut zones) left 17-23-um pockets; v2 (11/05 late): no bans
R_FILL = D4.W_TOP / 2 + 0.2e-3
GROW_STOP_UM2 = 1.0             # (MITRE_OPEN False) growth rounds stop when no tip is cut and the last round grew less than this
MITRE_OPEN = False              # legalise the growth by the mitre opening (W_TOP/2) + cut_tips; False: cut_tips only (the legal maximum;
                                # the opening deletes every growth bump narrower than ~40 um, e.g. the fill of a 3-way trench junction)
JFILL = True                    # junction fill after the rounds (see print_closure): pockets at cell vertices
GAP_MAX_UM = 15.0               # the gap rule (5-15 um on the STL top face)
JFILL_REACH_UM = 32.5           # junction-fill growth within GAP_MAX_UM / 2 + this of a trench point wider than GAP_MAX_UM (a legal
                                # growth is a union of 40-um disks: a reach of a few um left E2E23R it 77 ungrown)
JFILL_SEP_UM = 8.5              # junction fill: pads / pedestals (and their copies) down to this from each other (the user's design margin
                                # is 8 um, true limit 5 um; the tape-out trims gaps below 8.25 um); ground and centre box stay TRENCH_GAP
                                # (the tape-out trims lips within 8.6 um of the centre-box frustum).  At TRENCH_GAP the legal growth beside
                                # the E2E23R IN0 nose (radius 21 um) / RF pedestal corner is < 15 um2 and the IN0-RF trench stays 15.5 um.
JFILL_PASSES = 3
JFILL_SEP_TOL_UM = 0.05         # a junction fill that brings a body closer than min(its separation before, JFILL_SEP_UM (pads) / TRENCH_GAP
                                # (ground, centre box)) - this to another body or its own copies is rejected


def tips_of(P, keep=None, cell=D4.CELL):
    legal = D4.cut_tips(P, cell, keep=keep)
    tips, bridges = [], []
    for c in D4.pieces(P.difference(legal.buffer(1e-6))):
        if c.area * 1e6 <= D4.CORNER_UM2:
            continue
        touch = D4.pieces(c.buffer(5e-4).intersection(legal.boundary.buffer(5e-4)))
        (tips if len(touch) <= 1 else bridges).append(c)
    return legal, tips, bridges


def fix_narrow(g, body, max_pass=6):
    """growth parts of g that make it narrower than the body (drc40.narrowest, capped at W_TOP - W_TOL) removed: an islet that the erosion
    splits off (a blob on a thin link) with its link, or the thin parts the opening loses; body is never cut."""
    w_b = min(D4.narrowest(body), (D4.W_TOP - D4.W_TOL) * 1e3)
    for _ in range(max_pass):
        w = D4.narrowest(g)
        if w >= w_b - 1e-6:
            break
        d = w / 2e3
        E = sorted([p for p in D4.pieces(g.buffer(-d, quad_segs=8)) if p.area > 1e-12], key=lambda p: -p.area)
        if len(E) > 1:
            rm = unary_union([p.buffer(d + 1e-4, quad_segs=8) for p in E[1:]])
        else:
            rm = g.difference(E[0].buffer(d, quad_segs=8)) if E else g
        rm = rm.difference(body)
        if rm.area < 1e-12:
            break
        g = max(D4.pieces(g.difference(rm.buffer(1e-5)).buffer(0)), key=lambda p: p.area)
    return g


def _rot(g, q):
    return rotate(g, 90 * q, origin=(0, 0))


def print_closure(W, pod, cl=None, pod_raw=None, max_round=4, pix=PIX, log=None):
    import gap_closure as GC
    import anh_driver as AD
    from surrogate3d.mesh_v2 import ground_fill, rot4, HALF, TRENCH_GAP
    cl = dict(cl) if cl is not None else GC.close_gaps(W, pod)
    chip = box(-HALF, -HALF, HALF, HALF)
    cb = cl['cb']
    cb4 = rot4(cb)
    body = {'OUT': cl['cap_OUT'], 'IN': cl['cap_IN'], 'RF': cl['pod']}
    keep = {'OUT': None, 'IN': None, 'RF': pod_raw if pod_raw is not None else pod}
    n = int(round(2 * HALF / pix))
    p0 = GC.PIX
    GC.PIX = pix                                                           # gap_closure.raster / polygonise use the module PIX
    plog, trim, regrow = [], {k: 0.0 for k in body}, {k: 0.0 for k in body}
    bans = {k: [] for k in body}
    bridges_all = {}
    r_half, r_cb = TRENCH_GAP / 2 / pix, TRENCH_GAP / pix
    frz = np.zeros((n, n), bool)
    mf = int(round(EDGE_FREEZE_UM / (pix * 1e3)))
    frz[mf:-mf, mf:-mf] = True

    def mesher_ground(b):
        tops = [rot4(b['OUT']), rot4(b['IN']), cb4] + [_rot(b['RF'], q).intersection(chip).buffer(0) for q in range(4)]
        g = ground_fill(tops, chip)
        g = g.difference(unary_union(tops).buffer(TRENCH_GAP - 1e-6, quad_segs=16)).buffer(0)   # the mesher's mitre opening is not
        g = D4.cut_tips(g, max(abs(v) for v in chip.bounds)).intersection(chip).buffer(0)   # anti-extensive: its corners spiked to 5.15 um
        return unary_union([p for p in D4.pieces(g) if p.area >= AD.GND_ISLAND_MIN]).buffer(0)  # of IN0 (E2E23 it 47), 2.74 um (E2E23R it 44)

    def legal(grown, k):
        g = GC.polygonise(grown, HALF).buffer(-pix * 0.7072, join_style=2)       # no pixel overhang (see above)
        add = g.difference(body[k]).buffer(0)
        add = D4._open(add, SLIVER / 2, join=2).intersection(add) if not add.is_empty else add
        g = unary_union([add, body[k]]).buffer(0)
        g = g.buffer(HEAL, join_style=2).buffer(-HEAL, join_style=2).union(body[k]).buffer(0)
        g = max(D4.pieces(g), key=lambda p: p.area)
        g0_ = g
        if MITRE_OPEN:
            g = unary_union([D4._open(g0_, D4.W_TOP / 2, join=2).intersection(g0_), body[k]]).buffer(0)   # drc40-legal growth (as the
        g = D4.cut_tips(g, HALF, keep=body[k].buffer(1e-6))     # mesher ground): mitre opening by 20 um CLIPPED to the growth (a mitre
        #  opening is not anti-extensive: its corners spiked 9.7 um into the trench, 11/05 seed test), unsupported tips cut,
        if not BANS:                                            #  plus the round opening of the growth by R_FILL (a union of 20-um
            g = unary_union([g, D4._open(g0_, R_FILL, join=1)]).buffer(0)   # disks: legal), which refills a cut corner as far as legal
            g = D4.cut_tips(g, HALF, keep=body[k].buffer(1e-6))
        g = max(D4.pieces(g), key=lambda p: p.area)
        if not MITRE_OPEN:                                      # no islet on a thin link (the opening removed those)
            g = D4.cut_tips(fix_narrow(g, body[k]), HALF, keep=body[k].buffer(1e-6))
            g = max(D4.pieces(g), key=lambda p: p.area)
        return g

    jfill = {k: 0.0 for k in body}
    grew = float('inf')
    try:
        for rnd in range(max_round):
            cut = {}
            for k, P in body.items():
                _, tips, bridges = tips_of(P, keep=keep[k], cell=HALF)
                bridges_all[k] = [(round(c.area * 1e6), round(c.centroid.x * 1e3), round(c.centroid.y * 1e3)) for c in bridges]
                if tips:
                    cut[k] = unary_union(tips)
            if not cut and (rnd > 0 and grew < GROW_STOP_UM2 or MITRE_OPEN):   # growth repeats until it converges: the ground of the
                break                                                         # grown tops can shrink (a tip below 40 um dropped), freeing trench
            grew = 0.0
            for k, T in cut.items():
                P2 = body[k].difference(T.buffer(2e-4)).buffer(0)
                ps = sorted(D4.pieces(P2), key=lambda g: -g.area)
                if len(ps) > 1:
                    plog.append(dict(round=rnd, body=k, dropped_parts_um2=[round(g.area * 1e6, 1) for g in ps[1:]]))
                trim[k] += body[k].area * 1e6 - ps[0].area * 1e6
                body[k] = ps[0]
                bans[k].append(T.buffer(TRENCH_GAP / 2 + 1e-3))
                plog.append(dict(round=rnd, body=k, cut_um2=round(T.area * 1e6, 1), at_um=[(round(c.centroid.x * 1e3), round(c.centroid.y * 1e3))
                                                                                          for c in D4.pieces(T)]))
            gnd = mesher_ground(body)
            names = [f'{k}{q}' for q in range(4) for k in ('OUT', 'IN', 'RF')]
            polys = {f'{k}{q}': _rot(body[k], q).intersection(chip).buffer(0) for q in range(4) for k in ('OUT', 'IN', 'RF')}
            masks = {nm: GC.raster([polys[nm]], n, HALF) for nm in names}
            static = GC.raster([gnd, cb4], n, HALF)
            dst = ndimage.distance_transform_edt(~static)
            D = np.empty((len(names), n, n), np.float32)
            for i, nm in enumerate(names):
                D[i] = ndimage.distance_transform_edt(~masks[nm])
            o2 = np.argsort(D, axis=0)[:2]                                   # nearest / second-nearest body by TRUE distance (separation
            d1 = np.take_along_axis(D, o2[:1], 0)[0]                         #  test below; the ban-modified distances only pick the cells)
            d2 = np.take_along_axis(D, o2[1:2], 0)[0]
            for i, nm in enumerate(names):
                k, q = nm[:-1], int(nm[-1])
                if BANS and bans[k]:
                    D[i][GC.raster([_rot(unary_union(bans[k]), q)], n, HALF) & ~masks[nm]] = np.inf
            lab = D.argmin(0)
            del D
            for i, nm in enumerate(names):
                if not nm.endswith('0'):
                    continue
                cell = (lab == i) & ~static
                d_oth = np.where(o2[0] == i, d2, d1)                           # distance to the nearest OTHER body: a cell bordering a banned
                grown = (ndimage.distance_transform_edt(cell) > r_half) & (dst > r_cb) & (d_oth > r_cb)   # zone reaches that body's edge
                grown &= frz
                grown |= masks[nm]
                lc, nc = ndimage.label(grown)
                if nc > 1:                                                   # keep the component that holds the body
                    sz = ndimage.sum(grown, lc, range(1, nc + 1))
                    grown = lc == (1 + int(np.argmax(sz)))
                k = nm[:-1]
                g = legal(grown, k)
                regrow[k] += (g.area - body[k].area) * 1e6
                grew += (g.area - body[k].area) * 1e6
                body[k] = g
        for jp in range(JFILL_PASSES if JFILL else 0):                     # junction fill (11/06): the Voronoi growth keeps half a trench
            gnd = mesher_ground(body)                                      # off every cell boundary, so where three bodies meet (a cell
            tops = {f'{k}{q}': _rot(body[k], q).intersection(chip).buffer(0) for q in range(4) for k in ('OUT', 'IN', 'RF')}   # vertex) it
            masks = {nm: GC.raster([p], n, HALF) for nm, p in tops.items()}   # grows nothing: E2E23R it 67 kept a 23.0-um pocket between
            static = GC.raster([gnd, cb4], n, HALF)                        # IN0, RF0 and the centre box.  Each body in turn (copies follow)
            metal = static | np.logical_or.reduce(list(masks.values()))    # grows, near the trench wider than GAP_MAX_UM only, to TRENCH_GAP
            er = ndimage.distance_transform_edt(~metal) > GAP_MAX_UM / 2e3 / pix   # from every other body as it stands, legalised as above
            if not (er & frz).any():
                break
            near = ndimage.distance_transform_edt(~er) <= (GAP_MAX_UM / 2 + JFILL_REACH_UM) / 1e3 / pix
            dst_j = ndimage.distance_transform_edt(~static)
            r_j = JFILL_SEP_UM / 1e3 / pix
            grew_j = 0.0
            for k in ('IN', 'OUT', 'RF'):
                oth = np.logical_or.reduce([m for nm, m in masks.items() if nm[:-1] != k])
                own = np.logical_or.reduce([masks[f'{k}{q}'] for q in (1, 2, 3)])
                ok_ = (ndimage.distance_transform_edt(~oth) > r_j) & (ndimage.distance_transform_edt(~own) > r_j) & (dst_j > r_cb) & near & frz
                grown = ok_ | masks[f'{k}0']
                lc, _ = ndimage.label(grown)
                lb = lc[masks[f'{k}0']]
                grown = lc == np.bincount(lb[lb > 0]).argmax()
                g = legal(grown, k)
                add = g.difference(body[k]).buffer(0)
                if add.area * 1e6 < GROW_STOP_UM2:
                    continue
                pads_o = unary_union([p for nm, p in tops.items() if nm[:-1] != k])
                stat_o = unary_union([gnd, cb4])

                def seps(b):                                               # (to other pads / pedestals, to ground + centre box, to own copies)
                    cp = [_rot(b, q).intersection(chip) for q in range(4)]
                    return (min(c_.distance(pads_o) for c_ in cp) * 1e3, min(c_.distance(stat_o) for c_ in cp) * 1e3,
                            b.distance(unary_union(cp[1:])) * 1e3)
                s0, s1 = seps(body[k]), seps(g)
                floor = (min(s0[0], JFILL_SEP_UM), min(s0[1], TRENCH_GAP * 1e3), min(s0[2], JFILL_SEP_UM))
                bad = [i for i in range(3) if s1[i] < floor[i] - JFILL_SEP_TOL_UM]
                rec = dict(stage='junction_fill', round=jp, body=k, add_um2=round(add.area * 1e6, 1), sep_um=[round(v, 2) for v in s1],
                           at_um=[(round(c.centroid.x * 1e3), round(c.centroid.y * 1e3)) for c in D4.pieces(add) if c.area * 1e6 > 1])
                if bad:
                    plog.append(dict(rec, rejected=True))
                    continue
                plog.append(rec)
                jfill[k] += (g.area - body[k].area) * 1e6
                regrow[k] += (g.area - body[k].area) * 1e6
                grew_j += (g.area - body[k].area) * 1e6
                body[k] = g
                for q in range(4):
                    tops[f'{k}{q}'] = _rot(g, q).intersection(chip).buffer(0)
                    masks[f'{k}{q}'] = GC.raster([tops[f'{k}{q}']], n, HALF)
            if grew_j < GROW_STOP_UM2:
                break
        gnd = mesher_ground(body)
        metal = GC.raster([rot4(body['OUT']), rot4(body['IN']), cb4, gnd] + [_rot(body['RF'], q).intersection(chip) for q in range(4)], n, HALF)
        trench = ~metal
        e = ndimage.distance_transform_edt(trench) * pix * 1e3
        m = int(EDGE_UM / (pix * 1e3))
        inner = np.zeros_like(trench)
        inner[m:-m, m:-m] = True
        er = ndimage.distance_transform_edt(trench) > 7.5e-3 / pix
        wide = ndimage.distance_transform_edt(~er) <= 7.5e-3 / pix
        stats = dict(max_gap_um=float(2 * e[inner].max()), wide15_um2=float((wide & inner).sum() * (pix * 1e3) ** 2), rounds=rnd + 1,
                     last_round_growth_um2=float(grew), junction_fill_um2={k: round(v, 1) for k, v in jfill.items()})
        bodies = {f'{k}{q}': _rot(body[k], q).intersection(chip) for q in range(4) for k in ('OUT', 'IN', 'RF')}
        bodies.update({f'CB{q}': _rot(cb, q) for q in range(4)}, GND=gnd)
        sep = []                                                           # minimum separation between distinct bodies (design 10.24 um)
        nm_ = sorted(bodies)
        for i, a_ in enumerate(nm_):
            for b_ in nm_[i + 1:]:
                if a_.startswith('CB') and b_.startswith('CB'):
                    continue
                d_ = bodies[a_].distance(bodies[b_]) * 1e3
                if d_ < 12.0:
                    sep.append((round(d_, 2), a_, b_))
        sep.sort()
        stats.update(min_sep_um=sep[0][0] if sep else None, min_sep_pair=sep[0][1:] if sep else None)
    finally:
        GC.PIX = p0
    n0 = int(round(2 * HALF / p0))                                         # trench stats / masks of the printable geometry, as close_gaps
    metal0 = GC.raster([rot4(body['OUT']), rot4(body['IN']), cb4, gnd] + [_rot(body['RF'], q).intersection(chip) for q in range(4)], n0, HALF)
    tr0 = ~metal0

    def opening(mask, r):
        er = ndimage.distance_transform_edt(mask) > r
        return ndimage.distance_transform_edt(~er) <= r
    o8, o12 = opening(tr0, 4.0 / (p0 * 1e3)), opening(tr0, 6.0 / (p0 * 1e3))
    a0 = (p0 * 1e3) ** 2
    st0 = dict(trench_um2=float(tr0.sum() * a0), narrow_um2=float((tr0 & ~o8).sum() * a0), wide_um2=float(o12.sum() * a0))
    out = dict(cl)
    out.update(cap_OUT=body['OUT'], cap_IN=body['IN'], pod=body['RF'], gnd_full=gnd, print_log=plog, trim_um2=trim, regrow_um2=regrow,
               print_stats=stats, bridges=bridges_all, stats=dict(cl.get('stats') or {}, **st0), masks=(metal0, tr0 & ~o8, o12))
    if log:
        log(f"[print closure] trim {', '.join(f'{k} {v:.0f}' for k, v in trim.items())} um2, regrow {', '.join(f'{k} {v:.0f}' for k, v in regrow.items())} "
            f"um2; widest gap {stats['max_gap_um']:.1f} um, trench > 15 um {stats['wide15_um2']:.0f} um2; min separation {stats['min_sep_um']} um "
            f"{stats['min_sep_pair']}; junction fill {stats['junction_fill_um2']} um2; bridges {bridges_all}")
    return out
