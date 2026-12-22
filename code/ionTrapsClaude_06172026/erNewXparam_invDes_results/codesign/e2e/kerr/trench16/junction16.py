"""junction16.py -- E2E16 junction narrowing (2026-10-16, user: "switch to centerline shape optimization, with junctions having
narrowed gaps").

Every two-body trench of an E2E16 layout is 10.24-10.5 um wide by construction (derived ground and flush pedestal: 10.24 um; tied pad /
centre-box outlines: trench16/tie16.py).  Where three trenches meet, the largest inscribed disk is 11.8 um (symmetric Y) to 12.8 um
(T), above the 12-um maximum-gap rule.  This module narrows the trenches locally around every such junction, deterministically, on
any full-chip layout (the loop mesh, the certification closure, the print files):

  1. junctions = local maxima of the trench distance transform (full chip, 0.5-um raster) with an inscribed disk > 2 FIND_R that touch
     at least three distinct bodies (two-body wide trenches are not junctions and are left alone);
  2. per junction c, in a 2 WIN window at 0.1 um: distance maps d_b to every body; a trench pixel p belongs to its nearest body b1 and
     lies (d_b2 - d_b1) / 2 from the bisector with the second-nearest body b2.  The trench is narrowed to a band of half-width h(p)
     around the bisectors:  b1 grows over p  iff  (d_b2 - d_b1) / 2 > h(p),  with
        h(p) = h_j + (5.12 um - h_j) smoothstep((|p - c| - R0) / (R1 - R0))      (h_j at the junction, the plain trench beyond R1);
     the centre box is fixed (its frustum flank is the binding 3-D clearance, and the print's centre-box lip trim keeps ~9.9 um at the
     top): it does not claim its Voronoi cell, the other bodies grow to 2 h_cb from it (gap_closure's rule), h_cb >= H_CB_MIN;
  3. h_j starts at H_START (9.4-um trench, T-junction disk 11.75 um) and h_cb at 5.12 um; both are lowered by H_STEP (h_cb to
     H_CB_MIN = 4.9 um: with the simplification margin a >= 9.93-um top gap = 8.6-um 3-D clearance to the frustum flank at z 25 um,
     exactly the print's centre-box lip trim (TAPEOUT_CB_LIP_TRIM_UM 8.6), so the print does not re-trim it; h_j to H_MIN = 4.1 um, an 8.2-um
     trench + the raster margin, >= 8.3 um in practice) until the window's largest disk is <= TARGET (11.8 um); oblique junctions that the
     symmetric bands cannot fix (a stem meeting the centre box at an angle, a sharp pedestal tip aimed at the junction) get a second
     stage (_shave): the largest disk is shrunk directly by growing its wall bodies one pixel layer at a time, keeping every floor;
  4. metal is only added (never removed); a body keeps only the grown pieces connected to it; junctions are computed in the sector
     -45 deg <= angle < 45 deg and replicated by the 90-deg rotations, so the narrowed layout is exactly C4.
Bodies: OUT0-3, IN0-3 (rotations of the q = 0 pads), RF0-3 (pedestal copies, clipped to the cell), CB (rot4 of the q = 0 face; fixed),
GND parts (each part a body; the output ground is the union).  Entry point narrow(cap_OUT, cap_IN, pod, gnd_full, cb_q) -> dict."""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
from scipy import ndimage
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if os.path.join(CO, 'anh_run') not in sys.path:
    sys.path.insert(0, os.path.join(CO, 'anh_run'))
import fast_raster as FR                                                     # noqa: E402

HALF = 0.5
W_TR = 0.01024
CFG = dict(target=11.8e-3, h_start=4.7e-3, h_min=4.1e-3, h_step=0.15e-3, h_cb_min=4.9e-3, r0=10e-3, r1=20e-3, win=24e-3,
           pix=0.05e-3, pix_find=0.5e-3, find_r=5.6e-3, edge=8e-3, simp=0.04e-3, min_piece=0.05e-6, three_tol=1.5e-3)


def parts(g):
    if g is None or g.is_empty:
        return []
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def rot4(p):
    return unary_union([rotate(p, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)


def raster(geom, xs, ys):
    """bool mask [row = y, col = x] of geom on the pixel centres xs (columns) x ys (rows)."""
    M = np.zeros((len(ys), len(xs)), bool)
    for g in parts(geom):
        bx0, by0, bx1, by1 = g.bounds
        i0 = max(int(np.searchsorted(xs, bx0)) - 1, 0)
        i1 = min(int(np.searchsorted(xs, bx1)) + 1, len(xs))
        k0 = max(int(np.searchsorted(ys, by0)) - 1, 0)
        k1 = min(int(np.searchsorted(ys, by1)) + 1, len(ys))
        if i1 <= i0 or k1 <= k0:
            continue
        m = FR._ring_mask(np.asarray(g.exterior.coords), xs[i0:i1], ys[k0:k1])
        for h in g.interiors:
            m &= ~FR._ring_mask(np.asarray(h.coords), xs[i0:i1], ys[k0:k1])
        M[k0:k1, i0:i1] |= m
    return M


def polygonise(mask, xs, ys):
    """bool mask -> shapely (multi)polygon: union of the pixel squares (exact staircase), merged row runs."""
    pix = float(xs[1] - xs[0])
    boxes = []
    for k in np.nonzero(mask.any(1))[0]:
        row = mask[k].astype(np.int8)
        d = np.diff(np.concatenate([[0], row, [0]]))
        st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        y0, y1 = ys[k] - pix / 2, ys[k] + pix / 2
        for a, b in zip(st, en):
            boxes.append(box(xs[a] - pix / 2, y0, xs[b - 1] + pix / 2, y1))
    if not boxes:
        return Polygon()
    return unary_union(boxes).buffer(0)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def bodies_of(cap_OUT, cap_IN, pod, gnd_full, cb_q):
    chip = box(-HALF, -HALF, HALF, HALF)
    B = {}
    for q in range(4):
        B[f'OUT{q}'] = rotate(cap_OUT, 90 * q, origin=(0, 0)).buffer(0)
        B[f'IN{q}'] = rotate(cap_IN, 90 * q, origin=(0, 0)).buffer(0)
        B[f'RF{q}'] = rotate(pod, 90 * q, origin=(0, 0)).intersection(chip).buffer(0)
    B['CB'] = rot4(cb_q)
    gm = unary_union(parts(gnd_full)).buffer(1e-7, join_style=2).buffer(-1e-7, join_style=2).intersection(chip).buffer(0)   # merge touching pieces
    for k, g in enumerate(sorted(parts(gm), key=lambda g: -g.area)):
        B[f'GND{k}'] = g
    return {k: v for k, v in B.items() if not v.is_empty}


def find_junctions(B, cfg=CFG):
    """[(x, y, r_disk, walls)] of the junction spots (full chip): trench distance-transform maxima with radius >= find_r touching >= 3
    bodies within r + three_tol, at least `edge` inside the cell."""
    pix = cfg['pix_find']
    n = int(round(2 * HALF / pix))
    xs = (np.arange(n) + 0.5) * pix - HALF
    M = np.zeros((n, n), bool)
    for g in B.values():
        M |= raster(g, xs, xs)
    dt = ndimage.distance_transform_edt(~M) * pix
    mx = ndimage.maximum_filter(dt, size=int(round(2e-3 / pix)) * 2 + 1)
    cand = (dt >= mx - 1e-12) & (dt >= cfg['find_r'])
    k = int(round(cfg['edge'] / pix))
    cand[:k] = cand[-k:] = False
    cand[:, :k] = cand[:, -k:] = False
    lab, nl = ndimage.label(cand, structure=np.ones((3, 3)))
    out = []
    for i in range(1, nl + 1):
        jj, ii = np.nonzero(lab == i)
        m = int(np.argmax(dt[jj, ii]))
        x, y, r = xs[ii[m]], xs[jj[m]], float(dt[jj[m], ii[m]])
        if any(math.hypot(x - o[0], y - o[1]) < 3e-3 for o in out):
            continue
        P = Point(x, y)
        walls = sorted(nm for nm, g in B.items() if g.distance(P) <= r + cfg['three_tol'])
        if len(walls) >= 3:
            out.append((float(x), float(y), r, walls))
    return out


def narrow_one(c, B, fixed=('CB',), cfg=CFG):
    """growth polygons {body: polygon} that narrow the junction at c, and a report."""
    pix, win = cfg['pix'], cfg['win']
    nw = int(round(2 * win / pix))
    xs = c[0] - win + (np.arange(nw) + 0.5) * pix
    ys = c[1] - win + (np.arange(nw) + 0.5) * pix
    wb = box(c[0] - win - 2e-3, c[1] - win - 2e-3, c[0] + win + 2e-3, c[1] + win + 2e-3)
    names = [nm for nm, g in B.items() if g.intersects(wb)]
    masks = np.stack([raster(B[nm].intersection(wb), xs, ys) for nm in names])
    D = np.stack([ndimage.distance_transform_edt(~m) * pix if m.any() else np.full(m.shape, 1.0) for m in masks])
    isfix = np.array([nm in fixed for nm in names])
    nf = np.nonzero(~isfix)[0]
    Dn = D[nf]
    order = np.argsort(Dn, axis=0)
    lab1 = nf[order[0]]                                                 # nearest NON-fixed body
    d1 = np.take_along_axis(Dn, order[:1], 0)[0]
    d2 = np.take_along_axis(Dn, order[1:2], 0)[0] if len(nf) > 1 else np.full(d1.shape, 1.0)
    dfix = D[isfix].min(0) if isfix.any() else np.full(d1.shape, 1.0)
    metal = masks.any(0)
    trench = ~metal
    X, Y = np.meshgrid(xs, ys)
    rr = np.hypot(X - c[0], Y - c[1])
    sm = smoothstep((rr - cfg['r0']) / (cfg['r1'] - cfg['r0']))
    half_gap = (d2 - d1) / 2
    zone = trench & (rr < cfg['r1'])
    meas = rr < cfg['r0'] + 4e-3

    def attempt(hj, hcb):
        # fixed bodies (centre box) do not claim their Voronoi cell: the others grow to 2 h_cb from them (gap_closure's rule for the
        # centre box); between two non-fixed bodies the trench is a band of half-width h around their bisector
        h = hj + (W_TR / 2 - hj) * sm
        hc = hcb + (W_TR / 2 - hcb) * sm
        mg = pix / 2 + cfg['simp']                                       # margin: the simplified staircase stays outside the band
        grow = zone & (half_gap > h + mg) & (dfix > 2 * hc + 2 * mg)
        dt = ndimage.distance_transform_edt(~(metal | grow)) * pix
        return grow, 2 * float(dt[meas].max())

    disk0 = 2 * float((ndimage.distance_transform_edt(trench) * pix)[meas].max())
    hj, hcb = cfg['h_start'], W_TR / 2
    grow, disk = attempt(hj, hcb)
    steps = 0
    while disk > cfg['target'] and steps < 40:
        steps += 1
        if hj <= cfg['h_min'] + 1e-9 and hcb <= cfg['h_cb_min'] + 1e-9:
            break
        hj = max(cfg['h_min'], hj - cfg['h_step'])                       # both together: the centre-box trench reaches 10.0 um first
        hcb = max(cfg['h_cb_min'], hcb - cfg['h_step'])
        grow, disk = attempt(hj, hcb)
    gb = [grow & (lab1 == k) for k in range(len(names))]
    shaved = 0
    if disk > cfg['target'] and cfg.get('shave', True):
        gb, disk, shaved = _shave(c, masks, gb, isfix, rr, meas, hj, hcb, pix, cfg)
    out = {}
    for k, nm in enumerate(names):
        g = gb[k]
        if g.sum() == 0:
            continue
        Pg = polygonise(g, xs, ys)
        P = polygonise(g | masks[k], xs, ys).intersection(Pg.buffer(pix, join_style=2)).buffer(0)   # growth + the body pixels it abuts
        P = P.simplify(cfg['simp'], preserve_topology=True).buffer(0)    # no 0.1-um staircase in the BEM mesh
        P = unary_union([p for p in parts(P) if p.area > cfg['min_piece']])
        if not P.is_empty:
            out[nm] = P
    rep = dict(c_um=[c[0] * 1e3, c[1] * 1e3], walls=list(names), disk0_um=disk0 * 1e3, disk_um=disk * 1e3, hj_um=hj * 1e3,
               hcb_um=hcb * 1e3, grown_um2={nm: P.area * 1e6 for nm, P in out.items()}, ok=disk <= cfg['target'] + 1e-6, shave_steps=shaved)
    return out, rep


def _shave(c, masks, gb, isfix, rr, meas, hj, hcb, pix, cfg):
    """stage 2 for oblique junctions (a stem meeting a fixed bar at an angle, a sharp derived tip aimed at the junction), where the
    bisector bands cannot reach the target: shrink the LARGEST inscribed disk directly.  Each step finds the disk centre p* (radius rho),
    and for every non-fixed wall body b (within rho + 0.3 um of p*) tries adding its one-pixel-layer frontier within rho + 1 um of p*,
    restricted to pixels that keep the floors to every other body (2 h_min, 2 h_cb_min to the fixed centre box, + the simplification
    margin); the trial that lowers the disk most is kept.  Stops at the target or when no trial helps.  Metal is only added."""
    mg = pix / 2 + cfg['simp']
    nb = len(masks)
    M = [masks[k] | gb[k] for k in range(nb)]
    D = [ndimage.distance_transform_edt(~m) * pix if m.any() else np.full(m.shape, 1.0) for m in M]
    floor_nf = 2 * cfg['h_min'] + 2 * mg
    floor_cb = 2 * cfg['h_cb_min'] + 2 * mg

    def disk_of(metal):
        dt = ndimage.distance_transform_edt(~metal) * pix
        dm = np.where(meas, dt, -1.0)
        j = int(np.argmax(dm))
        return 2 * float(dm.flat[j]), np.unravel_index(j, dm.shape)

    metal = np.any(M, axis=0)
    disk, pstar = disk_of(metal)
    steps = 0
    while disk > cfg['target'] and steps < cfg.get('shave_steps', 80):
        rho = disk / 2
        X = np.hypot(*np.meshgrid(np.arange(M[0].shape[1]) - pstar[1], np.arange(M[0].shape[0]) - pstar[0])) * pix
        best = None
        for b in range(nb):
            if isfix[b] or D[b][pstar] > rho + 0.3e-3:
                continue
            ok = ~metal & (D[b] <= 1.5 * pix) & (X <= rho + 1e-3)
            for o in range(nb):
                if o != b:
                    ok &= D[o] >= (floor_cb if (isfix[o] or isfix[b]) else floor_nf)
            if not ok.any():
                continue
            d_new, p_new = disk_of(metal | ok)
            if best is None or d_new < best[0]:
                best = (d_new, b, ok, p_new)
        if best is None or best[0] >= disk - 1e-7:
            break
        disk, b, ok, pstar = best
        gb[b] = gb[b] | ok
        M[b] = M[b] | ok
        metal = metal | ok
        D[b] = ndimage.distance_transform_edt(~M[b]) * pix
        steps += 1
    return gb, disk, steps


def _rot_name(nm, q):
    for kind in ('OUT', 'IN', 'RF'):
        if nm.startswith(kind) and nm[len(kind):].isdigit():
            return f'{kind}{(int(nm[len(kind):]) + q) % 4}'
    return 'GND' if nm.startswith('GND') else nm


def _attach(body, growth, cfg=CFG):
    """body U growth, keeping only the pieces that touch the body (a body is one connected polygon)."""
    if growth is None or growth.is_empty:
        return body
    U = unary_union([body, growth.buffer(1e-7, join_style=2)]).buffer(0).simplify(0)
    ps = parts(U)
    if len(ps) == 1:
        return ps[0]
    big = [p for p in ps if p.intersects(body.buffer(1e-6))]
    return unary_union(big).buffer(0) if big else body


def narrow(cap_OUT, cap_IN, pod, gnd_full, cb_q, cfg=CFG, log=None):
    """narrowed layout: dict(cap_OUT, cap_IN, pod, gnd_full, report).  Inputs/outputs as gap_closure.close_gaps (q = 0 pads and pedestal,
    full-chip ground); cb_q = the q = 0 centre-box top (Polygon([0, 0] + spec.cb_top))."""
    t0 = time.time()
    B = bodies_of(cap_OUT, cap_IN, pod, gnd_full, cb_q)
    J = find_junctions(B, cfg)
    sect = [j for j in J if -45.0 <= math.degrees(math.atan2(j[1], j[0])) < 45.0]
    grow_all = {}
    reps = []
    for (x, y, r, walls) in sect:
        g, rep = narrow_one((x, y), B, cfg=cfg)
        rep['walls_found'] = walls
        reps.append(rep)
        for nm, P in g.items():
            for q in range(4):
                nq = _rot_name(nm, q)
                grow_all.setdefault(nq, []).append(rotate(P, 90 * q, origin=(0, 0)))
    G = {nm: unary_union(ps).buffer(0) for nm, ps in grow_all.items()}
    capO = _attach(cap_OUT, G.get('OUT0'))
    capI = _attach(cap_IN, G.get('IN0'))
    chip = box(-HALF, -HALF, HALF, HALF)
    podn = _attach(pod, G.get('RF0'))
    gnd = gnd_full
    if 'GND' in G:
        U = unary_union([gnd_full, G['GND'].buffer(1e-7, join_style=2)]).buffer(0).simplify(0)
        g0b = gnd_full.buffer(1e-6)
        gnd = unary_union([p for p in parts(U) if p.intersects(g0b)]).buffer(0)
    gnd = gnd.intersection(chip).buffer(0)
    out = dict(cap_OUT=capO.buffer(0), cap_IN=capI.buffer(0), pod=podn.buffer(0), gnd_full=gnd)
    rep = dict(n_junctions_chip=len(J), n_sector=len(sect), spots=reps, t_s=time.time() - t0,
               added_um2=dict(OUT=(out['cap_OUT'].area - cap_OUT.area) * 1e6, IN=(out['cap_IN'].area - cap_IN.area) * 1e6,
                              RF=(out['pod'].area - pod.area) * 1e6, GND=(gnd.area - gnd_full.intersection(chip).area) * 1e6),
               max_disk_before_um=max([s['disk0_um'] for s in reps], default=0.0), max_disk_um=max([s['disk_um'] for s in reps], default=0.0),
               all_ok=all(s['ok'] for s in reps))
    out['report'] = rep
    if log:
        log(f"    [junction] {rep['n_sector']} junctions per sector ({rep['n_junctions_chip']} in the cell): widest disk "
            f"{rep['max_disk_before_um']:.2f} -> {rep['max_disk_um']:.2f} um; added OUT {rep['added_um2']['OUT']:.1f} IN "
            f"{rep['added_um2']['IN']:.1f} RF {rep['added_um2']['RF']:.1f} um2 per copy, ground {rep['added_um2']['GND']:.1f} um2 "
            f"({rep['t_s']:.1f}s){'' if rep['all_ok'] else ' -- NOT ALL BELOW TARGET'}")
    return out


def measure(cap_OUT, cap_IN, pod, gnd_full, cb_q, cfg=CFG):
    """junction disks of a layout without narrowing (diagnostic): list of (x_um, y_um, disk_um, walls)."""
    B = bodies_of(cap_OUT, cap_IN, pod, gnd_full, cb_q)
    c2 = dict(cfg, find_r=5.3e-3)
    return [(x * 1e3, y * 1e3, 2 * r * 1e3, w) for x, y, r, w in find_junctions(B, c2)]


# ------------------------------------------------------------------ the narrowed layout in the BEM meshes and the certification closure
GROUND = dict(g=None)
LAST = {}


def install_ground_override():
    """surrogate3d.mesh_v2.ground_fill returns GROUND['g'] (the narrowed full-chip ground) while it is set, else the original."""
    from surrogate3d import mesh_v2 as MV
    if getattr(MV.ground_fill, '_e2e16', False):
        return
    g0 = MV.ground_fill

    def ground_fill(tops_full, chip):
        return GROUND['g'] if GROUND['g'] is not None else g0(tops_full, chip)
    ground_fill._e2e16 = True
    ground_fill._orig = g0
    MV.ground_fill = ground_fill


class ground_override:
    def __init__(self, g):
        self.g = g

    def __enter__(self):
        install_ground_override()
        GROUND['g'] = self.g
        return self

    def __exit__(self, *exc):
        GROUND['g'] = None
        return False


def use_narrow_convention(log=print):
    """E2E16 certification / pick / DRC convention, in this process: every gap_closure.close_gaps result (already wrapped by
    fabclose.use_flush_convention, so call that first) is narrowed at its junctions (narrow()), and ground_variants.build_variant meshes the
    narrowed ground when its pads / pedestal are the last narrowed closure's (the certification front end sets W.cap = closed caps and
    passes the closed pedestal).  closed_it<it>.wkt.json then holds the narrowed geometry, which the print files use."""
    import gap_closure as GC
    import ground_variants as GV
    install_ground_override()
    if not getattr(GC.close_gaps, '_e2e16', False):
        c0 = GC.close_gaps

        def close_gaps(W, pod, **kw):
            cl = c0(W, pod, **kw)
            cb = Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0)
            nl = narrow(cl['cap_OUT'], cl['cap_IN'], cl['pod'], cl['gnd_full'], cb, log=log)
            rep = nl.pop('report')
            cl.update(nl)
            cl['junction_narrow'] = dict(n_sector=rep['n_sector'], max_disk_before_um=rep['max_disk_before_um'], max_disk_um=rep['max_disk_um'],
                                         all_ok=rep['all_ok'], added_um2=rep['added_um2'],
                                         spots=[{k: v for k, v in sp.items() if k != 'walls'} for sp in rep['spots']])
            if isinstance(cl.get('stats'), dict):
                cl['stats'] = dict(cl['stats'], junction_narrow=dict(max_disk_um=rep['max_disk_um'], added_um2=rep['added_um2']))
            LAST.clear()
            LAST.update(cap_OUT=cl['cap_OUT'], cap_IN=cl['cap_IN'], pod=cl['pod'], gnd_full=cl['gnd_full'])
            return cl
        close_gaps._e2e16 = True
        close_gaps._orig = c0
        for att in ('_e2e15',):
            if getattr(c0, att, False):
                setattr(close_gaps, att, True)
        GC.close_gaps = close_gaps
    if not getattr(GV.build_variant, '_e2e16', False):
        b0 = GV.build_variant

        def build_variant(W, bld, phi, pod, mode):
            g = None
            if LAST and W.cap['OUT'].equals(LAST['cap_OUT']) and W.cap['IN'].equals(LAST['cap_IN']) and pod.equals(LAST['pod']):
                g = LAST['gnd_full']
            if g is None:
                return b0(W, bld, phi, pod, mode)
            with ground_override(g):
                return b0(W, bld, phi, pod, mode)
        build_variant._e2e16 = True
        GV.build_variant = build_variant
