"""tie16.py -- E2E16 trench-centreline constraints (2026-10-16, user: "switch to centerline shape optimization, with junctions having
narrowed gaps"; HANDOFF_PACKET_2026-10-16/09 Route A).

The layout's trenches are of two kinds:
  * DERIVED: pad / pedestal, pad / ground, pedestal / ground, centre box / pedestal.  The ground (chip - tops (+) 10.24 um) and the
    flush RF pedestal (raw pedestal extended to 10.24 um from every other top within 40 um) are rebuilt from the pads every iteration,
    so these trenches are exactly 10.24 um wide and move with the pad outline that bounds them: the pad outline IS the trench edge.
  * FREE: between two optimised outlines -- OUT / IN, a pad and a C4 copy of a pad, IN / centre box.  Before E2E16 each side moved on
    its own (min gap 10.3 um, the KR3 max-gap rows, the fabrication homotopy); a bare-floor trench of 10-35 um could open and the
    certification closure filled it.
This module ties every FREE trench: each facing sample pair (p on pad P, q on body Q) gets a two-sided linear row in the DC projection,
    W_T - EPS <= gap(p, q) <= W_T + EPS        (W_T = 10.24 um = the derived trenches and the closure, EPS = 0.1 um; compatible with the
                                                 wedge's non-forcing min-gap rows gap' >= min(10.3 um, gap)),
linearised at the current geometry like the wedge's min-gap rows (gap' = g + row . a, row = -B_p (n_p . u) + D_q . u).  Both outlines
move together: the free motion of a tied trench is its centreline.  Pairs whose gap is wider at the start close by RATE per iteration
(upper bound max(W_T + EPS, g - RATE)), so a seed with wider trenches converges to tied trenches in a few iterations.
A pair is TIED when: g < REACH (no ground strip can sit between, 15 + 2 x 10.24 um), the segment p-q crosses no metal, the two
outlines face each other (|n . u| >= COS_MIN on both ends) and no third body comes closer to the midpoint than g / 2 + THIRD_TOL (so the
junction zones, which junction16.py narrows, are not forced).
Fixed topology: a pair separated by a ground strip only (segment crosses ground and nothing else, g < GUARD_REACH) gets a one-sided row
gap >= min(g, GUARD_GAP) so the strip cannot pinch into an island (E2E14R it 108-111).
IN / centre box: the wedge's own min-gap row measured IN against the centre-box BASE (z = 0, 8 um outside the top), i.e. >= 18 um at the
top; the certifier then closed the top gap to 10.24 um anyway (the 8-9 um 'IN tip deficit' of every E2E15 iterate).  E2E16 drops that
row (patch_constraints) and ties IN to the centre-box TOP (3-D clearance of the IN lip to the frustum flank = top gap - 1.33 um ~ 9.1 um);
a one-sided IN / CB-top min-gap row (>= W_T - EPS) replaces it for samples that are not tied."""
from __future__ import annotations

import inspect
import math
import textwrap

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.affinity import rotate
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HALF = 0.5
CFG = dict(w_t=10.24e-3, eps=0.1e-3, rate=1.0e-3, reach=35.3e-3, cos_min=0.8, third_tol=4.0e-3, guard_reach=50e-3, guard_gap=36e-3,
           thin=2, inset=0.4e-3, cbmin_reach=30e-3, jexcl=16e-3, jexcl_cb=10e-3, jfind_r=5.3e-3)


def rotm(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def parts(g):
    if g is None or g.is_empty:
        return []
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def rot4(p):
    return unary_union([rotate(p, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)


# ------------------------------------------------------------------ centre-box top face: positions, normals, displacement rows
def cb_face(W, n=257):
    """q = 0 face of the centre-box top (x = xe(y), |y| <= c) sampled at n points: xy, outward normals, Dx, Dy (n x n_par): the
    face motion per DOF exactly as CoPadWedge.new_spec moves it (x += basis(t) a_CB, y *= (c + dc) / c)."""
    sp = W.spec
    c = sp.c
    t = np.linspace(0, 1, n)
    t0 = np.linspace(0, 1, len(sp.cb_top))
    x = np.interp(t, t0, sp.cb_top[:, 0])
    y = np.interp(t, t0, sp.cb_top[:, 1])
    xy = np.column_stack([x, y])
    dxdy = np.gradient(x, y)
    nrm = np.column_stack([np.ones(n), -dxdy])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    Dx = np.zeros((n, W.n_par))
    Dy = np.zeros((n, W.n_par))
    Dx[:, W.sl['CB']] = W.cbf.basis(t)
    Dy[:, W.sl['CB'].start] = y / c
    return dict(xy=xy, n=nrm, Dx=Dx, Dy=Dy)


def _targets(W):
    """movable target bodies: (name, xy, n, D (k x 2 x n_par)) for OUT / IN copies q = 0..3 and the four centre-box faces."""
    out = []
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy, n, B = np.asarray(S['xy'], float), np.asarray(S['n'], float), np.asarray(S['B'], float)
        for q in range(4):
            R = rotm(90 * q)
            nr = n @ R.T
            D = nr[:, :, None] * B[:, None, :]                                    # sample motion = n_rot (B . a)
            out.append((f'{nm}{q}', xy @ R.T, nr, D))
    F = cb_face(W)
    for q in range(4):
        R = rotm(90 * q)
        D = np.stack([F['Dx'], F['Dy']], axis=1)                                # (k, 2, n_par) in the q = 0 frame
        Dr = np.einsum('ij,kjp->kip', R, D)
        out.append((f'CB{q}', F['xy'] @ R.T, F['n'] @ R.T, Dr))
    return out


def metal_layout(W, lay):
    """full-chip bodies of the current loop layout (kr3_driver.layout_of): dict name -> polygon, plus the ground union."""
    chip = box(-HALF, -HALF, HALF, HALF)
    Bd = {}
    for q in range(4):
        Bd[f'OUT{q}'] = rotate(W.cap['OUT'], 90 * q, origin=(0, 0)).buffer(0)
        Bd[f'IN{q}'] = rotate(W.cap['IN'], 90 * q, origin=(0, 0)).buffer(0)
        Bd[f'RF{q}'] = rotate(lay['pod_flush'], 90 * q, origin=(0, 0)).intersection(chip).buffer(0)
    cb = Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0)
    for q in range(4):
        Bd[f'CB{q}'] = rotate(cb, 90 * q, origin=(0, 0)).buffer(0)
    gnd = lay.get('gnd_full')
    if gnd is not None:
        gnd = unary_union([g for g in parts(gnd) if g.area >= 5e-3]).buffer(0)      # islands < GND_ISLAND_MIN are merged in the loop
    Bd['GND'] = gnd if gnd is not None else Polygon()
    return Bd


def junctions(W, lay, cfg=CFG):
    """junction centres (mm, full chip) of the current loop layout (junction16.find_junctions, inscribed disk > 2 jfind_r)."""
    import junction16 as JN
    cb = Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0)
    B = JN.bodies_of(W.cap['OUT'], W.cap['IN'], lay['pod_flush'], lay['gnd_full'], cb)
    return np.array([[x, y] for x, y, _, _ in JN.find_junctions(B, dict(JN.CFG, find_r=cfg['jfind_r']))]).reshape(-1, 2)


def pairs(W, lay, cfg=CFG, jc=None):
    """facing pairs of the q = 0 pad samples: list of dicts (kind 'tie' | 'guard' | 'cbmin', g, row, nm, i, target).  Pairs whose
    midpoint lies within jexcl of a junction centre (jc, default: junctions(W, lay)) are not tied: junction16 narrows that zone."""
    jc = junctions(W, lay, cfg) if jc is None else np.asarray(jc, float).reshape(-1, 2)
    Bd = metal_layout(W, lay)
    T = _targets(W)
    trees = [(nm, cKDTree(xy), xy, n, D) for nm, xy, n, D in T]
    cb_all = unary_union([Bd[f'CB{q}'] for q in range(4)]).buffer(0)
    nong = unary_union([g for k, g in Bd.items() if k != 'GND']).buffer(0)
    gnd = Bd['GND']
    names = [k for k in Bd if k != 'GND']
    out = []
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy, n, B = np.asarray(S['xy'], float), np.asarray(S['n'], float), np.asarray(S['B'], float)
        fixed = np.asarray(S['fixed'], bool)
        m = len(xy)
        best_g = np.full(m, np.inf)
        best_t = np.full(m, -1)
        best_j = np.zeros(m, int)
        for ti, (tn, tree, txy, tn_, tD) in enumerate(trees):
            if tn == f'{nm}0':
                continue
            g, j = tree.query(xy, distance_upper_bound=cfg['guard_reach'])
            ok = np.isfinite(g) & (g < best_g) & (g > 1e-6)
            best_g[ok], best_t[ok], best_j[ok] = g[ok], ti, j[ok]
        has = best_t >= 0
        idx = np.nonzero(has & ~fixed)[0]
        if not len(idx):
            continue
        tq = np.array([trees[best_t[i]][2][best_j[i]] for i in idx])
        tnv = np.array([trees[best_t[i]][3][best_j[i]] for i in idx])
        g = best_g[idx]
        u = (tq - xy[idx]) / g[:, None]
        cs = np.einsum('ij,ij->i', n[idx], u)
        ct = -np.einsum('ij,ij->i', tnv, u)
        a0 = xy[idx] + cfg['inset'] * u
        a1 = tq - cfg['inset'] * u
        segs = shapely.linestrings(np.stack([a0, a1], axis=1))
        short = g <= 2 * cfg['inset'] + 1e-6
        x_nong = np.where(short, False, shapely.intersects(segs, nong))
        x_gnd = np.where(short | gnd.is_empty, False, shapely.intersects(segs, gnd) if not gnd.is_empty else False)
        mid = shapely.points(0.5 * (xy[idx] + tq))
        own = f'{nm}0'
        third = np.full(len(idx), np.inf)
        tname = np.array([trees[best_t[i]][0] for i in idx])
        for k in names:
            dk = shapely.distance(mid, Bd[k])
            excl = (k == own) | (tname == k)
            third = np.where(excl, third, np.minimum(third, dk))
        third = np.minimum(third, shapely.distance(mid, gnd) if not gnd.is_empty else np.inf)
        facing = (cs >= cfg['cos_min']) & (ct >= cfg['cos_min'])
        mxy = 0.5 * (xy[idx] + tq)
        tname0 = np.array([trees[best_t[i]][0] for i in idx])
        rex = np.where(np.char.startswith(tname0.astype(str), 'CB'), cfg['jexcl_cb'], cfg['jexcl'])
        near_j = (np.min(np.linalg.norm(mxy[:, None, :] - jc[None, :, :], axis=2), axis=1) < rex) if len(jc) else np.zeros(len(idx), bool)
        tie = (g < cfg['reach']) & ~x_nong & ~x_gnd & facing & (third >= g / 2 + cfg['third_tol']) & ~near_j
        guard = x_gnd & ~x_nong & facing & (g < cfg['guard_reach'])
        for k, i in enumerate(idx):
            kind = 'tie' if tie[k] else ('guard' if guard[k] else None)
            if kind is None:
                continue
            tn, _, _, _, tD = trees[best_t[i]]
            row = -B[i] * cs[k] + tD[best_j[i]].T @ u[k]
            out.append(dict(kind=kind, g=float(g[k]), row=row, nm=nm, i=int(i), target=tn, xy=xy[i].copy(), q=tq[k].copy()))
        if nm == 'IN':                                    # IN / centre-box TOP min gap for every IN sample within reach (replaces the
            pts = shapely.points(xy)                      # wedge's IN / centre-box BASE row, see patch_constraints)
            dcb = shapely.distance(pts, cb_all)
            tied_i = {p['i'] for p in out if p['nm'] == 'IN' and p['kind'] == 'tie' and p['target'].startswith('CB')}
            Fc = [t for t in T if t[0].startswith('CB')]
            fxy = np.vstack([t[1] for t in Fc])
            fD = np.concatenate([t[3] for t in Fc])
            ftree = cKDTree(fxy)
            for i in np.nonzero((dcb < cfg['cbmin_reach']) & ~fixed)[0]:
                if i in tied_i:
                    continue
                gq, j = ftree.query(xy[i])
                uu = (fxy[j] - xy[i]) / max(gq, 1e-9)
                row = -B[i] * float(n[i] @ uu) + fD[j].T @ uu
                out.append(dict(kind='cbmin', g=float(gq), row=row, nm=nm, i=int(i), target='CB', xy=xy[i].copy(), q=fxy[j].copy()))
    return out


def rows(W, lay, cfg=CFG, pr=None, jc=None):
    """(G, h, info) with G a <= h for the tie / guard / cbmin pairs (thinned to every cfg['thin']-th sample per pad and kind)."""
    pr = pairs(W, lay, cfg, jc=jc) if pr is None else pr
    G, h = [], []
    wlo, whi = cfg['w_t'] - cfg['eps'], cfg['w_t'] + cfg['eps']
    info = dict(tie_n=0, guard_n=0, cbmin_n=0)
    dev, wide, narrow = [], 0, 0
    for kind in ('tie', 'guard', 'cbmin'):
        sel = [p for p in pr if p['kind'] == kind]
        for nm in ('OUT', 'IN'):
            ss = sorted([p for p in sel if p['nm'] == nm], key=lambda p: p['i'])[::cfg['thin']]
            for p in ss:
                g, r = p['g'], p['row']
                if kind == 'tie':
                    hi = max(whi, g - cfg['rate'])
                    lo = min(wlo, g + cfg['rate'])
                    G.append(r); h.append(hi - g)                      # g + r.a <= hi
                    G.append(-r); h.append(g - lo)                     # g + r.a >= lo
                    dev.append(abs(g - cfg['w_t']))
                    wide += int(g > whi + 0.4e-3)
                    narrow += int(g < wlo - 0.1e-3)
                elif kind == 'guard':
                    G.append(-r); h.append(g - min(g, cfg['guard_gap']))
                else:
                    G.append(-r); h.append(g - min(g, wlo))
                info[f'{kind}_n'] += 1
    info.update(tie_dev_max_um=(max(dev) * 1e3 if dev else 0.0), tie_dev_rms_um=(float(np.sqrt(np.mean(np.square(dev)))) * 1e3 if dev else 0.0),
                tie_n_wide=wide, tie_n_narrow=narrow,
                tie_targets=sorted({p['target'] for p in pr if p['kind'] == 'tie'}))
    n = W.n_par
    return (np.array(G) if G else np.zeros((0, n))), np.array(h, float), info


def patch_constraints():
    """surrogate3d.fastgeo.constraints_np (runtime source patch, ionTrapsSurrogate untouched): (1) the E2E15 chip-edge rows (pads up to
    the cell boundary, as fabclose.patch_chip_edge) and (2) NO IN / centre-box BASE min-gap rows (tie16 ties / bounds IN against the
    centre-box TOP instead).  Must run before fabclose.patch_chip_edge (which then sees the _e2e15_edge mark and does nothing)."""
    from surrogate3d import fastgeo as FG
    if getattr(FG.constraints_np, '_e2e16_cb', False):
        return
    src = textwrap.dedent(inspect.getsource(FG.constraints_np))
    reps = [("rhs.append(de[sel] - np.minimum(G_MIN + 3e-4, de[sel]))", "rhs.append(np.maximum(de[sel], 0.0))"),
            ("        if nm == 'IN':\n            ring = cb_base.exterior\n", "        if False:                         # E2E16: IN / CB-top rows in tie16\n            ring = cb_base.exterior\n")]
    for a, b in reps:
        if src.count(a) != 1:
            raise RuntimeError(f'fastgeo.constraints_np changed: cannot patch {a[:60]!r}')
        src = src.replace(a, b)
    ns = dict(FG.__dict__)
    exec(compile(src, FG.__file__ + ' [E2E16 chip edge + CB top]', 'exec'), ns)
    fn = ns['constraints_np']
    fn._e2e15_edge = True
    fn._e2e16_cb = True
    FG.constraints_np = fn
