"""fabclose.py -- in-loop fabricability homotopy for the E2E15 campaigns (2026-10-15, user: "fix the in-loop DRCs to prevent gaps from
opening in the first place ... not need the abrupt closure at the end ... some deviations are ok early in the loop, but the loop should
gradually close them by the time optimization terminates").

Why the E2E14 loop opened gaps.  The loop's ground is re-derived by the mesher (ground = chip - (tops (+) 10.24 um), opened by the 15-um
minimum ground width; parts < 5000 um2 dropped).  Wherever two electrodes are 12-35 um apart, or pinch a ground strip into an island,
the loop sees bare trench floor; nothing in the objective resists that (E2E14R it 108 -> 111: the OUT/IN ground strip at (107, -451) um
became an island, a 79-um-wide, 9300-um2 trench per quarter).  The KR3 push rows move such samples 0.2 um per iteration and are mostly
dropped or scaled to zero by the forced-move cap; the certifier's closure (gap_closure.close_gaps) then filled everything at the end.

The homotopy.  Every iteration, on the geometry the loop has just evaluated:
  1. TARGET = the certifier's own closure (gap_closure.close_gaps, 0.5-um raster) of the loop layout, with the loop's FLUSH pedestal as
     the RF body (kr3_driver.layout_of: pedestal extended into the trench within 40 um, islands merged as in the loop).  A fabricable
     loop layout is a fixed point of this closure; with the raw pedestal instead, the closure re-partitions the (fabricable) flush fill
     between the pads and the pedestal, which is a convention, not a defect.
  2. DEFICIT d_i of every pad outline sample = how far its closed outline lies beyond it along the outward normal (ray in the closed cap).
  3. NO-RETREAT rows  B_i . a >= 0  on every sample with d_i > allow(it), and a PUSH (knot vector >= 0, bounded least squares) with
     B_i . push ~ s_i = min(step(it), d_i - allow(it)), clipped so that the sample stays >= G_MIN + 0.3 um (+ margin) from every other
     non-ground body (other pads and their C4 copies, centre box; raw RF pedestals + PED_MIN) and inside the cell (edge='rule': >= 10.3 um from
     the chip edge).  The driver projects (Adam step + push): the projection realises as much of the closure as the wedge's own rules
     (curvature, capacity, gaps) allow, and a = 0 satisfies every geometric row, so the no-retreat rows cannot make it infeasible.  (Hard
     forcing rows B_i . a >= s_i were tried first: at concave corners on the curvature limit they were jointly infeasible.)  The ground is
     not an obstacle: it re-derives 10.24 um from the pads.
  4. allow(it) falls linearly from allow0 to allow_end between it 0 and close_it (deviations tolerated early), step(it) = step0 before
     close_it and step_late after; samples with d_i <= allow(it) get neither row nor push.
Metrics: fab_open_um2 (closure growth of the two pads and the pedestal outside the 12-um chip-edge band, opened by 0.5 um so raster
jitter does not count), fab_open_edge_um2 (inside the band), fab_def_max_um; the driver adds the row / push statistics."""
import os
import sys
import time

import numpy as np
import shapely
from shapely.affinity import rotate
from shapely.geometry import box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (os.path.dirname(HERE), os.path.join(CO, 'e2e'), os.path.join(CO, 'anh_run'), os.path.join(CO, 'pkg')):
    if p not in sys.path:
        sys.path.insert(0, p)

HALF = 0.5
G_ROW = 0.0103                       # the wedge's minimum-gap rows: G_MIN + 0.3 um
MARGIN = 0.25e-3
EDGE_BAND = 0.012
OPEN_R = 0.5e-3                      # opening radius of the growth area (raster jitter of the 0.5-um closure)
PED_MIN = 0.024                      # a push never brings a pad within PED_MIN + G_ROW of the RAW pedestal: the flush fill between them
                                     # stays >= 24 um wide (support_drc W_MIN_UM; the E2E14R dry run squeezed the fill at the centre-box /
                                     # IN / pedestal junction to 22 um without this guard)
CFG = dict(allow0=6.0e-3, allow_end=0.8e-3, close_it=80, step0=1.0e-3, step_late=1.5e-3, pix=0.5e-3, edge='closure',
           thin=2, min_row=0.05e-3, ray=0.08, trust=2.5e-3)


def schedule(it):
    it = max(int(it), 0)
    f = max(0.0, 1.0 - it / max(CFG['close_it'], 1))
    allow = CFG['allow_end'] + (CFG['allow0'] - CFG['allow_end']) * f
    step = CFG['step0'] if it < CFG['close_it'] else CFG['step_late']
    return allow, step


def _parts(g):
    return [p for p in getattr(g, 'geoms', [g]) if not p.is_empty]


def rot4(p):
    return unary_union([rotate(p, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)


_CLOSE0 = []                         # the original gap_closure.close_gaps (before use_flush_convention wraps it)


def _close0():
    import gap_closure as GC
    if not _CLOSE0:
        _CLOSE0.append(getattr(GC.close_gaps, '_orig', GC.close_gaps))
    return _CLOSE0[0]


def flush_pedestal(W, pod):
    """the loop's pedestal: raw podium + the flush fill (kr3_driver.layout_of, islands merged as kr3_driver.MERGE_ISLANDS says)."""
    import kr3_driver as K3
    return K3.layout_of(W, pod, with_ground=False)['pod_flush']


def close_flush(W, pod, pix=None, **kw):
    """gap_closure.close_gaps of the loop layout: the RF body is the loop's flush pedestal, not the raw podium."""
    import gap_closure as GC
    podf = flush_pedestal(W, pod)
    pix0 = GC.PIX
    if pix is not None:
        GC.PIX = pix
    try:
        cl = _close0()(W, podf, **kw)
    finally:
        GC.PIX = pix0
    cl['pod_flush_in'] = podf
    return cl


def use_flush_convention():
    """E2E15 convention, in this process: every gap_closure.close_gaps(W, pod) call (in-loop DRC14, pick, certification front end)
    closes the loop layout with the flush pedestal, so a fabricable loop geometry is certified unchanged.  kr3_driver.MERGE_ISLANDS
    is set as in the loop (E2E8 and later: True) unless the caller already set it."""
    import gap_closure as GC
    import kr3_driver as K3
    if getattr(GC.close_gaps, '_e2e15', False):
        return
    f0 = _close0()
    if not getattr(K3, '_e2e15_merge_set', False):
        K3.MERGE_ISLANDS = True
        K3._e2e15_merge_set = True

    def close_gaps(W, pod, **kw):
        return close_flush(W, pod, **kw)
    close_gaps._e2e15 = True
    close_gaps._orig = f0
    GC.close_gaps = close_gaps


def targets(W, pod):
    """closure of the loop layout (flush pedestal, CFG['pix'] raster) -> dict(cl, pod_flush, t_s)."""
    t0 = time.time()
    cl = close_flush(W, pod, pix=CFG['pix'])
    return dict(cl=cl, pod_flush=cl['pod_flush_in'], t_s=time.time() - t0)


def _ray_lengths(starts, dirs, L, geom):
    """for each ray start + t dir (0 <= t <= L): the first t at which it meets geom (inf if never)."""
    ends = starts + L * dirs
    lines = shapely.linestrings(np.stack([starts, ends], axis=1))
    inter = shapely.intersection(lines, geom)
    t = np.full(len(starts), np.inf)
    ok = ~shapely.is_empty(inter)
    if ok.any():
        t[ok] = shapely.distance(shapely.points(starts[ok]), inter[ok])
    return t


def deficits(W, cl, nm):
    """d_i (mm): length of the closed cap beyond sample i along its outward normal (0 where the closure did not grow the pad)."""
    S = W.samples[nm]
    xy, n = np.asarray(S['xy'], float), np.asarray(S['n'], float)
    C = cl['cap_' + nm]
    eps = 0.3e-3
    st = xy - eps * n
    inside = shapely.contains_xy(C, st[:, 0], st[:, 1])
    t_out = _ray_lengths(st, n, CFG['ray'], C.boundary)                 # first crossing of the closed outline from inside
    d = np.where(inside & np.isfinite(t_out), t_out - eps, 0.0)
    return np.maximum(d, 0.0)


def inner_deficit_max(W, cl):
    """largest deficit (mm) whose closed outline point (sample + d n) lies away from the chip-edge band: deficits that only extend a pad to
    the cell boundary (the closure's convention at lead ends and thin edge strips, 500 um from the ion) are reported separately."""
    out = 0.0
    lim = HALF - EDGE_BAND - 0.5e-3
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy, n = np.asarray(S['xy'], float), np.asarray(S['n'], float)
        d = deficits(W, cl, nm)
        tgt = xy + d[:, None] * n
        inner = (np.abs(tgt[:, 0]) < lim) & (np.abs(tgt[:, 1]) < lim)
        if inner.any():
            out = max(out, float(d[inner].max()))
    return out


def clearance(W, pod, nm):
    """largest outward advance (mm) of each sample that keeps the wedge's gap rows satisfied: other pads (all C4 copies), the pad's own
    other copies, the centre box, the raw RF pedestals grown by PED_MIN; the chip edge x = HALF unless CFG['edge'] == 'closure'."""
    S = W.samples[nm]
    xy, n = np.asarray(S['xy'], float), np.asarray(S['n'], float)
    other = 'IN' if nm == 'OUT' else 'OUT'
    obs = [rot4(W.cap[other])] + [rotate(W.cap[nm], 90 * q, origin=(0, 0)) for q in (1, 2, 3)]
    obs += [rot4(W.cb_top_poly), rot4(pod).buffer(PED_MIN, join_style=1)]        # pedestal-width guard (see PED_MIN)
    O = unary_union(obs).buffer(0)
    st = xy + 0.05e-3 * n
    t = _ray_lengths(st, n, CFG['ray'], O) + 0.05e-3
    adv = t - G_ROW - MARGIN
    if CFG['edge'] != 'closure':
        with np.errstate(divide='ignore', invalid='ignore'):
            te = np.where(n[:, 0] > 1e-6, (HALF - xy[:, 0]) / n[:, 0], np.inf)
        adv = np.minimum(adv, te - G_ROW - MARGIN)
    else:
        with np.errstate(divide='ignore', invalid='ignore'):
            te = np.where(n[:, 0] > 1e-6, (HALF - xy[:, 0]) / n[:, 0], np.inf)
        adv = np.minimum(adv, te)                                         # up to the cell boundary, never beyond it
    return np.maximum(adv, 0.0)


def open_metrics(W, tg):
    cl, podf = tg['cl'], tg['pod_flush']
    inner = box(-HALF + EDGE_BAND, -HALF + EDGE_BAND, HALF - EDGE_BAND, HALF - EDGE_BAND)
    m = {}
    tot_in, tot_edge = 0.0, 0.0
    for key, old, new in (('OUT', W.cap['OUT'], cl['cap_OUT']), ('IN', W.cap['IN'], cl['cap_IN']), ('RF', podf, cl['pod'])):
        g = new.difference(old).buffer(-OPEN_R).buffer(OPEN_R)
        a_in = g.intersection(inner).area * 1e6
        a_all = g.area * 1e6
        m[f'fab_open_{key}_um2'] = a_in
        tot_in += a_in
        tot_edge += a_all - a_in
    m['fab_open_um2'] = tot_in
    m['fab_open_edge_um2'] = tot_edge
    return m


def rows(W, pod, it, tg=None):
    """(G, h, push, info, tg) for iteration it.
    G a <= h: NO-RETREAT rows -B_i . a <= 0 on every sample whose deficit exceeds allow(it) (a = 0 satisfies every geometric row of the
    wedge, so these rows can never make the projection infeasible).
    push: knot vector (>= 0 on each pad's knots, bounded least squares on the deficit samples) with B_i . push ~ s_i =
    min(step(it), d_i - allow(it)), clipped by the clearance to the other bodies and by what the knot bounds allow.  The driver adds it to
    the DC step BEFORE the projection, so the projection realises as much of the closure as the wedge's own rules allow."""
    from scipy.optimize import lsq_linear
    allow, step = schedule(it)
    tg = tg or targets(W, pod)
    cl = tg['cl']
    inner = box(-HALF + EDGE_BAND, -HALF + EDGE_BAND, HALF - EDGE_BAND, HALF - EDGE_BAND)
    Gs, info = [], dict(allow_um=allow * 1e3, step_um=step * 1e3)
    push = np.zeros(W.n_par)
    lo, hi = W.bounds
    dmax, dmax_in = 0.0, 0.0
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        d = deficits(W, cl, nm)
        xy = np.asarray(S['xy'], float)
        in_inner = shapely.contains_xy(inner, xy[:, 0], xy[:, 1])
        dmax = max(dmax, float(d.max()) if len(d) else 0.0)
        dmax_in = max(dmax_in, float(d[in_inner].max()) if in_inner.any() else 0.0)
        need = d - allow
        cand = np.nonzero((need > CFG['min_row']) & ~np.asarray(S['fixed'], bool))[0]
        info[f'n_{nm}'] = int(len(cand))
        if not len(cand):
            continue
        B = np.asarray(S['B'], float)
        Gs.append(-B[cand[::CFG['thin']]])
        adv = clearance(W, pod, nm)
        sl = W.sl[nm]
        Bs = B[:, sl]
        hi_s = np.minimum(np.maximum(hi[sl], 0.0), step)                    # outward knot moves only, at most one step
        s = np.minimum(np.minimum(need, step), adv)
        info[f'clipped_{nm}'] = int((adv[cand] < np.minimum(need[cand], step)).sum())
        A = np.vstack([Bs[cand], 0.05 * np.eye(Bs.shape[1])])               # small ridge: knots without deficit stay put
        b = np.concatenate([s[cand], np.zeros(Bs.shape[1])])
        ok_k = hi_s > 0
        if not ok_k.any():
            continue
        p = np.zeros(Bs.shape[1])
        pinned = np.zeros(len(xy), bool)
        for _ in range(4):                       # a sample the push would carry past its clearance is pinned there (weight 5) and refit
            Ap = np.vstack([A, 5.0 * Bs[pinned]])
            bp = np.concatenate([b, 5.0 * adv[pinned]])
            res = lsq_linear(Ap[:, ok_k], bp, bounds=(0.0, hi_s[ok_k]), method='bvls')
            p[:] = 0.0
            p[ok_k] = res.x
            over = (Bs @ p > adv + 0.05e-3) & ~pinned
            if not over.any():
                break
            pinned |= over
        info[f'pinned_{nm}'] = int(pinned.sum())
        push[sl] = p
        info[f'push_max_{nm}_um'] = float((Bs @ p).max() * 1e3)
    info.update(def_max_um=dmax * 1e3, def_max_inner_um=inner_deficit_max(W, cl) * 1e3, t_s=tg['t_s'])
    info.update(open_metrics(W, tg))
    G = np.vstack(Gs) if Gs else np.zeros((0, W.n_par))
    return G, np.zeros(len(G)), push, info, tg


def patch_chip_edge():
    """--fab-edge closure: the wedge's chip-edge rows (pad >= G_MIN + 0.3 um from x = HALF) become pad <= x = HALF, as the certifier's
    closure extends pads to the cell boundary where the ground strip is too thin to build.  Runtime source patch of
    surrogate3d.fastgeo.constraints_np (ionTrapsSurrogate is not edited)."""
    import inspect
    import textwrap
    from surrogate3d import fastgeo as FG
    if getattr(FG.constraints_np, '_e2e15_edge', False):
        return
    src = textwrap.dedent(inspect.getsource(FG.constraints_np))
    a = "rhs.append(de[sel] - np.minimum(G_MIN + 3e-4, de[sel]))"
    if src.count(a) != 1:
        raise RuntimeError('fastgeo.constraints_np changed: cannot patch the chip-edge rows')
    src = src.replace(a, "rhs.append(np.maximum(de[sel], 0.0))")
    ns = dict(FG.__dict__)
    exec(compile(src, FG.__file__ + ' [E2E15 chip edge]', 'exec'), ns)
    fn = ns['constraints_np']
    fn._e2e15_edge = True
    FG.constraints_np = fn


def _violations(W, x):
    """(largest violation (mm) of the projector's rows / box at x, per-group report): rows carry mixed units, so each is measured as a
    distance in knot space, (G_i x - h_i) / |G_i| (as fastloop.viol_mm)."""
    pr = W.projector
    rep = {}
    v = max(float((pr.lo - x).max()), float((x - pr.hi).max()))
    rep['box'] = v
    for lab, G_, h_ in (('extra', pr.Ge, pr.he), ('geo', pr.G_geo, pr.h_geo)):
        if G_ is None or not len(h_):
            continue
        nr = np.linalg.norm(G_, axis=1)
        ok_ = nr > 0
        r = np.full(len(h_), -np.inf)
        r[ok_] = (G_[ok_] @ x - h_[ok_]) / nr[ok_]
        bad = r > 1e-5
        rep[lab] = float(r.max()) if len(r) else 0.0
        rep[f'{lab}_n'] = int(bad.sum())
        rep[f'{lab}_n_forcing'] = int((bad & (h_ < 0)).sum())
        v = max(v, rep[lab])
    return v, rep


def install(W, G, h, log=None, tol=2e-5):
    """append the no-retreat rows (G, h = 0) to W.extra_rows.  The other modules' rows may already be in conflict on their own (forcing
    rows that cannot all be met within the trust box: the projection then returns the least-violating point, ~1 um off in E2E15R from
    it 32); a no-retreat row is dropped only if it makes the projection of 0 WORSE than that base violation by more than tol (mm).
    (v1 dropped every row as soon as the base itself was infeasible: E2E15R it 32-72 ran with no fabrication rows at all.)
    Returns (n_kept, forced knot move (mm), base violation (mm), group report of the base conflict)."""
    base = W.extra_rows
    n = W.n_par
    G0, h0 = ((np.atleast_2d(base[0]).reshape(-1, n), np.atleast_1d(base[1]).astype(float)) if base is not None
              else (np.zeros((0, n)), np.zeros(0)))

    def trial(Gr, hr, report=False):
        W.extra_rows = (np.vstack([G0, Gr]), np.concatenate([h0, hr])) if len(hr) else base
        try:
            x = W.project(np.zeros(n))
        except Exception as ex:                                            # never break the loop on the fabrication rows
            if log:
                log(f'    [fab] projection failed: {str(ex)[:120]}')
            return np.inf, 0.0, {}
        v, rep = _violations(W, x)
        return v, float(np.abs(x).max()), rep

    v0, mv0, rep0 = trial(G[:0], h[:0], report=True)
    if not len(h):
        return 0, mv0, v0, rep0
    v, mv, _ = trial(G, h)
    if v <= v0 + tol:
        return len(h), mv, v0, rep0
    keep = np.array([trial(G[k:k + 1], h[k:k + 1])[0] <= v0 + tol for k in range(len(h))], bool)
    v, mv, _ = trial(G[keep], h[keep])
    if v <= v0 + tol:
        return int(keep.sum()), mv, v0, rep0
    # (10/15 v3) the individually harmless rows still conflict together: accumulate them one by one (a row joins only if the set stays
    # within tol of the base violation) instead of dropping them all (v2 dropped every row: E2E15 it 89-90, E2E15R it 96)
    acc = np.zeros(len(h), bool)
    for k in np.nonzero(keep)[0]:
        acc[k] = True
        if trial(G[acc], h[acc])[0] > v0 + tol:
            acc[k] = False
    v, mv, _ = trial(G[acc], h[acc])
    if acc.any() and v <= v0 + tol:
        return int(acc.sum()), mv, v0, rep0
    trial(G[:0], h[:0])
    return 0, mv0, v0, rep0


def apply_push(W, push):
    """W.project(a) -> W.project(a + push) for THIS wedge object (the DC step of this iteration); clear_push() undoes it."""
    clear_push(W)
    if not np.any(push):
        return
    orig = W.project

    def project(a, _orig=orig, _p=np.asarray(push, float)):
        return _orig(np.asarray(a, float) + _p)
    project._fab_push = True
    W.project = project


def clear_push(W):
    if getattr(W.__dict__.get('project'), '_fab_push', False):
        del W.__dict__['project']
