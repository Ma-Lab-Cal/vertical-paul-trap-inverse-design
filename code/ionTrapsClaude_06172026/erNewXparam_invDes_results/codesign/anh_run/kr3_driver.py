"""kr3_driver.py -- KR3: continue the KR2 design of record (it 79) with the 8-12 um separation rule imposed gradually.
Same KR2 objective, floors and apparatus (anh_driver.Campaign, --obj fp --fp-kerr2); three additions:
  1. RF pedestals flush: at every mesh build the podium is extended to 10.24 um from the pads / centre box / ground fill
     (ground_variants.podium_flush), so every pad-podium trench is 10.24 um wide (the ground fill already follows the pads at 10.24 um).
  2. Maximum-gap rows in the DC projection: for every facing pad-pad (OUT-IN in the wedge, pad vs its +/-90 deg copies) and
     centre-box-IN sample pair closer than 36 um (= where no ground can sit between them), gap' <= gmax(it); the rows are
     linearised exactly like the wedge's minimum-gap rows (pad_wedge.PadWedge.constraints (a)/(b)) and appended through W.extra_rows.
  3. Homotopy: gmax starts at --gap-max-start (36 um = the pair search radius) and is lowered by --gap-rate after every ACCEPTED
     iteration (a rejected step never accumulates an infeasible requirement); rows for every pair above the bound; the run ends when every facing gap <= 12 um and the
     objective has settled (--stop-flat-n) or at --iters.
Usage: like anh_driver.py with --init-run KR2_it79_state (phi/spec/podium of KR2 it 79) and --tag KR3.  Extra: --gap-max-start (um),
--gap-rate (um/it), --gap-target (um, default 12), --gap-reach (um, pair search radius, default 36).  Logs gap statistics per iteration."""
from __future__ import annotations
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CO, 'pkg'))
import anh_driver as AD
import ground_variants as GV
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString
G, MV = AD.G, AD.MV
_build_jm0 = AD.build_jm


MERGE_ISLANDS = False           # E2E8: ground islands < AD.GND_ISLAND_MIN merge into the flush RF pedestal (podium_flush merge_islands)


def layout_of(W, pod, with_ground=True):
    """DRC layout without the BEM mesh (hand-off R7): flush pedestal (wedge q = 0), its fill, and -- with_ground -- the ground exactly as
    the mesh builds it (mesh_v2 ground_fill of the tops incl. the flush pedestals, wedge part, islands < GND_ISLAND_MIN dropped as in
    AD.sanitize_ground).  build_jm_flush takes its pedestal from here, so the two cannot diverge."""
    pod_f, fill, _ = GV.podium_flush(W, pod, merge_islands=MERGE_ISLANDS)
    out = dict(pod_flush=pod_f, fill=fill, fill_um2=float(fill.area * 1e6))
    if with_ground:
        from shapely.geometry import box, Polygon
        from shapely.ops import unary_union
        from surrogate3d.mesh_v2 import rot4, HALF, ground_fill, W0_POLY, parts
        chip = box(-HALF, -HALF, HALF, HALF)
        cb = Polygon(np.vstack([[0, 0], W.spec.cb_top])).buffer(0)
        tops = [rot4(W.cap['OUT']), rot4(W.cap['IN']), rot4(cb)] + [MV._rot(pod_f, 90 * q, origin=(0, 0)).buffer(0).intersection(chip) for q in range(4)]
        gnd_full = ground_fill(tops, chip)
        gw = gnd_full.intersection(W0_POLY).buffer(0)
        ps = parts(gw)
        out.update(gnd_full=gnd_full, gnd=unary_union([g for g in ps if g.area >= AD.GND_ISLAND_MIN]),
                   n_islands=sum(1 for g in ps if g.area < AD.GND_ISLAND_MIN))
    return out


def build_jm_flush(W, bld, phi, pod, h):
    """KR3 mesh: the pedestal extended into the wide trenches (fill recomputed for the current pads)."""
    lay = layout_of(W, pod, with_ground=False)
    pod_f, fill = lay['pod_flush'], lay['fill']
    jm = MV.JointMeshV2(W, bld, phi, pod_f, h)
    jm, _ = AD.sanitize_ground(jm, W, h)
    if AD.CAP_REMESH:
        jm = AD.remesh_cap(jm, h)
    jm.podium_flush = pod_f
    jm.podium_fill_um2 = float(fill.area * 1e6)
    return jm


AD.build_jm = build_jm_flush
import fast_raster as FR                                                       # noqa: E402  (E2E5 10/02: exact scanline raster)
USE_FAST_RASTER = True          # False -> the original matplotlib contains_points construction (kept for validation)
USE_GAP_CACHE = True            # gap_pairs memoised per geometry (row bookkeeping and the next iteration's rows share it)
FAST_GREEDY = False             # E2E8 (fastloop): greedy push loop skips the probe of a row the current minimum-norm point satisfies (exact)
SHARE_RASTER = False            # E2E8 (fastloop): one metal raster + one trench distance transform per geometry for gap_pairs / trench_stats
AD.KEYS.extend(['gap_max_um', 'gap_n_over12', 'gap_frac_over12', 'gmax_um', 'n_gap_rows', 'n_push', 'podium_fill_um2', 'trench_um2', 'trench_wide_um2', 'trench_narrow_um2'])


def rot(v, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.column_stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]])


class KR3Campaign(AD.Campaign):
    def _metal_raster(self, pix=0.5e-3):
        """current mesh layout on the 1000-um chip (design frame): metal mask, wide (> 12 um) and narrow (< 8 um) trench masks, polygons."""
        from scipy import ndimage
        from shapely.geometry import box, Polygon
        from shapely.ops import unary_union
        from surrogate3d.mesh_v2 import rot4, HALF
        from matplotlib.path import Path
        W = self.W; sp = W.spec
        chip = box(-HALF, -HALF, HALF, HALF)
        cb = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
        pod = getattr(self.jm, 'podium_flush', self.podium)
        pods = [MV._rot(pod, 90 * q, origin=(0, 0)).intersection(chip).buffer(0) for q in range(4)]
        gnd4 = unary_union([MV._rot(self.jm.polys['gnd'], 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)
        pads4 = unary_union([rot4(W.cap['OUT']), rot4(W.cap['IN'])]).buffer(0)
        cb4 = rot4(cb)
        n = int(round(2 * HALF / pix))
        if USE_FAST_RASTER:
            M = FR.raster_polys([pads4, cb4, gnd4] + pods, n, HALF, pix)
        else:
            xs = (np.arange(n) + 0.5) * pix - HALF
            X, Y = np.meshgrid(xs, xs); pts = np.column_stack([X.ravel(), Y.ravel()])
            M = np.zeros((n, n), bool)
            for p in [pads4, cb4, gnd4] + pods:
                for g in (p.geoms if hasattr(p, 'geoms') else [p]):
                    if g.is_empty or g.geom_type != 'Polygon':
                        continue
                    m = Path(np.asarray(g.exterior.coords)).contains_points(pts)
                    for h in g.interiors:
                        m &= ~Path(np.asarray(h.coords)).contains_points(pts)
                    M |= m.reshape(n, n)
        trench = ~M
        dt_tr = ndimage.distance_transform_edt(trench)                 # shared by every opening of the trench (SHARE_RASTER)
        def opening(mask, r):
            er = (dt_tr if mask is trench else ndimage.distance_transform_edt(mask)) > r
            return ndimage.distance_transform_edt(~er) <= r
        wide = opening(trench, (self.a.gap_target / 2 + 0.75) / (pix * 1e3)); narrow = trench & ~opening(trench, 4.0 / (pix * 1e3))   # push flag: inscribed disk > target + 1.5 um
        static = unary_union([gnd4] + pods).buffer(0)
        return dict(metal=M, trench=trench, wide=wide, narrow=narrow, pix=pix, half=HALF, n=n, metal_poly=unary_union([pads4, cb4, static]).buffer(0), static=static, pads4=pads4, cb4=cb4,
                    dt_trench=dt_tr)

    def _metal_raster_shared(self):
        """_metal_raster memoised on the geometry key (SHARE_RASTER): gap_pairs and trench_stats of one geometry read the same raster."""
        key = self._geom_key()
        c = getattr(self, '_raster_cache', None)
        if c is not None and c[0] == key:
            return c[1]
        R = self._metal_raster()
        self._raster_cache = (key, R)
        return R

    def _geom_key(self):
        """hash of everything gap_pairs / the rasters read: pads, outline samples and bases, centre box, flush podium, ground, rule params."""
        import hashlib
        h = hashlib.sha1()
        W = self.W
        for nm in ('OUT', 'IN'):
            h.update(W.cap[nm].wkb)
            for k in ('xy', 'n', 'B'):
                h.update(np.ascontiguousarray(W.samples[nm][k]).tobytes())
        if 'CB' in W.samples:
            for k in ('Bx', 'By'):
                h.update(np.ascontiguousarray(W.samples['CB'][k]).tobytes())
            h.update(np.ascontiguousarray(W.cb_base_pts).tobytes())
        h.update(np.ascontiguousarray(W.spec.cb_top).tobytes())
        h.update(W.cb_top_poly.wkb)
        jm = getattr(self, 'jm', None)
        if jm is not None and hasattr(jm, 'polys'):
            h.update(getattr(jm, 'podium_flush', self.podium).wkb)
            h.update(jm.polys['gnd'].wkb)
        h.update(repr((self.a.gap_reach, self.a.gap_target, USE_FAST_RASTER)).encode())
        return h.hexdigest()

    def gap_pairs(self):
        if not USE_GAP_CACHE:
            return self._gap_pairs_compute()
        key = self._geom_key()
        c = getattr(self, '_gap_cache', None)
        if c is not None and c[0] == key:
            self.gap_cache_hits = getattr(self, 'gap_cache_hits', 0) + 1
            return c[1]
        pairs = self._gap_pairs_compute()
        self._gap_cache = (key, pairs)
        return pairs

    def _gap_pairs_compute(self):
        """Rows of the separation rule.  For every outline sample of OUT / IN:
        (hold) its nearest MOVABLE metal (other pad, +/-90 deg copies of both pads, centre-box top), if no metal crosses the segment:
               gap' = g + row.a <= bound  (keeps compliant gaps compliant);
        (push) if the sample borders a trench wider than the target on the raster (largest inscribed disk), it is pushed by --gap-rate
               per iteration toward the nearest metal across that trench (movable target: both sides move; pedestal / ground target:
               the pad alone), until the raster no longer flags it.
        Returns (gap, row, kind, push) with push = True for raster violations."""
        W = self.W
        reach = self.a.gap_reach * 1e-3
        R = (self._metal_raster_shared() if SHARE_RASTER else self._metal_raster()) if getattr(self, 'jm', None) is not None and hasattr(self.jm, 'polys') else None
        metal_poly = R['metal_poly'] if R else None
        from shapely.prepared import prep
        metal_prep = prep(metal_poly) if metal_poly is not None else None
        static_b = R['static'].boundary if R else None
        pairs = []
        cb_ring = W.cb_top_poly.exterior
        for nm in ('OUT', 'IN'):
            S = W.samples[nm]
            xy, nrm, B = S['xy'], S['n'], S['B']
            m = len(xy)
            # candidate targets per sample: (distance, row, kind), movable bodies only
            cand = [[] for _ in range(m)]
            for onm in ('OUT', 'IN'):
                for deg in ((0,) if onm != nm else ()) + (90, -90):
                    O = W.samples[onm]
                    oxy, on = rot(O['xy'], deg), rot(O['n'], deg)
                    g, j = cKDTree(oxy).query(xy)
                    for i in np.nonzero((g < reach) & (g > 1e-6))[0]:
                        u = (oxy[j[i]] - xy[i]) / max(g[i], 1e-9)
                        row = -B[i] * np.dot(nrm[i], u) + O['B'][j[i]] * np.dot(on[j[i]], u)
                        cand[i].append((float(g[i]), row, f'{nm}-{onm}{deg:+d}', oxy[j[i]]))
            if 'CB' in W.samples:
                for i in range(m):
                    d = cb_ring.distance(Point(xy[i]))
                    if d < reach:
                        q = np.array(cb_ring.interpolate(cb_ring.project(Point(xy[i]))).coords[0])
                        u = (q - xy[i]) / max(d, 1e-9)
                        jb = int(np.argmin(np.linalg.norm(W.cb_base_pts - q, axis=1)))
                        row = -B[i] * np.dot(nrm[i], u) + (W.samples['CB']['Bx'][jb] * u[0] + W.samples['CB']['By'][jb] * u[1])
                        cand[i].append((float(d), row, f'{nm}-CB', q))
            # rotated copies of both pads (for movable targets found by the ray) and their sample bases
            copies = {}
            for onm in ('OUT', 'IN'):
                for deg in (0, 90, -90):
                    O = W.samples[onm]
                    copies[(onm, deg)] = (rot(O['xy'], deg), rot(O['n'], deg), O['B'], cKDTree(rot(O['xy'], deg)))
            pads4p = prep(R['pads4']) if R is not None else None
            cb4p = prep(R['cb4']) if R is not None else None
            for i in range(m):
                # hold row: nearest movable target whose segment crosses no metal
                best = None
                for d, row, kind, q in sorted(cand[i], key=lambda t: t[0]):
                    u = (q - xy[i]) / max(d, 1e-9)
                    if metal_poly is not None:
                        a0 = xy[i] + 0.5e-3 * u; a1 = q - 0.5e-3 * u
                        if d > 1.2e-3 and metal_prep.intersects(LineString([a0, a1])):
                            continue
                    best = (d, row, kind, u); break
                if best is not None:
                    pairs.append((best[0], best[1], best[2], False))
                if R is None:
                    continue
                # push row: does the sample border a wide trench?  ray from the sample through the wide pixels to the metal across
                pix, half, nn = R['pix'], R['half'], R['n']
                ci = int((xy[i][0] + half) / pix); cj = int((xy[i][1] + half) / pix)
                w = 24
                i0_, i1_, j0_, j1_ = max(ci - w, 0), min(ci + w + 1, nn), max(cj - w, 0), min(cj + w + 1, nn)
                win = R['wide'][j0_:j1_, i0_:i1_]
                if not win[max(cj - 2 - j0_, 0):cj + 3 - j0_, max(ci - 2 - i0_, 0):ci + 3 - i0_].any():
                    continue                                                    # not bordering a wide trench
                ys, xs = np.nonzero(win)
                cen = np.array([(xs.mean() + i0_ + 0.5) * pix - half, (ys.mean() + j0_ + 0.5) * pix - half])
                u = cen - xy[i]
                if np.linalg.norm(u) < 1e-6:
                    continue
                u = u / np.linalg.norm(u)
                if abs(np.dot(nrm[i], u)) < 0.5:
                    continue                                                    # the wide trench lies beside the sample: no leverage here
                dn = min([best[0]] if best is not None else [np.inf] + ([static_b.distance(Point(xy[i]))] if static_b is not None else []))
                if dn < (self.a.gap_target - 1.0) * 1e-3:
                    continue                                                    # tight on another side (min-gap row active): this sample cannot move out
                # ray march to the metal across the wide trench
                hit = None
                for t in np.arange(1.0e-3, reach, 0.25e-3):
                    p = xy[i] + t * u
                    pi, pj = int((p[0] + half) / pix), int((p[1] + half) / pix)
                    if not (0 <= pi < nn and 0 <= pj < nn):
                        break
                    if R['metal'][pj, pi]:
                        hit = (t, p); break
                if hit is None or hit[0] < (self.a.gap_target + 1.0) * 1e-3:
                    continue
                d, q = hit
                qq = Point(q + 0.5e-3 * u)
                if pads4p.contains(qq):                                         # movable pad target: nearest sample of the pad copy containing q
                    bestc = None
                    for (onm, deg), (oxy, on, OB, tree) in copies.items():
                        g, j = tree.query(q)
                        if bestc is None or g < bestc[0]:
                            bestc = (g, onm, deg, j, oxy, on, OB)
                    g, onm, deg, j, oxy, on, OB = bestc
                    row = -B[i] * np.dot(nrm[i], u) + OB[j] * np.dot(on[j], u)
                    pairs.append((float(d), row, f'{nm}-{onm}{deg:+d}', True))
                elif cb4p.contains(qq) and 'CB' in W.samples:
                    jb = int(np.argmin(np.linalg.norm(W.cb_base_pts - q, axis=1)))
                    row = -B[i] * np.dot(nrm[i], u) + (W.samples['CB']['Bx'][jb] * u[0] + W.samples['CB']['By'][jb] * u[1])
                    pairs.append((float(d), row, f'{nm}-CB', True))
                else:                                                           # pedestal / ground: the pad alone moves
                    pairs.append((float(d), -B[i] * np.dot(nrm[i], u), f'{nm}-static', True))
        return pairs

    def trench_stats(self):
        """raster check (0.5 um) of the current mesh layout: trench area with an inscribed disk > 12 um / < 8 um, within the 1000 um chip."""
        from scipy import ndimage
        from shapely.geometry import box, Polygon
        from shapely.ops import unary_union
        from surrogate3d.mesh_v2 import rot4, HALF, ground_fill
        if SHARE_RASTER:
            R = self._metal_raster_shared()
            pix, dt = R['pix'], R['dt_trench']
            def opening_s(r):
                return ndimage.distance_transform_edt(~(dt > r)) <= r
            o8, o12 = opening_s(4.0 / (pix * 1e3)), opening_s(6.0 / (pix * 1e3))
            a = (pix * 1e3) ** 2
            trench = R['trench']
            return dict(trench_um2=float(trench.sum() * a), trench_wide_um2=float(o12.sum() * a), trench_narrow_um2=float((trench & ~o8).sum() * a))
        W = self.W; sp = W.spec
        chip = box(-HALF, -HALF, HALF, HALF)
        cb = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
        pod = getattr(self.jm, 'podium_flush', self.podium)
        pods = [MV._rot(pod, 90 * q, origin=(0, 0)).intersection(chip).buffer(0) for q in range(4)]
        tops = [rot4(W.cap['OUT']), rot4(W.cap['IN']), rot4(cb)] + pods
        gnd = self.jm.polys['gnd']; gnd4 = unary_union([MV._rot(gnd, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)
        pix = 0.5e-3; n = int(round(2 * HALF / pix))
        if USE_FAST_RASTER:
            M = FR.raster_polys(tops + [gnd4], n, HALF, pix)
        else:
            from matplotlib.path import Path
            M = np.zeros((n, n), bool); xs = (np.arange(n) + 0.5) * pix - HALF
            X, Y = np.meshgrid(xs, xs); pts = np.column_stack([X.ravel(), Y.ravel()])
            for p in tops + [gnd4]:
                for g in (p.geoms if hasattr(p, 'geoms') else [p]):
                    if g.is_empty or g.geom_type != 'Polygon':
                        continue
                    m = Path(np.asarray(g.exterior.coords)).contains_points(pts)
                    for h in g.interiors:
                        m &= ~Path(np.asarray(h.coords)).contains_points(pts)
                    M |= m.reshape(n, n)
        trench = ~M
        def opening(mask, r):
            er = ndimage.distance_transform_edt(mask) > r
            return ndimage.distance_transform_edt(~er) <= r
        o8, o12 = opening(trench, 4.0 / (pix * 1e3)), opening(trench, 6.0 / (pix * 1e3))
        a = (pix * 1e3) ** 2
        return dict(trench_um2=float(trench.sum() * a), trench_wide_um2=float(o12.sum() * a), trench_narrow_um2=float((trench & ~o8).sum() * a))

    def gap_stats(self):
        pairs = self.gap_pairs()
        g = np.array([p[0] for p in pairs]) * 1e3 if pairs else np.zeros(0)
        npush = sum(1 for p in pairs if p[3])
        tgt = self.a.gap_target
        return dict(gap_max_um=float(g.max()) if len(g) else 0.0, gap_n_over12=npush, gap_frac_over12=float(npush / max(len(g), 1)), n_pairs=len(g))

    def gap_bound(self):
        """current upper bound (mm): fixed schedule lowered by --gap-rate after every ACCEPTED iteration (persisted in gap_bound.json)."""
        if not hasattr(self, '_gap_bound'):
            f = os.path.join(self.outdir, 'gap_bound.json')
            self._gap_bound = float(json.load(open(f))['bound_um']) * 1e-3 if os.path.exists(f) else self.a.gap_max_start * 1e-3
        return self._gap_bound

    def floor_rows_a(self, v, ga, dphi_pred):
        super().floor_rows_a(v, ga, dphi_pred)
        W = self.W
        pairs = self.gap_pairs()
        gmax = self.gap_bound()
        rows, rhs = [], []
        rate = self.a.gap_rate * 1e-3
        base = self.W.extra_rows
        hold_rows, hold_rhs = [], []
        for gi, row, kind, push in pairs:
            if (not push) and gmax - getattr(self, 'HOLD_BAND', 2e-3) < gi <= gmax + 2e-3:   # hold: a compliant gap may not open beyond the bound
                hold_rows.append(row); hold_rhs.append(max(gmax - gi, -rate))   # (an opened one closes at most `rate` per iteration)
        pushes = sorted([p for p in pairs if p[3]], key=lambda p: -p[0])   # widest trenches first

        def _set(rows_, rhs_):
            if base is not None:
                G0, h0 = base
                rows_ = list(np.atleast_2d(G0)) + list(rows_)
                rhs_ = list(np.atleast_1d(h0)) + list(rhs_)
            self.W.extra_rows = (np.array(rows_), np.array(rhs_)) if len(rows_) else None

        # wedge diagonals y = +/-x are interior cuts of the C4 tiling: a pad may not come closer than half a trench (5.12 um) to them
        # (a pad crossing a diagonal double-covers its own rotated image and breaks the BEM mesh)
        for nm in ('OUT', 'IN'):
            S = W.samples[nm]; xy, nrm, B = S['xy'], S['n'], S['B']
            for sgn in (1.0, -1.0):
                nd = np.array([-sgn, 1.0]) / np.sqrt(2.0)                      # unit normal of the line y = sgn * x
                dist = xy @ nd                                                 # signed distance (the wedge x > |y| lies on one side)
                side = np.sign(np.median(dist)) or 1.0
                d = side * dist
                for i in np.nonzero(d < 10e-3)[0]:
                    u = -side * nd                                              # direction from the sample toward the diagonal
                    if np.dot(nrm[i], u) > 0.2:
                        hold_rows.append(B[i] * np.dot(nrm[i], u)); hold_rhs.append(max(float(d[i]) - 5.12e-3, 0.0))
        # greedy: add the push rows one by one, keeping a row only if the rows alone force a move <= 1.5 um at every knot
        rows, rhs = list(hold_rows), list(hold_rhs)
        _set(rows, rhs)
        x0 = None
        try:
            x0 = self.W.project(np.zeros(self.W.n_par))
            base_move = float(np.abs(x0).max())
        except Exception:
            base_move = 0.0

        def _verified(x):                                                # FAST_GREEDY: only a feasible (converged) point may skip probes
            if x is None:
                return None
            pr = self.W.projector
            v = 0.0
            if len(pr.h):                                                # violation as a knot-space distance (rows carry mixed units)
                nr = np.linalg.norm(pr.G, axis=1); ok_ = nr > 0
                v = float(((pr.G[ok_] @ x - pr.h[ok_]) / nr[ok_]).max()) if ok_.any() else 0.0
            v = max(v, float((pr.lo - x).max()), float((x - pr.hi).max()))
            return x if v <= 1e-5 else None
        x0 = _verified(x0) if FAST_GREEDY else x0
        limit = base_move + 1.0e-3                                       # a push may add at most 1 um of forced knot move
        n_push, n_dropped, n_skip = 0, 0, 0
        for gi, row, kind, _ in pushes:
            if FAST_GREEDY and x0 is not None and float(np.dot(row, x0)) <= -rate - 1e-12:
                rows.append(row); rhs.append(-rate); n_push += 1; n_skip += 1   # the minimum-norm point already satisfies the row:
                continue                                                         # the projection of 0 is unchanged (<= limit), no probe
            _set(rows + [row], rhs + [-rate])
            try:
                a0 = self.W.project(np.zeros(self.W.n_par))
                ok = np.abs(a0).max() <= limit
            except Exception:
                ok = False
            if ok:
                rows.append(row); rhs.append(-rate); n_push += 1
                x0 = _verified(a0) if FAST_GREEDY else a0
            else:
                n_dropped += 1
        self.greedy_info = dict(n_push=n_push, n_dropped=n_dropped, n_probe_skipped=n_skip)
        _set(rows, rhs)
        if n_dropped:
            self._log(f'    [gap rows] {n_dropped} push rows dropped (forced knot move would exceed {limit*1e3:.2f} um; hold rows alone {base_move*1e3:.2f} um)')
        g = np.array([p[0] for p in pairs]) if pairs else np.zeros(1)
        n_over = int((g > gmax + 1e-6).sum())
        self.gap_info = dict(gmax_um=gmax * 1e3, n_gap_rows=len(rows), n_push=n_push)
        self._log(f'    [gap rows] bound {gmax*1e3:.2f} um: {n_push} samples on a wide trench (pushed {rate*1e3:.2f} um), {n_over} hold pairs above the bound (largest {g.max()*1e3:.2f} um), {len(rows)} rows')

    def row_from(self, it, mode, v, **kw):
        row = super().row_from(it, mode, v, **kw)
        try:
            st = self.gap_stats()
        except Exception:
            st = {}
        row.update(st)
        row.update(getattr(self, 'gap_info', {}))
        row['podium_fill_um2'] = float(getattr(self.jm, 'podium_fill_um2', np.nan))
        try:
            row.update(self.trench_stats())
        except Exception as ex:
            self._log(f'    [trench stats failed: {str(ex)[:80]}]')
        if kw.get('accepted') and it >= 0:                                     # lower the bound only after an accepted iteration
            self._gap_bound = max(self.a.gap_target * 1e-3, self.gap_bound() - self.a.gap_rate * 1e-3)
        json.dump(dict(bound_um=self.gap_bound() * 1e3, it=it), open(os.path.join(self.outdir, 'gap_bound.json'), 'w'))
        self._log(f"    [gaps] largest hold gap {st.get('gap_max_um', float('nan')):.2f} um, {st.get('gap_n_over12', 0)} of {st.get('n_pairs', 0)} outline samples on a trench wider than {self.a.gap_target:.0f} um, pedestal fill {row['podium_fill_um2']:.0f} um2; "
                  f"trench > 12 um {row.get('trench_wide_um2', float('nan')):.0f} um2 of {row.get('trench_um2', float('nan')):.0f} (< 8 um {row.get('trench_narrow_um2', float('nan')):.0f})")
        return row


def main():
    import argparse, textwrap
    src = open(os.path.join(HERE, 'anh_driver.py')).read()
    body = src[src.index('def main():'):src.index('    a = ap.parse_args()')]
    ap = argparse.ArgumentParser()
    exec(textwrap.dedent(body.split('ap = argparse.ArgumentParser()\n', 1)[1]), dict(argparse=argparse, ap=ap))
    ap.add_argument('--gap-target', type=float, default=12.0, help='upper bound of the pad gaps at the end (um)')
    ap.add_argument('--gap-rate', type=float, default=0.5, help='decrease of the gap bound per iteration (um)')
    ap.add_argument('--gap-max-start', type=float, default=36.0, help='initial bound (um)')
    ap.add_argument('--gap-reach', type=float, default=36.0, help='pairs closer than this get rows (um); beyond it the ground fill sits between')
    a = ap.parse_args()
    AD.Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'
    AD.Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'
    AD.Campaign.CURV = not a.no_curv_row
    KR3Campaign(a).run()


if __name__ == '__main__':
    main()
