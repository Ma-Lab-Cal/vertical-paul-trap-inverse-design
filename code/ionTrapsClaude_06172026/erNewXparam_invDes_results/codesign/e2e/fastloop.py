"""fastloop.py -- exact accelerations of the non-physics part of a co-design iteration (2026-10-05, E2E8), after the surrogate agent's
ionTrapsSurrogate/HANDOFF_FAST_LOOP_2026-10-05.md.  Every item sits behind a module flag with the old path intact; apply() installs
the enabled ones at RUNTIME (no file of ionTrapsSurrogate / ionTrapsDC is modified).  Only items that do not change what is enforced
are adopted (exact, or exact up to the OSQP tolerance); the [semantic change] items of the hand-off (exact capsule, slack QP, per-sample
medial-axis gap test) are not.

  FAST_SPLINE   (R1)  invdes_tools._periodic_cubic_eval_matrix: all cardinal columns in ONE CubicSpline solve (bit-identical; checked
                      at install time on random knots, else not installed).  Patched where the name is bound: invdes_tools,
                      constraint_tools (SurfaceSampler: RF wall rows / retraction / cone / dmin), co_geom, bem_engine.
  (R3a, "never set up OSQP with q = 0": NOT adopted.  Measured on the E2E7 replay: the 15 setups cost 0.08 s of 7.9 s (the time is the
                      OSQP iterations of the projection of 0, which hit max_iter regardless of the setup q), DC-step projection 0.63 ->
                      0.61 s; and the patch warm-started the first solve after a setup, which the original does not -> on E2E7 it 92
                      it turned a correct 0.30 um DC step into an infeasible 2.5 um one.)
  PROJ_GUARD          FastWedge.project for a != 0 (the DC step): the driver's solve is compared with a fresh OSQP solve (and, if neither
                      is feasible to GUARD_TOL, an eps 1e-10 / 2e5-iteration one); the feasible candidate closest to a is returned (the
                      projection IS the closest feasible point); none feasible (rows in conflict) -> the least-violating
                      candidate (never worse than the old behaviour, which took the driver's point); every intervention logged.  Violations
                      are measured as distances in knot space, (G_i x - h_i) / |G_i| (rows have mixed units).  Pre-existing
                      bug: OSQP at max_iter (eps 1e-8) can return a point violating the rows by O(1) -- E2E7 had 5 of 93 DC steps at
                      the 2.5 um trust bound with a negative predicted gain (rows ignored).  Changes a step ONLY where the old path
                      returned an infeasible (= wrong) projection; the projection itself is unique.
  FAST_GREEDY   (R3b) kr3_driver greedy push loop: a candidate row the current minimum-norm point already satisfies cannot change the
                      projection of 0 -> accepted without a probe (decision identical); used only while that point is VERIFIED
                      feasible for the current rows (an unconverged OSQP point is never trusted).  Flag lives in kr3_driver.
  FAST_SANITIZE       anh_driver.sanitize_ground: the kept DC panels keep their Phi rows (phi_at is per vertex), only the new floor
                      panels are evaluated (bit-identical; ~1.4 s whenever a ground island exists).
  FAST_RASTER   (R4a) kr3_driver: one metal raster per geometry key shared by gap_pairs and trench_stats, one distance transform of
                      the trench shared by the openings (identical masks).  Flag lives in kr3_driver (SHARE_RASTER).
  (R8, leggauss cache, is in torchphys/gate.py: _leggauss.)
validate(): bit-identity of the patched spline matrices on given control points; used by the replay A/B harness."""
import os, sys, time
import numpy as np

FAST_SPLINE = True
PROJ_GUARD = True
GUARD_TOL = 1e-4                # mm (100 nm) in knot space.  History: raw residual 1e-4 -> false alarm on a V/m head row (E2E8 it 52);
                                # 10 nm -> false alarm on an 11.5 nm clip residual (it ~62); the bad E2E7 it-92 point is 190 nm out / 9 um off
LOG_FILE = None                 # driver log the guard events are appended to
STATS = dict(guard_checked=0, guard_fixed=0, guard_zeroed=0)   # guard_zeroed = no feasible candidate (least-violating used)
FAST_GREEDY = True
FAST_SANITIZE = True
FAST_RASTER = True
_installed = {}


# ---------------------------------------------------------------- R1
def periodic_cubic_eval_matrix(t_knots, t_query):
    """W (len(t_query) x len(t_knots)): periodic cubic spline through cardinal data, all columns in one solve."""
    from scipy.interpolate import CubicSpline
    n = len(t_knots)
    tk = np.concatenate([t_knots, [t_knots[0] + 1.0]])
    V = np.vstack([np.eye(n), np.eye(n)[:1]])                      # cardinal data, periodic (V[0] == V[-1])
    return CubicSpline(tk, V, bc_type='periodic')(np.mod(t_query, 1.0))


def _spline_selftest(old, trials=6, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        n = int(rng.integers(20, 120))
        tk = np.sort(rng.random(n)); tk = (tk - tk[0]) / (tk[-1] + rng.random() * 0.05 + 1e-3)
        tq = rng.random(int(rng.integers(50, 400))) * 1.3 - 0.1
        if not np.array_equal(old(tk, tq), periodic_cubic_eval_matrix(tk, tq)):
            return False
    return True


def _install_spline(log):
    import invdes_tools as IT
    old = IT._periodic_cubic_eval_matrix
    if getattr(old, '_fastloop', False):
        return
    if not _spline_selftest(old):
        log('[fastloop] R1 spline matrix NOT installed: not bit-identical on the self-test')
        return
    periodic_cubic_eval_matrix._fastloop = True
    _installed['spline_old'] = old
    hit = []
    for name in ('invdes_tools', 'constraint_tools', 'co_geom', 'bem_engine'):
        m = sys.modules.get(name)
        if m is not None and getattr(m, '_periodic_cubic_eval_matrix', None) is old:
            m._periodic_cubic_eval_matrix = periodic_cubic_eval_matrix
            hit.append(name)
    _installed['spline'] = hit
    log(f'[fastloop] R1 spline matrix (one CubicSpline solve, bit-identical on the self-test) patched in {hit}')


# ---------------------------------------------------------------- projection guard (DC step)
def _glog(msg):
    print(msg, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, 'a') as f:
            f.write(msg + '\n')


def viol_mm(G, h, lo, hi, x):
    """largest constraint violation as a DISTANCE in knot space (mm): rows carry mixed units (mm gap rows, V/m head rows, MHz^2
    zigzag rows, coefficient floor rows), so a raw residual is meaningless across rows -- (G_i x - h_i) / |G_i|."""
    v = 0.0
    if len(h):
        nr = np.linalg.norm(G, axis=1)
        ok = nr > 0
        if ok.any():
            v = float(((G[ok] @ x - h[ok]) / nr[ok]).max())
    return max(v, float((lo - x).max()), float((x - hi).max()))


def _viol(P, x):
    return viol_mm(P.G, P.h, P.lo, P.hi, x)


def _install_guard(log):
    from surrogate3d import fastgeo as FG
    if getattr(FG.FastWedge.project, '_fastloop', False):
        return
    orig = FG.FastWedge.project

    def project(self, a):
        a = np.asarray(a, float)
        x = orig(self, a)
        if not np.any(a != 0.0):
            return x                                                   # forced-move probes: untouched (their semantics include failures)
        STATS['guard_checked'] += 1
        P = self.projector
        # the projection is the feasible point CLOSEST to a: always compare the driver's (possibly warm-started) solve with a fresh one
        cands = [('driver', x, _viol(P, x))]
        for lab, kw in (('fresh OSQP', {}), ('fresh OSQP eps 1e-10, 2e5 its', dict(eps=1e-10, max_iter=200000))):
            Q = FG.Projector(P.G_geo, P.h_geo, (P.lo, P.hi), **kw)
            if P.Ge is not None:
                Q.update_extra_rows(P.Ge, P.he)
            x2 = Q.project(a)
            cands.append((lab, x2, _viol(Q, x2)))
            if any(c[2] <= GUARD_TOL for c in cands):
                break                                                  # the tight re-solve only when nothing feasible yet
        feas = [c for c in cands if c[2] <= GUARD_TOL]
        if not feas:                                                   # rows in conflict (empty set): the least-violating candidate --
            STATS['guard_zeroed'] += 1                                 # never worse than the driver's own answer (the old behaviour)
            best = min(cands, key=lambda c: c[2])
            _glog(f'    [proj guard] no candidate within {GUARD_TOL*1e6:.0f} nm of feasibility (rows in conflict?): violations ' +
                  ', '.join(f'{c[0]} {c[2]*1e6:.1f} nm' for c in cands) + f' -> {best[0]} (|x| {np.abs(best[1]).max()*1e3:.2f} um)')
            return best[1]
        best = min(feas, key=lambda c: float(np.linalg.norm(c[1] - a)))
        if best[0] != 'driver' and np.abs(best[1] - x).max() > 1e-6:          # differs from the driver's answer by > 1 nm
            STATS['guard_fixed'] += 1
            _glog(f"    [proj guard] DC-step projection replaced: driver |x| {np.abs(x).max()*1e3:.2f} um (violation {cands[0][2]*1e6:.1f} nm, "
                  f"|x-a| {np.linalg.norm(x-a)*1e3:.3f} um) -> {best[0]} |x| {np.abs(best[1]).max()*1e3:.2f} um (violation {best[2]*1e6:.2f} nm, "
                  f"|x-a| {np.linalg.norm(best[1]-a)*1e3:.3f} um)")
        return best[1]
    project._fastloop = True
    FG.FastWedge.project = project
    _installed['guard_orig'] = orig
    log(f'[fastloop] projection guard: DC step = closest feasible point (to {GUARD_TOL*1e6:g} nm in knot space) of the driver / fresh / tight OSQP solves, else the least-violating one')


# ---------------------------------------------------------------- sanitize_ground (exact Phi reuse)
def _install_sanitize(log):
    import anh_driver as AD
    if getattr(AD.sanitize_ground, '_fastloop', False):
        return
    orig = AD.sanitize_ground

    def sanitize_ground(jm, W, h):
        from shapely.geometry import Point
        from shapely.prepared import prep
        from shapely.ops import unary_union
        gnd = jm.polys['gnd']
        parts = list(gnd.geoms) if hasattr(gnd, 'geoms') else [gnd]
        small = [g for g in parts if g.area < AD.GND_ISLAND_MIN]
        if not small:
            return jm, 0
        n_dc0 = len(jm.dc_idx)
        Phi0 = getattr(W, 'Phi', None)
        if Phi0 is None or Phi0.shape[0] != 3 * n_dc0 or not np.array_equal(np.asarray(W.tris0), jm.tris[:n_dc0]):
            return orig(jm, W, h)                                      # layout not the JointMeshV2 one: original path
        T, tag = jm.tris, jm.tag
        keep = np.ones(n_dc0, bool)
        idx = np.nonzero((tag[:n_dc0] == 'GND_top') | (tag[:n_dc0] == 'GND_wall'))[0]
        cen = T[idx].mean(1)
        for g in small:
            gp = prep(g.buffer(3e-4))
            drop = np.array([gp.contains(Point(c[0], c[1])) for c in cen])
            keep[idx[drop]] = False
        new_floor = np.concatenate([AD.MV.graded_mesh(g, 1.2 * h, 0.0) for g in small])
        new_floor = new_floor[AD.G._nondegenerate(new_floor)]
        fam_gnd = AD.MV.FAMILIES.index('GND')
        tris = np.concatenate([T[:n_dc0][keep], new_floor, T[n_dc0:]])
        family = np.concatenate([jm.family[:n_dc0][keep], np.full(len(new_floor), fam_gnd), jm.family[n_dc0:]])
        copy = np.concatenate([jm.copy[:n_dc0][keep], np.zeros(len(new_floor), int), jm.copy[n_dc0:]])
        tagn = np.concatenate([tag[:n_dc0][keep], np.array(['FLOOR'] * len(new_floor)), tag[n_dc0:]]).astype(str)
        n_dc = int(keep.sum()) + len(new_floor)
        jm.tris, jm.family, jm.copy, jm.tag, jm.N = tris, family, copy, tagn, len(tris)
        jm.dc_idx, jm.tow_idx = np.arange(n_dc), np.arange(n_dc, jm.N)
        jm.counts = {k: int((jm.tag == k).sum()) for k in np.unique(jm.tag)}
        jm.counts.update(dc=n_dc, tower=jm.N - n_dc)
        Vf = new_floor.reshape(-1, 3)
        Phi2 = W.phi_at(Vf[:, :2], np.array(['FLOOR'] * len(Vf)))      # only the new floor panels' vertices
        Phif = np.zeros((len(Vf), 3, W.n_par))
        Phif[:, :2, :] = Phi2
        Phik = Phi0.reshape(n_dc0, 3, 3, W.n_par)[keep].reshape(-1, 3, W.n_par)
        W.Phi, W.movable, W.tris0, W.N = np.concatenate([Phik, Phif]), np.ones(n_dc, bool), tris[:n_dc], n_dc
        jm.polys['gnd'] = unary_union([g for g in parts if g.area >= AD.GND_ISLAND_MIN])
        jm.n_islands = len(small)
        return jm, len(small)
    sanitize_ground._fastloop = True
    _installed['sanitize_orig'] = orig
    AD.sanitize_ground = sanitize_ground
    log('[fastloop] sanitize_ground: kept panels keep their Phi rows (phi_at only on the new floor panels)')


def apply(log=print):
    """Install the enabled items (idempotent).  Call after the drivers are imported."""
    if FAST_SPLINE:
        _install_spline(log)
    if PROJ_GUARD:
        _install_guard(log)
    if FAST_SANITIZE:
        _install_sanitize(log)
    import kr3_driver as K3
    K3.FAST_GREEDY = bool(FAST_GREEDY)
    K3.SHARE_RASTER = bool(FAST_RASTER)
    log(f'[fastloop] kr3_driver: FAST_GREEDY {K3.FAST_GREEDY}, SHARE_RASTER {K3.SHARE_RASTER}')
