"""elastic_proj.py (2026-10-15) -- the DC-step projection when the rows are jointly infeasible.

Finding (E2E15R it 29 on, E2E15 it 42 on): once the other modules' forcing rows (KR3 gap / pad-width / floor rows) conflict with the
wedge's geometric rows, surrogate3d.fastgeo.Projector.project has no feasible point: OSQP stops on primal infeasibility, the cyclic
clean-up then projects onto each violated row in turn for 100 sweeps (each row touches a few neighbouring knots, so on conflicting rows the
sweeps walk the knots in local bumps) and the result is clipped to the trust box.  fastloop's guard can only pick the least-violating of
such answers.  Every DC step then sat on the 2.5-um trust box with 5-47 % of its outline motion at wavelengths < 80 um (1-2 % before):
the pads rippled (40-50 um period), the ripples made notches the closure has to fill (E2E15R fab_open 340 -> 1016 um2, OUT roughness 6x).

Fix (runtime wrapper, used by e2e15_driver; nothing in ionTrapsSurrogate or the frozen baseline is edited): when the guarded projection
of a non-zero step still violates a row by more than fastloop.GUARD_TOL, the step is replaced by the ELASTIC projection
    min_x  1/2 |x - a|^2 + RHO * sum_i s_i    s.t.  g_i . x - c_i <= s_i,  s_i >= 0,  lo <= x <= hi
(rows normalised to knot-space distances g_i = G_i / |G_i|, c_i = h_i / |G_i|, everything in um): strictly convex, so ONE answer that moves
continuously with a; it equals the projection whenever the rows are feasible (exact penalty, RHO >> the multipliers ~ |x - a|), and
otherwise violates as few rows by as little as possible (L1) at the point closest to the intended step.  Forced-move probes (a = 0) are
left to the original code (their callers measure the conflict with them).
usage:  import elastic_proj as EP; EP.install(log)   after fastloop.apply();   python3 elastic_proj.py  -> self-test"""
import numpy as np

RHO = 100.0                     # per um of violation, in units of the um^2 distance term (multipliers are ~ |x - a| ~ 1-10 um)
EPS = 1e-9
STATS = dict(calls=0, used=0)


def elastic_project(G, h, lo, hi, a, rho=RHO):
    """x (mm) = argmin 1/2 |x - a|^2 + rho sum max(0, g_i x - c_i) over lo <= x <= hi (all in um internally); returns (x, info)."""
    import osqp
    import scipy.sparse as sps
    G = np.atleast_2d(np.asarray(G, float))
    h = np.asarray(h, float).ravel()
    n = len(a)
    nr = np.linalg.norm(G, axis=1) if len(h) else np.zeros(0)
    ok = nr > 0
    g = G[ok] / nr[ok, None]
    c = h[ok] / nr[ok] * 1e3
    m = len(c)
    au, lou, hiu = np.asarray(a, float) * 1e3, np.asarray(lo, float) * 1e3, np.asarray(hi, float) * 1e3
    P = sps.block_diag([sps.identity(n), sps.csc_matrix((m, m))], format='csc')
    q = np.concatenate([-au, np.full(m, rho)])
    A = sps.vstack([sps.hstack([sps.csc_matrix(g), -sps.identity(m)]),
                    sps.hstack([sps.identity(n), sps.csc_matrix((n, m))]),
                    sps.hstack([sps.csc_matrix((m, n)), sps.identity(m)])], format='csc')
    l = np.concatenate([np.full(m, -np.inf), lou, np.zeros(m)])
    u = np.concatenate([c, hiu, np.full(m, np.inf)])
    prob = osqp.OSQP()
    prob.setup(P=P, q=q, A=A, l=l, u=u, verbose=False, eps_abs=EPS, eps_rel=EPS, max_iter=200000, polish=True)
    res = prob.solve()
    z = np.asarray(res.x, float)
    if not np.all(np.isfinite(z)):
        raise RuntimeError(f'elastic projection failed: {res.info.status}')
    x = np.clip(z[:n], lou, hiu)
    r = g @ x - c if m else np.zeros(0)
    info = dict(status=res.info.status, n_viol=int((r > 1e-3).sum()), viol_max_um=float(r.max()) if m else 0.0,
                viol_sum_um=float(np.maximum(r, 0).sum()), dist_um=float(np.linalg.norm(x - au)))
    return x * 1e-3, info


def install(log=print, rho=RHO):
    """wrap surrogate3d.fastgeo.FastWedge.project OUTSIDE fastloop's guard: an infeasible non-zero step -> elastic.  If the guard is not
    installed yet (e2e15_driver installs this before e2e8_driver calls fastloop.apply), fastloop._install_guard is hooked so the elastic
    wrapper goes on top of the guard the moment it is installed (else the guard, wrapped around it, could prefer an infeasible OSQP answer
    with a smaller largest violation)."""
    from surrogate3d import fastgeo as FG
    import fastloop as FL
    if getattr(FG.FastWedge.project, '_elastic', False):
        return
    if FL.PROJ_GUARD and not getattr(FG.FastWedge.project, '_fastloop', False):
        g0 = FL._install_guard
        if getattr(g0, '_elastic_hook', False):
            return

        def hook(lg):
            g0(lg)
            _wrap(log, rho)
        hook._elastic_hook = True
        FL._install_guard = hook
        log(f'[elastic proj] armed: wraps the fastloop projection guard when fastloop installs it (rho {rho:g} per um)')
        return
    _wrap(log, rho)


def _wrap(log, rho):
    from surrogate3d import fastgeo as FG
    import fastloop as FL
    if getattr(FG.FastWedge.project, '_elastic', False):
        return
    prev = FG.FastWedge.project

    def project(self, a):
        a = np.asarray(a, float)
        x = prev(self, a)
        if not np.any(a != 0.0):
            return x
        STATS['calls'] += 1
        P = self.projector
        v = FL._viol(P, x)
        if v <= FL.GUARD_TOL:
            return x
        try:
            xe, info = elastic_project(P.G, P.h, P.lo, P.hi, a, rho=rho)
        except Exception as ex:
            FL._glog(f'    [elastic proj] failed ({str(ex)[:100]}): keeping the guarded answer')
            return x
        STATS['used'] += 1
        ve = FL._viol(P, xe)
        FL._glog(f'    [elastic proj] rows in conflict: guarded answer |x| {np.abs(x).max() * 1e3:.2f} um, violation {v * 1e3:.2f} um, '
                 f'|x-a| {np.linalg.norm(x - a) * 1e3:.2f} um -> elastic |x| {np.abs(xe).max() * 1e3:.2f} um, {info["n_viol"]} rows violated '
                 f'(max {ve * 1e3:.2f} um, sum {info["viol_sum_um"]:.2f} um), |x-a| {info["dist_um"]:.2f} um [{info["status"]}]')
        return xe
    project._elastic = True
    project._fastloop = getattr(prev, '_fastloop', False)
    FG.FastWedge.project = project
    log(f'[elastic proj] infeasible DC-step projections -> elastic L1 projection (rho {rho:g} per um), feasible ones unchanged; '
        f'wrapping {"the fastloop guard" if project._fastloop else "the bare projection"}')


if __name__ == '__main__':                                                 # self-test on a saved wedge
    import os, sys
    CO = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign'
    for p in (CO + '/e2e/kerr/drc15', CO + '/e2e/kerr', CO + '/e2e', CO + '/anh_run', CO + '/pkg', '/home/openam/Desktop/Nate/ionTrapsSurrogate'):
        sys.path.insert(0, p)
    import e2e7_certify as C7
    from surrogate3d.invdes_api import FastWedge
    from surrogate3d import fastgeo as FG
    run, it = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ('E2E15R', 29)
    phi, spec, pod = C7.EB.load_state(os.path.join(CO, 'runs_anh', run), it)
    W = FastWedge(pod, spec, h_pad=0.006)
    P0 = W.projector
    lo, hi = np.maximum(P0.lo, -2.5e-3), np.minimum(P0.hi, 2.5e-3)
    rng = np.random.default_rng(1)
    n = W.n_par

    def hf(x):
        out = []
        for nm in ('OUT', 'IN'):
            S = W.samples[nm]
            dn = np.asarray(S['B'], float) @ x * 1e3
            F = np.abs(np.fft.rfft(dn)) ** 2
            L = W.cap[nm].length * 1e3
            k = np.arange(len(F))
            lam = np.where(k > 0, L / np.maximum(k, 1), np.inf)
            out.append(f'{nm} rms {np.sqrt((dn ** 2).mean()):.2f} um, <80 um {F[lam < 80].sum() / max(F.sum(), 1e-30) * 100:.1f} %')
        return ', '.join(out)

    # 1) feasible case: a smooth random step, geometric rows only -> the elastic answer must equal the projection
    a = rng.normal(size=n) * 1.5e-3
    Q = FG.Projector(P0.G_geo, P0.h_geo, (lo, hi))
    x0 = Q.project(a)
    xe, info = elastic_project(Q.G, Q.h, lo, hi, a)
    print(f'feasible: viol proj {FG.Projector.__name__} {max(0, (Q.G @ x0 - Q.h).max()) * 1e6:.1f} nm, |x_elastic - x_proj| '
          f'{np.abs(xe - x0).max() * 1e6:.2f} nm, elastic {info}')
    # 2) infeasible: forcing rows that push 12 OUT samples outward by 4 um (beyond the 2.5-um box) -> conflict with the box + geo rows
    S = W.samples['OUT']
    B = np.asarray(S['B'], float)
    idx = rng.choice(len(B), 12, replace=False)
    Gf, hf_ = -B[idx], np.full(12, -4e-3)
    Q.update_extra_rows(Gf, hf_)
    for lab, a in (('a = small step', rng.normal(size=n) * 0.3e-3), ('a = 0 + tiny', np.full(n, 1e-9))):
        x0 = Q.project(a)
        xe, info = elastic_project(Q.G, Q.h, lo, hi, a)
        v0 = ((Q.G @ x0 - Q.h) / np.linalg.norm(Q.G, axis=1)).max() * 1e3
        print(f'infeasible ({lab}): original |x| {np.abs(x0).max() * 1e3:.2f} um, max violation {v0:.2f} um; {hf(x0)}')
        print(f'                    elastic  |x| {np.abs(xe).max() * 1e3:.2f} um, max violation {info["viol_max_um"]:.2f} um, '
              f'{info["n_viol"]} rows, |x-a| {info["dist_um"]:.2f} um; {hf(xe)}')
