"""DC pad inverse design — orchestrator (plan of record: DC_INVERSE_PLAN.md).

Fixed-master-mesh patch model: the gapless plane means shapes only change the
Dirichlet data pattern, so the BEM system is assembled/factorized ONCE and the
whole shape loop is differentiable tensor contractions + a tiny exact QP.

Pipeline per iteration:
  splines -> soft coverage X_p[r][j] = chi_p(R^r y_j) on plane panels
          -> D(theta) = normalized harmonic coefficients per unit electrode volt
          -> a* = exact box-QP (deterministic global optimum)
          -> J = [d_t(a*) - lam*sum_punish d_j(a*)^2]/d_ref - shape penalties
          -> envelope-theorem gradient (a* fixed) via torch autograd -> Adam.

Objective scaling: lam = kappa/d_ref with d_ref = max_a |d_t| over the voltage
box at iteration 0.  At full drive the penalty/reward ratio is kappa*anh^2
(anh = sqrt(sum_S d_j^2)/d_t), so kappa sets the anharmonicity level at which
the penalty bites: kappa=1e4 -> ~1e-2, kappa=1e6 -> ~1e-3.

Run: /home/openam/anaconda3/envs/comsolEnv/bin/python dc_inverse_design.py
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import dc_harmonics as H
import dc_shapes as S
import dc_bias_opt as B
import dc_patch_model as P

HERE = os.path.dirname(os.path.abspath(__file__))
DT = torch.float64
torch.set_default_dtype(DT)

X0 = np.array([0.0, 0.0, 0.180])   # atom location (RF null of record), mm
R0 = 1e-3                          # harmonic length scale: 1 um in mm
LMAX_PUNISH = 6
LMAX_REPORT = 8
TARGET_LM = (2, 2)                 # c22 (cos 2phi)
VMAX = 10.0
PAD_NAMES = ['OUT', 'IN']          # reps E01 (outer), E02 (inner)
PAD_ISLANDS = ['E01', 'E02']


def load_initial_splines(n_cp=12):
    polys = S.load_pad_polygons(kind='full')
    return [S.fit_polygon(polys[isl], n_cp=n_cp) for isl in PAD_ISLANDS]


def coverage_tensors(splines, cover_pts, is_plane, tau):
    """X (n_pads, 4, N) torch: chi_p(R^r y_j); zero on blade panels.

    cover_pts = dc_patch_model.coverage_points(mesh) (4, N, 3) — the
    convention hinge; only plane rows are evaluated.
    """
    n = cover_pts.shape[1]
    X = torch.zeros(len(splines), 4, n)
    mask = torch.as_tensor(is_plane)
    for r in range(4):
        pr = cover_pts[r][mask, :2]
        for p, sp in enumerate(splines):
            X[p, r, mask] = sp.coverage(pr, tau)
    return X


_MW_W = {}   # dense eval-matrix cache for the min-width penalty


def min_width_penalty(spline, w_min, n_dense=2048, arc_gap=8, detect=1.5):
    """Fab constraint: no metal feature of this pad narrower than w_min (mm).

    Detection on a dense polyline: candidate pairs are points closer than
    detect*w_min in space but more than arc_gap points apart along the curve,
    whose MIDPOINT lies deeper inside the polygon than 0.2 x the pair
    distance (the depth gate SCALES WITH D: a genuine neck has midpoint depth
    ~D/2 at every scale, so the thinnest violations cannot escape detection,
    while shallow along-boundary sagitta pairs are dropped).  Penalty =
    sum relu(w_min - D)^2 over confirmed pairs; differentiable through the
    pair distances.
    """
    n_cp = spline.cp.shape[0]
    key = (n_cp, n_dense)
    if key not in _MW_W:
        _MW_W[key] = torch.as_tensor(S.eval_matrix(n_cp, n_dense))
    Pl = _MW_W[key] @ spline.cp                      # (n_dense, 2)
    D = torch.cdist(Pl, Pl)
    with torch.no_grad():
        idx = torch.arange(n_dense)
        sep = (idx[None, :] - idx[:, None]) % n_dense
        arc = torch.minimum(sep, n_dense - sep)
        cand = (D < detect * w_min) & (arc > arc_gap)
        cand = torch.triu(cand, diagonal=1)
        ij = cand.nonzero()
        if len(ij):
            # genuine cross-feature pairs have midpoint depth ~ D/2;
            # along-boundary sagitta pairs are far shallower than 0.2*D
            mids = 0.5 * (Pl[ij[:, 0]] + Pl[ij[:, 1]]).detach()
            deep = (spline.signed_distance(mids) <
                    -0.2 * D[ij[:, 0], ij[:, 1]].detach())
            ij = ij[deep]
    if len(ij) == 0:
        return Pl.new_zeros(())
    viol = torch.relu(w_min - D[ij[:, 0], ij[:, 1]])
    return (viol ** 2).sum() / n_dense


def polyline_containment(spline, lim):
    """Whole-boundary chip containment (prevents clip-induced fragmentation)."""
    ex = torch.relu(spline.polyline().abs() - lim)
    return (ex ** 2).sum()


# k=1 reduced-coordinate map: 8 pad volts <- (a_out, b_out, a_in, b_in),
# quadrant pattern (a, b, -a, -b) per family (DC_INVERSE_PLAN.md sec.2)
_P_K1 = torch.tensor([[1., 0, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0],
                      [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                      [0, 0, -1, 0], [0, 0, 0, -1]], dtype=DT)


def shim_ranges(M, vmax=VMAX, eps=1e-30):
    """Curvature-free stray-field compensation range (E_x, E_z) in V/m.

    Exact closed form of the shim LPs of analyze_shims.py (verified to
    machine precision against scipy HiGHS on the conforming matrices), fully
    differentiable through M:

      z (k = 0, 2 DOF g_out/g_in): the c20 = 0 line hits the |V| <= vmax box
        where the larger |c20-response| family sits at the rail, so
        E_z = |c10_out c20_in - c10_in c20_out| vmax / max|c20_p| * 1e6.
      x (k = 1, 4 DOF): null c1-1, c21, s21 -> the feasible set is the
        1-D null direction n of the 3x4 reduced constraint matrix
        (generalised 4-D cross product, i.e. signed 3x3 minors), scaled to
        the box: E_x = |c11-row . n| vmax / ||n||_inf * 1e6.

    E_y = E_x exactly (C4).  M is the raw c-per-volt matrix (NOT wrms
    weighted); rows used: (1,-1)=1, (1,0)=2, (1,1)=3, (2,-1)=5, (2,0)=6,
    (2,1)=7.
    """
    f = torch.stack([M[2, :4].sum(), M[2, 4:].sum()])
    g = torch.stack([M[6, :4].sum(), M[6, 4:].sum()])
    Ez = (f[0] * g[1] - f[1] * g[0]).abs() * vmax \
        / (g.abs().max() + eps) * 1e6
    A = M[[1, 7, 5]] @ _P_K1
    r = M[3] @ _P_K1
    n = torch.stack([(-1.0) ** i
                     * torch.det(A[:, [j for j in range(4) if j != i]])
                     for i in range(4)])
    Ex = (r * n).sum().abs() * vmax / (n.abs().max() + eps) * 1e6
    return Ex, Ez


def overlap_penalties(X):
    """Orbit self-overlap + all pairwise family overlaps from coverage
    tensors (generic in the number of families).

    chi_p at rotated fundamental centroids samples the WHOLE square, so
    mean_{r,j} X[p,r,j] X[p,(r+s)%4,j] measures the physical island
    overlapping its own s-rotated image (up to the uniform panel area).
    """
    pen = X.new_zeros(())
    npan = X.shape[-1]
    nf = X.shape[0]
    for p in range(nf):
        for s in (1, 2):
            pen = pen + (X[p] * torch.roll(X[p], -s, dims=0)).sum() / npan
    for p in range(nf):
        for pp in range(p + 1, nf):
            for s in range(4):
                pen = pen + (X[p] * torch.roll(X[pp], -s, dims=0)).sum() \
                    / npan
    return pen


def edge_contact_penalty(spline, margin=0.4995, k=3):
    """Electrical-path-to-edge constraint: the k-th largest L-inf coordinate
    of the dense polyline must exceed `margin`, i.e. an arc of the boundary
    (>= k dense points, ~6 um point spacing at n_dense = 256) reaches the
    chip edge.  After the chip clip this leaves a contact tab whose width
    the min-width penalty already keeps >= 2 um.  Differentiable through
    the polyline."""
    linf = spline.polyline().abs().max(dim=1).values
    kth = torch.topk(linf, int(k)).values[-1]
    return torch.relu(margin - kth) ** 2


def foot_support_penalty(spline, foot_pts, tau, chi_min=0.7):
    """Pedestal must SUPPORT the pillar: coverage >= chi_min on sample
    points of the (buffered) foot polygon."""
    chi = spline.coverage(foot_pts, tau)
    return (torch.relu(chi_min - chi) ** 2).sum() / max(len(foot_pts), 1)


def reduce_pillar_columns(M):
    """(ncoef, 12) -> (ncoef, 10): opposite pillar copies share one bias
    (pair A = copies 0+2, pair B = copies 1+3), so their columns add."""
    return torch.cat([M[:, :8],
                      (M[:, 8:9] + M[:, 10:11]),
                      (M[:, 9:10] + M[:, 11:12])], dim=1)


def expand_pillar_biases(a10):
    """(10,) reduced biases -> (12,) physical per-copy voltages."""
    a10 = np.asarray(a10, dtype=float)
    return np.r_[a10[:8], a10[8], a10[9], a10[8], a10[9]]


class Problem:
    def __init__(self, args):
        t0 = time.time()
        self.args = args
        if getattr(args, 'model', 'flat') == 'dc3d':
            import dc_3d_model as D3
            cache = os.path.join(
                HERE, 'dc_geometry',
                f'dc3d_master_h{int(args.h_up*1000):03d}_'
                f'{os.path.splitext(os.path.basename(args.tower_npz))[0]}'
                '.npz')
            self.mesh = D3.build_dc3d_master(
                h_up=args.h_up, h_mid=args.h_low, h_bot=args.h_bot,
                tower_npz=args.tower_npz, cache=cache)
            self.is_plane = np.asarray(self.mesh.is_paintable, dtype=bool)
            self.cover_pts = P.coverage_points(self.mesh)
            print(f'[mesh] DC3D N={self.mesh.N} '
                  f'paintable={self.is_plane.sum()} '
                  f'({time.time()-t0:.1f}s)', flush=True)
            self.model = D3.Dc3dModel(self.mesh, infinity=args.infinity)
        elif getattr(args, 'model', 'flat') == 'twoplane':
            import dc_twoplane_model as TP
            TP.Z_LOW = float(args.z_low)
            pil = bool(getattr(args, 'pillars', False))
            cache = os.path.join(
                HERE, 'dc_geometry',
                f'twoplane_master_h{int(args.h_up*1000):03d}'
                f'_z{int(round(args.z_low*1e3)):02d}'
                f'{"_pil" if pil else ""}.npz')
            self.mesh = TP.build_twoplane_master(
                h_up=args.h_up, h_low=args.h_low, blade_nu=args.blade_nu,
                blade_nv=args.blade_nv, cache=cache,
                tower_npz=(args.tower_npz if pil else None))
            self.is_plane = np.asarray(self.mesh.is_upper, dtype=bool)
            self.cover_pts = P.coverage_points(self.mesh)
            print(f'[mesh] TWO-PLANE N={self.mesh.N} '
                  f'upper={self.is_plane.sum()} z_low={args.z_low} '
                  f'({time.time()-t0:.1f}s)', flush=True)
            self.model = TP.TwoPlaneModel(self.mesh, infinity=args.infinity)
        else:
            cache = os.path.join(
                HERE, 'dc_geometry',
                f'master_mesh_h{int(args.h_plane*1000):03d}.npz')
            self.mesh = P.build_master_mesh(h_plane=args.h_plane,
                                            blade_nu=args.blade_nu,
                                            blade_nv=args.blade_nv,
                                            cache=cache)
            self.is_plane = np.asarray(self.mesh.is_plane, dtype=bool)
            self.cover_pts = P.coverage_points(self.mesh)
            print(f'[mesh] N={len(self.is_plane)} '
                  f'plane={self.is_plane.sum()} '
                  f'blade={(~self.is_plane).sum()}  '
                  f'({time.time()-t0:.1f}s)', flush=True)
            self.model = P.PatchModel(self.mesh, infinity=args.infinity)
        self.lm = H.lm_index(LMAX_REPORT)
        F = np.stack([H.moment_vectors_rotated(self.mesh.tris, X0,
                                               LMAX_REPORT, R0, q)
                      for q in range(4)], axis=1)      # (ncoef, 4, N)
        self.model.set_moments(F)
        self.model.free_blocks()
        print(f'[model] assembled+factorized+adjoints ({time.time()-t0:.1f}s)',
              flush=True)

        self.wrms = torch.as_tensor(H.cylinder_rms_weights(LMAX_REPORT))
        self.t_idx = self.lm.index(TARGET_LM)
        self.punish = [i for i, (l, m) in enumerate(self.lm)
                       if 1 <= l <= LMAX_PUNISH and (l, m) != TARGET_LM]
        feet = [f.buffer(args.keepout_buffer)
                for f in S.blade_foot_polygons()]
        self.keepout = torch.as_tensor(
            S.sample_polygon_interior(feet, spacing=0.004))
        self.splines = load_initial_splines(n_cp=args.n_cp)
        if args.init_ckpt:
            ck = np.load(args.init_ckpt)
            for i, key in ((0, 'cp_out'), (1, 'cp_in')):
                cp = np.asarray(ck[key], dtype=float)
                if len(cp) == args.n_cp:
                    self.splines[i].cp = torch.as_tensor(cp)
                else:                      # re-fit to the new resolution
                    from shapely.geometry import Polygon
                    sp0 = S.PadSpline(torch.as_tensor(cp))
                    self.splines[i] = S.fit_polygon(
                        Polygon(sp0.polyline().detach().numpy()),
                        n_cp=args.n_cp)
                    print(f'[init] {key} re-fit {len(cp)} -> {args.n_cp} cp',
                          flush=True)
            print(f'[init] control points resumed from {args.init_ckpt} '
                  f'(iter {int(ck["iter"])})', flush=True)

        self.pillars = bool(getattr(args, 'pillars', False))
        if self.pillars:
            assert getattr(args, 'model', 'flat') in ('twoplane', 'dc3d'), \
                'pillar biasing needs the two-plane or dc3d model'
            from shapely.geometry import Polygon as _Poly
            ped = None
            if args.init_ckpt:
                ckp = np.load(args.init_ckpt)
                if 'cp_ped' in ckp.files:
                    cpp = np.asarray(ckp['cp_ped'], dtype=float)
                    if len(cpp) == args.n_cp_ped:
                        ped = S.PadSpline(torch.as_tensor(cpp))
            if ped is None:
                from dc_mesh_builder import _rot2 as _r2i, _clean as _cli
                tzi = np.load(args.tower_npz, allow_pickle=True)
                footi = _cli(_Poly(_r2i(np.asarray(tzi['foot_xy'], float),
                                        45.0)))
                base = S.load_pad_polygons()['E03'].union(
                    footi.buffer(0.015)).buffer(0.001).buffer(-0.001)
                ped = S.fit_polygon(base, n_cp=args.n_cp_ped)
                print(f'[init] pedestal from E03 + buffered new foot '
                      f'({args.n_cp_ped} cp, area {base.area:.5f} mm^2)',
                      flush=True)
            self.splines.append(ped)
            tower = self.mesh.mask('BLADE')
            ind = torch.zeros(4, self.mesh.N)
            ind[0, torch.as_tensor(np.asarray(tower, bool))] = 1.0
            self.tower_ind = ind
            # foot polygon of the tower (production frame), for the support
            # constraint (pedestal must cover it) and the pad keep-out
            from dc_mesh_builder import _rot2 as _r2, _clean as _cl
            tz = np.load(args.tower_npz, allow_pickle=True)
            foot = _cl(_Poly(_r2(np.asarray(tz['foot_xy'], float), 45.0)))
            self.foot_poly = foot
            self.foot_pts = torch.as_tensor(S.sample_polygon_interior(
                [foot.buffer(args.foot_buffer)], spacing=0.004))
            from shapely.affinity import rotate as _rot
            feet = [_rot(foot, 90 * q, origin=(0, 0)).buffer(
                args.keepout_buffer) for q in range(4)]
            self.keepout = torch.as_tensor(
                S.sample_polygon_interior(feet, spacing=0.004))
            print(f'[init] pillar family active: foot area '
                  f'{foot.area * 1e6:.0f} um^2, {len(self.foot_pts)} support '
                  f'pts, {len(self.keepout)} keep-out pts', flush=True)

        for sp in self.splines:
            sp.cp.requires_grad_(True)
        h_ref = (args.h_up
                 if getattr(args, 'model', 'flat') in ('twoplane', 'dc3d')
                 else args.h_plane)
        self.tau = args.tau if args.tau > 0 else h_ref / 2.0
        if getattr(args, 'model', 'flat') == 'dc3d':
            self.model.bind(self.splines, self.tau)
        with torch.no_grad():
            self.bend0 = float(sum(sp.bending_energy()
                                   for sp in self.splines) / len(self.splines))
        self.d_ref = None   # set on first iterate

    def norm_M(self, X):
        """Normalized coefficient matrix D (ncoef, 8), torch."""
        return self.wrms[:, None] * self.model.M_matrix(X)

    def shape_penalties(self, X, breakdown=None):
        a = self.args
        terms = dict(overlap=a.w_overlap * overlap_penalties(X))
        pads = self.splines[:2] if self.pillars else self.splines
        ko = ct = ar = be = X.new_zeros(())
        for sp in pads:                    # keep-out applies to PADS only:
            ko = ko + a.w_keepout * S.region_overlap(sp, self.keepout,
                                                     self.tau)
        for sp in self.splines:
            ct = ct + a.w_contain * S.containment(sp, lim=a.contain_lim)
            ar = ar + a.w_area * S.min_area(sp, a.a_min)
            be = be + (a.w_bend / self.bend0) * sp.bending_energy()
        mw = pc = X.new_zeros(())
        for sp in self.splines:
            mw = mw + a.w_minwidth * min_width_penalty(sp, a.min_width)
            pc = pc + a.w_pcontain * polyline_containment(sp, a.pcontain_lim)
        terms.update(keepout=ko, contain=ct, area=ar, bend=be,
                     minwidth=mw, pcontain=pc)
        if getattr(a, 'w_edge', 0.0) > 0:
            ed = X.new_zeros(())
            for sp in self.splines:
                ed = ed + a.w_edge * edge_contact_penalty(
                    sp, margin=a.edge_margin, k=a.edge_k)
            terms['edge'] = ed
        if self.pillars and getattr(a, 'w_foot', 0.0) > 0:
            terms['foot'] = a.w_foot * foot_support_penalty(
                self.splines[2], self.foot_pts, self.tau)
        if breakdown is not None:
            breakdown.update({k: float(v) for k, v in terms.items()})
        return sum(terms.values())

    def iterate(self, lam):
        X = coverage_tensors(self.splines, self.cover_pts, self.is_plane,
                             self.tau)
        if self.pillars:
            # pillar family = pedestal coverage + fixed tower indicator
            X = torch.cat([X[:2],
                           (X[2] + self.tower_ind).unsqueeze(0)], dim=0)
        M = self.model.M_matrix(X)          # (ncoef, 4*n_families)
        D_full = self.wrms[:, None] * M
        D = reduce_pillar_columns(D_full) if self.pillars else D_full
        if self.d_ref is None:
            self.d_ref = float(VMAX *
                               np.abs(D[self.t_idx].detach().numpy()).sum())
        a, info = B.solve_bias_qp(D.detach().numpy(), self.t_idx,
                                  self.punish, lam, vmax=VMAX)
        at = torch.as_tensor(a)
        d = D @ at
        J = (d[self.t_idx] - lam * (d[self.punish] ** 2).sum()) / self.d_ref
        bd = {}
        pen = self.shape_penalties(X, breakdown=bd)
        Ex = Ez = None
        if self.args.w_shim > 0:
            # conservative pads-only shim wall (pillars cannot help k = 1
            # and only add z-range on top of this bound; see plan sec. 1)
            Ex, Ez = shim_ranges(M[:, :8])
            spen = self.args.w_shim * (
                torch.relu(1.0 - Ex / self.args.shim_min) ** 2
                + torch.relu(1.0 - Ez / self.args.shim_min) ** 2)
            bd['shim'] = float(spen)
            pen = pen + spen
        dd = d.detach()
        anh = float(torch.sqrt((dd[self.punish] ** 2).sum())
                    / (abs(float(dd[self.t_idx])) + 1e-300))
        return J - pen, dict(J=float(J - pen), d_t=float(dd[self.t_idx]),
                             anh=anh, pen=float(pen), pen_bd=bd, a=a.tolist(),
                             kkt=float(info.get('kkt_residual', np.nan)),
                             shim_Ex=(None if Ex is None else float(Ex)),
                             shim_Ez=(None if Ez is None else float(Ez)),
                             d=dd.numpy().tolist())


def run(pb, args, tag):
    lam = args.kappa / pb.d_ref
    outdir = os.path.join(HERE, args.out)
    os.makedirs(outdir, exist_ok=True)
    opt = torch.optim.Adam([sp.cp for sp in pb.splines], lr=args.lr)
    hist = []
    for it in range(args.iters):
        if args.lr_min > 0:   # cosine decay to settle at constraint walls
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (
                1.0 + np.cos(np.pi * it / max(args.iters - 1, 1)))
            for g in opt.param_groups:
                g['lr'] = lr
        opt.zero_grad()
        J, log = pb.iterate(lam)
        (-J).backward()
        opt.step()
        log['iter'] = it
        hist.append({k: v for k, v in log.items() if k != 'd'} |
                    ({'d': log['d']} if it % 25 == 0 or
                     it == args.iters - 1 else {}))
        if it % 10 == 0 or it == args.iters - 1:
            sh = '' if log['shim_Ex'] is None else \
                f'  Ecf=({log["shim_Ex"]:.0f},{log["shim_Ez"]:.0f})V/m'
            print(f'[{tag}] it {it:4d}  J={log["J"]:+.6e}  '
                  f'd22={log["d_t"]:+.6e}  anh={log["anh"]:.4e}  '
                  f'pen={log["pen"]:.3e}{sh}', flush=True)
        if it == 0:
            print(f'[{tag}] pen breakdown at init: ' +
                  '  '.join(f'{k}={v:.3e}' for k, v in log['pen_bd'].items()),
                  flush=True)
        if it % 25 == 0 or it == args.iters - 1:
            payload = dict(cp_out=pb.splines[0].cp.detach().numpy(),
                           cp_in=pb.splines[1].cp.detach().numpy(),
                           a=np.array(log['a']), d=np.array(log['d']),
                           lam=lam, d_ref=pb.d_ref, iter=it,
                           kappa=args.kappa, x0=X0, r0=R0,
                           lm=np.array(pb.lm), wrms=pb.wrms.numpy(),
                           tau=pb.tau, h_plane=args.h_plane,
                           model=getattr(args, 'model', 'flat'),
                           h_up=args.h_up, h_low=args.h_low,
                           z_low=args.z_low,
                           pillars=bool(getattr(args, 'pillars', False)),
                           tower_npz=str(getattr(args, 'tower_npz', '')))
            if getattr(args, 'pillars', False):
                payload['cp_ped'] = pb.splines[2].cp.detach().numpy()
            np.savez(os.path.join(outdir, f'{tag}_ckpt.npz'), **payload)
            if args.keep_ckpts:
                np.savez(os.path.join(outdir, f'{tag}_it{it:04d}.npz'),
                         **payload)
            with open(os.path.join(outdir, f'{tag}_history.json'), 'w') as f:
                json.dump(dict(args=vars(args), lam=lam, d_ref=pb.d_ref,
                               tag=tag, history=hist), f)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--kappa', type=float, default=1e4)
    ap.add_argument('--h-plane', type=float, default=0.008)
    ap.add_argument('--model', default='flat',
                    choices=('flat', 'twoplane', 'dc3d'),
                    help="'twoplane' = electrode metal only at the top "
                         "plane + full carrier sheet at --z-low "
                         "(DC_TWOPLANE_PLAN.md); refactorises per iteration. "
                         "'dc3d' = full-3D conductor class: coverage-painted "
                         "top/bottom sheets + differentiable side-wall "
                         "curtains + 10-um field trench (DC3D_PLAN.md); "
                         "reassembles wall blocks per iteration")
    ap.add_argument('--h-up', type=float, default=0.012,
                    help='twoplane: upper-plane mesh edge (mm)')
    ap.add_argument('--h-low', type=float, default=0.020,
                    help='twoplane: carrier-plane mesh edge (mm)')
    ap.add_argument('--z-low', type=float, default=0.025,
                    help='twoplane: carrier plane height (mm)')
    ap.add_argument('--h-bot', type=float, default=0.028,
                    help='dc3d: bottom-sheet (z=0) mesh edge (mm)')
    ap.add_argument('--pillars', action='store_true',
                    help='RF pillars + pedestals as DC electrodes '
                         '(pair-tied biases; DC_PILLAR_PLAN.md)')
    ap.add_argument('--tower-npz', default='dc_geometry/pillar_it297.npz',
                    help='tower mesh npz (tris + foot_xy, native frame)')
    ap.add_argument('--n-cp-ped', type=int, default=24)
    ap.add_argument('--w-edge', type=float, default=0.0,
                    help='electrical-path-to-edge penalty weight (0 = off)')
    ap.add_argument('--edge-margin', type=float, default=0.4995)
    ap.add_argument('--edge-k', type=int, default=3)
    ap.add_argument('--w-foot', type=float, default=0.0,
                    help='pedestal-supports-pillar penalty weight')
    ap.add_argument('--foot-buffer', type=float, default=0.002,
                    help='foot buffer for the support constraint (mm)')
    ap.add_argument('--blade-nu', type=int, default=72)
    ap.add_argument('--blade-nv', type=int, default=30)
    ap.add_argument('--n-cp', type=int, default=12)
    ap.add_argument('--tau', type=float, default=0.0)
    ap.add_argument('--infinity', default='neutral')
    ap.add_argument('--w-overlap', type=float, default=1000.0)
    ap.add_argument('--w-keepout', type=float, default=3000.0)
    ap.add_argument('--keepout-buffer', type=float, default=1e-3,
                    help='blade-foot keep-out buffer, mm (strict clearance)')
    ap.add_argument('--min-width', type=float, default=2.5e-3,
                    help='min-width penalty threshold, mm (spec 2 um + '
                         'sampling margin)')
    ap.add_argument('--w-minwidth', type=float, default=3e7)
    ap.add_argument('--pcontain-lim', type=float, default=0.4995,
                    help='whole-polyline chip containment limit, mm')
    ap.add_argument('--w-pcontain', type=float, default=1e5)
    ap.add_argument('--w-contain', type=float, default=1e4)
    ap.add_argument('--contain-lim', type=float, default=0.52)
    ap.add_argument('--w-area', type=float, default=1e6)
    ap.add_argument('--a-min', type=float, default=0.002)
    ap.add_argument('--shim-min', type=float, default=660.0,
                    help='curvature-free shim-range penalty threshold, V/m '
                         '(spec 600; the margin absorbs patch-model error '
                         'and keeps a gradient before violation)')
    ap.add_argument('--w-shim', type=float, default=0.0,
                    help='weight of the shim-range penalty (0 = off)')
    ap.add_argument('--w-bend', type=float, default=0.01,
                    help='relative bending weight (auto-scaled by init value)')
    ap.add_argument('--out', default='inverse_results')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--init-ckpt', default='',
                    help='resume control points from a checkpoint npz')
    ap.add_argument('--lr-min', type=float, default=0.0,
                    help='cosine-decay the lr to this value (0 = constant)')
    ap.add_argument('--keep-ckpts', action='store_true',
                    help='keep every periodic checkpoint as its own file')
    args = ap.parse_args()

    pb = Problem(args)
    if args.init_ckpt:
        pb.d_ref = float(np.load(args.init_ckpt)['d_ref'])  # keep lam fixed
    else:
        with torch.no_grad():
            X = coverage_tensors(pb.splines, pb.cover_pts, pb.is_plane,
                                 pb.tau)
            D0 = pb.norm_M(X)
            pb.d_ref = float(VMAX * np.abs(D0[pb.t_idx].numpy()).sum())
    print(f'[scale] d_ref={pb.d_ref:.6e}  lambda={args.kappa/pb.d_ref:.6e}',
          flush=True)
    run(pb, args, args.tag)
    print('[done]')


if __name__ == '__main__':
    main()
