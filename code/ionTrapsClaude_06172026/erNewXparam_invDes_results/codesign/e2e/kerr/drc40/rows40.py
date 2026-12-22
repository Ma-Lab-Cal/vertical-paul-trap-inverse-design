"""rows40.py (2026-11-05) -- in-loop rows of the 40-um support rule (drc40.py) for the E2E23 campaigns.
LLNL 11/05: >= 20 um wide support under every 10-um overhang of the 20/5/5 print profile; user 11/05: the 10-um overhang stays, no fill.
So every printed top part must be >= 40 um wide (neck = top eroded by 10 um, >= 20 um wide).  In the loop:
  - ground: drc40.install_ground (the mesher's ground >= 40 um wide, unsupported ground cut);
  - pads: the E2E13 ray width rows at --pad-wmin 40 (thin strips) and here DC BALL rows at the drc40 faults of the loop pads (the acute
    tips the width rays miss: a ray from a tip flank meets the other flank at cos < 0.5, or not at all);
  - RF pedestal = foot (+) 10 um (+ trace strip), whose neck is the foot itself: here RF BALL rows hold the shrinking-ball radius of the
    front blade foot >= 10 um (foot = a union of 20-um disks <=> a neck >= 20 um wide under the 10-um lip).
Shrinking-ball radius of outline point x_i with inward normal v_i: r_i = min_j |x_j - x_i|^2 / (2 v_i . (x_j - x_i)) over the outline
points j with v_i . (x_j - x_i) > 0 (the largest disk tangent at x_i inside the region; the local radius of curvature for j -> i).
A region is a union of disks of radius R  <=>  r_i >= R at every outline point.
DC rows (pad wedge: outward normal displacement d_k = B_k . a, d = x_j - x_i, s = v_i . d, j the minimiser; R_PAD = 20 um):
    r_i + (1 - r_i / s) d_i + ((d . n_j) / s - r_i (v_i . n_j) / s) d_j >= R_PAD   ->   -(c_i B_i + c_j B_j) . a <= max(r_i - R_PAD, -STEP_DC)
  on the samples within 2 um of an unsupported piece or within R_NECK + 2 um of a thin-neck piece (drc40.faults of W.cap) with
  r_i < R_PAD + BAND and a TIP-type minimiser (tip_type: j close to i along the outline -- the tip is blunted by retracting its apex;
  the half-width balls of strips are left to the E13 width rows); unit rows with |row| >= NR_MIN, demand capped at STEP_DC of knot
  motion per iteration.  Away from the faults nothing is imposed, so the 90-deg corners drc40 tolerates stay.  width_filter(E13): the
  E13 width rows whose ray crosses a tip are dropped.  (v1, 11/05 19:34-19:50: all-sample rows, rhs in r units / |row| and the E13 tip
  rows made the DC projection infeasible by 2-69 um (elastic fallback, 53-77 rows violated) and the tips sharpened; restarted.)
RF rows (RF step: g + J . dphi >= 0): g_k = max(r_k - R_FOOT, -STEP_RF), J_k = dr_k/dphi (autograd through the blade builder) on the dense
  foot samples (600) in front of the trace strip (x < strip start - 10 um, design frame) with r_k < R_FOOT + BAND.
v4 (11/05 20:05, DC_MODE 'off'): NO in-loop pad-tip rows.  The pad outline is a displacement field on the generation's outline with
  |delta''| <= CURV_MAX 40/mm and |delta| <= CAP_FRAC 0.35 x local half width per generation (fastgeo constraints (d), (e)): a sharp
  pad tip can be offset but not rounded inside the loop, so the ball (v2) and pull (v3) rows were infeasible against the wedge's own
  rows (dry runs from the seed: 3-15 um violation every step, faults growing).  The pad tips are removed by the printable closure
  (tip cut back to the supported outline, the neighbours grow into the trench) and the certification evaluates that geometry.  Kept in
  the loop: the width filter (E13 rows across tips dropped: the projection is feasible again) and the RF foot rows.
v5 (11/05 20:40, DC_MODE 'hold'): the seed is made drc40-legal before iteration 0 (seed40.py: acute pad tips rounded with radius 21 um)
  and dc_hold_rows keep it so (ball radius at tip-type samples >= R_PAD, or not decreasing where already below; zero step feasible).
v5b (20:58): STEP_RF 1.0 -> 0.3 um/it; RFStepper.step monitor.  v5c (21:15): the RF step's extra rows are scaled to unit |J| (the e2e3
  head row in V/m per mm made enforce_halfspaces drop the foot / wall / E13 rows as degenerate whenever it was active; see install).
v5d (11/05 23:00): SPACING rows in the RF step: adjacent realized control points (cad_protocol2._realized_cps) closer than S_GUARD
  are kept >= S_TGT (g = max(d - S_TGT, -STEP_RF), J = dd/dphi by autograd).  E2E23R it 35-48: the front foot (x 125-142 um) must widen
  to 10.3 um where the outline turns concave; the normal-only moves pushed foot-section points 4 / 5 together (0.31 um) and every
  step (0.17 um) failed the driver's CAD_MIN_SPACING_UM 0.3 guard: 14 rejected RF steps, foot frozen at 4.39 um.  The rows act in the
  final halfspace projection, which may move the points tangentially.
v5e (11/05 23:20): env DRC40_FOOT_MARGIN_UM: the foot rows aim at R_FOOT_ROW = R_FOOT + margin (legality still R_FOOT).  E2E23R:
  the front foot is a strip of half-width 10.5 um ending in a nose that must be a semicircle of radius >= 10.3 um (0.2 um slack);
  the ~5 spline control points round the nose cannot hold that, and every step traded one kink for another (it 51-53: 4.26 -> 0.52
  um).  RT relaunched with margin 1.0 um (strip widened to >= 11.3 um, kinks up to 1 um tolerated).
Metrics: drc40_dc_rows, drc40_dc_forcing, drc40_dc_fault_um2 (loop pads), drc40_rf_rows, drc40_foot_rmin_um (front foot)."""
import math
import os

import numpy as np
import shapely
from shapely.ops import unary_union

import drc40 as D4

R_PAD = D4.W_TOP / 2                                                                # 20 um (the check allows 19.75: narrowest >= 39.5 um)
R_FOOT = D4.W_NECK / 2 + 0.3e-3
R_FOOT_ROW = R_FOOT + float(os.environ.get('DRC40_FOOT_MARGIN_UM', '0')) * 1e-3   # v5e: row target (legality stays R_FOOT)
STEP_DC = 1.0e-3
STEP_RF = 0.3e-3                                                                    # v5b: +1 um of ball radius needs ~6 um of control-point motion
BAND = 5.0e-3
N_FOOT = 600
ARC_RATIO = 2.0
NR_MIN = 0.1
S_GUARD = 1.0e-3                                                                    # v5d spacing rows on pairs closer than this,
S_TGT = 0.5e-3                                                                      # kept >= this (driver guard 0.3 um)
R_HOLD = R_PAD - 0.5e-3                                                             # hold: arcs (r >= R_HOLD_MIN) kept >= 19.5 um
R_HOLD_MIN = R_PAD - 1.0e-3
DC_MODE = 'hold'                                                                    # 'hold' (v5) | 'off' (v4) | 'pull' (v3) | 'ball' (v2)
KEYS = ('drc40_dc_rows', 'drc40_dc_forcing', 'drc40_dc_fault_um2', 'drc40_rf_rows', 'drc40_foot_rmin_um', 'drc40_width_dropped')
INFO = {}
LAST_DC = []                                                                        # (pad, i, j, |row|) of the last dc_rows call
LAST_RF = [None, None]                                                              # (g, J) of the last rf_rows call (RF step monitor)


def ball_np(xy, n_out):
    """(r, j, s) shrinking-ball radius of every outline sample (closed loop xy, outward normals n_out)."""
    v = -np.asarray(n_out, float)
    d = xy[None, :, :] - xy[:, None, :]
    num = (d ** 2).sum(-1)
    s = (d * v[:, None, :]).sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(s > 1e-9, num / (2 * s), np.inf)
    np.fill_diagonal(r, np.inf)
    j = np.argmin(r, axis=1)
    i = np.arange(len(xy))
    return r[i, j], j, s[i, j]


def tip_type(xy, j):
    """True where the minimiser j of sample i lies close to i ALONG THE OUTLINE (arc <= ARC_RATIO x chord + 2 samples): the ball is set by
    the local tip geometry, which the pad can blunt by retracting the apex.  Otherwise (a strip: j on the opposite side, far along the
    outline) the ball radius is a half width, which needs room on both sides; the E13 width rows (40 um) handle those."""
    N = len(xy)
    h = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).mean())
    i = np.arange(N)
    k = np.abs(i - j)
    arc = np.minimum(k, N - k) * h
    chord = np.linalg.norm(xy[j] - xy, axis=1)
    return arc <= ARC_RATIO * chord + 2 * h


def width_filter(E13):
    """E13.dc_width_rows without the rows whose width ray crosses a TIP (ray partner close along the outline, as tip_type): there the
    forcing 'widen to 40 um' row cannot be met (both flanks at the minimum gap) and only fights the ball rows; the tip is blunted instead."""
    if getattr(E13.dc_width_rows, '_drc40', False):
        return
    WM = E13.WM

    def dc_width_rows(W):
        Gs, hs = [], []
        for nm in ('OUT', 'IN'):
            S = W.samples[nm]
            B = np.asarray(S['B'], float)
            xy = np.asarray(S['xy'], float)
            w, jhit, cosj = W.width_rays(nm)
            sel = np.nonzero(np.isfinite(w) & (jhit >= 0) & (w <= WM['target'] + WM['band']) & (cosj >= WM['cos']))[0][::2]
            if len(sel):
                keep = ~tip_type(xy, np.where(jhit >= 0, jhit, 0))[sel]
                INFO['drc40_width_dropped'] = INFO.get('drc40_width_dropped', 0) + int((~keep).sum())
                sel = sel[keep]
            if len(sel):
                Gs.append(-B[sel] - B[jhit[sel]] / cosj[sel][:, None])
                hs.append(np.maximum(w[sel] - WM['target'], -WM['step']))
        if not Gs:
            return np.zeros((0, W.n_par)), np.zeros(0)
        return np.vstack(Gs), np.concatenate(hs)
    dc_width_rows._drc40 = True
    E13.dc_width_rows = dc_width_rows


def tip_cuts(P, cell=D4.CELL):
    """(legal, tips): legal = P minus every drc40.unsupported_cut piece (iterated, drc40.cut_tips); tips = the removed pieces that touch the
    legal part in ONE place (a tip, to be retracted), not the bridges (thin arms joining two parts: to be widened by the width rows)."""
    legal = D4.cut_tips(P, cell)
    tips = []
    for c in D4.pieces(P.difference(legal.buffer(1e-6))):
        if c.area * 1e6 <= D4.CORNER_UM2:
            continue
        touch = D4.pieces(c.buffer(5e-4).intersection(legal.boundary.buffer(5e-4)))
        if len(touch) <= 1:
            tips.append(c)
    return legal, tips


def dc_pull_rows(W):
    """(G, h, info): RETRACTION rows  B_i . a <= -min(STEP_DC, dist(x_i, legal))  on the outline samples inside a tip piece (tip_cuts of
    W.cap): the tip moves inward toward the supported outline by <= STEP_DC per iteration.  Inward moves never conflict with the
    minimum-gap rows (v2 ball rows at sharp tips did: their linearisation pushed the neighbouring sample outward into the gap)."""
    Gs, hs = [], []
    info = dict(drc40_dc_rows=0, drc40_dc_forcing=0, drc40_dc_fault_um2=0.0)
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy = np.asarray(S['xy'], float)
        B = np.asarray(S['B'], float)
        fixed = np.asarray(S.get('fixed', np.zeros(len(xy), bool)), bool)
        legal, tips = tip_cuts(W.cap[nm])
        uns, thin, _ = D4.faults(W.cap[nm])
        info['drc40_dc_fault_um2'] += sum(p.area for p in uns + thin) * 1e6
        if not tips:
            continue
        T = unary_union(tips).buffer(0.3e-3)
        inside = shapely.contains_xy(T, xy[:, 0], xy[:, 1]) & ~fixed
        idx = np.nonzero(inside)[0]
        if not len(idx):
            continue
        d = shapely.distance(shapely.points(xy[idx]), legal)
        for i, di in zip(idx, d):
            nb = np.linalg.norm(B[i])
            if di < 0.05e-3 or nb < 1e-9:
                continue
            Gs.append(B[i] / nb)
            hs.append(-min(STEP_DC, float(di)) / nb)
    if Gs:
        G, h = np.vstack(Gs), np.array(hs)
        info.update(drc40_dc_rows=int(len(h)), drc40_dc_forcing=int((h < 0).sum()))
        return G, h, info
    return np.zeros((0, W.n_par)), np.zeros(0), info


def dc_rows(W):
    """(G, h, info) of the DC ball rows of the two pads."""
    Gs, hs = [], []
    del LAST_DC[:]
    info = dict(drc40_dc_rows=0, drc40_dc_forcing=0, drc40_dc_fault_um2=0.0)
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy, n = np.asarray(S['xy'], float), np.asarray(S['n'], float)
        B = np.asarray(S['B'], float)
        fixed = np.asarray(S.get('fixed', np.zeros(len(xy), bool)), bool)
        uns, thin, _ = D4.faults(W.cap[nm])
        info['drc40_dc_fault_um2'] += sum(p.area for p in uns + thin) * 1e6
        zones = [p.buffer(2e-3) for p in uns] + [p.buffer(D4.R_NECK + 2e-3) for p in thin]
        if not zones:
            continue
        Z = unary_union(zones)
        near = shapely.contains_xy(Z, xy[:, 0], xy[:, 1]) & ~fixed
        if not near.any():
            continue
        r, j, s = ball_np(xy, n)
        v = -n
        tip = tip_type(xy, j)
        for i in np.nonzero(near & tip & (r < R_PAD + BAND) & np.isfinite(r))[0]:
            jj = j[i]
            d = xy[jj] - xy[i]
            ci = 1.0 - r[i] / s[i]
            cj = float(d @ n[jj]) / s[i] - r[i] * float(v[i] @ n[jj]) / s[i]
            row = -(ci * B[i] + cj * B[jj])
            nr = np.linalg.norm(row)
            if not np.isfinite(nr) or nr < NR_MIN:                                  # (v1: |row| ~ 0.01 -> a 1-um demand on r became a
                continue                                                            #  66-um knot move: projection infeasible)
            Gs.append(row / nr)                                                     # unit rows: rhs in knot-space mm, capped at STEP_DC
            hs.append(max((r[i] - R_PAD) / nr, -STEP_DC))
            LAST_DC.append((nm, int(i), int(jj), float(nr)))
    if Gs:
        G, h = np.vstack(Gs), np.array(hs)
        info.update(drc40_dc_rows=int(len(h)), drc40_dc_forcing=int((h < 0).sum()))
        return G, h, info
    return np.zeros((0, W.n_par)), np.zeros(0), info


def dc_hold_rows(W):
    """(G, h, info) v5 HOLD rows: at every tip-type, non-fixed sample of the two pads with R_HOLD_MIN <= r_i < R_PAD + BAND (the seed40
    arcs, 21 um), the ball row of dc_rows with rhs max(r_i - R_HOLD, 0) / |row|: an arc never goes below R_HOLD (19.5 um, the drc40
    width tolerance).  Samples already below R_HOLD_MIN (the 90-deg corners drc40 tolerates) get no row: zero-slack rows there made a
    degenerate cone that OSQP could not project onto (dry run 11/05: 2-18 um geometric violations).  The zero step satisfies every row."""
    Gs, hs = [], []
    del LAST_DC[:]
    info = dict(drc40_dc_rows=0, drc40_dc_forcing=0, drc40_dc_fault_um2=0.0)
    for nm in ('OUT', 'IN'):
        S = W.samples[nm]
        xy, n = np.asarray(S['xy'], float), np.asarray(S['n'], float)
        B = np.asarray(S['B'], float)
        fixed = np.asarray(S.get('fixed', np.zeros(len(xy), bool)), bool)
        uns, thin, _ = D4.faults(W.cap[nm])
        info['drc40_dc_fault_um2'] += sum(p.area for p in uns + thin) * 1e6
        r, j, s = ball_np(xy, n)
        v = -n
        tip = tip_type(xy, j)
        for i in np.nonzero(tip & ~fixed & (r >= R_HOLD_MIN) & (r < R_PAD + BAND) & np.isfinite(r))[0]:
            jj = j[i]
            d = xy[jj] - xy[i]
            ci = 1.0 - r[i] / s[i]
            cj = float(d @ n[jj]) / s[i] - r[i] * float(v[i] @ n[jj]) / s[i]
            row = -(ci * B[i] + cj * B[jj])
            nr = np.linalg.norm(row)
            if not np.isfinite(nr) or nr < NR_MIN:
                continue
            Gs.append(row / nr)
            hs.append(max(r[i] - R_HOLD, 0.0) / nr)
            LAST_DC.append((nm, int(i), int(jj), float(nr)))
    if Gs:
        G, h = np.vstack(Gs), np.array(hs)
        info.update(drc40_dc_rows=int(len(h)), drc40_dc_forcing=0)
        return G, h, info
    return np.zeros((0, W.n_par)), np.zeros(0), info


def _foot(bld, phi_t):
    import torch
    from invdes_tools import _periodic_cubic_eval_matrix
    lp = bld.loops(phi_t)[0]                                                        # (L, 2) foot control loop, design frame
    Wm = torch.as_tensor(_periodic_cubic_eval_matrix(np.arange(bld.L) / bld.L, np.linspace(0, 1, N_FOOT, endpoint=False)), dtype=torch.float64)
    return Wm @ lp


def foot_ball(bld, phi_t):
    """(r (N,), p (N, 2)) torch shrinking-ball radius of the dense foot loop (design frame), graph-attached to phi_t."""
    import torch
    p = _foot(bld, phi_t)
    t = torch.roll(p, -1, 0) - torch.roll(p, 1, 0)
    v = torch.stack([-t[:, 1], t[:, 0]], 1)
    v = v / torch.linalg.norm(v, dim=1, keepdim=True)
    area = 0.5 * torch.sum(p[:, 0] * torch.roll(p[:, 1], -1) - torch.roll(p[:, 0], -1) * p[:, 1])
    if float(area) < 0:                                                             # left normal of a clockwise loop points outward
        v = -v
    d = p[None, :, :] - p[:, None, :]
    num = (d ** 2).sum(-1)
    s = (d * v[:, None, :]).sum(-1)
    big = torch.full_like(num, 1.0)
    r = torch.where(s > 1e-9, num / (2 * s.clamp_min(1e-12)), big)
    r = r + torch.eye(len(p), dtype=torch.float64) * 1.0
    return r.min(1).values, p


def front_mask(bld, p_np):
    """dense foot samples in front of the trace strip (the podium there is the 70-um strip, wide by construction)."""
    import co_geom as G
    x_back = float(p_np[:, 0].max())
    x0 = min(x_back + G.POD_R - 0.030, G.POD_X_END - 0.05)
    return p_np[:, 0] < x0 - 0.010


def rf_rows(camp):
    """(g, J, info) of the RF foot ball rows (g + J . dphi >= 0)."""
    import torch
    bld, phi = camp.bld, np.asarray(camp.phi, float)
    phi_t = torch.as_tensor(phi, dtype=torch.float64).clone().requires_grad_(True)
    r, p = foot_ball(bld, phi_t)
    rn, pn = r.detach().numpy(), p.detach().numpy()
    fr = front_mask(bld, pn)
    info = dict(drc40_foot_rmin_um=float(rn[fr].min() * 1e3) if fr.any() else float('nan'), drc40_rf_rows=0)
    sel = np.nonzero(fr & (rn < R_FOOT_ROW + BAND))[0][::2]
    if not len(sel):
        return np.zeros(0), np.zeros((0, phi.size)), info
    gs, Js = [], []
    for k in sel:
        g = torch.autograd.grad(r[int(k)], phi_t, retain_graph=True)[0].numpy().ravel()
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < 1e-14:
            continue
        gs.append(max(float(rn[k]) - R_FOOT_ROW, -STEP_RF))
        Js.append(g)
    info['drc40_rf_rows'] = len(gs)
    if not gs:
        return np.zeros(0), np.zeros((0, phi.size)), info
    return np.array(gs), np.vstack(Js), info


def spacing_rows(phi, zs):
    """(g, J, d_min): rows g + J.dphi >= 0 keeping adjacent realized control points >= S_TGT apart (pairs closer than S_GUARD)."""
    import torch
    from invdes_tools import forward_phi_map
    ph = np.asarray(phi, float)
    t = torch.tensor(ph, dtype=torch.float64, requires_grad=True)
    r = forward_phi_map(t, zs, freeze_bottom=False)[0][:, :, :2]
    d = torch.linalg.norm(r[:, 1:] - r[:, :-1], dim=2)
    dn = d.detach().numpy()
    sel = np.argwhere(dn < S_GUARD)
    g, J = [], []
    for a, b in sel:
        gr, = torch.autograd.grad(d[a, b], t, retain_graph=True)
        g.append(max(dn[a, b] - S_TGT, -STEP_RF))
        J.append(gr.numpy().ravel())
    if not g:
        return np.zeros(0), np.zeros((0, ph.size)), float(dn.min())
    return np.array(g), np.array(J), float(dn.min())


def install(D7, AD, log=print, E13=None):
    """wrap E2E7Campaign.floor_rows_phi / floor_rows_a / row_from (call innermost, after every other driver patch)."""
    C = D7.E2E7Campaign
    if getattr(C.floor_rows_a, '_drc40', False):
        return
    frp0, fra0, row0 = C.floor_rows_phi, C.floor_rows_a, C.row_from

    def floor_rows_phi(self, v, gphi):
        ge, Je = frp0(self, v, gphi)
        try:
            gr, Jr, info = rf_rows(self)
        except Exception as ex:                                                     # never break the loop on these rows
            self._log(f'    [drc40] RF foot rows failed: {str(ex)[:150]}')
            return ge, Je
        INFO.update(info)
        LAST_RF[:] = [gr, Jr]
        if len(gr):
            ge = np.asarray(ge, float)
            Je = np.asarray(Je, float).reshape(len(ge), -1)
            ge, Je = np.concatenate([ge, gr]), np.vstack([Je, Jr])
        self._log(f"    [drc40] RF: front foot ball radius min {info['drc40_foot_rmin_um']:.2f} um (target {R_FOOT * 1e3:.1f}, rows to {R_FOOT_ROW * 1e3:.1f}); "
                  f"{info['drc40_rf_rows']} rows ({int((gr < 0).sum()) if len(gr) else 0} forcing)")
        return ge, Je

    def floor_rows_a(self, v, ga, dphi_pred):
        fra0(self, v, ga, dphi_pred)
        try:
            if DC_MODE == 'off':                                                    # metrics only (see the module note on v4)
                info = dict(drc40_dc_rows=0, drc40_dc_forcing=0, drc40_dc_fault_um2=sum(
                    p.area for nm in ('OUT', 'IN') for p in sum(D4.faults(self.W.cap[nm])[:2], [])) * 1e6)
                Gd, hd = np.zeros((0, self.W.n_par)), np.zeros(0)
            else:
                Gd, hd, info = {'hold': dc_hold_rows, 'pull': dc_pull_rows, 'ball': dc_rows}[DC_MODE](self.W)
        except Exception as ex:
            self._log(f'    [drc40] DC ball rows failed: {str(ex)[:150]}')
            return
        INFO.update(info)
        if len(hd):
            n = self.W.n_par
            G0, h0 = self.W.extra_rows if self.W.extra_rows is not None else (np.zeros((0, n)), np.zeros(0))
            self.W.extra_rows = (np.vstack([np.atleast_2d(G0).reshape(-1, n), Gd]), np.concatenate([np.atleast_1d(h0).astype(float), hd]))
        self._log(f"    [drc40] DC: loop-pad faults {info['drc40_dc_fault_um2']:.0f} um2; {info['drc40_dc_rows']} {DC_MODE} rows "
                  f"({info['drc40_dc_forcing']} forcing)")

    def row_from(self, it, mode, v, **kw):
        row = row0(self, it, mode, v, **kw)
        row.update({k: INFO.get(k, float('nan')) for k in KEYS})
        INFO['drc40_width_dropped'] = 0
        return row

    import co_driver as CD
    if not getattr(CD.RFStepper.step, '_drc40', False):
        st0 = CD.RFStepper.step

        def step(self_, phi, r, lr_scale=1.0, extra_rows=None):                     # monitor: are the foot rows met by the step taken?
            nr_max = nr_min = float('nan')
            n_sp, d_sp = 0, float('nan')
            try:                                                                    # v5d: spacing rows
                gs, Js, d_sp = spacing_rows(phi, self_.zs)
                n_sp = len(gs)
                if n_sp:
                    if extra_rows is not None and len(extra_rows[0]):
                        ge0 = np.asarray(extra_rows[0], float)
                        extra_rows = (np.concatenate([ge0, gs]), np.vstack([np.asarray(extra_rows[1], float).reshape(len(ge0), -1), Js]))
                    else:
                        extra_rows = (gs, Js)
            except Exception as ex:
                log(f'    [drc40] spacing rows failed: {str(ex)[:120]}')
            if extra_rows is not None and len(extra_rows[0]):                       # v5c: unit rows.  cad_protocol2.enforce_halfspaces drops every
                ge_ = np.asarray(extra_rows[0], float)                              # row with |J|^2 < 1e-6 max |J|^2 as degenerate; the e2e3 head
                Je_ = np.asarray(extra_rows[1], float).reshape(len(ge_), -1)        # row (V/m per mm, |J| ~ 1e4) thus switched off the foot, wall
                nr = np.linalg.norm(Je_, axis=1)                                    # and E13 rows (|J| 0.2-1) in the RT run (11/05 21:10: 109 foot
                nr_max, nr_min = float(nr.max()), float(nr.min())                   # rows unmet; offline: a 1e3-norm row does the same).  The
                sc = np.where(nr > 1e-12, nr, 1.0)                                  # constraint g + J.dphi >= 0 is unchanged by the row scale.
                extra_rows = (ge_ / sc, Je_ / sc[:, None])
            phi_new, rinfo = st0(self_, phi, r, lr_scale=lr_scale, extra_rows=extra_rows)
            try:
                g_, J_ = LAST_RF
                dphi = (np.asarray(phi_new, float) - np.asarray(phi, float)).ravel()
                if g_ is not None and len(g_):
                    m = g_ + J_ @ dphi
                    log(f"    [drc40] RF step: |dphi| {np.abs(dphi).max() * 1e3:.2f} um, accepted {rinfo.get('accepted')}, foot rows g+J.dphi min "
                        f"{m.min() * 1e3:+.3f} um ({int((m < -1e-6).sum())} of {len(m)} unmet), lr {rinfo.get('lr', float('nan')):.2e}, corr "
                        f"{rinfo.get('ncorr', float('nan')) * 1e3:.2f} um, ctrl {rinfo.get('ctrl_passes')}, wall rows {rinfo.get('wall_rows')} "
                        f"(active {rinfo.get('wall_active')}), extra rows {0 if extra_rows is None else len(extra_rows[0])} (|J| {nr_min:.2g}..{nr_max:.2g}, "
                        f"scaled to 1); spacing rows {n_sp} (min spacing {d_sp * 1e3:.2f} -> {CD.P.min_spacing(phi_new, self_.zs) * 1e3:.2f} um)")
            except Exception as ex:
                log(f'    [drc40] RF step monitor failed: {str(ex)[:120]}')
            return phi_new, rinfo
        step._drc40 = True
        CD.RFStepper.step = step
    floor_rows_a._drc40 = True
    C.floor_rows_phi, C.floor_rows_a, C.row_from = floor_rows_phi, floor_rows_a, row_from
    if E13 is not None:
        width_filter(E13)
    for k in KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    log(f'[drc40] in-loop rows ON: DC {DC_MODE} rows at the loop-pad tips (<= {STEP_DC * 1e3:.1f} um/it; E13 width rows across tips dropped), '
        f'RF front-foot ball radius >= {R_FOOT * 1e3:.1f} um (forcing <= {STEP_RF * 1e3:.1f} um/it)')
