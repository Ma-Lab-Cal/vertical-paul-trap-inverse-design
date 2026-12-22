"""cad_protocol2.py -- cad_protocol.py + ACTIVE-SET treatment of the hard standoff wall
(2026-09-10). The wall |surface - ion| >= R_REQ is the binding constraint at the optimum
(C22 wants the tip closer), so instead of rejecting wall hits and throttling the global lr:
  1. the wall-normal component is projected out of the gradient BEFORE Adam (per surface
     sample row, so momentum never accumulates an inward push);
  2. the Adam step is projected onto the linearized feasible set g + J.d >= 0 (POCS on the
     dense-surface rows within CAD_WALL_BAND_S_UM of the wall) before the band controller,
     and again after the controller/normal-only projection;
  3. the iterate is RETRACTED exactly onto the wall by least-norm Newton corrections on the
     violated rows (nonlinearity residual ~ step^2/2R = nm);
  4. the hard check keeps a physical tolerance CAD_WALL_TOL_NM (default 5 nm) as a safety net.
The soft hinge wall is disabled in this mode (pen_weight -> 0) so the tip actually rides the
wall. CAD_WALL_MODE=soft reproduces cad_protocol.py exactly (validated: identical steps).
Engine interface unchanged: engine.evaluate(phi) -> dict(C22, C32, C42, g_clean, g32, g42, timings)."""
import os, sys, csv, json, time
import numpy as np
REPO = os.environ.get('CAD_REPO', '/home/openam/Desktop/Nate/ionTrapsClaude_06172026')
sys.path.insert(0, REPO); sys.path.insert(0, f'{REPO}/scripts')
from objective_tools import a2a3
from constraint_tools import (distance_penalty_grad, cone_penalty_grad, plane_penalty_grad,
                              curvature_penalty_grad, min_ion_distance, cone_clearance, plane_clearance,
                              SurfaceSampler, Z_ION)

R_REQ = float(os.environ.get('CAD_R_REQ_MM', '0.0750'))     # hard surface standoff (mm)
HP = dict(lr=float(os.environ.get('CAD_LR', '3e-5')), budget_clean=4.0, budget_anh=4.0, cap_frac=0.1, kappa=0.5,
          pen_weight=5e-5, pen_rsoft=R_REQ + 0.0002, pen_tau=2e-4, cone_weight=5e-5,
          plane_weight=1e-4, curv_weight=2e-4, margin_foot=0.030)

WALL_MODE = os.environ.get('CAD_WALL_MODE', 'activeset')                  # 'activeset' | 'soft' (legacy)
WALL_TOL = float(os.environ.get('CAD_WALL_TOL_NM', '5')) * 1e-6           # mm: hard check is d >= R_REQ - WALL_TOL
WALL_BAND_G = float(os.environ.get('CAD_WALL_BAND_G_NM', '50')) * 1e-6    # mm: rows this close are ACTIVE for the gradient
WALL_BAND_S = float(os.environ.get('CAD_WALL_BAND_S_UM', '3')) * 1e-3     # mm: rows carried into the linearized step check
WALL_TARGET = 1e-6                                                        # mm: retraction lands violated rows 1 nm outside
if WALL_MODE == 'activeset': HP['pen_weight'] = 0.0

# --- inlined from scripts/run_campaign.py / run_campaign_bem.py (so the Modal package needs no COMSOL-side modules)
def project_feasible_grad(g_obj, constraint_grads):
    """Remove from the objective gradient any component whose descent step (-g_obj) would push deeper
    into an ACTIVE constraint (penalty grads point toward increasing violation; gate 2e-3 on |g_c|)."""
    g = np.array(g_obj, dtype=float)
    for gc in constraint_grads:
        gc = np.asarray(gc, dtype=float)
        if gc.shape != g.shape: continue
        n2 = float((gc * gc).sum())
        if n2 < (2e-3) ** 2: continue
        dot = float((g * gc).sum())
        if dot < 0.0: g = g - (dot / n2) * gc
    return g
def clip_part(g, budget):
    n = float(np.linalg.norm(np.asarray(g).ravel()))
    if n > budget > 0: return g * (budget / n), n
    return g, n

NORMAL_ONLY = os.environ.get('CAD_NORMAL_ONLY', '0') == '1'
MIN_SPACING = float(os.environ.get('CAD_MIN_SPACING_UM', '0')) * 1e-3     # mm; 0 disables the guard
def _realized_cps(phi, zs):
    import torch
    from invdes_tools import forward_phi_map
    return forward_phi_map(torch.as_tensor(np.asarray(phi, dtype=float)), zs, freeze_bottom=False)[0].detach().numpy()[:, :, :2]
def min_spacing(phi, zs):
    r = _realized_cps(phi, zs); return float(np.linalg.norm(np.diff(r, axis=1), axis=2).min())
def project_normal(dphi, phi, zs):
    """Remove the along-curve (tangential) component of each control point's move -- tangential
    moves do not change the shape but Adam's per-coordinate normalization amplifies their noise
    into control-point bunching (sliver panels, broken gradients)."""
    r = _realized_cps(phi, zs); t = np.zeros_like(r)
    t[:, 1:-1] = r[:, 2:] - r[:, :-2]; t[:, 0] = r[:, 1] - r[:, 0]; t[:, -1] = r[:, -1] - r[:, -2]
    t /= np.linalg.norm(t, axis=2, keepdims=True) + 1e-30
    out = dphi - (dphi * t).sum(axis=2, keepdims=True) * t
    out[:, 0] = dphi[:, 0]; out[:, -1] = dphi[:, -1]           # pinned (y=0) apex points: keep their x-only move
    out[:, 0, 1] = 0.0; out[:, -1, 1] = 0.0
    return out

STEP_PROJECT = os.environ.get('CAD_STEP_PROJECT', '0') == '1'
def project_step_feasible(dphi, wall_grads, thresh=2e-3):
    """Remove from the STEP any component that moves into an active soft wall (cone/plane; the standoff
    wall is handled by the active-set machinery below in activeset mode)."""
    d = np.array(dphi, dtype=float)
    for gc in wall_grads:
        gc = np.asarray(gc, dtype=float); n2 = float((gc * gc).sum())
        if n2 < thresh ** 2: continue
        a = float((d * gc).sum())
        if a > 0: d = d - (a / n2) * gc
    return d

def clip_activity(phi, zs, eps=5e-5):
    """Number of raw control points sitting on a forward-map clip bound (a kink for autograd)."""
    import torch
    from invdes_tools import _lower_clip_x, PLANE_MARGIN_DEFAULT
    q = np.asarray(phi); Nz, Nc, _ = q.shape
    xclip = _lower_clip_x(torch.as_tensor(np.asarray(zs))[:, None, None].expand(Nz, Nc, 1).double()).numpy()[:, :, 0]
    clipLevel = np.concatenate([np.linspace(0, 0.008, Nc // 2), np.linspace(0.008, 0, (Nc + Nc % 2) // 2)])
    ax = int(((q[:, :, 0] - xclip) < eps).sum()); ay = int(((q[:, 1:-1, 1] - clipLevel[None, 1:-1]) < eps).sum())
    ap = int((((q[:, :, 0] - np.sqrt(2 * PLANE_MARGIN_DEFAULT ** 2)) - q[:, :, 1]) < eps).sum())
    return ax, ay, ap

# ---------------------------------------------------------------------------------------------
# active-set standoff wall
# ---------------------------------------------------------------------------------------------
def wall_rows(phi, zs, band, n_q=256, n_z=96):
    """Dense-surface standoff constraints g_k = |p_k - ion| - R_REQ (mm) for every sample with
    g_k < band, with their EXACT Jacobian rows dg_k/dphi (autograd through forward_phi_map and the
    same SurfaceSampler(256x96, full z) that min_ion_distance uses, so guard and projection agree).
    Returns (g (m,), J (m, Nz*Nc*2), d_min)."""
    import torch
    from invdes_tools import forward_phi_map
    phi_t = torch.as_tensor(np.asarray(phi, dtype=float), dtype=torch.float64).requires_grad_(True)
    cp, _ = forward_phi_map(phi_t, zs)
    s = SurfaceSampler(cp.detach().numpy(), zs, n_q=n_q, n_z=n_z, z_window=None)
    p = s.points(cp)
    d = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + (p[..., 2] - Z_ION) ** 2).reshape(-1)
    g = d.detach().numpy() - R_REQ
    idx = np.nonzero(g < band)[0]
    global _LAST_ROWS; _LAST_ROWS = (s, idx)
    J = np.zeros((len(idx), phi_t.numel()))
    if len(idx):
        dk = d[torch.as_tensor(idx)]
        try:
            (Jt,) = torch.autograd.grad(dk, phi_t, grad_outputs=torch.eye(len(idx), dtype=torch.float64), is_grads_batched=True)
            J = Jt.reshape(len(idx), -1).numpy()
        except Exception:
            for i, k in enumerate(idx):
                (gk,) = torch.autograd.grad(d[int(k)], phi_t, retain_graph=True)
                J[i] = gk.reshape(-1).numpy()
    return g[idx], J, float(d.detach().min())

WALL_SIGMA_B = float(os.environ.get('CAD_WALL_SIGMA_B', '0'))     # cp-index width of the smooth retraction modes (0 = raw space)
def wall_modes(phi, zs, sigma_b=None):
    """Basis Bm (Nz*Nc*2, K) of SMOOTH outward-normal displacement modes: one Gaussian window (width sigma_b
    in cp-index units) per control point, times that point's outward normal. The 5-tap sigma=1.5 smoothing
    attenuates a single-cp move ~12x (2-D centre weight 0.085), so least-norm corrections in RAW space are
    10-16x the surface violation (765 nm for 48 nm in the as3 run) and their second-order asymmetry kicks C32;
    a sigma_b=2.5 window is transmitted ~0.7x, so corrections stay ~1.5x the violation."""
    if sigma_b is None: sigma_b = WALL_SIGMA_B
    r = _realized_cps(phi, zs); Nz, Nc, _ = r.shape
    t = np.zeros_like(r); t[:, 1:-1] = r[:, 2:] - r[:, :-2]; t[:, 0] = r[:, 1] - r[:, 0]; t[:, -1] = r[:, -1] - r[:, -2]
    t /= np.linalg.norm(t, axis=2, keepdims=True) + 1e-30
    n = np.stack([t[:, :, 1], -t[:, :, 0]], axis=2)                     # rotate tangent -> normal
    cen = r.mean(axis=1, keepdims=True); n *= np.sign(((r - cen) * n).sum(axis=2, keepdims=True) + 1e-30)   # outward
    n[:, 0] = [1.0, 0.0]; n[:, -1] = [-1.0, 0.0]                        # pinned (y=0) apex points move in x only
    ii, jj = np.meshgrid(np.arange(Nz), np.arange(Nc), indexing='ij')
    cols = []
    for i0 in range(Nz):
        for j0 in range(Nc):
            w = np.exp(-((ii - i0) ** 2 + (jj - j0) ** 2) / (2.0 * sigma_b ** 2))
            cols.append((w[:, :, None] * n).reshape(-1))
    return np.array(cols).T                                             # (Nz*Nc*2, Nz*Nc)

_LAST_ROWS = None
def wall_actual(phi_new, zs, sampler, idx):
    """Actual g at the SAME material samples (sampler frozen at the row-building phi)."""
    import torch
    from invdes_tools import forward_phi_map
    cp = forward_phi_map(torch.as_tensor(np.asarray(phi_new, dtype=float)), zs)[0].detach(); p = sampler.points(cp)
    return (torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + (p[..., 2] - Z_ION) ** 2).reshape(-1).numpy() - R_REQ)[idx]

def enforce_halfspaces(v, A, b, n_sweep=300, eps=1e-8, Bm=None):
    """MINIMAL-NORM modification of v such that A_k . v >= b_k for every row k (in the smooth-mode metric when
    Bm is given: v + Bm c with |c| minimal). Solved on the dual (lambda >= 0, c = Ac^T lambda) by projected
    Gauss-Seidel -- the standard LCP contact solver -- so rows end exactly ON the wall (lambda>0) or naturally
    outside (lambda=0); sequential POCS sweeps in a broad basis overshoot (tip parked 99 nm off the wall).
    Degenerate rows (dead cps) are dropped. Returns (v, n_sweeps, max_residual_violation)."""
    v0 = np.array(v, dtype=float).reshape(-1)
    if A.shape[0] == 0: return v0, 0, 0.0
    Ac = A @ Bm if Bm is not None else A
    r = b - A @ v0                                   # required increase per row; > 0 means violated
    G = Ac @ Ac.T; dg = np.diag(G).copy(); ok = dg > 1e-6 * dg.max()
    if r[ok].max() <= eps: return v0, 0, 0.0
    idx = np.nonzero(ok)[0]; G = G[np.ix_(idx, idx)]; dg = dg[idx]; rr = r[idx]; lam = np.zeros(len(idx)); sweep = 0
    for sweep in range(1, n_sweep + 1):
        for k in range(len(idx)):
            lam[k] = max(0.0, lam[k] - (G[k] @ lam - rr[k]) / dg[k])
        viol = rr - G @ lam
        if viol.max() <= eps: break
    c = Ac[idx].T @ lam
    return v0 + (Bm @ c if Bm is not None else c), sweep, float(max(viol.max(), 0.0))

def project_tangent(v, A, Bm=None):
    """Make v tangent to the active wall rows (A v = 0) with the smallest modification (in the smooth-mode
    subspace when Bm is given); degenerate rows dropped."""
    v = np.array(v, dtype=float); vf = v.reshape(-1)
    if A.shape[0] == 0: return v
    rn = np.sqrt((A * A).sum(1)); keep = rn > 1e-3 * rn.max(); A = A[keep]
    Ac = A @ Bm if Bm is not None else A
    M = Ac @ Ac.T; M[np.diag_indices_from(M)] += 1e-8 * np.trace(M) / A.shape[0]
    c = -Ac.T @ np.linalg.solve(M, A @ vf)
    return (vf + (Bm @ c if Bm is not None else c)).reshape(v.shape)

def retract_wall(phi, zs, max_iter=6, neutral=(), Bm=None, band=5e-5):
    """Exact restoration of the standoff wall after a step: Newton iterations of the minimal-norm INEQUALITY
    problem  g_k + J_k.dphi >= WALL_TARGET  over the dense-surface rows within `band` of the wall (dual
    projected Gauss-Seidel, raw space; Bm optional). Only the binding rows move -- solving the rows as
    EQUALITIES (the 09/10 attempts 1-4) forced nearly-parallel adjacent samples to hit individual targets,
    which needs the tiny-sensitivity 'difference' direction: 600 nm / dC32 1.5e-3 for a 29 nm violation,
    20 um for 131 nm. Measured with the inequality solve: 50 nm / dC32 1e-6 and 215 nm / 2e-5.
    `neutral` is accepted for API compatibility and ignored (equality neutrality rows are ill-conditioned).
    Returns (phi, info)."""
    phi = np.array(phi, dtype=float); info = dict(n_newton=0, viol_pre_nm=0.0, corr_nm=0.0, n_rows=0, dmin_pre_um=None)
    for k in range(max_iter):
        g, J, dmin = wall_rows(phi, zs, band=band)
        if k == 0: info['viol_pre_nm'] = float(max(0.0, -g.min()) * 1e6) if len(g) else 0.0; info['n_rows'] = int((g < 0).sum()); info['dmin_pre_um'] = dmin * 1e3
        if len(g) == 0 or g.min() >= -1e-7: break
        dphi, nsw, resid = enforce_halfspaces(np.zeros(phi.size), J, WALL_TARGET - g, Bm=Bm)
        cap = max(50.0 * float(-g.min()), 5e-5); mx = float(np.abs(dphi).max())
        if mx > cap:
            print(f'    [retract] WARNING correction {mx*1e6:.0f} nm for a {-g.min()*1e6:.1f} nm violation (rows {len(g)}, sweeps {nsw}, resid {resid*1e6:.2f} nm) -- capped to {cap*1e6:.0f} nm', flush=True)
            dphi = dphi * (cap / mx); info['capped'] = info.get('capped', 0) + 1
        phi = phi + dphi.reshape(phi.shape); info['corr_nm'] += mx * 1e6 if mx <= cap else cap * 1e6; info['n_newton'] += 1
    return phi, info

def run(engine, phi, zs, n_iters, outdir, tag, extra_cfg=None, until_compliant=False, max_iters=None,
        fixed=None, it_offset=0, on_iter=None):
    """n_iters = minimum iterations; if until_compliant, keep iterating past n_iters until the
    evaluated iterate has |C32|<=cap3 and |C42|<=cap4 (caps = 10% of init, or `fixed`=(c22_b,cap3,cap4)).
    max_iters bounds the total; it_offset numbers the iterations (resumed runs); on_iter(it) is called
    after each iteration's files are written."""
    os.makedirs(outdir, exist_ok=True)
    phi = np.array(phi, dtype=float); rows = []
    adam_m = np.zeros_like(phi); adam_v = np.zeros_like(phi); adam_t = 0; consec_rej = 0
    lr_backoff = 1.0; settle_halve = int(os.environ.get('CAD_SETTLE_HALVE', '0')); n_rej_total = 0
    c22_b = cap3 = cap4 = None
    if fixed is not None: c22_b, cap3, cap4 = fixed; engine.c22_b = c22_b
    if max_iters is None: max_iters = n_iters
    compliant_final = None
    csvf = open(f'{outdir}/metrics_{tag}.csv', 'w', newline=''); cw = csv.writer(csvf)
    cw.writerow(['it', 'C22', 'C32', 'C42', 'a2', 'a3', 'dmin_um', 'accepted', 't_iter', 't_solve', 't_grads', 't_step', 'ncorr', 'g_clean_norm'])
    T0 = time.time()
    print(f'[{tag}] wall mode {WALL_MODE}: R_REQ={R_REQ*1e3:.3f} um, tol {WALL_TOL*1e6:.0f} nm, band_g {WALL_BAND_G*1e6:.0f} nm, band_s {WALL_BAND_S*1e3:.1f} um, pen_weight {HP["pen_weight"]}', flush=True)
    it = it_offset - 1
    while True:
        it += 1
        if it - it_offset >= max_iters: print(f'[{tag}] reached max_iters={max_iters} -- stopping', flush=True); break
        t_it = time.time()
        r = engine.evaluate(phi)
        C22, C32, C42 = r['C22'], r['C32'], r['C42']
        if c22_b is None:
            c22_b = C22; cap3 = HP['cap_frac'] * abs(C32); cap4 = HP['cap_frac'] * abs(C42)
            print(f'[{tag}] baseline C22={c22_b:.6f}; caps |C32|<={cap3:.3e} |C42|<={cap4:.3e}', flush=True)
        a2, a3 = a2a3(C22, C32, C42)
        compliant = (abs(C32) <= cap3) and (abs(C42) <= cap4)
        if it - it_offset >= n_iters - 1 and (compliant or not until_compliant):
            tm = r.get('timings', {})
            row = dict(it=it, C22=C22, C32=C32, C42=C42, a2=a2, a3=a3, dmin_um=min_ion_distance(phi, zs, z_window=None) * 1e3, accepted=None, t_iter=time.time() - t_it,
                       t_solve=tm.get('t_solve', float('nan')), t_grads=tm.get('t_grads', float('nan')), t_step=0.0, ncorr=0.0, g_clean_norm=float('nan'), timings=tm, compliant=compliant, final=True)
            rows.append(row); cw.writerow([row[k] for k in ['it', 'C22', 'C32', 'C42', 'a2', 'a3', 'dmin_um', 'accepted', 't_iter', 't_solve', 't_grads', 't_step', 'ncorr', 'g_clean_norm']]); csvf.flush()
            np.savetxt(f'{outdir}/phi_{tag}_final.txt', phi.reshape(-1, 2))
            print(f'[{tag}] it {it}: C22={C22:.6f} C32={C32:+.4e} C42={C42:+.4e} a2={a2:+.3e} compliant={compliant} -> FINAL (no further step)', flush=True)
            compliant_final = compliant
            if on_iter: on_iter(it)
            break
        if it - it_offset >= n_iters - 1 and not compliant:
            print(f'[{tag}] it {it}: NOT compliant (|C32| {abs(C32):.2e} vs cap {cap3:.2e}, |C42| {abs(C42):.2e} vs cap {cap4:.2e}) -- continuing', flush=True)
        t_s = time.time()
        g_clean, n_c = clip_part(np.asarray(r['g_clean']), HP['budget_clean'])
        g32, g42 = np.asarray(r['g32']), np.asarray(r['g42'])
        Bm = None
        if WALL_MODE == 'activeset':
            pen, g_pen = 0.0, np.zeros_like(phi)
            gw, Jw, ddense = wall_rows(phi, zs, WALL_BAND_S)
            if WALL_SIGMA_B > 0: Bm = wall_modes(phi, zs)
        else:
            pen, g_pen, ddense = distance_penalty_grad(phi, zs, R_soft=HP['pen_rsoft'], tau=HP['pen_tau'], weight=HP['pen_weight'], freeze_bottom=False, z_window=None)
            gw, Jw = np.zeros(0), np.zeros((0, phi.size))
        pcone, g_cone, _ = cone_penalty_grad(phi, zs, weight=HP['cone_weight'], freeze_bottom=False)
        pplane, g_plane, _ = plane_penalty_grad(phi, zs, weight=HP['plane_weight'], margin_foot=HP['margin_foot'], freeze_bottom=False)
        pcurv, g_curv, _ = curvature_penalty_grad(phi, zs, weight=HP['curv_weight'], freeze_bottom=False)
        g_obj = project_feasible_grad(g_clean, [g_pen, g_cone, g_plane])
        g_rest = g_obj + g_pen + g_cone + g_plane + g_curv
        # (1) active-set gradient projection: descent (-g_rest) must not move active rows inward
        act = gw <= WALL_BAND_G; n_act = int(act.sum()); n_sw_g = 0
        if WALL_MODE == 'activeset' and n_act:
            g_rest, n_sw_g, _ = enforce_halfspaces(g_rest, -Jw[act], np.zeros(n_act)); g_rest = g_rest.reshape(phi.shape)
        lr = HP['lr'] * lr_backoff
        if settle_halve and until_compliant and it - it_offset >= n_iters:   # settle phase: halve lr every settle_halve extra its
            lr *= 0.5 ** ((it - it_offset - n_iters) // settle_halve + 1)
        if consec_rej >= 3:
            print(f'[{tag}] it {it}: wedge escape (SGD fallback + Adam reset)', flush=True)
            adam_m = np.zeros_like(phi); adam_v = np.zeros_like(phi); adam_t = 0
        # orthogonal actuation: deflate span{g32,g42} out of what Adam integrates
        Gsp = np.stack([g32.ravel(), g42.ravel()]); Msp = Gsp @ Gsp.T
        cf = np.linalg.lstsq(Msp, Gsp @ g_rest.ravel(), rcond=1e-10)[0]
        g_rest = g_rest - (cf[0] * g32 + cf[1] * g42)
        if consec_rej < 3:
            mc = 0.9 * adam_m + 0.1 * g_rest; vc = 0.999 * adam_v + 0.001 * g_rest * g_rest; tc = adam_t + 1
            mh = mc / (1 - 0.9 ** tc); vh = vc / (1 - 0.999 ** tc)
            dphi_rest = -lr * mh / (np.sqrt(vh) + 1e-8); adam_cand = (mc, vc, tc)
        else:
            dphi_rest = -lr * g_rest; adam_cand = None
        # (2a) linearized wall feasibility of the Adam step BEFORE the controller sees it
        n_sw_s = 0
        if WALL_MODE == 'activeset' and len(gw):
            dphi_rest, n_sw_s, _ = enforce_halfspaces(dphi_rest, Jw, -gw); dphi_rest = dphi_rest.reshape(phi.shape)
        # predictive band controller (run_campaign_bem.py semantics)
        v32, v42 = g32.ravel(), g42.ravel(); d = []
        for val, cap_l, gv in ((C32, cap3, v32), (C42, cap4, v42)):
            pred = val + float(gv @ dphi_rest.ravel())
            if abs(val) > cap_l: tgt = HP['kappa'] * val
            elif abs(pred) > 0.7 * cap_l: tgt = np.sign(pred) * 0.5 * cap_l
            else: tgt = pred
            d.append(tgt - pred)
        corr_cap = 0.6 * np.linalg.norm(dphi_rest.ravel())
        tgt32, tgt42 = C32 + float(v32 @ dphi_rest.ravel()) + d[0], C42 + float(v42 @ dphi_rest.ravel()) + d[1]
        def apply_proj(dv):
            dv = np.array(dv, dtype=float)
            if NORMAL_ONLY: dv = project_normal(dv, phi, zs)
            if STEP_PROJECT: dv = project_step_feasible(dv, [g_pen, g_cone, g_plane])
            if WALL_MODE == 'activeset' and len(gw): dv = enforce_halfspaces(dv, Jw, -gw)[0].reshape(phi.shape)
            return dv
        n_ctrl = 0
        if WALL_MODE == 'activeset':
            # fixed-point controller: actuators tangent to the active wall rows and passed through the SAME projections as the
            # step; iterate until the linear prediction of the realized step meets the target (a one-shot correction is
            # partly undone by the normal-only / wall projections, which is why C42 was not being controlled)
            Ja = Jw[act] if n_act else np.zeros((0, phi.size))
            g32a, g42a = apply_proj(project_tangent(g32, Ja)), apply_proj(project_tangent(g42, Ja)); A32, A42 = g32a.ravel(), g42a.ravel()
            M = np.array([[v32 @ A32, v32 @ A42], [v42 @ A32, v42 @ A42]]); sv = np.linalg.svd(M, compute_uv=False)
            Minv = np.linalg.inv(M) if sv.min() > 1e-6 * sv.max() else np.linalg.pinv(M, rcond=0.05)
            # the RETRACTION (exact wall restoration, smooth-mode basis so a 1-2 sample residual costs ~1.5x its size in raw
            # moves instead of 10-16x) is part of the loop, so its first-order C32/C42 effect is compensated in the same step
            dphi_lin = apply_proj(dphi_rest); corr = np.zeros_like(phi)
            phi_new, rinfo = retract_wall(phi + dphi_lin, zs, Bm=Bm); dphi = phi_new - phi
            for n_ctrl in range(1, 6):
                miss = np.array([tgt32 - (C32 + float(v32 @ dphi.ravel())), tgt42 - (C42 + float(v42 @ dphi.ravel()))])
                if abs(miss[0]) < 0.02 * cap3 and abs(miss[1]) < 0.02 * cap4: break
                ab = Minv @ miss; step_c = ab[0] * g32a + ab[1] * g42a
                room = corr_cap - float(np.linalg.norm(corr.ravel())); ns = float(np.linalg.norm(step_c.ravel()))
                if room <= 0: break
                if ns > room: step_c = step_c * (room / ns)
                corr = corr + step_c; dphi_lin = apply_proj(dphi_rest + corr)
                phi_new, rinfo = retract_wall(phi + dphi_lin, zs, Bm=Bm); dphi = phi_new - phi
            ncorr = float(np.linalg.norm(corr.ravel()))
        else:
            M = np.array([[v32 @ v32, v32 @ v42], [v42 @ v32, v42 @ v42]])
            w, V = np.linalg.eigh(M); corr = None
            if w.min() > 1e-12 * w.max():
                ab = np.linalg.solve(M, np.array(d)); cand = ab[0] * g32 + ab[1] * g42
                if np.linalg.norm(cand.ravel()) <= corr_cap: corr = cand
            if corr is None:
                keep = w > 0.05 * w.max(); Minv = (V[:, keep] / w[keep]) @ V[:, keep].T
                ab = Minv @ np.array(d); corr = ab[0] * g32 + ab[1] * g42
            ncorr = float(np.linalg.norm(corr.ravel()))
            if ncorr > corr_cap > 0: corr = corr * (corr_cap / ncorr)
            dphi = dphi_rest + corr
            if NORMAL_ONLY: dphi = project_normal(dphi, phi, zs)
            if STEP_PROJECT: dphi = project_step_feasible(dphi, [g_pen, g_cone, g_plane])
        if WALL_MODE != 'activeset': phi_new = phi + dphi
        if os.environ.get('CAD_DEBUG_WALL') == '1' and WALL_MODE == 'activeset' and len(gw):
            _smp, _idx = _LAST_ROWS if _LAST_ROWS is not None and len(_LAST_ROWS[1]) == len(gw) else (None, None)
            lin = gw + Jw @ dphi_lin.ravel(); act = wall_actual(phi + dphi_lin, zs, _smp, _idx) if _smp is not None else lin * np.nan
            k = np.argsort(lin)[:3]
            print(f'    [wall-debug] step: linear min(g+Jd) {lin.min()*1e6:+.2f} nm | same-samples actual min {np.nanmin(act)*1e6:+.2f} nm | '
                  f'fresh-sampler dmin before retraction {(min_ion_distance(phi + dphi_lin, zs, z_window=None)-R_REQ)*1e6:+.2f} nm | 3 lowest rows (lin/act nm): '
                  f'{[(round(lin[i]*1e6,1), round(act[i]*1e6,1)) for i in k]} | dphi_lin max {np.abs(dphi_lin).max()*1e6:.0f} nm norm {np.linalg.norm(dphi_lin)*1e6:.0f} nm', flush=True)
        if WALL_MODE != 'activeset': rinfo = dict(n_newton=0, viol_pre_nm=0.0, corr_nm=0.0, n_rows=0)
        pred32, pred42 = C32 + float(v32 @ dphi.ravel()), C42 + float(v42 @ dphi.ravel())    # linear prediction of the realized step
        d_new = min_ion_distance(phi_new, zs, z_window=None); d_cur = min_ion_distance(phi, zs, z_window=None)
        sp_new = min_spacing(phi_new, zs) if MIN_SPACING > 0 else 1.0
        r_hard = R_REQ - WALL_TOL if WALL_MODE == 'activeset' else R_REQ
        feas = (d_new >= r_hard and cone_clearance(phi_new, zs) > 0 and plane_clearance(phi_new, zs, margin_foot=HP['margin_foot']) > 0 and sp_new >= MIN_SPACING)
        accepted = False
        if not feas and d_cur < r_hard and d_new > d_cur:
            print(f'[{tag}] it {it}: infeasible-state escape', flush=True); accepted = True
        elif not feas:
            print(f'[{tag}] it {it}: step REJECTED (dmin {d_new*1e3:.4f} um, min spacing {sp_new*1e3:.2f} um, cone {cone_clearance(phi_new, zs)*1e3:+.2f} um, plane {plane_clearance(phi_new, zs, margin_foot=HP["margin_foot"])*1e3:+.2f} um) -- lr backoff', flush=True); consec_rej += 1; n_rej_total += 1
            lr_backoff = max(lr_backoff * 0.5, 1.0 / 64)
        else:
            accepted = True
        if accepted:
            phi = phi_new; consec_rej = 0; lr_backoff = min(1.0, lr_backoff * 1.4)
            if adam_cand is not None: adam_m, adam_v, adam_t = adam_cand
        t_step = time.time() - t_s; t_iter = time.time() - t_it
        tm = r.get('timings', {})
        row = dict(it=it, C22=C22, C32=C32, C42=C42, a2=a2, a3=a3, dmin_um=ddense * 1e3, accepted=accepted, t_iter=t_iter,
                   t_solve=tm.get('t_solve', float('nan')), t_grads=tm.get('t_grads', float('nan')), t_step=t_step, ncorr=ncorr, g_clean_norm=n_c, timings=tm,
                   lr=lr, step_max_um=float(np.abs(dphi).max()) * 1e3, n_rej_total=n_rej_total, dmin_new_um=d_new * 1e3,
                   wall_rows=int(len(gw)), wall_active=n_act, ctrl_passes=n_ctrl, ctrl_tgt32=tgt32, ctrl_tgt42=tgt42, ctrl_pred32=pred32, ctrl_pred42=pred42, wall_sweeps_grad=n_sw_g, wall_sweeps_step=n_sw_s, **{f'retract_{k}': v for k, v in rinfo.items()})
        rows.append(row)
        cw.writerow([row[k] for k in ['it', 'C22', 'C32', 'C42', 'a2', 'a3', 'dmin_um', 'accepted', 't_iter', 't_solve', 't_grads', 't_step', 'ncorr', 'g_clean_norm']]); csvf.flush()
        print(f'[{tag}] it {it}: C22={C22:.6f} C32={C32:+.4e} C42={C42:+.4e} a2={a2:+.3e} dmin={ddense*1e3:.4f}um acc={accepted} '
              f't_iter={t_iter:.0f}s (solve {row["t_solve"]:.0f}s, grads {row["t_grads"]:.0f}s, step {t_step:.1f}s)  |g|={n_c:.2f} corr={ncorr:.2e} lr={lr:.1e} step_max={float(np.abs(dphi).max())*1e3:.2f}um '
              f'clips(x,y,plane)={clip_activity(phi, zs)} wall[rows {len(gw)} active {n_act} viol_pre {rinfo["viol_pre_nm"]:.1f}nm newton {rinfo["n_newton"]} corr {rinfo["corr_nm"]:.1f}nm] dmin_new={d_new*1e3:.4f}um ctrl[{n_ctrl} passes; C32 tgt {tgt32:+.2e} pred {pred32:+.2e} | C42 tgt {tgt42:+.2e} pred {pred42:+.2e}]', flush=True)
        np.savetxt(f'{outdir}/phi_{tag}_it{it}.txt', phi.reshape(-1, 2))   # phi AFTER step it (input to it+1)
        if on_iter: on_iter(it)
    json.dump({'tag': tag, 'HP': HP, 'R_REQ': R_REQ, 'wall_mode': WALL_MODE, 'wall_tol_nm': WALL_TOL * 1e6, 'wall_band_g_nm': WALL_BAND_G * 1e6, 'wall_band_s_um': WALL_BAND_S * 1e3, 'wall_sigma_b': WALL_SIGMA_B,
               'c22_base': c22_b, 'cap3': cap3, 'cap4': cap4, 'rows': rows, 'compliant_final': compliant_final,
               'total_s': time.time() - T0, 'n_iters_min': n_iters, 'until_compliant': until_compliant, 'it_offset': it_offset, **(extra_cfg or {})}, open(f'{outdir}/summary_{tag}.json', 'w'), indent=1, default=float)
    return rows
