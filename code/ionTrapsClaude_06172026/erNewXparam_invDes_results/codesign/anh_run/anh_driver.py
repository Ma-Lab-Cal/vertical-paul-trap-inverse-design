"""anh_driver.py -- RF/DC coupled inverse design on the shared C4 BEM (Modal app codesign-anh) with the
ANHARMONICITY objective (user spec 2026-09-21, pkg/anh_objective.py):

  principal goal (floors): |C22| >= (1 - tol) C22_init   and   axial DC curvature C2 >= (1 - tol) C2max_init,
  targets: RF a2 A^2 <= 7e-10, RF a3 A^3 <= 1e-17 (identically 0), DC a2 A^2 <= 2e-8, |DC a3 A^3| <= 1e-12
  (SI Table S1 / 10), with IN, OUT, TOWER(+podium) and CENTER/GROUND biasable in [-10, 10] V.
  Stop when every condition is met on the evaluated state, or after --iters iterations.

Loop = co_driver method A on the mesh_v2 conventions (FastWedge / JointMeshV2, the surrogate-era electrode
model): one joint evaluation per candidate (all sectors, DC drive); RF block = cad_protocol2 active-set step
(Adam, standoff wall, band controller on C32 / C42 whose C42 cap IS the RF a2 target) carrying the linearised
floor rows (C22, C2max) and the shim rows when close; DC block = Adam + OSQP projection (gap constraints +
the same linearised rows), simultaneous, fresh-mesh acceptance against the RF-only candidate.
Every iteration persists phi_it*.txt, spec_gen*.npz, podium_it*.wkt, C_it*.npy, metrics.csv, history.json,
checkpoint.pkl in runs_anh/<tag>/.  Final: fine-mesh certification of init and final (final_fine.json).
Run with cwd = /home/openam/Desktop/Nate/ionTrapsSurrogate.
2026-09-30: --dc-only (ablation): the RF block is skipped entirely (phi frozen); mirror of --rf-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
SUR = '/home/openam/Desktop/Nate/ionTrapsSurrogate'
for p in (os.path.join(CO, 'pkg'), SUR):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('CAD_MIN_SPACING_UM', '0.3')          # the seed blade's knot spacing is 0.80 um: the CAD campaign's 0.8 um guard stalls the RF block
import co_driver as CD                                          # noqa: E402  (sets the cad_protocol2 env, imports G / P)
import functools                                                # noqa: E402
import co_eval                                                  # noqa: E402
import invdes_tools as IT                                       # noqa: E402
import constraint_tools as CT                                   # noqa: E402


Z_CENTRES = None          # capsule exclusion: centres (mm) of the 75-um spheres along the allowed ion-height range


def install_capsule(z_min, z_max, step=0.010):
    """Exclusion zone = union of the standoff spheres for every admissible ion height (a sphere stretched along z):
    the wall rows, the retraction and the hard guard of cad_protocol2 are evaluated at a ladder of sphere centres
    (10 um apart: sagitta 0.17 um) and combined."""
    global Z_CENTRES
    Z_CENTRES = np.arange(z_min, z_max + 1e-9, step)
    P = CD.P
    if not hasattr(P, '_wall_rows_point'):
        P._wall_rows_point, P._retract_point, P._min_dist_point = P.wall_rows, P.retract_wall, CT.min_ion_distance

    def wall_rows_capsule(phi, zs, band, **kw):
        n_par = int(np.asarray(phi).size)
        gs, Js, dd = [], [], np.inf
        for zc in Z_CENTRES:
            P.Z_ION = float(zc)
            g, J, d = P._wall_rows_point(phi, zs, band, **kw)
            g = np.atleast_1d(np.asarray(g, float))
            gs.append(g)
            Js.append(np.asarray(J, float).reshape(len(g), n_par))
            dd = min(dd, float(d))
        return np.concatenate(gs), np.vstack(Js), dd

    def retract_capsule(phi, zs, **kw):
        return P._retract_point(phi, zs, **kw)          # retract_wall calls the (capsule) wall_rows of the module namespace

    def min_dist_capsule(phi, zs, **kw):
        best = np.inf
        for zc in Z_CENTRES:
            CT.Z_ION = float(zc)
            best = min(best, P._min_dist_point(phi, zs, **kw))
        return best
    P.wall_rows, P.retract_wall, P.min_ion_distance = wall_rows_capsule, retract_capsule, min_dist_capsule


def update_capsule(z, half=0.010, step=0.005):
    """Option (a): the capsule follows the current ion height, spanning +-half (mm) around it."""
    global Z_CENTRES
    Z_CENTRES = z + np.arange(-half, half + 1e-9, step)


def set_ion_height(z_ion):
    """Re-anchor EVERYTHING that references the ion position (mm above the trench floor): the multipole origin sent
    to the BEM server, the clearance clip of the blade forward map, the 75 um standoff sphere (wall rows, retraction,
    hard guard) and the optical-access cone apex.  The x = y plane clearance does not depend on the ion."""
    z = float(z_ion)
    ion = np.array([0.0, 0.0, z])
    co_eval.X0 = ion                                            # payload x0 (co_eval._run reads the module global)
    IT.Z_ION = z                                                # forward map: ion-clearance ball
    CT.Z_ION = z                                                # min_ion_distance, distance penalties
    CT.ION = ion
    CD.P.Z_ION = z                                              # wall_rows / standoff rows in cad_protocol2
    CD.P.cone_penalty_grad = functools.partial(CT.cone_penalty_grad, apex=ion)
    CD.P.cone_clearance = functools.partial(CT.cone_clearance, apex=ion)
    return ion
import anh_objective as AO                                      # noqa: E402
G, P = CD.G, CD.P
from surrogate3d import mesh_v2 as MV, seed as SD               # noqa: E402
from surrogate3d.invdes_api import FastWedge, _push_aside       # noqa: E402
from surrogate3d.evalclient import Evaluator                    # noqa: E402
from shapely import wkt as _wkt                                 # noqa: E402

APP = 'codesign-anh'
WANT = ['C22', 'C32', 'C42', 'C2max', 'Ex', 'Ez11']
KEYS = ['it', 'mode', 'z_ion_um', 'C22', 'C32', 'C42', 'a2rf_A2', 'a2rfP_A2', 'a3rfP_A3', 'C2dc', 'C2dc_max', 'f_axial_MHz', 'a2dc_A2', 'a3dc_A3', 'Ex', 'Ez',
        'Ez11', 'J_rf', 'J_dc', 'J_c', 'C2c', 'C2c_frac', 'Fj', 'chi_r', 'chi_rz', 'sigE', 'chi_rf', 'a2rf_diag_A2', 'Ex_head', 'Ez_head', 'J_shim', 'C3dc', 'C4dc', 'd44', 'd4m4', 'item1_met', 'met_chi_r', 'met_chi_rz', 'met_sigE', 'chi_xx', 'chi_xy', 'chi_xy_between', 'chi_xy_diag', 'chi_xz', 'chi_zz', 'S_r', 'q_z', 'met_C22', 'met_C2dc', 'met_a2rf', 'met_a3rf', 'met_a2dc', 'met_a3dc', 'met_shim', 'all_met', 'dmin_um', 'accepted',
        'dc_scale', 'n_eval', 't_iter', 'N', 'rf_step_max_um', 'dc_step_max_um', 'v_OUT', 'v_IN', 'v_TOW', 'v_GND']


def smooth_step(W, step, sigma_mm=0.02):
    """Gaussian smoothing of a knot displacement along each pad outline (arc length, circular): the linear chart is
    accurate for smooth knot fields only (Adam's per-coordinate normalisation produces knot-scale sign steps)."""
    out = np.array(step, float)
    for nm, ring in (('OUT', W.out0), ('IN', W.inn0)):
        sl = W.sl[nm]
        s = np.asarray(ring.knot_s, float)
        L = float(ring.L)
        d = np.abs(s[:, None] - s[None, :])
        d = np.minimum(d, L - d)
        K = np.exp(-0.5 * (d / sigma_mm) ** 2)
        K /= K.sum(1, keepdims=True)
        out[sl] = K @ out[sl]
    return out


GND_ISLAND_MIN = 5e-3     # mm^2: ground islands smaller than this are modelled as floor (the mesh_v2 ground-fill opening
                          # rule makes such islands appear / vanish with ~1 um pad moves: a 320 um^2 island 90 um from the
                          # axis shifts the axial curvature by 3.6 %, so the model must be made single-valued)


def sanitize_ground(jm, W, h):
    """Replace small ground islands by floor panels (z = 0); updates the joint mesh and the wedge's affine field."""
    from shapely.geometry import Point
    from shapely.prepared import prep
    from shapely.ops import unary_union
    gnd = jm.polys['gnd']
    parts = list(gnd.geoms) if hasattr(gnd, 'geoms') else [gnd]
    small = [g for g in parts if g.area < GND_ISLAND_MIN]
    if not small:
        return jm, 0
    T, tag = jm.tris, jm.tag
    n_dc0 = len(jm.dc_idx)
    keep = np.ones(n_dc0, bool)
    idx = np.nonzero((tag[:n_dc0] == 'GND_top') | (tag[:n_dc0] == 'GND_wall'))[0]
    cen = T[idx].mean(1)
    for g in small:
        gp = prep(g.buffer(3e-4))
        drop = np.array([gp.contains(Point(c[0], c[1])) for c in cen])
        keep[idx[drop]] = False
    new_floor = np.concatenate([MV.graded_mesh(g, 1.2 * h, 0.0) for g in small])
    new_floor = new_floor[G._nondegenerate(new_floor)]
    fam_gnd = MV.FAMILIES.index('GND')
    tris = np.concatenate([T[:n_dc0][keep], new_floor, T[n_dc0:]])
    family = np.concatenate([jm.family[:n_dc0][keep], np.full(len(new_floor), fam_gnd), jm.family[n_dc0:]])
    copy = np.concatenate([jm.copy[:n_dc0][keep], np.zeros(len(new_floor), int), jm.copy[n_dc0:]])
    tagn = np.concatenate([tag[:n_dc0][keep], np.array(['FLOOR'] * len(new_floor)), tag[n_dc0:]]).astype(str)
    n_dc = int(keep.sum()) + len(new_floor)
    jm.tris, jm.family, jm.copy, jm.tag, jm.N = tris, family, copy, tagn, len(tris)
    jm.dc_idx, jm.tow_idx = np.arange(n_dc), np.arange(n_dc, jm.N)
    jm.counts = {k: int((jm.tag == k).sum()) for k in np.unique(jm.tag)}
    jm.counts.update(dc=n_dc, tower=jm.N - n_dc)
    Vm = tris[:n_dc].reshape(-1, 3)
    Phi2 = W.phi_at(Vm[:, :2], np.repeat(jm.tag[:n_dc], 3))
    Phi = np.zeros((len(Vm), 3, W.n_par))
    Phi[:, :2, :] = Phi2
    W.Phi, W.movable, W.tris0, W.N = Phi, np.ones(n_dc, bool), tris[:n_dc], n_dc
    jm.polys['gnd'] = unary_union([g for g in parts if g.area >= GND_ISLAND_MIN])
    jm.n_islands = len(small)
    return jm, len(small)


CAP_REMESH = os.environ.get('ANH_CAP_REMESH', '1') != '0'


def remesh_cap(jm, h):
    """Replace the builder's blade-cap panels (concentric scaled rings of the thin top outline: hundreds of
    sliver panels with < 1 um altitude on 30 um edges) by a graded triangulation of the same cap polygon.
    The sliver rows make the dense BEM system near-singular for some blade shapes (2026-09-23, ANH12 it 14:
    a 0.2 um blade move flipped C32 by 3e-3 and halved C2max; without the cap both meshes agree to 0.2 %).
    The new cap panels are static tower panels: their slots in the blade-shape gradient are zero."""
    import types
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    m = jm.tag == 'CAP'
    if not m.any():
        return jm
    n_dc = len(jm.dc_idx)
    n_cap = int(m.sum())
    z_cap = float(jm.tris[m][:, :, 2].mean())
    cap_poly = unary_union([Polygon(t[:, :2]) for t in jm.tris[m]]).buffer(1e-6).buffer(-1e-6).buffer(0)
    new = np.concatenate([MV.graded_mesh(g, h, z_cap) for g in (cap_poly.geoms if hasattr(cap_poly, 'geoms') else [cap_poly]) if g.area > 1e-7])
    new = new[G._nondegenerate(new)]
    fam_pil = MV.FAMILIES.index('PIL')
    keep = ~m
    i_cap = np.nonzero(m[n_dc:])[0]                       # cap slots inside the tower block (builder order: blade, cap, strip)
    jm.tris = np.concatenate([jm.tris[keep], new])
    jm.family = np.concatenate([jm.family[keep], np.full(len(new), fam_pil)])
    jm.copy = np.concatenate([jm.copy[keep], np.zeros(len(new), int)])
    jm.tag = np.concatenate([jm.tag[keep], np.array(['CAP'] * len(new))]).astype(str)
    jm.N = len(jm.tris)
    jm.tow_idx = np.arange(n_dc, jm.N)
    jm.counts = {k: int((jm.tag == k).sum()) for k in np.unique(jm.tag)}
    jm.counts.update(dc=n_dc, tower=jm.N - n_dc)
    jm.n_cap_builder, jm.i_cap_builder, jm.n_cap_new = n_cap, i_cap, len(new)

    def g_phi(self, dFdx_tower):
        n_pod = int((self.tag[self.tow_idx] == 'POD_top').sum() + (self.tag[self.tow_idx] == 'POD_lip').sum())
        dx = np.asarray(dFdx_tower)[n_pod:len(self.tow_idx) - self.n_cap_new]          # blade + strip rows (cap removed)
        full = np.zeros((len(dx) + self.n_cap_builder,) + dx.shape[1:])
        mask = np.ones(len(full), bool)
        mask[self.i_cap_builder - n_pod] = False
        full[mask] = dx
        return self.builder.vjp(self.phi, full)
    jm.g_phi = types.MethodType(g_phi, jm)
    return jm


def build_jm(W, bld, phi, pod, h):
    jm = MV.JointMeshV2(W, bld, phi, pod, h)
    jm, _ = sanitize_ground(jm, W, h)
    if CAP_REMESH:
        jm = remesh_cap(jm, h)
    return jm


def rss_gb():
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e9
    except Exception:
        return float('nan')


def start_mem_watchdog(limit_gb, log):
    """Exit the driver (checkpoint stays valid; resume with --resume) if its resident memory exceeds limit_gb."""
    import threading

    def run():
        while True:
            time.sleep(5.0)
            r = rss_gb()
            if r > limit_gb:
                log(f'[mem watchdog] RSS {r:.1f} GB > {limit_gb:.0f} GB: exiting (resume from the checkpoint)')
                os._exit(3)
    th = threading.Thread(target=run, daemon=True)
    th.start()


def jdef(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)



class _HttpFn:
    """drop-in for modal.Function: .remote(payload bytes) -> result bytes over HTTP (the Lambda server behind an ssh tunnel)."""

    def __init__(self, url):
        self.url = url.rstrip('/')

    def remote(self, payload: bytes) -> bytes:
        import urllib.request
        req = urllib.request.Request(self.url, data=payload, method='POST', headers={'Content-Type': 'application/octet-stream'})
        with urllib.request.urlopen(req, timeout=1800) as r:
            return r.read()

class Campaign:
    def __init__(self, a):
        self.a = a
        self.z = float(a.z_ion)
        self.ion = set_ion_height(self.z)
        if a.z_opt:
            install_capsule(a.z_min, a.z_max)
            update_capsule(self.z, a.capsule_half)
        self.z_m = self.z_v = 0.0
        self.z_t = 0
        self.outdir = os.path.join(CO, 'runs_anh', a.tag)
        os.makedirs(self.outdir, exist_ok=True)
        start_mem_watchdog(a.mem_limit_gb, self._log)
        self.zs, phi0 = G.load_rf_init()
        self.bld = SD.builder_res(a.nu, a.nv)
        self.h = a.h_pad
        if os.environ.get('CODESIGN_LAMBDA_URL'):                 # 2026-09-28: Lambda A100 server (modal_anh/lambda_server.py) via ssh tunnel
            self.ev = Evaluator(local=True, verbose=False)
            self.ev.local = False
            self.ev.fn = _HttpFn(os.environ['CODESIGN_LAMBDA_URL'])
            print(f'[evaluator] Lambda server at {os.environ["CODESIGN_LAMBDA_URL"]}', flush=True)
        else:
            self.ev = Evaluator(local=False, verbose=False, app=APP)
        self.rf = CD.RFStepper(self.zs, cap3=CD.CAP3, cap4=CD.CAP4, lr=a.rf_lr)
        self.rows, self.hist, self.n_eval, self.it0, self.norm = [], [], 0, 0, None
        self.targets = dict(AO.TARGETS)
        if a.obj == 'fp':
            import fp_objective as FP
            self.targets = dict(FP.TARGETS)
            if a.fp_noregress:
                self.targets['no_regress'] = True
            if a.fp_drop_a3:
                self.targets['a3dc'] = 1e30
            if a.fp_sige_item1:
                self.targets['sigE_item1'] = True
            if a.fp_kerr or a.fp_kerr2:
                self.targets['kerr'] = True
                self.targets['kerr_targets'] = dict(FP.KERR_TARGETS)
            if a.fp_kerr2:
                self.targets['kerr2'] = True
                self.targets['kerr2_targets'] = dict(FP.KERR2_TARGETS)
                self.targets['kerr2_caps'] = dict(FP.KERR2_CAPS)
        ck = os.path.join(self.outdir, 'checkpoint.pkl')
        if a.resume and os.path.exists(ck):
            self._load(ck)
        else:
            if a.init_run:
                src = os.path.join(CO, 'runs_anh', a.init_run)
                self.phi = np.loadtxt(os.path.join(src, 'phi_final.txt')).reshape(13, 30, 2)
                self.spec = G.PadSpec.from_npz(os.path.join(src, 'spec_final.npz'))
                self.podium = _wkt.loads(open(os.path.join(src, 'podium_final.wkt')).read())
            else:
                self.phi = np.array(phi0, float)
                self.spec = G.initial_spec()
                self.podium = G.podium_polygon(self.bld, self.phi)
            if a.c22_floor > 0 and a.c2_floor > 0:
                self.norm = dict(C22_0=float(a.c22_floor), C2_ref=float(a.c2_floor))
            self.W = FastWedge(self.podium, self.spec, h_pad=self.h)
            self.jm = build_jm(self.W, self.bld, self.phi, self.podium, self.h)
            self.dc = CD.DCStepper(self.W.n_par, lr=a.dc_lr, lr_min=a.dc_lr_min, n_sched=a.dc_sched, shim_min=a.shim_min, shim_margin=10.0)
            self.dc.keep_on_reject = bool(getattr(a, 'dc_adam_keep', False))
            if self.norm is not None:
                self._set_cap4()
                self._log(f'[{a.tag}] floors from the command line: C22 >= {self.norm["C22_0"]:.6f}, C2dc >= {self.norm["C2_ref"]:.4e}; init from {a.init_run or "CAD seed"}')
            self._log(f'[{a.tag}] anharmonicity co-design: N={self.jm.N} {self.jm.counts} n_par={self.W.n_par} h_pad={self.h*1e3:.1f} um '
                      f'blade {a.nu}x{a.nv}; targets {self.targets}; tol_keep {a.tol_keep}; w_rf {a.w_rf} w_dc {a.w_dc}')

    # ------------------------------------------------------------------ io
    def _log(self, msg):
        print(msg, flush=True)
        with open(os.path.join(self.outdir, 'log.txt'), 'a') as f:
            f.write(msg + '\n')

    def _save_iter(self, it, row, extra, C=None):
        np.savetxt(os.path.join(self.outdir, f'phi_it{it}.txt'), self.phi.reshape(-1, 2))
        self.spec.to_npz(os.path.join(self.outdir, f'spec_gen{it}.npz'))
        open(os.path.join(self.outdir, f'podium_it{it}.wkt'), 'w').write(self.podium.wkt)
        if C is not None:
            np.save(os.path.join(self.outdir, f'C_it{it}.npy'), np.asarray(C))
        self.rows.append(row)
        self.hist.append(dict(row=row, **extra))
        with open(os.path.join(self.outdir, 'metrics.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(KEYS)
            for r in self.rows:
                w.writerow([r.get(k, '') for k in KEYS])
        json.dump(dict(args=vars(self.a), norm=self.norm, targets=self.targets, history=self.hist, n_eval=self.n_eval),
                  open(os.path.join(self.outdir, 'history.json'), 'w'), indent=1, default=jdef)
        pickle.dump(dict(it=it, phi=self.phi, spec_path=os.path.join(self.outdir, f'spec_gen{it}.npz'), podium=self.podium.wkt,
                         rf=self.rf.state(), dc=self.dc.state(), norm=self.norm, rows=self.rows, hist=self.hist, n_eval=self.n_eval,
                         z=self.z, z_adam=(self.z_m, self.z_v, self.z_t)),
                    open(os.path.join(self.outdir, 'checkpoint.pkl'), 'wb'))

    def _load(self, ck):
        s = pickle.load(open(ck, 'rb'))
        self.phi = s['phi']
        self.spec = G.PadSpec.from_npz(s['spec_path'])
        self.podium = _wkt.loads(s['podium'])
        self.W = FastWedge(self.podium, self.spec, h_pad=self.h)
        self.jm = build_jm(self.W, self.bld, self.phi, self.podium, self.h)
        self.dc = CD.DCStepper(self.W.n_par, lr=self.a.dc_lr, lr_min=self.a.dc_lr_min, n_sched=self.a.dc_sched, shim_min=self.a.shim_min, shim_margin=10.0)
        self.dc.load(s['dc'])
        if self.a.dc_lr_reset:
            self.dc.lr, self.dc.lr_min = self.a.dc_lr, self.a.dc_lr_min
        self.rf.load(s['rf'])
        if self.a.rf_reset:
            self.rf.lr_backoff, self.rf.consec_rej = 1.0, 0
        self.norm, self.rows, self.hist, self.n_eval = s['norm'], s['rows'], s['hist'], s['n_eval']
        if 'z' in s:
            self.z = float(s['z'])
            self.z_m, self.z_v, self.z_t = s.get('z_adam', (0.0, 0.0, 0))
            self.ion = set_ion_height(self.z)
            if self.a.z_opt:
                update_capsule(self.z, self.a.capsule_half)
        if self.a.c22_floor > 0 and self.a.c2_floor > 0:
            self.norm = dict(C22_0=float(self.a.c22_floor), C2_ref=float(self.a.c2_floor))
        self.it0 = int(s['it']) + 1
        self._set_cap4()
        self._log(f'[{self.a.tag}] resumed at it {self.it0} (N={self.jm.N})')

    # ------------------------------------------------------------------ helpers
    def spec_obj(self):
        n = self.norm or dict(C22_0=-1.0, C2_ref=-1.0)
        if self.a.obj == 'fp':
            return dict(mode='fp', C22_0=n['C22_0'], C2_ref=n['C2_ref'], targets=self.targets, w1=self.a.fp_w1, w_s=self.a.fp_ws, f_r_rf=self.a.fp_fr,
                        tol_keep=self.a.tol_keep, shim_min=self.a.shim_min, vmax=self.a.vmax, v_start=getattr(self, 'v_last', None))
        return dict(mode='anh', C22_0=n['C22_0'], C2_ref=n['C2_ref'], targets=self.targets, w_rf=self.a.w_rf, w_dc=self.a.w_dc,
                    kappa_h=self.a.kappa_h, tol_keep=self.a.tol_keep, shim_min=self.a.shim_min, dc_obj=self.a.dc_obj, vmax=self.a.vmax)

    def _set_cap4(self):
        """Band-controller caps from the proxy targets: a2 ~ 3/4 r4 -> |C42/C22| <= T2/(3/4 A^2) x KAPPA4/KAPPA2;
        a3 = r3 a2 with a2 at its target -> |C32/C22| <= T3/(A T2) x KAPPA3/KAPPA2 (never looser than the old CAP3)."""
        T2, T3 = self.targets['a2rf'], self.targets.get('a3rf', 1e-17)
        if self.a.obj == 'fp':                    # worst-angle pseudopotential shift = (sqrt15/2) |c42/c22| A^2 (pure (l,-2) content)
            r4max = T2 / (np.sqrt(15.0) / 2.0 * AO.A_UM ** 2)
            self.rf.cap4 = float(self.a.cap4_margin * r4max * AO.KAPPA[4] / AO.KAPPA[2] * self.norm['C22_0'])
            self.rf.cap3 = float(CD.CAP3)
            return
        r4max = T2 / (0.75 * AO.A_UM ** 2)
        r3max = T3 / (AO.A_UM * T2)
        self.rf.cap4 = float(self.a.cap4_margin * r4max * AO.KAPPA[4] / AO.KAPPA[2] * self.norm['C22_0'])
        self.rf.cap3 = float(min(CD.CAP3, self.a.cap4_margin * r3max * AO.KAPPA[3] / AO.KAPPA[2] * self.norm['C22_0']))

    def evaluate(self, jm, want=None, want_grad=True):
        want = (WANT + (['C2c'] if self.a.dc_obj in ('cancel', 'both') else []) + (['Jdc'] if self.a.dc_grad == 'jdc' else [])) if want is None else list(want)
        r = self.ev.evaluate(jm, self.a.obj, self.spec_obj(), want=list(want), want_grad=want_grad)
        r.pop('dFdx', None)                                       # per-panel gradients already chained to phi / a
        self.n_eval += 1
        v = r['values']
        if self.a.obj == 'fp' and getattr(self, 'v_last', None) is None:
            self.v_last = list(v['v_axial'])
        if self.norm is None:
            self.norm = dict(C22_0=float(v['C22_0']), C2_ref=float(v['C2dc_ref']))
            self._set_cap4()
            self._log(f'[{self.a.tag}] ion at z = {self.a.z_ion*1e3:.0f} um above the floor; floors: C22 >= {self.norm["C22_0"]:.6f} (init {abs(v["C22"]):.6f}), '
                      f'C2dc >= {self.norm["C2_ref"]:.4e} (init max {v["C2dc_max"]:.4e}, {v["f_axial_max_MHz"]:.3f} MHz); caps C42 {self.rf.cap4:.3e} C32 {self.rf.cap3:.3e}')
        return r

    def fmt(self, v):
        if self.a.obj == 'fp' and self.a.fp_kerr2:
            return (f"C22={v['C22']:.5f} C42/C22={v['c42_c22']:+.2e} | C2dc={v['C2dc']:.4e} (max {v['C2dc_max']:.4e}) | S_z={v['sigE']:.2e} q_z={v['q_z']:.2e} S_r={v['S_r']:.2e} | chi[Hz/q] "
                    f"xz={v['chi_xz']:.5f} zz={v['chi_zz']:.5f} xx={v['chi_xx']:.5f} xy={v['chi_xy']:.5f} | shim(null kept) {v['Ex_head']:.0f}/{v['Ez_head']:.0f} | "
                    f"J_rf={v['J_rf']:.3f} J_dc={v['J_dc']:.3f} Fj={v['Fj']:+.3f} met={''.join('1' if v['met'][k] else '0' for k in ('C22', 'C2dc', 'shim', 'S_z', 'chi_xz', 'chi_zz', 'chi_xx', 'chi_xy', 'S_r', 'q_z'))}")
        if self.a.obj == 'fp' and self.a.fp_kerr:
            return (f"C22={v['C22']:.5f} C42/C22={v['c42_c22']:+.2e} | C2dc={v['C2dc']:.4e} (max {v['C2dc_max']:.4e}) a2dc={v['a2dc_A2']:+.2e} | chi[Hz/q] xx={v['chi_xx']:.5f} xy={v['chi_xy']:.5f} "
                    f"({v['chi_xy_between']:+.4f}/{v['chi_xy_diag']:+.4f}) xz={v['chi_xz']:.5f} zz={v['chi_zz']:.5f} | S_z={v['sigE']:.2e} S_r={v['S_r']:.2e} | shim {v['Ex_head']:.0f}/{v['Ez_head']:.0f} | "
                    f"J_rf={v['J_rf']:.3f} J_dc={v['J_dc']:.3f} Fj={v['Fj']:+.3f} met={''.join('1' if v['met'][k] else '0' for k in ('C22', 'C2dc', 'shim', 'chi_xx', 'chi_xy', 'chi_xz', 'chi_zz', 'S_z', 'S_r'))}")
        if self.a.obj == 'fp':
            return (f"C22={v['C22']:.5f} C42/C22={v['c42_c22']:+.2e} chi_rf={v['chi_rf']:.2e} (x {v['a2rf_A2']:+.2e}) | C2dc={v['C2dc']:.4e} (max {v['C2dc_max']:.4e}) a2dc={v['a2dc_A2']:+.2e} a3dc={v['a3dc_A3']:+.2e} "
                    f"| chi_r={v['chi_r']:.2e} chi_rz={v['chi_rz']:.2e} sigE={v['sigE']:.2e} | shim {v['Ex_head']:.0f}/{v['Ez_head']:.0f} (sym {v['Ex']:.0f}/{v['Ez11']:.0f}) | J_rf={v['J_rf']:.3f} J_dc={v['J_dc']:.3f} Fj={v['Fj']:+.3f} "
                    f"met={''.join('1' if v['met'][k] else '0' for k in ('C22', 'C2dc', 'a2rf', 'a2dc', 'a3dc', 'shim', 'chi_r', 'chi_rz', 'sigE'))}")
        return (f"C22={v['C22']:.5f} C32={v['C32']:+.2e} C42={v['C42']:+.2e} a2rfP={v['a2rfP_A2']:+.2e} a3rfP={v['a3rfP_A3']:+.2e} | C2dc={v['C2dc']:.4e} (max {v['C2dc_max']:.4e}, "
                f"{v['f_axial_MHz']:.2f} MHz) a2dc={v['a2dc_A2']:+.2e} a3dc={v['a3dc_A3']:+.2e} | Ex={v['Ex']:.0f} Ez={v['Ez']:.0f} (Ez11 {v.get('Ez11', 0):.0f}) "
                + (f"C2c={v['C2c']:.4e} ({v['C2c_frac']*100:.2f} % of floor) " if 'C2c' in v else '') + f"Fj={v['Fj']:+.4f} "
                f"met={''.join('1' if v['met'][k] else '0' for k in ('C22', 'C2dc', 'a2rf', 'a3rf', 'a2dc', 'a3dc', 'shim'))}")

    def row_from(self, it, mode, v, **kw):
        row = dict(it=it, mode=mode, n_eval=self.n_eval, N=self.jm.N, dmin_um=P.min_ion_distance(self.phi, self.zs, z_window=None) * 1e3, z_ion_um=self.z * 1e3)
        for k in ('C22', 'C32', 'C42', 'a2rf_A2', 'a2rfP_A2', 'a3rfP_A3', 'C2dc', 'C2dc_max', 'f_axial_MHz', 'a2dc_A2', 'a3dc_A3', 'Ex', 'Ez', 'Ez11', 'J_rf', 'J_dc', 'J_c', 'C2c', 'C2c_frac', 'Fj', 'all_met',
                  'chi_r', 'chi_rz', 'sigE', 'chi_rf', 'a2rf_diag_A2', 'Ex_head', 'Ez_head', 'J_shim', 'C3dc', 'C4dc', 'd44', 'd4m4', 'item1_met',
                  'chi_xx', 'chi_xy', 'chi_xy_between', 'chi_xy_diag', 'chi_xz', 'chi_zz', 'S_r', 'q_z'):
            row[k] = v.get(k, np.nan)
        for k in ('chi_r', 'chi_rz', 'sigE'):
            row['met_' + k] = bool(v['met'].get(k, True))
        for k in ('C22', 'C2dc', 'a2rf', 'a3rf', 'a2dc', 'a3dc', 'shim'):
            row['met_' + k] = bool(v['met'].get(k, True))
        for k, val in zip(('v_OUT', 'v_IN', 'v_TOW', 'v_GND'), v['v_axial']):
            row[k] = float(val)
        row.update(kw)
        return row

    def rf_pack(self, v, gphi):
        return dict(C22=v['C22'], C32=v['C32'], C42=v['C42'], g_clean=-np.asarray(gphi['Fj'], float), g32=gphi['C32'], g42=gphi['C42'])

    def floor_rows_phi(self, v, gphi):
        """Linearised floors for the RF step: C22 - C22_0 + g.dphi >= 0, C2max - C2_ref + g.dphi >= 0 (+ shims when close)."""
        f = 1.0 - 0.5 * self.a.floor_tol
        ge = [abs(v['C22']) - f * self.norm['C22_0']] + ([v[self.FV] - f * self.norm['C2_ref']] if self.CURV else [])
        Je = [np.sign(v['C22']) * np.asarray(gphi['C22'], float).ravel()] + ([np.asarray(gphi[self.FG], float).ravel()] if self.CURV else [])
        tgt = self.dc.shim_min + self.dc.shim_margin + self.a.rf_shim_buffer
        for k in ('Ex', 'Ez11'):                       # Ex = Ey (pads); Ez with towers and ground (the OUT/IN closed form is not a bound here)
            if v[k] - tgt < 200.0:
                ge.append(v[k] - tgt)
                Je.append(np.asarray(gphi[k], float).ravel())
        return np.array(ge), np.stack(Je)

    def floor_rows_a(self, v, ga, dphi_pred):
        """Rows for the DC projection (G a <= h): -g_C2max.a <= C2max_rf - C2_ref etc., the RF step's linear effect included."""
        rows, rhs = ([-np.asarray(ga[self.FG], float)], [float(dphi_pred['C2max']) - (1.0 - 0.5 * self.a.floor_tol) * self.norm['C2_ref']]) if self.CURV else ([], [])
        tgt = self.dc.shim_min + self.dc.shim_margin
        for k in ('Ex', 'Ez11'):
            if dphi_pred[k] - tgt < 200.0:
                rows.append(-np.asarray(ga[k], float))
                rhs.append(float(dphi_pred[k]) - tgt)
        if self.a.rf_null_tol > 0:                    # RF-neutral DC steps: |dC32|, |dC42| <= tol to first order (rows constant all run)
            for k in ('C32', 'C42'):
                gk = np.asarray(ga[k], float)
                rows += [gk, -gk]
                rhs += [self.a.rf_null_tol, self.a.rf_null_tol]
        self.W.extra_rows = (np.array(rows), np.array(rhs)) if rows else None

    def rebuild(self, phi_new, spec_new, podium_prev):
        pod_new = G.podium_polygon(self.bld, phi_new)
        spec_p, pinfo = _push_aside(self.W, spec_new, pod_new, podium_prev)
        W_new = FastWedge(pod_new, spec_p, h_pad=self.h)
        jm_new = build_jm(W_new, self.bld, phi_new, pod_new, self.h)
        return pod_new, spec_p, W_new, jm_new, pinfo

    # ------------------------------------------------------------------ main loop
    def run(self):
        a = self.a
        r = self.evaluate(self.jm)
        if self.it0 == 0:
            v = r['values']
            self._log(f'[{a.tag}] init  {self.fmt(v)}')
            self._save_iter(-1, self.row_from(-1, 'init', v, accepted=True, dc_scale=0, t_iter=r['t'], rf_step_max_um=0, dc_step_max_um=0), dict(), C=r['C'])
        for it in range(self.it0, a.iters):
            t0 = time.time()
            v, gphi, ga = r['values'], r['g_phi'], r['g_a']
            if v['all_met'] and not a.no_stop_met:
                self._log(f'[{a.tag}] ALL CONDITIONS MET at it {it-1}: stopping')
                break
            # ---- ion-height block (model: exact z-translation of the coefficient matrix; no extra BEM solve)
            zinfo = ''
            if a.z_opt:
                Cn = np.asarray(r['C'], float)
                sp_ = self.spec_obj()
                sp_['want'] = []
                h_ = 0.5
                vp_, _ = AO.build(AO.translate_C_z(Cn, +h_), sp_)
                vm_, _ = AO.build(AO.translate_C_z(Cn, -h_), sp_)
                gz = (vp_['Fj'] - vm_['Fj']) / (2 * h_)                        # dFj / dz  (per um)
                self.z_t += 1
                self.z_m = 0.9 * self.z_m + 0.1 * gz
                self.z_v = 0.999 * self.z_v + 0.001 * gz * gz
                dz_um = a.z_lr * 1e3 * (self.z_m / (1 - 0.9 ** self.z_t)) / (np.sqrt(self.z_v / (1 - 0.999 ** self.z_t)) + 1e-12)   # ascent on Fj
                dz_um = float(np.clip(dz_um, -a.z_lr * 1e3, a.z_lr * 1e3))
                z_new = float(np.clip(self.z + dz_um * 1e-3, a.z_min, a.z_max))
                dz_um = (z_new - self.z) * 1e3
                # line search on the model: the height step may not breach the floors or the shim floor
                for _ in range(8):
                    vz_, _ = AO.build(AO.translate_C_z(Cn, dz_um), sp_)
                    ok_ = (abs(vz_['C22']) >= (1 - a.floor_tol) * self.norm['C22_0'] and vz_['C2dc_max'] >= (1 - a.floor_tol) * self.norm['C2_ref']
                           and vz_['Ex'] >= a.shim_min and vz_['Ez11'] >= a.shim_min and vz_['Fj'] >= v['Fj'] - 1e-3)
                    if ok_ or abs(dz_um) < 0.05:
                        if not ok_:
                            dz_um = 0.0
                            vz_ = v
                        break
                    dz_um *= 0.5
                z_new = self.z + dz_um * 1e-3
                zinfo = f' z {self.z*1e3:.1f}->{z_new*1e3:.1f}um (dFj/dz {gz:+.3f}/um, model dFj {vz_["Fj"] - v["Fj"]:+.3f})'
                if abs(dz_um) > 1e-6:
                    v = vz_                                                   # slacks of the floor rows at the new height (gradients at the old)
                    self.z = z_new
                    self.ion = set_ion_height(self.z)
                    update_capsule(self.z, a.capsule_half)                    # the +-capsule_half exclusion follows the ion
            # ---- RF block
            ge, Je = self.floor_rows_phi(v, gphi)
            pack = self.rf_pack(v, gphi)
            rf_restore = abs(v['C22']) < (1 - a.floor_tol) * self.norm['C22_0'] or getattr(self, 'force_rf_restore', False)
            self.force_rf_restore = False
            if rf_restore:
                pack['g_clean'] = -np.sign(v['C22']) * np.asarray(gphi['C22'], float)      # descent on -|C22|: restore the RF floor
                if self.rf.adam_m is not None:                                              # momentum of the objective descent would swamp it
                    self.rf.adam_m[:] = 0.0
                    self.rf.adam_v[:] = 0.0
                    self.rf.adam_t = 0
                self._log(f"    [rf restore] C22 {v['C22']:.5f} < band {(1 - a.floor_tol) * self.norm['C22_0']:.5f}: C22-gradient step (RF Adam moments reset)")
            if a.dc_only:                                                                  # ablation: RF block skipped, blades frozen
                phi_new, rinfo = self.phi.copy(), dict(accepted=False, why='dc-only: RF block skipped', step_max_um=0.0, wall_rows=0, wall_active=0,
                                                        ctrl_passes=0, tgt32=0.0, tgt42=0.0, dmin_um=0.0, dmin_new_um=0.0, ncorr=0)
            else:
                phi_new, rinfo = self.rf.step(self.phi, pack, extra_rows=(ge, Je))
                if not rinfo['accepted']:
                    self._log(f'    [rf] {rinfo["why"]}')
            dphi = (phi_new - self.phi).ravel()
            pred = {k: v[k if k != 'C2max' else self.FV] + float(np.asarray(gphi[k if k != 'C2max' else self.FG], float).ravel() @ dphi) for k in ('C2max', 'Ex', 'Ez11') + tuple(k for k in getattr(self, 'EXTRA_PRED', ()) if k in gphi and k in v)}
            # ---- DC block (simultaneous)
            self.floor_rows_a(v, ga, pred)
            gj = np.asarray(ga['Fj'], float)
            if a.dc_grad == 'c2c':                    # the DC step follows d ln C2c alone (the RF proxy terms are met and belong to the RF block)
                gj = np.asarray(ga['C2c'], float) / max(float(v['C2c']), 1e-30)
            elif a.dc_grad == 'jdc':                  # the DC step follows the total DC objective (ascent on -J_dc)
                gj = -np.asarray(ga['Jdc'], float)
            step, lr_dc = self.dc.propose(gj)
            step = smooth_step(self.W, step, a.dc_smooth)
            a_adam = self.W.project(step)
            gs = float(getattr(self, 'gstep', a.dc_gstep))
            g_step = smooth_step(self.W, gj / (np.abs(gj).max() + 1e-30) * a.dc_gstep, a.dc_smooth)
            a_grad = self.W.project(g_step)
            if a.dc_tangent:
                # the floor rows strip most of the raw gradient (the objective wants the curvature lower, the floor
                # forbids it): ANH2 moved only ~0.15 um tangentially per 1 um of raw step.  Scaling the RAW step
                # instead runs into the geometric rows (the projected direction changes and the prediction turns
                # negative), so: take the small-step projected DIRECTION (minus the rows' own offset a0, which is
                # the floor restoration when the point sits below the band) and scale THAT to gs.
                a0 = self.W.project(np.zeros(self.W.n_par))
                d = a_grad - a0
                mx = float(np.abs(d).max())
                if mx > 0:
                    # scan the step length along that direction and keep the best PREDICTED gain after projection
                    # (the geometric rows -- pad spacing, wall -- may bound the useful step well below gs)
                    best, scan = None, []
                    for k in (0.15e-3, 0.25e-3, 0.4e-3, 0.6e-3, 1e-3, 1.5e-3, 2.5e-3, 4e-3):
                        if k > max(gs, 0.15e-3) * 1.05:                 # never beyond the current adaptive step
                            break
                        cand = a0 + d * (k / mx)
                        ac = self.W.project(cand)
                        pk = float(gj @ ac)
                        scan.append(f'{k*1e3:.2f}:{pk:+.2e}')
                        if best is None or pk > best[1]:
                            best = (k, pk, cand, ac)
                    g_step, a_grad = best[2], best[3]
                    self._log('    [dc tangent scan um:pred] ' + ' '.join(scan))
            pa, pg = float(gj @ a_adam), float(gj @ a_grad)
            use_grad = (pg > pa) and not a.dc_adam_only
            if use_grad:
                step = g_step
            self._log(f'    [dc step] Adam pred dFj {pa:+.3e}, gradient step {pg:+.3e} (tangential {np.abs(a_grad).max()*1e3:.2f} um, gs {gs*1e3:.2f} um)'
                      f' -> {"gradient" if use_grad else "Adam"}; lr_dc {lr_dc*1e3:.0f} um')
            try:
                pod0, spec0, W0, jm0, pinfo0 = self.rebuild(phi_new, self.spec, self.podium)
            except Exception as ex:                                    # a mesh build that failed in its isolated child: reject the RF step
                self._log(f'    [rebuild failed after the RF step] {str(ex)[:160]} -> RF step rejected this iteration')
                phi_new = self.phi.copy()
                rinfo['step_max_um'] = 0.0
                pod0, spec0, W0, jm0, pinfo0 = self.podium, self.spec, self.W, self.jm, dict(cut_OUT_um2=0.0, cut_IN_um2=0.0)
            r0 = self.evaluate(jm0)
            # the RF step erodes the axial curvature through the podium push-aside (not in the blade gradient): if the
            # RF-only candidate falls below the floor band AND below the current state, retry the RF step at half size
            v0_ = r0['values']
            bad_c2 = self.CURV and v0_[self.FV] < (1 - a.floor_tol) * self.norm['C2_ref'] and v0_[self.FV] < v[self.FV] - 1e-12
            bad_c22 = abs(v0_['C22']) < (1 - a.floor_tol) * self.norm['C22_0'] and abs(v0_['C22']) < abs(v['C22']) - 1e-12
            if (bad_c2 or bad_c22) and rinfo['accepted']:
                phi_h = self.phi + 0.5 * (phi_new - self.phi)
                phi_h, _ = P.retract_wall(phi_h, self.zs)
                pod_h, spec_h, W_h, jm_h, pinfo_h = self.rebuild(phi_h, self.spec, self.podium)
                r_h = self.evaluate(jm_h)
                self._log(f"    [rf floor retry] C2max {v0_[self.FV]:.4e} C22 {v0_['C22']:.5f} below a floor band: half step -> C2max {r_h['values'][self.FV]:.4e} C22 {r_h['values']['C22']:.5f} (Fj {r_h['values']['Fj']:+.4f} vs {v0_['Fj']:+.4f})")
                better = (r_h['values'][self.FV] > v0_[self.FV]) if bad_c2 else (abs(r_h['values']['C22']) > abs(v0_['C22']))
                if better:
                    phi_new, pod0, spec0, W0, jm0, pinfo0, r0 = phi_h, pod_h, spec_h, W_h, jm_h, pinfo_h, r_h
                still_bad = (r0['values'][self.FV] < v[self.FV] - 1e-12) if bad_c2 else (abs(r0['values']['C22']) < abs(v['C22']) - 1e-12)
                if still_bad and not rf_restore:
                    # still eroding: skip the RF step this iteration (current geometry is the RF-only reference); if the
                    # eroded floor is C22, force a C22-restoration step next iteration (otherwise the RF block deadlocks
                    # on the band edge)
                    phi_new, pod0, spec0, W0, jm0, pinfo0, r0 = self.phi.copy(), self.podium, self.spec, self.W, self.jm, dict(cut_OUT_um2=0.0, cut_IN_um2=0.0), r
                    self.force_rf_restore = bool(bad_c22)
                    self._log(f"    [rf floor retry] RF step skipped (would erode {'C22' if bad_c22 else 'the axial curvature'} below the floor band)"
                              + ('; C22 restoration forced next iteration' if bad_c22 else ''))
                rinfo['step_max_um'] = float(np.abs(phi_new - self.phi).max()) * 1e3
                dphi = (phi_new - self.phi).ravel()
                pred = {k: v[k if k != 'C2max' else self.FV] + float(np.asarray(gphi[k if k != 'C2max' else self.FG], float).ravel() @ dphi) for k in ('C2max', 'Ex', 'Ez11') + tuple(k for k in getattr(self, 'EXTRA_PRED', ()) if k in gphi and k in v)}
                self.floor_rows_a(v, ga, pred)
            if a.rf_only:
                # settle mode: RF block only (the DC design is frozen); the RF-only candidate is the new state
                self.phi, self.podium, self.spec, self.W, self.jm, r = phi_new, pod0, spec0, W0, jm0, r0
                vn = r['values']
                row = self.row_from(it, 'RF-settle', vn, accepted=True, dc_scale=0.0, t_iter=time.time() - t0, rf_step_max_um=rinfo['step_max_um'], dc_step_max_um=0.0)
                self._log(f'[{a.tag}] it {it:3d}  {self.fmt(vn)}  dmin={row["dmin_um"]:.3f}um rf_step={rinfo["step_max_um"]:.2f}um wall[{rinfo["wall_rows"]}/{rinfo["wall_active"]}]{zinfo} '
                          f'ctrl[{rinfo["ctrl_passes"]} tgt42 {rinfo["tgt42"]:+.2e}] push {pinfo0}  ({row["t_iter"]:.0f}s, evals {self.n_eval}, RSS {rss_gb():.1f} GB)')
                self._save_iter(it, row, dict(rf=rinfo, push=pinfo0, N=jm0.N, v_axial=vn['v_axial']), C=r['C'])
                if vn['all_met'] and not a.no_stop_met:
                    self._log(f'[{a.tag}] ALL CONDITIONS MET at it {it}: stopping')
                    break
                continue
            # DC restoration mode: below the floor band the DC step follows the curvature gradient instead of the objective's
            restore_mode = self.CURV and r0['values'][self.FV] < (1 - a.floor_tol) * self.norm['C2_ref']
            if restore_mode:
                gcm = np.asarray(ga[self.FG], float)
                step = smooth_step(self.W, gcm / (np.abs(gcm).max() + 1e-30) * a.dc_gstep, a.dc_smooth)
                self._log(f"    [dc restore] C2max {r0['values'][self.FV]:.4e} < band: curvature-gradient step (pred dC2max {float(gcm @ self.W.project(step)):+.2e})")
            F_ref = r0['values']['Fj']
            accepted, chosen = False, (0.0, np.zeros(self.W.n_par), pod0, spec0, W0, jm0, pinfo0, r0)
            cand_steps = [('gradient' if use_grad else 'Adam', step)]
            if a.dc_tangent and not restore_mode and not use_grad:      # Adam rejected at every scale -> the tangential gradient step
                cand_steps.append(('gradient', g_step))
            for cname, cstep in cand_steps:
                for scale in (1.0, 0.5, 0.25):
                    aa = self.W.project(scale * cstep)
                    try:
                        pod_new, spec_p, W_new, jm_new, pinfo = self.rebuild(phi_new, self.W.new_spec(aa), self.podium)
                    except Exception as ex:
                        self._log(f'    [rebuild failed x{scale}] {ex}')
                        continue
                    r_new = self.evaluate(jm_new)
                    Fn = r_new['values']['Fj']
                    vn_ = r_new['values']
                    # C22 is set by the RF block: a DC candidate only has to keep it (within chatter) relative to the RF-only candidate
                    c22_ok = abs(vn_['C22']) >= min((1 - a.floor_tol) * self.norm['C22_0'], abs(r0['values']['C22']) - 2e-4)
                    floors_ok = c22_ok and (not self.CURV or vn_[self.FV] >= (1 - a.floor_tol) * self.norm['C2_ref'])
                    # a candidate may not sit further below a floor than the RF-only candidate does (recovery steps stay acceptable)
                    floors_ok = floors_ok or (abs(vn_['C22']) >= abs(r0['values']['C22']) - 1e-12 and vn_[self.FV] >= r0['values'][self.FV] - 1e-12)
                    restoring = (vn_[self.FV] > r0['values'][self.FV] + 1e-12 and r0['values'][self.FV] < self.norm['C2_ref']) or \
                                (abs(vn_['C22']) > abs(r0['values']['C22']) + 1e-12 and abs(r0['values']['C22']) < self.norm['C22_0'])
                    tol = a.tol_restore if (restoring or restore_mode) else a.tol_a
                    if restore_mode:
                        floors_ok = vn_[self.FV] > r0['values'][self.FV] + 1e-12 and c22_ok
                    # shim floor (hard): a candidate may not push Ex (= Ey) or the true Ez range below shim_min, unless it improves on the RF-only candidate
                    shim_ok = (vn_['Ex'] >= a.shim_min or vn_['Ex'] > r0['values']['Ex'] + 1e-9) and (vn_['Ez11'] >= a.shim_min or vn_['Ez11'] > r0['values']['Ez11'] + 1e-9)
                    floors_ok = floors_ok and shim_ok
                    ok_obj = Fn >= F_ref - tol
                    rf_ok_ = vn_['J_rf'] <= r0['values']['J_rf'] + a.rf_tol * (max(1.0, r0['values']['J_rf']) if a.rf_tol_rel else 1.0)
                    if a.dc_grad == 'c2c' and not restore_mode:      # noise-aware: C2c may not drop beyond the chatter band, RF pollution bounded
                        ok_obj = (np.log(max(vn_['C2c'], 1e-30) / max(r0['values']['C2c'], 1e-30)) >= -a.tol_a) and rf_ok_
                    elif a.dc_grad == 'jdc' and not restore_mode:    # total DC objective may not worsen beyond tol_a, RF pollution bounded
                        ok_obj = (vn_['J_dctot'] <= r0['values']['J_dctot'] + a.tol_a) and rf_ok_
                    if ok_obj and floors_ok:
                        accepted, chosen = True, (scale, aa, pod_new, spec_p, W_new, jm_new, pinfo, r_new)
                        use_grad = (cname == 'gradient')
                        break
                    self._log(f'    [backtrack {cname} x{scale}] Fj {Fn:+.4f} vs RF-only {F_ref:+.4f} (pred {float(gj @ aa):+.2e}); ' + (f"C2c {vn_['C2c']:.4e} vs {r0['values']['C2c']:.4e} J_rf {vn_['J_rf']:.3f} vs {r0['values']['J_rf']:.3f}; " if 'C2c' in vn_ else '') + f'floors {"ok" if floors_ok else "VIOLATED"}: '
                              f'C22 {vn_["C22"]:.5f} (>= {self.norm["C22_0"]:.5f}) C2max {vn_[self.FV]:.4e} (>= {self.norm["C2_ref"]:.4e}) Ex {vn_["Ex"]:.0f} Ez11 {vn_["Ez11"]:.0f}')
                if accepted:
                    break
            scale, aa, pod_new, spec_p, W_new, jm_new, pinfo, r_new = chosen
            if accepted:
                self.dc.accept()
                if a.dc_tangent and use_grad and not restore_mode:      # adaptive tangential step: grow on full-scale accepts
                    self.n_acc_full = (getattr(self, 'n_acc_full', 0) + 1) if scale >= 1.0 else 0
                    if scale < 1.0:
                        self.gstep = max(gs * max(scale, 0.5), a.dc_gstep / 8)
                    elif self.n_acc_full >= 2:
                        self.gstep, self.n_acc_full = min(gs * 1.25, a.dc_gstep_max), 0
            else:
                self.dc.reject(lr_floor=a.dc_lr_min)
                if a.dc_tangent and any(c[0] == 'gradient' for c in cand_steps):
                    self.gstep, self.n_acc_full = max(gs * 0.5, a.dc_gstep / 8), 0
                self._log(f'    [dc rejected] lr halved to {self.dc.lr*1e3:.1f} um' + (f'; tangential step {getattr(self, "gstep", a.dc_gstep)*1e3:.2f} um' if a.dc_tangent else ''))
            self.phi, self.podium, self.spec, self.W, self.jm, r = phi_new, pod_new, spec_p, W_new, jm_new, r_new
            if a.obj == 'fp':
                self.v_last = list(r['values']['v_axial'])
            del pod0, spec0, W0, jm0, r0, chosen
            import gc
            gc.collect()
            vn = r['values']
            row = self.row_from(it, 'A', vn, accepted=accepted, dc_scale=scale, t_iter=time.time() - t0,
                                rf_step_max_um=rinfo['step_max_um'], dc_step_max_um=float(np.abs(aa).max() * 1e3))
            self._log(f'[{a.tag}] it {it:3d}  {self.fmt(vn)}  dmin={row["dmin_um"]:.3f}um rf_step={rinfo["step_max_um"]:.2f}um '
                      f'dc_step={row["dc_step_max_um"]:.2f}um(x{scale}) wall[{rinfo["wall_rows"]}/{rinfo["wall_active"]}]{zinfo} '
                      f'ctrl[{rinfo["ctrl_passes"]} tgt42 {rinfo["tgt42"]:+.2e}] push {pinfo}  ({row["t_iter"]:.0f}s, evals {self.n_eval}, RSS {rss_gb():.1f} GB)')
            self._save_iter(it, row, dict(rf=rinfo, push=pinfo, lr_dc=lr_dc, N=jm_new.N, v_axial=vn['v_axial']), C=r['C'])
            if vn['all_met'] and not a.no_stop_met:
                self._log(f'[{a.tag}] ALL CONDITIONS MET at it {it}: stopping')
                break
            if a.stop_flat_n > 0 and len(self.rows) > a.stop_flat_n:          # asymptote: Fj gained < tol (relative) over the last n its
                f_now, f_old = float(self.rows[-1]['Fj']), float(self.rows[-1 - a.stop_flat_n]['Fj'])
                if f_now - f_old < a.stop_flat_tol * abs(f_old):
                    self._log(f'[{a.tag}] ASYMPTOTE at it {it}: Fj {f_old:+.4f} -> {f_now:+.4f} over {a.stop_flat_n} its (< {a.stop_flat_tol*100:.2f} %): stopping')
                    break
        self.finalize(r)

    # ------------------------------------------------------------------ final certification
    def finalize(self, r):
        a = self.a
        v = r['values']
        json.dump(dict(it=self.rows[-1]['it'], values={k: vv for k, vv in v.items()}, norm=self.norm, targets=self.targets, n_eval=self.n_eval, z_ion=self.z),
                  open(os.path.join(self.outdir, 'final.json'), 'w'), indent=1, default=jdef)
        np.savetxt(os.path.join(self.outdir, 'phi_final.txt'), self.phi.reshape(-1, 2))
        self.spec.to_npz(os.path.join(self.outdir, 'spec_final.npz'))
        open(os.path.join(self.outdir, 'podium_final.wkt'), 'w').write(self.podium.wkt)
        # fine-mesh certification (mesh_v2 'fine': h_pad 4.5 um, blade 104 x 60) of the init and of the final state
        out = {}
        bf = SD.builder_fine()
        zs, phi0 = G.load_rf_init()
        phi_i = np.loadtxt(os.path.join(self.outdir, 'phi_it-1.txt')).reshape(13, 30, 2)
        spec_i = G.PadSpec.from_npz(os.path.join(self.outdir, 'spec_gen-1.npz'))
        pod_i = _wkt.loads(open(os.path.join(self.outdir, 'podium_it-1.wkt')).read())
        for tag, (phi, spec, pod) in dict(init=(phi_i, spec_i, pod_i), final=(self.phi, self.spec, self.podium)).items():
            W = FastWedge(pod, spec, h_pad=MV.RES['fine']['h_pad'])
            jm = build_jm(W, bf, phi, pod, MV.RES['fine']['h_pad'])
            rr = self.ev.evaluate(jm, a.obj, self.spec_obj(), want=[], want_grad=False)
            out[tag] = dict(values=rr['values'], N=jm.N, t=rr['t'])
            np.save(os.path.join(self.outdir, f'C_fine_{tag}.npy'), rr['C'])
            self._log(f'[{a.tag}] FINE {tag}: {self.fmt(rr["values"])} (N {jm.N})')
        json.dump(out, open(os.path.join(self.outdir, 'final_fine.json'), 'w'), indent=1, default=jdef)
        self._log(f'[{a.tag}] DONE: {self.n_eval} evaluations')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--obj', default='anh', choices=['anh', 'fp'], help="objective: 'anh' (2026-09-21 proxies) or 'fp' (full-potential, 2026-09-25)")
    ap.add_argument('--fp-w1', type=float, default=30.0, help='fp: weight of the item-1 log-hinges (SI axial a2/a3, RF worst-angle a2)')
    ap.add_argument('--fp-ws', type=float, default=30.0, help='fp: weight of the shim-headroom log-hinges')
    ap.add_argument('--fp-fr', type=float, default=5.0e6, help='fp: RF-only radial secular frequency defining kappa (Hz, 40Ca+)')
    ap.add_argument('--fp-noregress', action='store_true', help='fp: item-1-weight hinges keeping chi_r, chi_rz, sigE at or below the CAD seed values')
    ap.add_argument('--dc-adam-keep', action='store_true', help='DC Adam keeps its updated moments on a rejected step (momentum can turn after a stall)')
    ap.add_argument('--fp-drop-a3', action='store_true', help='fp: no DC a3 target (a3 = r3 a2 is not independent)')
    ap.add_argument('--fp-sige-item1', action='store_true', help='fp: sigE <= target as an item-1-weight log-hinge (default: soft s() term)')
    ap.add_argument('--fp-kerr2', action='store_true', help='fp: KR2 corrected-Kerr axial-bus objective (targets S_z, chi_xz, chi_zz; caps chi_xx, chi_xy, S_r, q_z at the seed; shims with the cubic null kept)')
    ap.add_argument('--stop-flat-n', type=int, default=0, help='stop when Fj improved by less than --stop-flat-tol (relative) over the last n iterations')
    ap.add_argument('--stop-flat-tol', type=float, default=2e-3)
    ap.add_argument('--fp-kerr', action='store_true', help='fp: Kerr-matrix objective (per-phonon shifts chi_xx, chi_xy, chi_xz, chi_zz + stray-field S_z, S_r; targets seed/10; no SI hinges)')
    ap.add_argument('--iters', type=int, default=80)
    ap.add_argument('--h-pad', type=float, default=0.006)
    ap.add_argument('--nu', type=int, default=80)
    ap.add_argument('--nv', type=int, default=40)
    ap.add_argument('--w-rf', type=float, default=1.0)
    ap.add_argument('--w-dc', type=float, default=1.0)
    ap.add_argument('--kappa-h', type=float, default=1e4)
    ap.add_argument('--floor-tol', type=float, default=2e-3, help='acceptance: floors may be missed by at most this relative amount')
    ap.add_argument('--tol-keep', type=float, default=0.005, help='floors at (1 - tol) x the init values')
    ap.add_argument('--cap4-margin', type=float, default=0.8, help='C42 cap = margin x the RF a2 target')
    ap.add_argument('--rf-lr', type=float, default=None)
    ap.add_argument('--dc-lr', type=float, default=150e-3)
    ap.add_argument('--dc-lr-min', type=float, default=20e-3)
    ap.add_argument('--dc-sched', type=int, default=30)
    ap.add_argument('--dc-gstep', type=float, default=6e-3)
    ap.add_argument('--dc-smooth', type=float, default=0.02, help='arc-length sigma (mm) of the outline smoothing of the DC knot step')
    ap.add_argument('--dc-obj', default='floor', choices=['floor', 'cancel', 'both'], help="DC objective: 'floor' = a2/a3 at the curvature floor; 'cancel' = curvature of the exact a2 = a3 = 0 branch (goal C2c >= floor)")
    ap.add_argument('--dc-grad', default='fj', choices=['fj', 'c2c', 'jdc'], help="DC step gradient: the joint objective Fj, or d ln C2c alone (with --dc-obj cancel)")
    ap.add_argument('--rf-tol', type=float, default=0.05, help='with --dc-grad c2c: J_rf a DC candidate may add over the RF-only candidate')
    ap.add_argument('--dc-tangent', action='store_true', help='normalise the PROJECTED (floor-tangential) DC gradient step to --dc-gstep, adaptive size')
    ap.add_argument('--dc-gstep-max', type=float, default=4e-3, help='upper limit (mm) of the adaptive tangential step')
    ap.add_argument('--tol-a', type=float, default=1e-3)
    ap.add_argument('--tol-restore', type=float, default=0.05, help='objective a floor-restoring DC candidate may cost')
    ap.add_argument('--rf-shim-buffer', type=float, default=25.0)
    ap.add_argument('--shim-min', type=float, default=600.0, help='shim range floor (V/m) in x, y, z')
    ap.add_argument('--mem-limit-gb', type=float, default=16.0, help='driver RSS watchdog limit (exits cleanly; resume with --resume)')
    ap.add_argument('--vmax', type=float, default=10.0, help='DC bias box (V) on every electrode: inner axial problem, cancellation branch, shim ranges')
    ap.add_argument('--rf-null-tol', type=float, default=0.0, help='> 0: DC projection rows |g_C32.a| <= tol, |g_C42.a| <= tol (pad steps RF-neutral to first order)')
    ap.add_argument('--rf-tol-rel', action='store_true', help='the RF allowance of a DC step is rf_tol x max(1, J_rf) (relative while the RF penalty is large)')
    ap.add_argument('--no-curv-row', action='store_true', help='no curvature floor row / restoration: the curvature floor is only the convergence criterion (the objective maximises C2c)')
    ap.add_argument('--dc-adam-only', action='store_true', help='DC block: Adam step only (no gradient-step candidate selection)')
    ap.add_argument('--floor-on', default='c2max', choices=['c2max', 'c2c'], help="which axial curvature the --c2-floor bounds: the max-curvature bias (c2max) or the exact-cancellation branch C2c (c2c, with --dc-obj cancel)")
    ap.add_argument('--no-stop-met', action='store_true', help='keep iterating when all targets are met (maximise C2c further)')
    ap.add_argument('--rf-only', action='store_true', help='settle mode: RF block only, DC frozen')
    ap.add_argument('--dc-only', action='store_true', help='ablation: DC block only, RF blades frozen at the initial shape')
    ap.add_argument('--z-opt', action='store_true', help='optimise the ion height (capsule exclusion over [z-min, z-max])')
    ap.add_argument('--z-min', type=float, default=0.150)
    ap.add_argument('--z-max', type=float, default=0.270)
    ap.add_argument('--z-lr', type=float, default=2e-3, help='Adam learning rate of the ion height (mm)')
    ap.add_argument('--capsule-half', type=float, default=0.010, help='half-length (mm) of the moving capsule exclusion around the ion height')
    ap.add_argument('--z-ion', type=float, default=0.180, help='ion height above the trench floor (mm): multipole origin, standoff sphere, cone apex')
    ap.add_argument('--init-run', default=None, help='start from runs_anh/<run>/{phi,spec,podium}_final')
    ap.add_argument('--c22-floor', type=float, default=-1.0, help='absolute C22 floor (default: (1 - tol_keep) x init)')
    ap.add_argument('--c2-floor', type=float, default=-1.0, help='absolute axial C2 floor (V/um^2)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--dc-lr-reset', action='store_true', help='on resume, reset the DC learning rate to --dc-lr')
    ap.add_argument('--rf-reset', action='store_true', help='on resume, reset the RF learning-rate backoff')
    a = ap.parse_args()
    if a.floor_on == 'c2c' and a.dc_obj not in ('cancel', 'both'):
        ap.error('--floor-on c2c needs --dc-obj cancel')
    Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'      # value key of the floored axial curvature
    Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'        # gradient key
    Campaign.CURV = not a.no_curv_row
    Campaign(a).run()


if __name__ == '__main__':
    main()
