"""gap_closure.py -- close every metal-to-metal gap of a design to the 10.24 um trench (8-12 um rule, upper bound included):
every body (8 DC pads, 4 RF pedestals, the ground fill) grows to its Voronoi cell eroded by half the trench (5.12 um) on a 0.25 um
raster of the 1000 um chip; the centre box stays fixed and its neighbours stop 10.24 um from it.  The closed geometry is then
evaluated on the fine BEM mesh with the ground overhang model (ground_variants.build_variant conventions): KR2 objective values
at the KR2 inner bias and the GGI infidelity at the e2e bias.  Usage (cwd ionTrapsSurrogate, CODESIGN_LAMBDA_URL set):
    python3 gap_closure.py KR2_it79=KR2:79 seed=KR2:-1
Output: anharm/ground_variants/closed_<label>.{json,png,wkt.json} and rows 'closed' in <label>.json / GROUND_VARIANTS.md."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CO, 'pkg')); sys.path.insert(0, os.path.join(CO, 'e2e'))
import ground_variants as GV
import anh_driver as AD
import fp_objective as FP
import e2e_objective as E2E
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.affinity import rotate as _rot
from shapely import wkt as _wkt
from scipy import ndimage
from surrogate3d.mesh_v2 import ground_fill, rot4, parts, HALF, TRENCH_GAP
G, SD, MV = AD.G, AD.SD, AD.MV
OUT = GV.OUT
PIX = 0.25e-3
HALF_TRENCH = TRENCH_GAP / 2


def raster(polys, n, lim):
    from matplotlib.path import Path
    M = np.zeros((n, n), bool)
    xs = (np.arange(n) + 0.5) * PIX - lim
    for p in polys:
        for g in parts(p):
            b = g.bounds
            i0, i1 = max(int((b[0] + lim) / PIX) - 1, 0), min(int((b[2] + lim) / PIX) + 2, n)
            j0, j1 = max(int((b[1] + lim) / PIX) - 1, 0), min(int((b[3] + lim) / PIX) + 2, n)
            if i1 <= i0 or j1 <= j0:
                continue
            X, Y = np.meshgrid(xs[i0:i1], xs[j0:j1])
            pts = np.column_stack([X.ravel(), Y.ravel()])
            m = Path(np.asarray(g.exterior.coords)).contains_points(pts)
            for h in g.interiors:
                m &= ~Path(np.asarray(h.coords)).contains_points(pts)
            M[j0:j1, i0:i1] |= m.reshape(X.shape)
    return M


def polygonise(mask, lim, simp=1.5e-4):
    """boolean mask -> shapely (multi)polygon (largest parts), via marching squares on a padded mask."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = mask.shape[0]
    pad = np.pad(mask.astype(float), 1)
    fig = plt.figure(); ax = fig.add_subplot(111)
    cs = ax.contour(np.arange(pad.shape[1]), np.arange(pad.shape[0]), pad, levels=[0.5])
    segs = cs.allsegs[0]; plt.close(fig)
    polys = []
    for c in segs:                                                   # (x_col, y_row) in padded pixel units
        xy = np.column_stack([(c[:, 0] - 1 + 0.5) * PIX - lim, (c[:, 1] - 1 + 0.5) * PIX - lim])
        if len(xy) < 4:
            continue
        p = Polygon(xy).buffer(0)
        if p.is_empty or p.area < 4 * PIX * PIX:
            continue
        polys.append(p)
    # nest holes: polygons contained in another become holes
    polys.sort(key=lambda p: -p.area)
    outers, used = [], set()
    for i, p in enumerate(polys):
        if i in used:
            continue
        holes = []
        for j in range(i + 1, len(polys)):
            if j not in used and p.contains(polys[j].representative_point()):
                holes.append(polys[j]); used.add(j)
        q = p
        for h in holes:
            q = q.difference(h)
        outers.append(q.buffer(0))
    g = unary_union(outers).buffer(0)
    return g.simplify(simp, preserve_topology=True).buffer(0)


def close_gaps(W, pod, chip_lim=HALF):
    """Voronoi closure on the full 1000-um chip (design frame).  Returns dict of new polygons (q = 0 pads, podium, full ground) + stats."""
    sp = W.spec
    chip = box(-chip_lim, -chip_lim, chip_lim, chip_lim)
    cb = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
    bodies = {}
    for q in range(4):
        bodies[f'OUT{q}'] = _rot(W.cap['OUT'], 90 * q, origin=(0, 0)).buffer(0)
        bodies[f'IN{q}'] = _rot(W.cap['IN'], 90 * q, origin=(0, 0)).buffer(0)
        bodies[f'RF{q}'] = _rot(pod, 90 * q, origin=(0, 0)).intersection(chip).buffer(0)
    cb4 = rot4(cb)
    tops = [rot4(W.cap['OUT']), rot4(W.cap['IN']), cb4] + [bodies[f'RF{q}'] for q in range(4)]
    bodies['GND'] = ground_fill(tops, chip)
    n = int(round(2 * chip_lim / PIX))
    names = list(bodies)
    D = np.empty((len(names), n, n), np.float32)
    masks = {}
    for k, nm in enumerate(names):
        m = raster([bodies[nm]], n, chip_lim)
        masks[nm] = m
        D[k] = ndimage.distance_transform_edt(~m)
    cbm = raster([cb4], n, chip_lim)
    dcb = ndimage.distance_transform_edt(~cbm)
    r_half = HALF_TRENCH / PIX
    r_cb = TRENCH_GAP / PIX
    # FABRICABILITY (2026-10-05, E2E7 it 90 audit).  The BEM mesher (mesh_v2.JointMeshV2 + AD.sanitize_ground) does NOT use a closure
    # ground: it re-derives the ground from the exported tops (ground_fill: chip - tops (+) 10.24 um, mitre opening by GND_MIN_W / 2) and
    # models ground parts < AD.GND_ISLAND_MIN as floor.  Closure ground it would not build -- islands (E2E7 it 90: a 572 um2 x 4 sliver
    # between OUT and the RF pedestal -> a 37.5 um trench in the solved geometry), slivers thinner than GND_MIN_W, the narrow ground tip
    # between two converging pads -- leaves an unfabricable wide trench.  Two stages:
    #   A. Voronoi growth of every body incl. the ground (as before);
    #   B. the ground = the mesher's ground of the stage-A tops, computed EXACTLY, held FIXED like the centre box; the pads / pedestals
    #      grow again among themselves into everything else (the islands / slivers / tips MERGE INTO THE NEIGHBOURING ELECTRODES), 10.24 um
    #      from each other, from the ground and from the centre box.  A piece of a pad / pedestal disconnected from its main part (the
    #      export keeps one polygon per body) has its cell area barred to that body and the growth repeats.
    # Since the stage-B pads stay 10.24 um from the stage-A mesher ground, the mesher's ground of the final tops contains it: the exported
    # ground IS the mesher's ground and no further pass is needed (the residual is logged).
    def biggest(g):
        return max(parts(g), key=lambda p: p.area)

    def mesher_ground(new):
        capO, capI, podp = (biggest(polygonise(new[k], chip_lim)) for k in ('OUT0', 'IN0', 'RF0'))
        tops_x = [rot4(capO), rot4(capI), cb4] + [_rot(podp, 90 * q, origin=(0, 0)).intersection(chip).buffer(0) for q in range(4)]
        gm = ground_fill(tops_x, chip)
        gm = unary_union([g for g in parts(gm) if g.area >= AD.GND_ISLAND_MIN]).buffer(0)
        return capO, capI, podp, gm, raster([gm], n, chip_lim)

    def where_um(mask, top=4):
        lc, nc = ndimage.label(mask)
        if not nc:
            return []
        sz = ndimage.sum(mask, lc, range(1, nc + 1)) * (PIX * 1e3) ** 2
        cm = ndimage.center_of_mass(mask, lc, range(1, nc + 1))
        return [(round(float(sz[i])), round(((cm[i][1] + 0.5) * PIX - chip_lim) * 1e3, 1), round(((cm[i][0] + 0.5) * PIX - chip_lim) * 1e3, 1))
                for i in np.argsort(sz)[::-1][:top]]
    a_um2 = (PIX * 1e3) ** 2
    lab = D.argmin(0)                                                    # ---- stage A
    newA = {}
    for k, nm in enumerate(names):
        cell = (lab == k) & ~cbm
        grown = ndimage.distance_transform_edt(cell) > r_half            # cell eroded by half the trench
        grown &= dcb > r_cb                                              # 10.24 um from the fixed centre box
        grown |= masks[nm]                                               # never lose original metal
        newA[nm] = grown
    del D
    _, _, _, gmA, gmA_r = mesher_ground(newA)                            # ---- stage B
    dropped = newA['GND'] & ~gmA_r
    dropped &= ndimage.distance_transform_edt(~(ndimage.distance_transform_edt(~gmA_r) > 2.0)) <= 3.0   # > 0.5 um outside (no raster edges)
    fab_log = [dict(stage='A: closure ground the mesher would not build', um2=round(float(dropped.sum() * a_um2), 1), at_um=where_um(dropped))]
    static = cbm | gmA_r
    dst = ndimage.distance_transform_edt(~static)
    pads_ = [nm for nm in names if nm != 'GND']
    DB = np.stack([ndimage.distance_transform_edt(~newA[nm]).astype(np.float32) for nm in pads_])
    ban = np.zeros(DB.shape, bool)
    for it_fab in range(8):
        Dm = np.where(ban, np.inf, DB)
        labB = Dm.argmin(0)
        labB = np.where(np.isinf(Dm.min(0)), DB.argmin(0), labB)
        new = {}
        for k, nm in enumerate(pads_):
            cell = (labB == k) & ~static
            grown = ndimage.distance_transform_edt(cell) > r_half
            grown &= dst > r_cb                                          # 10.24 um from the (mesher) ground and the centre box
            grown |= newA[nm]
            new[nm] = grown
        bad = {}
        for k, nm in enumerate(pads_):
            lc, nc = ndimage.label(new[nm])
            if nc > 1:
                sz = ndimage.sum(new[nm], lc, range(1, nc + 1))
                thin = (lc > 0) & (lc != 1 + int(np.argmax(sz))) & ~newA[nm]
                if thin.sum() > 0:
                    bad[k] = thin
        if not bad:
            break
        for k, thin in bad.items():
            zone = ndimage.distance_transform_edt(~thin) <= r_half + 2
            ban[k] |= zone & (labB == k) & ~newA[pads_[k]]
        fab_log.append(dict(stage=f'B pass {it_fab}: disconnected pad pieces re-assigned', um2={pads_[k]: round(float(t.sum() * a_um2), 2) for k, t in bad.items()}))
    if bad:
        fab_log.append('B NOT CONVERGED')
    del DB
    fab_log.append(dict(stage='B: pad / pedestal growth into the released ground', um2={nm: round(float((new[nm] & ~newA[nm]).sum() * a_um2), 1) for nm in pads_ if nm.endswith('0')}))
    capO, capI, podp, gm, gm_r = mesher_ground(new)
    fab_log.append(dict(stage='final mesher ground vs stage-B ground', lost_um2=round(float((gmA_r & ~gm_r).sum() * a_um2), 1),
                        gained_um2=round(float((gm_r & ~gmA_r).sum() * a_um2), 1), lost_at=where_um(gmA_r & ~gm_r, 3)))
    new['GND'] = gm_r                                                    # the ground as built (the mesher's ground, rasterised)
    metal_new = np.zeros((n, n), bool)
    for m in new.values():
        metal_new |= m
    metal_new |= cbm
    trench = ~metal_new
    # trench width classification (largest inscribed disk): < 8 um / 8..12 / > 12 um
    def opening(mask, r):
        er = ndimage.distance_transform_edt(mask) > r
        return ndimage.distance_transform_edt(~er) <= r
    o8, o12 = opening(trench, 4.0 / (PIX * 1e3)), opening(trench, 6.0 / (PIX * 1e3))
    stats = dict(trench_um2=float(trench.sum() * (PIX * 1e3) ** 2), narrow_um2=float((trench & ~o8).sum() * (PIX * 1e3) ** 2), wide_um2=float(o12.sum() * (PIX * 1e3) ** 2))
    # q = 0 pads / podium as single polygons (those of the last pass); ground = the mesher's ground of these tops
    out = dict(cap_OUT=capO, cap_IN=capI, pod=podp, gnd_full=gm, cb=cb,
               grown_um2={nm: float((new[nm].sum() - masks[nm].sum()) * (PIX * 1e3) ** 2) for nm in names}, stats=stats, fab_log=fab_log,
               masks=(metal_new, trench & ~o8, o12))
    return out


def evaluate_closed(label, run, it, ev, bld, spec):
    d = os.path.join(CO, 'runs_anh', run)
    specg = G.PadSpec.from_npz(os.path.join(d, f'spec_gen{it}.npz')); pod = _wkt.loads(open(os.path.join(d, f'podium_it{it}.wkt')).read())
    phi = np.loadtxt(os.path.join(d, f'phi_it{it}.txt')).reshape(13, 30, 2)
    W = G.CoPadWedge(pod, specg, h_pad=GV.H)
    t0 = time.time()
    cl = close_gaps(W, pod)
    st = cl['stats']
    print(f"{label}: closure done ({time.time()-t0:.0f}s): grown um2 {{{', '.join(f'{k}:{v:.0f}' for k, v in cl['grown_um2'].items() if v > 0.5)}}}; "
          f"trench {st['trench_um2']:.0f} um2, < 8 um {st['narrow_um2']:.0f}, > 12 um {st['wide_um2']:.0f} ({100*st['wide_um2']/st['trench_um2']:.1f} %)", flush=True)
    json.dump(dict(cap_OUT=cl['cap_OUT'].wkt, cap_IN=cl['cap_IN'].wkt, pod=cl['pod'].wkt, gnd_full=cl['gnd_full'].wkt, grown_um2=cl['grown_um2'], stats=st),
              open(os.path.join(OUT, f'closed_{label}.wkt.json'), 'w'))
    # figure: original outlines vs closed metal
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    metal, narrow, wide = cl['masks']
    img = np.zeros(metal.shape, int); img[metal] = 1; img[~metal] = 2; img[narrow] = 3; img[wide] = 4
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(1, 2, figsize=(22, 11))
    for a, lim in ((ax[0], 500), (ax[1], 200)):
        a.imshow(img, origin='lower', extent=[-500, 500, -500, 500], cmap=ListedColormap(['white', '#d9d9d9', '#2ca02c', '#d62728', '#ff7f0e']), vmin=0, vmax=4, interpolation='nearest')
        for q in range(4):
            for nm in ('OUT', 'IN'):
                p = _rot(W.cap[nm], 90 * q, origin=(0, 0)); a.plot(np.array(p.exterior.xy[0]) * 1e3, np.array(p.exterior.xy[1]) * 1e3, 'k', lw=0.6)
            p = _rot(pod, 90 * q, origin=(0, 0)); a.plot(np.array(p.exterior.xy[0]) * 1e3, np.array(p.exterior.xy[1]) * 1e3, 'r', lw=0.6)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect('equal')
    ax[0].set_title(f'{label}: gap closure (grey = metal after closure, black = original pads, red = original pedestals; trench green 8..12 um, red < 8, orange > 12)')
    ax[1].set_title(f"trench {st['trench_um2']/1e3:.0f}e3 um2: > 12 um {st['wide_um2']/1e3:.1f}e3 um2 ({100*st['wide_um2']/st['trench_um2']:.1f} %), < 8 um {st['narrow_um2']:.0f} um2")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'closed_{label}.png'), dpi=110); plt.close(fig)
    # BEM: modified caps + podium, overhang ground model
    W.cap['OUT'], W.cap['IN'] = cl['cap_OUT'], cl['cap_IN']
    jm, info = GV.build_variant(W, bld, phi, cl['pod'], 'overhang')
    info['grown_um2'] = cl['grown_um2']; info['closure_stats'] = st
    r = ev.evaluate(jm, 'fp', dict(spec), want=[], want_grad=False)
    v = r['values']; C = np.asarray(r['C'], float)
    np.save(os.path.join(OUT, f'C_{label}_closed.npy'), C)
    ve, _ = E2E.build(C, dict(spec, e2e=dict(tag='ground_variants', workers=1, refine=True, log_dir=os.path.join(OUT, 'ggi')), n_eval=99), want_grad=False)
    keys = ('C22', 'C32', 'C42', 'C2dc', 'C2dc_max', 'sigE', 'chi_xz', 'chi_zz', 'chi_xx', 'chi_xy', 'S_r', 'q_z', 'Ex_head', 'Ez_head', 'Ex', 'Ez11', 'Fj', 'J_rf', 'J_dc', 'v_axial')
    row = dict(label=label, mode='closed', N=int(jm.N), info=info, t=time.time() - t0, **{k: v[k] for k in keys},
               r_ggi=ve['r'], r_pos=ve['r_pos'], sigE_Vm=ve['sigE_Vm'], v_e2e=ve['v_axial'], Fj_e2e=ve['Fj'])
    print(f"{label} closed   N={jm.N} C22={v['C22']:.5f} C2max={v['C2dc_max']/9.7095e-5*100:.1f}% S_z={v['sigE']:.2e} chi_xz={v['chi_xz']:.4f} chi_zz={v['chi_zz']:.4f} "
          f"chi_xx={v['chi_xx']:.4f} chi_xy={v['chi_xy']:.4f} shims {v['Ex_head']:.0f}/{v['Ez_head']:.0f} Fj_kr2={v['Fj']:+.3f} | GGI r={ve['r']:.4e} sigE={ve['sigE_Vm']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    f = os.path.join(OUT, f'{label}.json')
    prev = json.load(open(f)) if os.path.exists(f) else {}
    prev['closed'] = row
    json.dump(prev, open(f, 'w'), indent=1, default=AD.jdef)
    return row


def main():
    ev = AD.Evaluator(local=True, verbose=False); ev.local = False; ev.fn = AD._HttpFn(os.environ['CODESIGN_LAMBDA_URL'])
    zs, phi0 = G.load_rf_init(); bld = SD.builder_res(104, 60)
    targets = dict(FP.TARGETS); targets.update(kerr=True, kerr_targets=dict(FP.KERR_TARGETS), kerr2=True, kerr2_targets=dict(FP.KERR2_TARGETS), kerr2_caps=dict(FP.KERR2_CAPS))
    spec = dict(mode='fp', C22_0=0.567, C2_ref=9.7095e-05, targets=targets, w1=30.0, w_s=30.0, f_r_rf=5e6, tol_keep=0.005, shim_min=600.0, vmax=12.0)
    for arg in sys.argv[1:]:
        label, rest = arg.split('='); run, it = rest.split(':')
        evaluate_closed(label, run, int(it), ev, bld, spec)
    # refresh the markdown table
    rows = [r for lab in sorted({a.split('=')[0] for a in sys.argv[1:]} | {'KR2_it79', 'seed'}) if os.path.exists(os.path.join(OUT, f'{lab}.json'))
            for r in json.load(open(os.path.join(OUT, f'{lab}.json'))).values()]
    L = ['# Ground / gap model variants (BEM, fine settings h_pad 4.5 um, blade 104x60)', '',
         'asis = as optimised (raised ground, sheer walls, islands < 5000 um2 = floor); overhang = ground with the fab profile (lip wall 18-30 um, bare stem, floor under',
         'the overhang); flush = overhang + islands kept; podium = overhang + RF pedestals extended to 10.24 um from pads / centre box / ground;',
         'closed = overhang + EVERY body (pads, pedestals, ground) grown to its Voronoi cell minus 5.12 um (all gaps 10.24 um; centre box fixed).',
         'KR2 objective values at the KR2 inner bias (+/-12 V, dipole nulled, curvature 9.7095e-5 V/um^2); GGI r at the e2e bias policy.', '',
         '| state | model | N | C22 | C2max % | S_z /nm | chi_xz | chi_zz | chi_xx | chi_xy | shims Ex/Ez (null kept) | Fj_KR2 | GGI r | sigma_E (V/m) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['label']} | {r['mode']} | {r['N']} | {r['C22']:.5f} | {r['C2dc_max']/9.7095e-5*100:.1f} | {r['sigE']:.2e} | {r['chi_xz']:.4f} | {r['chi_zz']:.4f} | {r['chi_xx']:.4f} | {r['chi_xy']:.4f} | "
                 f"{r['Ex_head']:.0f} / {r['Ez_head']:.0f} | {r['Fj']:+.3f} | {r['r_ggi']:.4e} | {r['sigE_Vm']:.3f} |")
    open(os.path.join(OUT, 'GROUND_VARIANTS.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
