"""ground_variants.py -- re-evaluate a design with the raised ground modelled (a) as in the optimisation (sheer walls 0-30 um),
(b) with the fab overhang profile (lip wall 18-30 um like the pads, bare stem, floor extended under the 10.24 um overhang) and
(c) (b) plus a flush ground: the small ground islands that the optimisation replaced by floor (< 5000 um2) kept as raised ground,
so that every trench the ground can fill is 10.24 um wide.  BEM on the Lambda server (values only), KR2 objective values at the
KR2 inner bias, GGI infidelity at the e2e bias policy.  Usage: python3 ground_variants.py KR2_it79=KR2:79 seed=KR2:-1
(cwd = ionTrapsSurrogate, CODESIGN_LAMBDA_URL set).  Output: anharm/ground_variants/<label>.json + GROUND_VARIANTS.md"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CO, 'pkg')); sys.path.insert(0, os.path.join(CO, 'e2e'))
import anh_driver as AD
import fp_objective as FP
import e2e_objective as E2E
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely import wkt as _wkt
G, SD, MV = AD.G, AD.SD, AD.MV
from surrogate3d.mesh_v2 import wall_strips, erode_except_edge, rot4, parts, Z_LIP, Z_TOP, UNDERCUT, HALF, W0_POLY, FAMILIES
OUT = os.path.join(CO, 'anharm', 'ground_variants'); os.makedirs(OUT, exist_ok=True)
H = 0.0045


def rebuild_dc(jm, keep, add_list):
    """replace the DC panels: keep[mask over dc panels] + list of (tris, tag) all family GND copy 0."""
    n_dc0 = len(jm.dc_idx)
    T, tag = jm.tris, jm.tag
    newT = [T[:n_dc0][keep]] + [np.asarray(t, float) for t, _ in add_list if len(t)]
    newtag = [tag[:n_dc0][keep]] + [np.array([nm] * len(t)) for t, nm in add_list if len(t)]
    fam = [jm.family[:n_dc0][keep]] + [np.full(len(t), FAMILIES.index('GND')) for t, _ in add_list if len(t)]
    cp = [jm.copy[:n_dc0][keep]] + [np.zeros(len(t), int) for t, _ in add_list if len(t)]
    n_dc = sum(len(t) for t in newT)
    jm.tris = np.concatenate(newT + [T[n_dc0:]])
    jm.tag = np.concatenate(newtag + [tag[n_dc0:]]).astype(str)
    jm.family = np.concatenate(fam + [jm.family[n_dc0:]])
    jm.copy = np.concatenate(cp + [jm.copy[n_dc0:]])
    jm.N = len(jm.tris); jm.dc_idx, jm.tow_idx = np.arange(n_dc), np.arange(n_dc, jm.N)
    jm.counts = {k: int((jm.tag == k).sum()) for k in np.unique(jm.tag)}; jm.counts.update(dc=n_dc, tower=jm.N - n_dc)
    return jm


def podium_flush(W, pod, reach=0.040, merge_islands=False):
    """RF pedestal extended into every trench region within `reach` of it that no other top (pads, centre box, ground fill)
    claims within TRENCH_GAP: the pad-podium gaps become TRENCH_GAP (10.24 um) wide.  Returns (podium_new (wedge q=0), fill, gnd_full).
    merge_islands (E2E8, 2026-10-05): ground parts < AD.GND_ISLAND_MIN (modelled as floor by AD.sanitize_ground -> an unfabricable wide
    trench, E2E7 it 90) do not claim their area: the pedestal fill merges them into the RF electrode."""
    from surrogate3d.mesh_v2 import TRENCH_GAP, ground_fill
    sp = W.spec
    chip = box(-HALF, -HALF, HALF, HALF)
    cb_top_q = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
    pods = [pod] + [MV._rot(pod, 90 * q, origin=(0, 0)).buffer(0) for q in (1, 2, 3)]
    tops_other = unary_union([rot4(W.cap['OUT']), rot4(W.cap['IN']), rot4(cb_top_q)]).buffer(0)
    tops_full = [rot4(W.cap['OUT']), rot4(W.cap['IN']), rot4(cb_top_q)] + [p.intersection(chip) for p in pods]
    gnd = ground_fill(tops_full, chip)
    if merge_islands:
        gnd = unary_union([g for g in parts(gnd) if g.area >= AD.GND_ISLAND_MIN]).buffer(0)
    pods4 = unary_union(pods).buffer(0)
    trench = chip.difference(unary_union([tops_other, pods4, gnd])).buffer(0)
    fill = trench.intersection(pods4.buffer(reach, join_style=1)).difference(unary_union([tops_other, gnd]).buffer(TRENCH_GAP, join_style=1)).buffer(0)
    fill = fill.buffer(-2e-4).buffer(2e-4).buffer(0)                       # 0.2 um opening: no hair-thin fingers
    fill = unary_union([g for g in parts(fill) if g.area > 1e-5]).buffer(0)  # pieces >= 10 um2
    fill = fill.intersection(pod.buffer(reach, join_style=1)).buffer(0)        # this pedestal's own neighbourhood only
    for q in (1, 2, 3):                                                       # C4 consistency: where the fills of two pedestals would meet,
        ov = fill.intersection(MV._rot(fill, 90 * q, origin=(0, 0))).buffer(0)  # leave a full trench between them
        if not ov.is_empty:
            fill = fill.difference(ov.buffer(TRENCH_GAP / 2, join_style=1)).buffer(0)
    fill = unary_union([g for g in parts(fill) if g.area > 1e-5]).buffer(0)
    pod_new = unary_union([pod, fill]).buffer(0)
    pod_new = max(parts(pod_new), key=lambda g: g.area)                     # the piece connected to the pedestal (q = 0)
    fill = pod_new.difference(pod).buffer(0)                                  # only the fill actually attached to the pedestal
    return pod_new, fill, gnd


def build_variant(W, bld, phi, pod, mode):
    h = H
    fill = None
    if mode == 'podium':
        pod, fill, _ = podium_flush(W, pod)
    jm = MV.JointMeshV2(W, bld, phi, pod, h)
    n_isl = 0
    if mode != 'flush':
        jm, n_isl = AD.sanitize_ground(jm, W, h)
    if AD.CAP_REMESH:
        jm = AD.remesh_cap(jm, h)
    info = dict(mode=mode, islands_to_floor=n_isl, N_before=int(jm.N), counts_before=dict(jm.counts), podium_area_um2=float(pod.area * 1e6),
                podium_fill_um2=float(fill.area * 1e6) if fill is not None else 0.0, podium_wkt=pod.wkt if mode == 'podium' else None)
    if mode == 'asis':
        return jm, info
    sp = W.spec
    chip = box(-HALF, -HALF, HALF, HALF)
    gnd_w = jm.polys['gnd']                                   # ground actually raised in this variant (wedge)
    gnd4 = unary_union([MV._rot(gnd_w, 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)
    capO, capI = W.cap['OUT'], W.cap['IN']
    pods = [pod] + [MV._rot(pod, 90 * q, origin=(0, 0)).buffer(0) for q in (1, 2, 3)]
    cb_base_q = Polygon(np.vstack([[0, 0], W.cb_base_pts])).buffer(0)
    stems = [erode_except_edge(rot4(capO), UNDERCUT), erode_except_edge(rot4(capI), UNDERCUT)] + [erode_except_edge(p.intersection(chip), UNDERCUT) for p in pods]
    gnd_stem = erode_except_edge(gnd4, UNDERCUT)               # ground stem = top outline eroded 10.24 um (not along chip edges)
    floor = chip.intersection(W0_POLY).difference(unary_union(stems + [rot4(cb_base_q), gnd_stem])).buffer(0)
    floor = floor.buffer(-1e-4).buffer(1e-4).buffer(0)
    n_dc = len(jm.dc_idx)
    keep = ~np.isin(jm.tag[:n_dc], ['GND_wall', 'FLOOR'])
    lip = wall_strips(gnd_w, Z_LIP, Z_TOP, 1.6 * h, 2)         # lip wall 18-30 um along the ground top outline (like the pads)
    fl = MV.graded_mesh(floor, 1.2 * h, 0.0)
    jm = rebuild_dc(jm, keep, [(lip, 'GND_lip'), (fl, 'FLOOR')])
    info.update(N=int(jm.N), counts=dict(jm.counts), floor_area_um2=float(floor.area * 1e6), ground_area_um2=float(gnd_w.area * 1e6),
                ground_stem_area_um2=float(gnd_stem.intersection(W0_POLY).area * 1e6))
    return jm, info


def main():
    ev = AD.Evaluator(local=True, verbose=False); ev.local = False; ev.fn = AD._HttpFn(os.environ['CODESIGN_LAMBDA_URL'])
    zs, phi0 = G.load_rf_init(); bld = SD.builder_res(104, 60)
    targets = dict(FP.TARGETS); targets.update(kerr=True, kerr_targets=dict(FP.KERR_TARGETS), kerr2=True, kerr2_targets=dict(FP.KERR2_TARGETS), kerr2_caps=dict(FP.KERR2_CAPS))
    spec = dict(mode='fp', C22_0=0.567, C2_ref=9.7095e-05, targets=targets, w1=30.0, w_s=30.0, f_r_rf=5e6, tol_keep=0.005, shim_min=600.0, vmax=12.0)
    rows = []
    for arg in [a for a in sys.argv[1:] if not a.startswith('--')]:
        label, rest = arg.split('='); run, it = rest.split(':'); it = int(it)
        d = os.path.join(CO, 'runs_anh', run)
        specg = G.PadSpec.from_npz(os.path.join(d, f'spec_gen{it}.npz')); pod = _wkt.loads(open(os.path.join(d, f'podium_it{it}.wkt')).read())
        phi = np.loadtxt(os.path.join(d, f'phi_it{it}.txt')).reshape(13, 30, 2)
        W = G.CoPadWedge(pod, specg, h_pad=H)
        res = {}
        modes = [a[8:].split(',') for a in sys.argv[1:] if a.startswith('--modes=')]
        for mode in (modes[0] if modes else ('asis', 'overhang', 'flush')):
            t0 = time.time()
            jm, info = build_variant(W, bld, phi, pod, mode)
            r = ev.evaluate(jm, 'fp', dict(spec), want=[], want_grad=False)
            v = r['values']; C = np.asarray(r['C'], float)
            np.save(os.path.join(OUT, f'C_{label}_{mode}.npy'), C)
            e2e_spec = dict(spec, e2e=dict(tag='ground_variants', workers=1, refine=True, log_dir=os.path.join(OUT, 'ggi')), n_eval=len(rows))
            ve, _ = E2E.build(C, e2e_spec, want_grad=False)
            keys = ('C22', 'C32', 'C42', 'C2dc', 'C2dc_max', 'sigE', 'chi_xz', 'chi_zz', 'chi_xx', 'chi_xy', 'S_r', 'q_z', 'Ex_head', 'Ez_head', 'Ex', 'Ez11', 'Fj', 'J_rf', 'J_dc', 'v_axial')
            row = dict(label=label, mode=mode, N=int(jm.N), info=info, t=time.time() - t0, **{k: v[k] for k in keys},
                       r_ggi=ve['r'], r_pos=ve['r_pos'], sigE_Vm=ve['sigE_Vm'], v_e2e=ve['v_axial'], Fj_e2e=ve['Fj'])
            res[mode] = row; rows.append(row)
            print(f"{label} {mode:8s} N={jm.N} C22={v['C22']:.5f} C2max={v['C2dc_max']/9.7095e-5*100:.1f}% S_z={v['sigE']:.2e} chi_xz={v['chi_xz']:.4f} chi_zz={v['chi_zz']:.4f} "
                  f"chi_xx={v['chi_xx']:.4f} chi_xy={v['chi_xy']:.4f} shims {v['Ex_head']:.0f}/{v['Ez_head']:.0f} Fj_kr2={v['Fj']:+.3f} | GGI r={ve['r']:.4e} sigE={ve['sigE_Vm']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        prev = json.load(open(os.path.join(OUT, f'{label}.json'))) if os.path.exists(os.path.join(OUT, f'{label}.json')) else {}
        prev.update(res)
        json.dump(prev, open(os.path.join(OUT, f'{label}.json'), 'w'), indent=1, default=AD.jdef)
    # markdown table
    L = ['# Ground model variants (BEM, fine settings h_pad 4.5 um, blade 104x60)', '',
         'asis = as optimised (raised ground with sheer walls 0-30 um, islands < 5000 um2 modelled as floor); overhang = ground with the fab profile',
         '(lip wall 18-30 um on the top outline, bare stem eroded 10.24 um, metal floor under the overhang); flush = overhang + the small islands kept as raised ground.',
         'KR2 objective values at the KR2 inner bias (+/-12 V, dipole nulled, curvature 9.7095e-5 V/um^2); GGI r at the e2e bias policy.', '',
         '| state | ground | N | C22 | C2max % | S_z /nm | chi_xz | chi_zz | chi_xx | chi_xy | shims Ex/Ez (null kept) | Fj_KR2 | GGI r | sigma_E (V/m) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    rows = [r for lab in sorted({r['label'] for r in rows}) for r in json.load(open(os.path.join(OUT, f'{lab}.json'))).values()]
    for r in rows:
        L.append(f"| {r['label']} | {r['mode']} | {r['N']} | {r['C22']:.5f} | {r['C2dc_max']/9.7095e-5*100:.1f} | {r['sigE']:.2e} | {r['chi_xz']:.4f} | {r['chi_zz']:.4f} | {r['chi_xx']:.4f} | {r['chi_xy']:.4f} | "
                 f"{r['Ex_head']:.0f} / {r['Ez_head']:.0f} | {r['Fj']:+.3f} | {r['r_ggi']:.4e} | {r['sigE_Vm']:.3f} |")
    open(os.path.join(OUT, 'GROUND_VARIANTS.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
