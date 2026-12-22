"""e2e3_certify.py -- E2E3 stage S3: fine-mesh certification of a run iterate under the revised end-to-end objective (2026-09-30).
Tape-out-exact geometry (pads of the iterate, flush RF pedestals, BEM ground with the overhang model; blade 104x60, h_pad 4.5 um:
anh_run/ground_variants.build_variant 'podium', as kr3_certify.py), BEM on the CPU server with the surface-noise tensor Q and its
per-panel maps; revised budget (e2e_objective2.build2, no gradient) at the iterate's design scalars (a2, T) for the heating anchors
A / x0.1 / x10 / x0.01; KR2 monitor values; gate-mode and COM heating hotspot maps (per-panel contributions to Gamma, Chu et al.
style); 8-12 um trench check of the same layout.
Usage (cwd ionTrapsSurrogate):  python3 e2e3_certify.py <run> <it|final> [a2 T]  -> runs_anh/<run>/e2e3_certify_<it>.json, *_hotspots.png, *_trench.png
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run')); sys.path.insert(0, os.path.join(CO, 'pkg')); sys.path.insert(0, HERE)
import anh_driver as AD, ground_variants as GV, gap_closure as GC        # noqa: E402
import e2e_objective2 as O2, noise_models as NM, e2e3_bem as EB           # noqa: E402
from shapely import wkt as _wkt                                           # noqa: E402
from shapely.geometry import box, Polygon                                 # noqa: E402
from shapely.ops import unary_union                                       # noqa: E402
from scipy import ndimage                                                 # noqa: E402
from surrogate3d.mesh_v2 import rot4, HALF                                # noqa: E402
G, SD, MV = AD.G, AD.SD, AD.MV
ANCHORS = ['A', 'Ax0.1', 'Ax10', 'Ax0.01']


def spec_e2e2():
    H2 = json.load(open(os.path.join(CO, 'runs_anh', 'E2E2', 'history.json')))
    A2 = H2['args']
    return dict(mode='fp', C22_0=0.5655, C2_ref=O2.C2_REF, targets=H2['targets'], w1=A2['fp_w1'], w_s=A2['fp_ws'], f_r_rf=A2['fp_fr'],
                tol_keep=A2['tol_keep'], shim_min=A2['shim_min'], vmax=A2['vmax'], v_start=None)


def hotspot_maps(tris, psiQ, areaQ, vmodes, omega, heat, title, path, gate=(1, 'axial_2')):
    """per-panel contribution to Gamma_m of the four C4 copies: 4 x A_H S e^2/(2 hbar^2) (sum_l lambda_lj v_ml)^2 / A_j, lambda = psi/4 (SI)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    l = np.arange(1, 5)
    lam_si = (np.asarray(psiQ, float) / 4.0) * 10.0 ** (6 * l)[None, :]
    A_si = np.asarray(areaQ, float) * 1e-6
    cen = np.asarray(tris, float).mean(1) * 1e3                                   # um
    fig, ax = plt.subplots(2, 2, figsize=(15, 13))
    out = {}
    for k, (m, nm) in enumerate(((gate[0], f'gate ({gate[1]})'), (0, 'COM (axial_1)'))):
        pref = heat['A_H'] * (omega[m] / heat['omega0']) ** (-heat['alpha_f']) * NM.QE ** 2 / (2 * NM.HBAR ** 2)
        c = 4.0 * pref * (lam_si @ np.asarray(vmodes[m], float)) ** 2 / A_si          # 1/s per panel (4 copies)
        tot = c.sum()
        dens = c / (np.asarray(areaQ, float) * 1e6 * 4)                             # 1/s per um^2
        o = np.argsort(-c)
        top = o[:max(1, int(np.searchsorted(np.cumsum(c[o]) / tot, 0.5)) + 1)]
        out[nm] = dict(Gamma=float(tot), panels_for_half=int(len(top)), z_mean_top_um=float(cen[top, 2].mean()), r_mean_top_um=float(np.hypot(cen[top, 0], cen[top, 1]).mean()))
        for j, (ia, ib, lab) in enumerate(((0, 1, 'x (um)'), (0, 2, 'x (um)'))):
            a = ax[k, j]
            sel = np.argsort(dens)
            sc = a.scatter(cen[sel, ia], cen[sel, ib], c=np.log10(dens[sel] + 1e-30), s=2, cmap='inferno', vmin=np.log10(dens.max()) - 4, vmax=np.log10(dens.max()))
            a.set_xlabel(lab); a.set_ylabel('y (um)' if j == 0 else 'z (um)'); a.set_aspect('equal')
            a.set_title(f'{nm}: Gamma = {tot:.3g} /s; log10 per-um^2 density ({"top view" if j == 0 else "side view"})')
            plt.colorbar(sc, ax=a, shrink=0.7)
            if j == 0:
                a.set_xlim(-250, 250); a.set_ylim(-250, 250)
            else:
                a.set_xlim(-250, 250); a.set_ylim(-10, 330)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return out


def main():
    run, its = sys.argv[1], sys.argv[2]
    d = os.path.join(CO, 'runs_anh', run)
    it = its if its == 'final' else int(its)
    if len(sys.argv) > 4:
        a2, T = float(sys.argv[3]), float(sys.argv[4])
    else:
        sf = os.path.join(d, 'scalars_final.json' if it == 'final' else f'scalars_it{it}.json')
        s = json.load(open(sf)) if os.path.exists(sf) else dict(a2=O2.C2_REF, T=O2.T0)
        a2, T = float(s['a2']), float(s['T'])
    phi, specg, pod = EB.load_state(d, it)
    t0 = time.time()
    W = G.CoPadWedge(pod, specg, h_pad=GV.H)
    jm, info = GV.build_variant(W, SD.builder_res(104, 60), phi, pod, 'podium')
    r = EB.solve(jm, os.environ.get('E2E3_CERT_URL', EB.URL_CPU), maps=True)
    C, Q = np.asarray(r['C'], float), np.asarray(r['Q'], float)
    np.savez(os.path.join(d, f'e2e3_certify_{its}.npz'), C=C, Q=Q, psiQ=r['psiQ'], areaQ=r['areaQ'], tris=r['tris'], N=jm.N)
    spec = spec_e2e2()
    gcfg = O2.run_gate_config(d)
    gmode, gi = O2.gate_mode_of(dict(gate_config=gcfg))
    print(f'{run} {its}: gate mode {gmode} (config {gcfg or "GGI default"})', flush=True)
    res = dict(run=run, it=its, gate_mode=gmode, gate_config=gcfg, N=int(jm.N), a2=a2, T=T, t_bem=r['t_wall'], Q_code=Q.tolist(), anchors={})
    for anchor in ANCHORS:
        sp = dict(spec, e2e=dict(tag=f'{run}_cert', log_dir=os.path.join(d, 'e2e3_certify_evals'), anchor=anchor, a2=a2, T=T, workers=4, gate_config=gcfg))
        v, _, _ = O2.build2(C, Q, sp, want_grad=False)
        res['anchors'][anchor] = {k: v.get(k) for k in O2.E2E3_KEYS + ['T_cap_us', 'C22', 'C2dc_max', 'Ex', 'Ez11', 'chi_xz', 'chi_zz', 'Fj_kr2'] if k in v}
        if anchor == 'A':
            vA = v
        print(f"{run} {its} anchor {anchor:6s}: r={v['r']:.4e} r0={v['r0']:.3e} SE={v['p_se']:.2e} RWA={v['r_rwa']:.2e} pos={v['r_pos']:.2e} heat={v['r_heat']:.2e} "
              f"Gg={v['Gam_gate']:.2f} nbar_g={v['nbar_gate']:.4f}", flush=True)
    heat = O2.noise_cfg(dict(O2.E2E3_DEFAULT, anchor='A'))['heat']
    res['hotspots_A'] = hotspot_maps(r['tris'], r['psiQ'], r['areaQ'], vA['v_modes'], 2 * np.pi * 1e6 * np.array([vA['f1_MHz'], vA['f2_MHz'], vA['f3_MHz'], vA['f4_MHz']]),
                                     heat, f'{run} it {its} (fine, tape-out geometry): surface-noise heating hotspots, anchor A, a2 {a2/O2.C2_REF:.3f} C2ref, T {T*1e6:.2f} us',
                                     os.path.join(d, f'e2e3_certify_{its}_hotspots.png'), gate=(gi, gmode))
    # 8-12 um trench check (kr3_certify)
    pod_f = _wkt.loads(info['podium_wkt'])
    chip = box(-HALF, -HALF, HALF, HALF)
    cb = Polygon(np.vstack([[0, 0], specg.cb_top])).buffer(0)
    pods = [MV._rot(pod_f, 90 * q, origin=(0, 0)).intersection(chip).buffer(0) for q in range(4)]
    gnd4 = unary_union([MV._rot(jm.polys['gnd'], 90 * q, origin=(0, 0)) for q in range(4)]).buffer(0)
    n = int(round(2 * HALF / GC.PIX))
    metal = GC.raster([rot4(W.cap['OUT']), rot4(W.cap['IN']), rot4(cb), gnd4] + pods, n, HALF)
    trench = ~metal

    def opening(mask, rr):
        er = ndimage.distance_transform_edt(mask) > rr
        return ndimage.distance_transform_edt(~er) <= rr
    o8, o12 = opening(trench, 4.0 / (GC.PIX * 1e3)), opening(trench, 6.0 / (GC.PIX * 1e3))
    a_ = (GC.PIX * 1e3) ** 2
    res['trench'] = dict(trench_um2=float(trench.sum() * a_), wide_um2=float(o12.sum() * a_), narrow_um2=float((trench & ~o8).sum() * a_))
    res['t'] = time.time() - t0
    json.dump(res, open(os.path.join(d, f'e2e3_certify_{its}.json'), 'w'), indent=1, default=AD.jdef)
    tr = res['trench']
    print(f"{run} {its} FINE N={jm.N}: C22={vA['C22']:.5f} C2max={vA['C2dc_max']:.4e} | anchor A r={vA['r']:.4e} | trench wide {tr['wide_um2']:.0f} um2 "
          f"({100*tr['wide_um2']/tr['trench_um2']:.1f} %), narrow {tr['narrow_um2']:.0f} um2 | hotspots {res['hotspots_A']} ({res['t']:.0f} s)")


if __name__ == '__main__':
    main()
