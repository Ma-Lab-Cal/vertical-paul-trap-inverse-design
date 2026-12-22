"""e2e6_geometry_summary.py -- geometry figures of merit + 3-D render for the E2E6 summary figure (2026-10-04).
  * trench width: largest inscribed disk of the trench (non-metal) raster, 0.25 um pixels, 1000 um chip -- the same raster/opening
    definition as kr3_driver.trench_stats / gap_closure.close_gaps; reports the max width (-> violation of the 12 um rule), its location,
    and the areas wider than 12 um / narrower than 8 um.  Seed: the CAD seed layout as built (ground = chip minus tops (+) 10.24 um);
    E2E6 it 150: the certified Voronoi-closed tape-out layout (close_gaps, as e2e3_closure.py).
  * 3-D render of the certified E2E6 geometry: the closed fine tape-out mesh rebuilt exactly as e2e3_closure.py (overhang ground,
    builder_res(104, 60)); full chip by the C4 rotations; depth-buffered render (make_report_anh.zbuffer_render).
Usage (cwd ionTrapsSurrogate): python3 e2e6_geometry_summary.py  -> e2e_fidelity/designs_e2e6/geometry_summary.json, E2E6_150_render_*.png
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run')); sys.path.insert(0, os.path.join(CO, 'pkg')); sys.path.insert(0, HERE)
import anh_driver as AD, ground_variants as GV, gap_closure as GC, e2e3_bem as EB, fast_raster as FR   # noqa: E402
import make_report_anh as MR                                                                            # noqa: E402
from scipy import ndimage                                                                               # noqa: E402
from shapely.geometry import box, Polygon                                                               # noqa: E402
from shapely.affinity import rotate as _rot                                                             # noqa: E402
from surrogate3d.mesh_v2 import ground_fill, rot4, HALF                                                 # noqa: E402
G, SD = AD.G, AD.SD
E2E = os.path.join(os.path.dirname(CO), 'e2e_fidelity')
OUT = os.path.join(E2E, 'designs_e2e6')
RUN = os.path.join(CO, 'runs_anh', 'E2E6')
PIX = GC.PIX                                                      # 0.25 um


def width_stats(metal, pix):
    trench = ~metal
    d = ndimage.distance_transform_edt(trench)                    # distance (px) to the nearest metal pixel
    k = np.unravel_index(int(np.argmax(d)), d.shape)
    n = metal.shape[0]
    x, y = (k[1] + 0.5) * pix - HALF, (k[0] + 0.5) * pix - HALF
    dmax_um = 2 * float(d[k]) * pix * 1e3                         # largest inscribed disk diameter

    def opening(mask, r):
        er = ndimage.distance_transform_edt(mask) > r
        return ndimage.distance_transform_edt(~er) <= r
    o8, o12 = opening(trench, 4.0 / (pix * 1e3)), opening(trench, 6.0 / (pix * 1e3))
    a = (pix * 1e3) ** 2
    # largest width away from the open chip boundary (the raster edge is not metal): ignore disks touching the outer 50 um band
    inner = np.zeros_like(trench); b = int(round(0.05 / pix)); inner[b:n - b, b:n - b] = True
    di = np.where(inner, d, 0); ki = np.unravel_index(int(np.argmax(di)), d.shape)
    xi, yi = (ki[1] + 0.5) * pix - HALF, (ki[0] + 0.5) * pix - HALF
    return dict(max_width_um=dmax_um, max_violation_um=max(dmax_um - 12.0, 0.0), max_at_um=[x * 1e3, y * 1e3],
                max_width_interior_um=2 * float(d[ki]) * pix * 1e3, max_violation_interior_um=max(2 * float(d[ki]) * pix * 1e3 - 12.0, 0.0),
                max_interior_at_um=[xi * 1e3, yi * 1e3], trench_um2=float(trench.sum() * a), wide_gt12_um2=float(o12.sum() * a),
                narrow_lt8_um2=float((trench & ~o8).sum() * a))


def unclosed_metal(W, pod, pix):
    sp = W.spec
    chip = box(-HALF, -HALF, HALF, HALF)
    cb = Polygon(np.vstack([[0, 0], sp.cb_top])).buffer(0)
    pods = [_rot(pod, 90 * q, origin=(0, 0)).intersection(chip).buffer(0) for q in range(4)]
    tops = [rot4(W.cap['OUT']), rot4(W.cap['IN']), rot4(cb)] + pods
    gnd = ground_fill(tops, chip)
    n = int(round(2 * HALF / pix))
    return FR.raster_polys(tops + [gnd], n, HALF, pix)


def main():
    t0 = time.time()
    res = {}
    # ---- seed (CAD), as built
    phi0, spec0, pod0 = EB.load_state(RUN, -1)
    W0 = G.CoPadWedge(pod0, spec0, h_pad=GV.H)
    res['seed'] = width_stats(unclosed_metal(W0, pod0, PIX), PIX)
    print('seed', res['seed'], f'{time.time()-t0:.0f}s', flush=True)
    # ---- E2E6 it 150: as optimised (prod, unclosed) and certified (Voronoi-closed)
    phi, spec, pod = EB.load_state(RUN, 150)
    W = G.CoPadWedge(pod, spec, h_pad=GV.H)
    res['E2E6_150_unclosed'] = width_stats(unclosed_metal(W, pod, PIX), PIX)
    print('E2E6 it150 unclosed', res['E2E6_150_unclosed'], flush=True)
    cl = GC.close_gaps(W, pod)
    res['E2E6_150_closed'] = width_stats(cl['masks'][0], PIX)
    res['E2E6_150_closed']['closure_stats'] = cl['stats']
    print('E2E6 it150 closed', res['E2E6_150_closed'], flush=True)
    # ---- render of the certified closed fine tape-out mesh
    W.cap['OUT'], W.cap['IN'] = cl['cap_OUT'], cl['cap_IN']
    jm, info = GV.build_variant(W, SD.builder_res(104, 60), phi, cl['pod'], 'overhang')
    res['E2E6_150_closed']['N_panels'] = int(jm.N)
    T, tags = MR.full_chip(jm)
    np.savez(os.path.join(OUT, 'E2E6_150_closed_fullchip_tris.npz'), T=T, tags=np.array([str(t) for t in tags]))
    colors = dict(MR.RENDER_COLORS, GND_lip=(0.66, 0.66, 0.66), GND_stem=(0.60, 0.60, 0.60))
    rgb = np.array([colors.get(str(t), (0.8, 0.8, 0.8)) for t in tags])
    L = (-HALF - 1e-6, HALF + 1e-6)
    from PIL import Image
    img = MR.zbuffer_render(T, rgb, 32, -55, L, L, (0, 0.31), px=1400)
    Image.fromarray((img * 255).astype(np.uint8)).save(os.path.join(OUT, 'E2E6_150_render_oblique.png'))
    img = MR.zbuffer_render(T, rgb, 28, -55, (-0.32, 0.32), (-0.32, 0.32), (0, 0.31), px=1400)
    Image.fromarray((img * 255).astype(np.uint8)).save(os.path.join(OUT, 'E2E6_150_render_zoom.png'))
    img = MR.zbuffer_render(T, rgb, 89.9, -90, (-0.3, 0.3), (-0.3, 0.3), (0, 0.31), px=1000)
    Image.fromarray((img * 255).astype(np.uint8)).save(os.path.join(OUT, 'E2E6_150_render_top.png'))
    res['tags'] = sorted(set(str(t) for t in tags))
    res['t'] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, 'geometry_summary.json'), 'w'), indent=1)
    print('DONE', f"N {jm.N} (certified mesh N 38216)", f"{res['t']:.0f}s")


if __name__ == '__main__':
    main()
