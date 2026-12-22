"""build_fov_e2e_smooth.py (2026-10-31) -- build_fov_e2e.py with smooth B-spline side walls (user 10/31: "The STEP and STL DC electrode
sidewalls look too panelized. Can we make them smoother curves?").  build_fov.py, build_fov_e2e.py and profile3d.py are not edited;
before build_fov_e2e is imported (it captures the construction functions at import) this wrapper replaces
  - profile3d.electrode_solid (DC pads)          -> smooth_walls.profile_solid (raises on failure: build_fov then takes its fallback path)
  - build_fov.fallback_solid_clean (ground, RF pedestals, pad fallback) -> smooth_walls.profile_solid, else the old resampled-polyline
    construction (split-neck staircases are still handled by build_fov_e2e.fallback_split_neck before this is reached)
and, after the import, swaps the 64-angle polyline centre-box loft in build_fov.main for smooth_walls.centre_box (runtime source patch,
checked to match exactly once; old loft if the smooth one fails).  Per-body construction records -> <outdir>/smooth_walls_<label>.json.
Usage: as build_fov_e2e.py (same environment variables and arguments)."""
import atexit
import inspect
import json
import os
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_fov as BF                                      # noqa: E402  (reads its flags from sys.argv at import)
import smooth_walls as SW                                   # noqa: E402

_poly_fallback = BF.fallback_solid_clean
RECORD = []


def smooth_fallback(Tr, z=BF.P3.Z, open_um=float(os.environ.get('TAPEOUT_OPEN_UM', '0.3'))):
    before = BF._entities()
    try:
        v, inf = SW.profile_solid(BF.occ, Tr, z, open_um)
        BF.occ.synchronize()
        if not BF.valid_solid(v):
            raise RuntimeError('smooth solid fails the Boolean validity test')
        BF.log(f'   smooth walls: {inf["pieces"]} B-spline pieces, max deviation {inf["max_dev_um"]:.3f} um, '
               f'ruled volume / expected {inf["v_ruled_mm3"] / inf["v_expected_mm3"] - 1:+.2e}')
        RECORD.append(dict(inf, area_um2=Tr.area * 1e6, path='fallback_solid_clean'))
        return v
    except Exception as ex:
        BF.log(f'   smooth walls failed ({str(ex)[:80]}) -> resampled-polyline construction')
        BF._rollback(before)
        RECORD.append(dict(how='resampled polyline (smooth failed)', error=str(ex)[:200], area_um2=Tr.area * 1e6, path='fallback_solid_clean'))
        return _poly_fallback(Tr, z, open_um)


def smooth_electrode(T, z=BF.P3.Z):
    v, inf = SW.profile_solid(BF.occ, T, z, float(os.environ.get('TAPEOUT_OPEN_UM', '0.3')))
    BF.log(f'   smooth walls: {inf["pieces"]} B-spline pieces, max deviation {inf["max_dev_um"]:.3f} um')
    RECORD.append(dict(inf, area_um2=T.area * 1e6, path='electrode_solid'))
    return v, dict(n_pieces=inf['pieces'], n_fans=0, v_expected=inf['v_expected_mm3'], Tr=T)


BF.fallback_solid_clean = smooth_fallback
BF.P3.electrode_solid = smooth_electrode
import build_fov_e2e as BE                                  # noqa: E402  (wraps the two functions above, patches make_layout)


def _cb(cb_base, cb_top):
    before = BF._entities()
    try:
        v, inf = SW.centre_box(BF.occ, cb_base, cb_top)
        BF.occ.synchronize()
        if not BF.valid_solid(v):
            raise RuntimeError('smooth centre box fails the Boolean validity test')
        BF.log(f'  CENTER: {inf["how"]}')
        RECORD.append(dict(inf, path='centre_box'))
        return v
    except Exception as ex:
        BF.log(f'  CENTER: smooth loft failed ({str(ex)[:60]}) -> 64-angle polyline loft')
        BF._rollback(before)
        rb, rt = BF.star_ring(cb_base), BF.star_ring(cb_top)
        out = BF.occ.addThruSections([BF.P3._poly_loop(rb, 0.0), BF.P3._poly_loop(rt, 0.030)], makeSolid=True, makeRuled=True)
        RECORD.append(dict(how='centre box: 64-angle polyline loft (smooth failed)', error=str(ex)[:200], path='centre_box'))
        return BF.vols(out)[0]


_src = textwrap.dedent(inspect.getsource(BF.main))
_a = ("        rb, rt = star_ring(lay['cb_base']), star_ring(lay['cb_top'])\n"
      "        out = occ.addThruSections([P3._poly_loop(rb, 0.0), P3._poly_loop(rt, 0.030)], makeSolid=True, makeRuled=True)\n"
      "        solids['CENTER'] = vols(out)[0]\n")
_b = "        solids['CENTER'] = _SMOOTH_CB(lay['cb_base'], lay['cb_top'])\n"
_c = "        log('  CENTER: frustum loft (64 matched angles)')\n"
if _src.count(_a) != 1 or _src.count(_c) != 1:
    raise RuntimeError('build_fov.main changed: cannot patch the centre-box loft')
_src = _src.replace(_a, _b).replace(_c, '')
_ns = dict(BF.__dict__)
_ns['_SMOOTH_CB'] = _cb
exec(compile(_src, BF.__file__ + ' [smooth centre box]', 'exec'), _ns)


def _dump():
    try:
        a = sys.argv
        label = a[a.index('--label') + 1]
        outdir = os.path.join(a[a.index('--outroot') + 1], label)
        n_poly = sum('polyline' in r.get('how', '') for r in RECORD)
        json.dump(dict(label=label, settings=dict(h_ctrl_um=SW.H_CTRL * 1e3, sigma_um=SW.SIGMA * 1e3, max_dev_um=SW.MAX_DEV * 1e3,
                                                  dp_um=SW.DP_TOL * 1e3, corner_deg=SW.CORNER_DEG, cb_angles=SW.N_CB, vol_tol=SW.VOL_TOL),
                       n_smooth=len(RECORD) - n_poly, n_polyline=n_poly, bodies=RECORD),
                  open(os.path.join(outdir, f'smooth_walls_{label}.json'), 'w'), indent=1, default=str)
    except Exception as ex:
        print('smooth_walls record not written:', ex, flush=True)


atexit.register(_dump)
if __name__ == '__main__':
    _ns['main']()
