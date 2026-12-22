"""mesher_tiny_accept.py -- runtime patch (no repo edit) of rich_mesher._mesh_polygon_exact_impl for certification (2026-10-22).

The runaway guard `len(V) > 40 * max(area / a_max, 1) + 200` aborts the whole build when triangle returns many small triangles for a
tiny polygon piece.  At the fine certification h this happens for sub-um-wide slivers with very sharp corners: E2E17W it 199, a
0.26 um wide, ~25 um long strip at r ~ 250 um (1.1 deg corner, nm-scale edges), 378 triangles for 7 um2 (limit 240).  The
triangulation itself is a valid,
boundary-conforming CDT.  With the patch a piece smaller than MAX_AREA_UM2 and with at most MAX_TRIS triangles is ACCEPTED as
triangulated (logged, polygon WKT appended to $MESHER_TINY_LOG); anything else still raises.  Meshes that passed the guard before are
bit-identical, so only builds that would otherwise abort change."""
import inspect
import os
import sys

MAX_AREA_UM2 = 100.0
MAX_TRIS = 5000
OLD = """            if len(V) > 40 * max(gg.area / a_max, 1.0) + 200:
                raise RuntimeError("""
NEW = """            if len(V) > 40 * max(gg.area / a_max, 1.0) + 200 and gg.area * 1e6 < _TINY_MAX_UM2 and len(V) <= _TINY_MAX_TRIS:
                _log(f'[tiny-accept] over-refined tiny piece accepted: {len(V)} tris, area {gg.area * 1e6:.2f} um2, '
                     f'bounds (mm) {tuple(round(b, 5) for b in gg.bounds)}')
                if os.environ.get('MESHER_TINY_LOG'):
                    with open(os.environ['MESHER_TINY_LOG'], 'a') as _fh:
                        _fh.write(f'{len(V)}\\t{gg.area * 1e6:.4f}\\t{h:.6g}\\t{gg.wkt}\\n')
            elif len(V) > 40 * max(gg.area / a_max, 1.0) + 200:
                raise RuntimeError("""


def install(dc_dir='/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich'):
    if dc_dir not in sys.path:
        sys.path.insert(0, dc_dir)
    import rich_mesher as RM
    assert os.path.realpath(RM.__file__) == os.path.realpath(os.path.join(dc_dir, 'rich_mesher.py')), RM.__file__
    src = inspect.getsource(RM._mesh_polygon_exact_impl)
    assert src.count(OLD) == 1, 'rich_mesher guard text changed'
    RM.__dict__['_TINY_MAX_UM2'] = MAX_AREA_UM2
    RM.__dict__['_TINY_MAX_TRIS'] = MAX_TRIS
    exec(compile(src.replace(OLD, NEW), RM.__file__ + ' [tiny-accept]', 'exec'), RM.__dict__)
    print(f'[tiny-accept] rich_mesher guard relaxed for pieces < {MAX_AREA_UM2:g} um2 with <= {MAX_TRIS} triangles', flush=True)
    return RM
