"""build_fov_e2e_seam.py (2026-11-04) -- build_fov_e2e_smooth.py with the seam-clean layout of seam_layout.install_e2e (user 11/04,
~/Downloads/problem: "a problematic artifact in both final invDes tapeouts. Get rid of it, and make sure it does not happen again").
build_fov.py, build_fov_e2e.py, build_fov_e2e_smooth.py and smooth_walls.py are not edited: build_fov_e2e_smooth is imported as a module
(smooth side walls patched in, its main() source copy in build_fov_e2e_smooth._ns), then make_layout is wrapped in build_fov and in that
copy, so main() builds the solids from the seam-clean layout.  The layout must pass seam_check (else RuntimeError, nothing is built).
Usage: as build_fov_e2e_smooth.py (same arguments and environment), plus
  TAPEOUT_LAYOUT_OUT    finished layout polygons (json, mm) -- input of seam_check.py --layout
  TAPEOUT_SEAM_RECORD   seam-join record (json): cut position, trace edges, trench, changes inside the cell, layout check verdict.
11/04 rev2 (user, ~/Downloads/image (5).png: "some ripple near the center of the design ... Remove them in both final designs"):
SMOOTH_STAIR_UM defaults to 2.5 here (smooth_walls: raster stairs above the 0.3 um corner tolerance are smoothed, not kept as corners);
SMOOTH_STAIR_UM=0 gives the 11/04 (rev 1) walls."""
import atexit
import json
import os
import sys

os.environ.setdefault('SMOOTH_STAIR_UM', '2.5')             # read by smooth_walls at import


def stair_record(outroot, label):
    """stair settings + runs into <outroot>/<label>/smooth_walls_<label>.json (written by build_fov_e2e_smooth's atexit _dump)."""
    import smooth_walls as SW
    rec = os.path.join(outroot, label, f'smooth_walls_{label}.json')
    if not os.path.exists(rec):
        return
    d = json.load(open(rec))
    d['settings'].update(stair_um=SW.STAIR * 1e3, max_dev_stair_um=SW.MAX_DEV_STAIR * 1e3)
    d['stair_runs'] = [dict(body=b.get('path'), **r) for b in d['bodies'] for r in (b.get('stairs') or [])]
    json.dump(d, open(rec, 'w'), indent=1, default=str)
    print(f"smooth walls: {len(d['stair_runs'])} stair runs smoothed (SMOOTH_STAIR_UM {SW.STAIR * 1e3:g})", flush=True)


def _stair_atexit():
    a = sys.argv
    try:
        stair_record(a[a.index('--outroot') + 1], a[a.index('--label') + 1])
    except Exception as ex:
        print('stair record not written:', ex, flush=True)


atexit.register(_stair_atexit)                              # registered before build_fov_e2e_smooth's _dump, so it runs after it
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_fov_e2e_smooth as BS                           # noqa: E402  (imports build_fov / build_fov_e2e; flags from sys.argv)
import seam_layout as SL                                    # noqa: E402

SL.install_e2e(BS.BF, namespaces=[BS._ns])

if __name__ == '__main__':
    BS._ns['main']()
