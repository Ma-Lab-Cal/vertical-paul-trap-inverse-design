"""seam_podfill.py (2026-11-06) -- pinholes (< 1 um2) in the seam-joined RF pedestals are filled before the layout seam check.
Why: E2E23B2 it 199 failed the layout seam check with a 'hole' of 6e-6 um2 in RF0-RF3 at (+-46.46, +-36.67) um.  The certified pedestal
outline has a 28-nm Z fold there (vertices (46.454, 36.676) -> (46.446, 36.680) -> (46.474, 36.666) um); seam_layout.make_layout_seam
closes the joined pedestal by 0.1 nm, which turns the fold into an interior ring.  seam_layout fills pinholes < 1 um2 in the certified
pedestal and ground and in the pads, but not in the pedestal after the join; the lofts use outer rings only, so such a hole is never printed.
Here seam_layout._check_and_dump fills them in lay['pods'] first (same _fill_pinholes, same 1-um2 limit), records the filled areas in the
seam record (pinholes_filled.pod_after_join_um2) and logs them; the check itself is unchanged.  seam_layout.py is not edited.
usage: import seam_podfill before the builder runs (with_seam_podfill.py does this for a script)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seam_layout as SL                                    # noqa: E402

_prev = SL._check_and_dump


def _check_and_dump(BF, lay, label, rec):
    pods, filled = [], []
    for n, p in lay['pods']:
        q, f = SL._fill_pinholes(p)
        pods.append((n, q))
        filled += f
    lay['pods'] = pods
    if filled:
        rec.setdefault('pinholes_filled', {})['pod_after_join_um2'] = [a * 1e6 for a in filled]
        BF.log(f'[podfill] {len(filled)} pinhole(s) in the seam-joined RF pedestals filled (largest {max(filled) * 1e6:.2e} um2)')
    return _prev(BF, lay, label, rec)


SL._check_and_dump = _check_and_dump
