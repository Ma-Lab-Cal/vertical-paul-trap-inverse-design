"""build_fov_e2e40.py (2026-11-05) -- build_fov_e2e_seam.py (seam-clean layout, stair-aware smooth walls) plus layout40.install_e2e: the
finished layout is made legal for the LLNL 40-um support rule (unsupported / thin-neck tips cut over the whole chip, RF corner pads at the
chip-edge ground wedges; drc40 + seam check again) before any solid is built.  E2E23 tape-out.  build_fov*.py, seam_layout.py and
smooth_walls.py are not edited.
Usage: as build_fov_e2e_seam.py (same arguments and environment; TAPEOUT_SEAM_RECORD gets a 'layout40' entry)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_fov_e2e_seam as BSEAM                          # noqa: E402  (installs the seam-clean layout; atexit stair record)
import layout40 as L4                                       # noqa: E402

L4.install_e2e(BSEAM.BS.BF, namespaces=[BSEAM.BS._ns])

if __name__ == '__main__':
    BSEAM.BS._ns['main']()
