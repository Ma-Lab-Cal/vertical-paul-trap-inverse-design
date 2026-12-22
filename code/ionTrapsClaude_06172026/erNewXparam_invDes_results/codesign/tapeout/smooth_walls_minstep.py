"""smooth_walls_minstep.py (2026-11-06) -- absolute floor on the sample spacing of the inner loft rings of smooth_walls (neck and
intermediate slope rings), as a runtime patch of smooth_walls._nearest_map (smooth_walls.py is unchanged).
Why: the E2E22S tape-out STLs (E2E22S3 / E2E22SR2 it 259) failed the volume-mesh gate ("PLC Error: A segment and a facet intersect").
_nearest_map makes the matched arc positions strictly increasing with the minimum step NECK_MIN_STEP (0.05) x the source ring's step;
with two slope bands the neck ring takes its step from the intermediate ring, so in the fans at convex corners (every top sample within
10 um of the corner maps to the neck corner) the neck samples end up 0.05^2 x 1 um = 2.3 nm apart.  Pieces of <= 3 samples become
straight edges of 2-12 nm (RF pedestal tips of E2E22SR2 at (+-44.1, +-44.1) and (+-71.65, -+38.2) um, E2E22S3 pads), and long pieces
start with 8 control points inside 0.09 um (E2E22S3 GROUND_1 corner at (664.7, -554.4) um): gmsh meshed those faces into overlapping
or folded triangles (dihedral 0.43 deg, edges piercing facets).
Here: minimum step max(NECK_MIN_STEP x source step x length ratio, MIN_STEP) with MIN_STEP = SMOOTH_MIN_STEP_UM (default 0.1 um) on every
inner ring.  The samples stay on their rings (the neck and slope outlines are unchanged); only the rulings inside a fan move, by at most
a few tenths of a um along the ring, and profile_solid's checks (simple rings and mid-sections, slope inside the top outline, ruled
volume) still decide.  Each body logs its smallest neck step.
usage: import smooth_walls_minstep before the builder runs (with_smooth_minstep.py does this for a script)."""
import os

import numpy as np

import smooth_walls as SW

MIN_STEP = float(os.environ.get('SMOOTH_MIN_STEP_UM', '0.1')) * 1e-3
_nm0 = SW._nearest_map
MINSTEP = []                                                         # smallest step of every mapped ring (um), in call order


def _nearest_map(P, s, Ls, ring):
    """as smooth_walls._nearest_map, with the minimum step floored at MIN_STEP."""
    import shapely
    L = ring.length
    p = shapely.line_locate_point(ring, shapely.points(P))
    d = (np.diff(p) + L / 2) % L - L / 2
    u = p[0] + np.r_[0, np.cumsum(d)]
    if abs(u[-1] - u[0] - L) > 1e-3 * L:
        raise RuntimeError(f'nearest-point map winds {(u[-1] - u[0]) / L:.3f} times')
    hmin = np.maximum(SW.NECK_MIN_STEP * np.diff(s) * L / Ls, MIN_STEP)
    if hmin.sum() >= L:
        raise RuntimeError(f'minimum steps exceed the ring length ({hmin.sum() * 1e3:.1f} >= {L * 1e3:.1f} um)')
    for j in range(1, len(u)):
        u[j] = max(u[j], u[j - 1] + hmin[j - 1])
    u[-1] = u[0] + L
    for j in range(len(u) - 2, 0, -1):
        u[j] = min(u[j], u[j + 1] - hmin[j])
    if np.any(np.diff(u) < 0.999 * hmin):
        raise RuntimeError('nearest-point map not monotone at the minimum step')
    MINSTEP.append(float(np.diff(u).min() * 1e3))
    return u


SW._nearest_map = _nearest_map
SW.MIN_STEP_PATCH = dict(min_step_um=MIN_STEP * 1e3, module=__file__)
print(f'[minstep] smooth_walls inner-ring sample spacing >= {MIN_STEP * 1e3:g} um (and >= NECK_MIN_STEP {SW.NECK_MIN_STEP:g} x the source step)',
      flush=True)
