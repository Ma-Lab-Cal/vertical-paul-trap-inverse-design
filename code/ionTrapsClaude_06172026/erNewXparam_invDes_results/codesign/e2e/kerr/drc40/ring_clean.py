"""ring_clean.py (2026-11-06) -- degenerate interior rings out of the BEM tops, and a coincident-panel guard on every loop mesh.
E2E22S it 210 (Q11 1.645e-3 -> 9.74e-3 for a <= 1 um DC / 5 um RF step): ground_variants.podium_flush unions the pedestal with its
trench fill (unary_union([pod, fill]).buffer(0)); where the two share an edge, round-off leaves zero-area interior rings along the seam
(3 collinear points).  They were nm-long up to it 209; at it 210 one is 3.18 um long at (39.7, 71.9)-(42.2, 74.0) um, MV.JointMeshV2 walls
it (z 18-30 um) into two coincident wall strips with opposite normals, the K0 solve puts +-30 (code units) on them (|psi/area| <= 2.8
elsewhere), and Q = 0.25 sum psi^2 / area (the surface-noise covariance) is 84 % those four panels.  C (the multipoles) is unaffected:
the opposite densities cancel in every field.  junction16._attach (union with the growth buffered 1e-7 mm) and the ground union leave the
same kind of rings in cap_OUT / gnd_full.
  clean(g):  drops interior rings of area < A_MIN (1 um2) or mean width 2 A / P < W_MIN (0.1 um), and parts of area < P_MIN (0.01 um2);
             none of them is fabricable (print gaps >= 5 um).  Everything else is returned unchanged.
  install(GV, JN, log): ground_variants.podium_flush (pedestal, fill, ground) and junction16.narrow (cap_OUT, cap_IN, pod, gnd_full)
             return cleaned polygons.
  guard(jm): RuntimeError when two panels of the loop mesh coincide with opposite normals (centroids < GUARD_D apart, n1.n2 < -0.99);
  install_guard(AD, log): wraps AD.build_jm with guard (the run stops instead of solving a near-singular K0) and logs the rings dropped
             since the previous mesh."""
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon

A_MIN = 1e-6            # mm2 (1 um2)
W_MIN = 1e-4            # mm (0.1 um): mean width 2 A / P of a ring
P_MIN = 1e-8            # mm2 (0.01 um2)
GUARD_D = 5e-5          # mm (50 nm)
STATS = dict(rings=0, longest_um=0.0, parts=0)


def _keep_ring(r):
    p = Polygon(r)
    a, per = abs(p.area), r.length
    return a >= A_MIN and 2 * a / max(per, 1e-30) >= W_MIN, per


def clean(g):
    """g without degenerate interior rings and zero-area parts (Polygon / MultiPolygon / empty; other types returned as they are)."""
    if g is None or g.is_empty or g.geom_type not in ('Polygon', 'MultiPolygon'):
        return g
    out, changed = [], False
    for p in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
        if p.area < P_MIN:
            STATS['parts'] += 1
            changed = True
            continue
        keep = []
        for r in p.interiors:
            ok, per = _keep_ring(r)
            if ok:
                keep.append(r)
            else:
                STATS['rings'] += 1
                STATS['longest_um'] = max(STATS['longest_um'], per * 1e3 / 2)
                changed = True
        out.append(Polygon(p.exterior, keep) if len(keep) != len(p.interiors) else p)
    if not changed:
        return g
    if not out:
        return Polygon()
    r = out[0] if len(out) == 1 and g.geom_type == 'Polygon' else MultiPolygon(out)
    return r if r.is_valid else r.buffer(0)


def install(GV, JN, log=print):
    """podium_flush / junction16.narrow return cleaned polygons (idempotent)."""
    if not getattr(GV.podium_flush, '_ring_clean', False):
        pf0 = GV.podium_flush

        def podium_flush(*a, **kw):
            pod, fill, gnd = pf0(*a, **kw)
            return clean(pod), clean(fill), clean(gnd)
        podium_flush._ring_clean = True
        GV.podium_flush = podium_flush
    if JN is not None and not getattr(JN.narrow, '_ring_clean', False):
        nw0 = JN.narrow

        def narrow(*a, **kw):
            out = nw0(*a, **kw)
            for k in ('cap_OUT', 'cap_IN', 'pod', 'gnd_full'):
                if k in out:
                    out[k] = clean(out[k])
            return out
        narrow._ring_clean = True
        JN.narrow = narrow
    log(f'[ring_clean] degenerate interior rings (area < {A_MIN * 1e6:g} um2 or width < {W_MIN * 1e3:g} um) and parts < {P_MIN * 1e6:g} um2 '
        f'dropped from the flush pedestal / fill / ground and the junction-narrowed tops; coincident-panel guard {GUARD_D * 1e6:.0f} nm')


def guard(jm):
    """(n_pairs, worst) of coincident opposite panels in jm.tris; raises RuntimeError if any."""
    T = np.asarray(jm.tris, float).reshape(-1, 3, 3)
    cen = T.mean(1)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    pr = cKDTree(cen).query_pairs(GUARD_D, output_type='ndarray')
    bad = pr[np.einsum('ij,ij->i', n[pr[:, 0]], n[pr[:, 1]]) < -0.99] if len(pr) else pr
    if len(bad):
        at = [tuple(np.round(cen[i] * 1e3, 2)) for i in bad[:6, 0]]
        raise RuntimeError(f'ring_clean.guard: {len(bad)} coincident opposite panel pair(s) in the loop mesh (N {len(T)}), at um {at}')
    return 0


def install_guard(AD, log=print):
    if getattr(AD.build_jm, '_ring_guard', False):
        return
    bj0 = AD.build_jm

    def build_jm(*a, **kw):
        s0 = dict(STATS)
        jm = bj0(*a, **kw)
        guard(jm)
        dr, dp = STATS['rings'] - s0['rings'], STATS['parts'] - s0['parts']
        if dr or dp:
            log(f'    [ring_clean] {dr} degenerate ring(s) (longest so far {STATS["longest_um"]:.3f} um), {dp} zero-area part(s) dropped; '
                f'mesh N {len(np.asarray(jm.tris).reshape(-1, 9))}: no coincident panels')
        return jm
    build_jm._ring_guard = True
    AD.build_jm = build_jm
