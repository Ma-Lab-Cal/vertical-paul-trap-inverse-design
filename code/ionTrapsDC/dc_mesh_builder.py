"""
dc_mesh_builder.py -- fundamental-cell meshes for the DC C4-sector BEM
(work package P2).  Units: mm.  Consumes the `dc_geometry/` package written
by P1a and emits `dc_bem_engine.PanelMesh` objects plus a metadata dict.

THE FUNDAMENTAL CELL.  `dc_bem_engine.C4BEM` meshes ONE fundamental cell of
the C4 action and reconstructs the other three by rotation, so the cell must
satisfy  Gamma = U_q R^q Gamma_0  with no overlap.  The natural choice here
is *per C4 orbit of islands*, not a literal geometric wedge:

    orbit                       fundamental piece            label
    SUB (C4 invariant)          SUB clipped to the wedge      'SUB'
    E01,E04,E07,E10 outer pads  the WHOLE island E01          'E01'
    E02,E05,E08,E11 inner pads  the WHOLE island E02          'E02'
    E03,E06,E09,E12 pillars     the WHOLE island E03          'E03'

Only the substrate needs clipping (its orbit has size 1); the eight pads sit
entirely inside the -45..+45 deg wedge already, and the pillar/blade -- whose
axis lies ON the +45 deg cut -- is shipped WHOLE, straddling the seam.  Its
four rotations are exactly the four pillars, so nothing is double covered and
nothing is missed.  The four pieces have total in-plane area 0.250000 mm^2
and their four rotations tile the 1x1 mm plane exactly (checked at import
time by `check_tiling`).  Drive bookkeeping is therefore uniform: copy q of
the panels labelled `rep` is the physical island `ISLAND_OF[rep][q]`, e.g.
`solve_electrode(mesh, 'E01', copy_q=1)` energises island E04 = outerPad1.

THE PLANE IS GAPLESS.  Neighbouring islands share their boundary; each
polygon is meshed independently, so the shared edges carry two independent
non-conforming panel rows.  That is exactly the COMSOL situation (§4 of
dc_geometry/EXTRACTION_NOTES.md) and is handled by collocation + the
analytic near-field corrections.  No artificial dielectric gap is inserted.

CONFIGURATIONS
  build_replica    -- flatModel as printed: plane sheets + the extracted
                      216-triangle pillar tower (closed, includes its bottom
                      cap, so the tower's footprint is a HOLE in the plane
                      sheet), optionally midpoint-subdivided.
  build_production -- the same plane layout with the optimised RF blade
                      (dc_geometry/blade_mesh.npz, built centred on theta=0)
                      rotated by +45 deg onto the pillar diagonal: the old
                      tower-foot hole is filled back in with island metal and
                      the blade's own foot polygon (all four C4 copies of it)
                      is boolean-subtracted from every plane island it
                      overlaps.  The blade is grounded and keeps the pillar
                      island's name 'E03' so drive bookkeeping is unchanged.

Run as a script for a self-test + preview figures:
    python dc_mesh_builder.py [h] [h_bnd]
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from dc_bem_engine import PanelMesh, mesh_polygon, subdivide

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, 'dc_geometry')
FIGDIR = os.path.join(HERE, 'figures')

Z_PLANE = 0.030                      # mm, the chip plane
REPS = ['SUB', 'E01', 'E02', 'E03']  # C4 orbit representatives = mesh labels
# physical island reached by rotating the representative q times
ISLAND_OF = {'SUB': ['SUB'] * 4,
             'E01': ['E01', 'E04', 'E07', 'E10'],
             'E02': ['E02', 'E05', 'E08', 'E11'],
             'E03': ['E03', 'E06', 'E09', 'E12']}
# COMSOL named selection of each physical island (from layout.json)
SELECTION = {'SUB': 'Substrate',
             'E01': 'outerPad4', 'E04': 'outerPad1',
             'E07': 'outerPad2', 'E10': 'outerPad3',
             'E02': 'innerPad4', 'E05': 'innerPad1',
             'E08': 'innerPad2', 'E11': 'innerPad3',
             'E03': 'electrode4', 'E06': 'electrode1',
             'E09': 'electrode2', 'E12': 'electrode3'}
SLIVER_AREA = 1e-8                   # mm^2, panels below this are dropped


# ==========================================================================
# geometry loading
# ==========================================================================
def _clean(poly, min_hole: float = 1e-12):
    """buffer(0) + drop numerically-degenerate holes left by the clipper."""
    from shapely.geometry import MultiPolygon, Polygon
    g = poly.buffer(0)
    out = []
    for sub in (g.geoms if isinstance(g, MultiPolygon) else [g]):
        holes = [r for r in sub.interiors if Polygon(r).area > min_hole]
        out.append(Polygon(sub.exterior, holes))
    return out[0] if len(out) == 1 else MultiPolygon(out)


def load_geometry() -> Dict:
    """The P1a package: fundamental in-plane polygons, tower mesh, blade."""
    from shapely import wkt as _wkt
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    pz = np.load(os.path.join(GEO, 'layout_polygons.npz'), allow_pickle=True)
    key = {(str(i), str(k), int(q)): _wkt.loads(str(w)) for i, k, q, w
           in zip(pz['island'], pz['kind'], pz['sector_q'], pz['wkt'])}
    full = {nm: _clean(key[(nm, 'full', -1)]) for nm in SELECTION}

    mz = np.load(os.path.join(GEO, 'pillar_mesh.npz'), allow_pickle=True)
    tower = mz['verts'][mz['tris']][mz['is_tower']]           # (216,3,3)
    cap = mz['tri_face_id'][mz['is_tower']] == 43             # bottom cap
    foot = _clean(unary_union([Polygon(t[:, :2]) for t in tower[cap]]))

    return dict(
        z_plane=float(np.asarray(pz['z_plane_mm']).ravel()[0]),
        # the four fundamental in-plane pieces
        plane={'SUB': _clean(key[('SUB', 'clip_inplace', 0)]),
               'E01': full['E01'], 'E02': full['E02'], 'E03': full['E03']},
        full=full,
        tower=tower, tower_foot=foot,
        sector=_wkt.loads(str(np.asarray(pz['sector_wkt']).ravel()[0])))


def check_tiling(geo: Optional[Dict] = None, tol: float = 1e-9) -> Dict:
    """The four fundamental pieces must be disjoint, total 0.25 mm^2, and
    their four rotations must tile the 1x1 mm plane."""
    from shapely.affinity import rotate
    from shapely.geometry import box
    from shapely.ops import unary_union
    geo = geo or load_geometry()
    P = [geo['plane'][r] for r in REPS]
    ov = max([P[a].intersection(P[b]).area for a in range(4)
              for b in range(a + 1, 4)])
    cell = unary_union(P)
    tiled = unary_union([rotate(cell, 90 * q, origin=(0, 0)) for q in range(4)])
    rep = dict(overlap_mm2=float(ov), cell_area_mm2=float(cell.area),
               tiled_area_mm2=float(tiled.area),
               tiled_symdiff_mm2=float(
                   tiled.symmetric_difference(box(-.5, -.5, .5, .5)).area))
    bad = (ov > tol or abs(cell.area - 0.25) > tol
           or rep['tiled_symdiff_mm2'] > 1e-6)
    if bad:
        raise AssertionError(f'fundamental cell does not tile: {rep}')
    return rep


# ==========================================================================
# assembly helper
# ==========================================================================
class _Builder:
    """Accumulates named parts and turns them into a PanelMesh + metadata."""

    def __init__(self, verbose: int = 1):
        self.parts: List[Tuple[str, str, np.ndarray]] = []
        self.notes: List[str] = []
        self.verbose = int(verbose)

    def add(self, part: str, electrode: str, tris, poly_area=None):
        t = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
        a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0],
                                          t[:, 2] - t[:, 0]), axis=1)
        n_bad = int((a < SLIVER_AREA).sum())
        if n_bad:
            self.notes.append(f'{part}: dropped {n_bad} sliver panels '
                              f'< {SLIVER_AREA:g} mm^2')
            t, a = t[a >= SLIVER_AREA], a[a >= SLIVER_AREA]
        self.parts.append((part, electrode, t))
        if self.verbose:
            extra = ('' if poly_area is None else
                     f', polygon {poly_area:.6f} mm^2')
            print(f'  [mesh] {part:<14s} -> {len(t):5d} panels, '
                  f'{a.sum():.6f} mm^2{extra}'
                  + (f'  ({n_bad} slivers dropped)' if n_bad else ''))
        return len(t)

    def finish(self, meta: Dict) -> Tuple[PanelMesh, Dict]:
        mesh = PanelMesh.concat([PanelMesh(t, None, [e])
                                 for _, e, t in self.parts])
        # keep the label order canonical (SUB, E01, E02, E03)
        order = [n for n in REPS if n in mesh.names]
        lab = np.array([order.index(mesh.names[e]) for e in mesh.electrode])
        mesh = PanelMesh(mesh.tris, lab, order)
        ar = mesh.areas.numpy()
        pmeta, i0 = [], 0
        for part, e, t in self.parts:
            a = ar[i0:i0 + len(t)]
            pmeta.append(dict(part=part, electrode=e, n_panels=int(len(t)),
                              area_mm2=float(a.sum()),
                              min_panel_area_mm2=float(a.min()),
                              max_panel_area_mm2=float(a.max())))
            i0 += len(t)
        meta = dict(meta)
        meta.update(
            n_panels=int(mesh.N), n_panels_all_copies=int(4 * mesh.N),
            area_mm2=float(ar.sum()), min_panel_area_mm2=float(ar.min()),
            max_panel_area_mm2=float(ar.max()),
            median_panel_edge_mm=float(np.median(
                mesh.diameters.numpy())),
            parts=pmeta,
            electrodes={n: dict(
                n_panels=int((mesh.electrode == i).sum()),
                area_mm2=float(ar[mesh.electrode == i].sum()),
                islands=ISLAND_OF[n],
                comsol_selection=[SELECTION[k] for k in ISLAND_OF[n]])
                for i, n in enumerate(mesh.names)},
            island_map={isl: [rep, q] for rep, lst in ISLAND_OF.items()
                        for q, isl in enumerate(lst)},
            notes=self.notes)
        if self.verbose:
            print(f'  [mesh] TOTAL {mesh.N} fundamental panels '
                  f'({4 * mesh.N} over all copies), {ar.sum():.6f} mm^2')
            for s in self.notes:
                print(f'  [mesh] NOTE {s}')
        return mesh, meta


def _plane_part(b: _Builder, name: str, poly, h, h_bnd, z, tag=None):
    t = mesh_polygon(poly, h, z=z, h_bnd=h_bnd, min_area=SLIVER_AREA)
    if len(t) == 0:
        raise RuntimeError(f'polygon {name} produced no panels at h={h}')
    b.add(tag or f'{name}_plane', name, t, poly_area=poly.area)


# ==========================================================================
# A. replica configuration (flatModel as printed)
# ==========================================================================
def build_replica(h: float = 0.020, h_bnd: Optional[float] = None,
                  tower_subdiv: int = 1, verbose: int = 1,
                  geo: Optional[Dict] = None) -> Tuple[PanelMesh, Dict]:
    """Fundamental-cell mesh of `flatModel.mph`.

    h            target in-plane edge length (mm)
    h_bnd        boundary sampling length (default h/2.5)
    tower_subdiv midpoint-subdivision levels applied to the extracted
                 216-triangle pillar tower (x4 panels per level).  The COMSOL
                 tower mesh is coarse and the tower is the conductor nearest
                 the ion, so >= 1 is recommended.
    """
    geo = geo or load_geometry()
    h_bnd = float(h_bnd if h_bnd is not None else h / 2.5)
    z = geo['z_plane']
    b = _Builder(verbose)
    if verbose:
        print(f'[replica] h={h} mm, h_bnd={h_bnd:.4f} mm, '
              f'tower_subdiv={tower_subdiv}')
    for nm in REPS:
        poly = geo['plane'][nm]
        if nm == 'E03':
            # the extracted tower is CLOSED (it carries its own bottom cap at
            # z=0.03), so the plane sheet must leave that footprint open
            poly = _clean(poly.difference(geo['tower_foot']))
        _plane_part(b, nm, poly, h, h_bnd, z)
    tw = torch.as_tensor(geo['tower'], dtype=torch.float64)
    b.add('E03_tower', 'E03', subdivide(tw, int(tower_subdiv)).numpy())
    meta = dict(config='replica', h=float(h), h_bnd=h_bnd,
                tower_subdiv=int(tower_subdiv), z_plane_mm=z,
                tower_source='dc_geometry/pillar_mesh.npz (216 closed tris)',
                tiling=check_tiling(geo))
    return b.finish(meta)


# ==========================================================================
# B. production configuration (optimised RF blade replaces the pillar)
# ==========================================================================
def _rot2(xy, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.asarray(xy) @ np.array([[c, s], [-s, c]])


def build_production(h: float = 0.020, h_bnd: Optional[float] = None,
                     blade_npz: Optional[str] = None, blade_deg: float = 45.0,
                     verbose: int = 1, geo: Optional[Dict] = None
                     ) -> Tuple[PanelMesh, Dict]:
    """Fundamental-cell mesh of the DC plane + the optimised RF blade.

    The blade of `blade_npz` is built centred on the +x axis (theta = 0); it
    is rotated by `blade_deg` (= +45 deg) onto the diagonal where the printed
    pillar it replaces used to sit.  Steps:
      (i)   the pillar island's coplanar trace gets its old tower-foot hole
            filled back in with island metal (the layout.json `full` polygon
            already is trace + bottom cap, i.e. the filled shape);
      (ii)  the C4 orbit of the ROTATED blade-foot polygon is boolean-
            subtracted from every plane island it overlaps (the foot straddles
            the +45 deg seam, so copies q=0 and q=3 both bite into the
            fundamental cell) -- per-island areas are reported in the metadata;
      (iii) the whole rotated blade is added, grounded, labelled 'E03' (the
            pillar island's name) so drive bookkeeping stays uniform.
    """
    from shapely.geometry import Polygon
    from shapely.affinity import rotate
    from shapely.ops import unary_union
    geo = geo or load_geometry()
    h_bnd = float(h_bnd if h_bnd is not None else h / 2.5)
    z = geo['z_plane']
    blade_npz = blade_npz or os.path.join(GEO, 'blade_mesh.npz')
    bz = np.load(blade_npz, allow_pickle=True)
    btris = np.array(bz['tris'], dtype=float)
    btris[:, :, :2] = _rot2(btris[:, :, :2].reshape(-1, 2),
                            blade_deg).reshape(-1, 3, 2)
    foot0 = _clean(Polygon(_rot2(np.asarray(bz['foot_xy'], float), blade_deg)))
    # all four C4 copies of the foot: the fundamental cell is bitten by more
    # than one of them because the blade straddles the +45 deg seam
    foot_all = unary_union([rotate(foot0, 90 * q, origin=(0, 0))
                            for q in range(4)])
    bmeta = json.loads(str(np.asarray(bz['meta_json']).ravel()[0]))

    if verbose:
        print(f'[production] h={h} mm, h_bnd={h_bnd:.4f} mm, blade '
              f'{os.path.basename(blade_npz)} ({len(btris)} panels) rotated '
              f'{blade_deg:+.1f} deg; foot {foot0.area:.6f} mm^2')

    b = _Builder(verbose)
    removed, kept = {}, {}
    for nm in REPS:
        poly = _clean(geo['plane'][nm].difference(foot_all))   # (i)+(ii)
        removed[nm] = float(geo['plane'][nm].area - poly.area)
        kept[nm] = float(poly.area)
        _plane_part(b, nm, poly, h, h_bnd, z)
    b.add('E03_blade', 'E03', btris)

    # per physical island: how much metal the blade footprint takes
    isl_removed = {isl: float(geo['full'][isl].intersection(foot_all).area)
                   for isl in SELECTION}
    if verbose:
        print('  [mesh] blade foot removes in-plane metal:')
        for isl, a in sorted(isl_removed.items(), key=lambda kv: -kv[1]):
            if a > 1e-12:
                print(f'         {isl} ({SELECTION[isl]:<10s}) '
                      f'{a:.6f} mm^2 of {geo["full"][isl].area:.6f}'
                      f'  ({100*a/geo["full"][isl].area:.2f} %)')
        print(f'         total {sum(isl_removed.values()):.6f} mm^2 '
              f'(= 4 x foot {4*foot0.area:.6f})')
    meta = dict(config='production', h=float(h), h_bnd=h_bnd,
                z_plane_mm=z, blade_npz=os.path.abspath(blade_npz),
                blade_rotation_deg=float(blade_deg), blade_meta=bmeta,
                blade_n_panels=int(len(btris)),
                blade_foot_area_mm2=float(foot0.area),
                blade_foot_orbit_area_mm2=float(foot_all.area),
                plane_area_removed_by_blade_mm2=removed,
                plane_area_kept_mm2=kept,
                island_area_removed_by_blade_mm2=isl_removed,
                tower_foot_hole_filled=True,
                tiling=check_tiling(geo))
    return b.finish(meta)


# ==========================================================================
# preview figures
# ==========================================================================
_COL = {'SUB': '#c8c8c8', 'E01': '#1f77b4', 'E02': '#d62728', 'E03': '#2ca02c'}


def preview(mesh: PanelMesh, path: str, title: str = '',
            meta: Optional[Dict] = None) -> str:
    """Top view of all four C4 copies + 3-D view of the fundamental cell."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig = plt.figure(figsize=(12.4, 5.6))
    ax = fig.add_subplot(1, 2, 1)
    for q in range(4):
        T = mesh.rotated(q).numpy()
        for i, nm in enumerate(mesh.names):
            m = mesh.electrode == i
            if not m.any():
                continue
            c = _COL.get(nm, f'C{i}')
            ax.add_collection(PolyCollection(
                T[m][:, :, :2], facecolors=c, edgecolors='k',
                linewidths=0.12, alpha=1.0 if q == 0 else 0.42,
                label=(f'{nm} -> {"/".join(ISLAND_OF[nm])}' if q == 0 else None)))
    ax.plot([0, .5, 0, .5], [0, .5, 0, -.5], 'k--', lw=.8)
    ax.plot([-.5, .5, .5, -.5, -.5], [-.5, -.5, .5, .5, -.5], 'k-', lw=1.0)
    ax.set_xlim(-.53, .53)
    ax.set_ylim(-.53, .53)
    ax.set_aspect('equal')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    ax.set_title('top view: fundamental cell (solid) + its 3 C4 images')
    ax.legend(loc='upper left', fontsize=7, framealpha=.9)

    ax3 = fig.add_subplot(1, 2, 2, projection='3d')
    T = mesh.tris.numpy()
    for i, nm in enumerate(mesh.names):
        m = mesh.electrode == i
        if not m.any():
            continue
        ax3.add_collection3d(Poly3DCollection(
            T[m], facecolors=_COL.get(nm, f'C{i}'), edgecolors='k',
            linewidths=0.1, alpha=.95))
    ax3.set_xlim(-.1, .55)
    ax3.set_ylim(-.55, .55)
    ax3.set_zlim(0, .45)
    ax3.set_box_aspect((0.65, 1.1, 0.45))
    ax3.set_xlabel('x (mm)')
    ax3.set_ylabel('y (mm)')
    ax3.set_zlabel('z (mm)')
    ax3.view_init(elev=26, azim=-58)
    sub = '' if meta is None else (
        f"\nN = {meta['n_panels']} fundamental panels "
        f"({meta['n_panels_all_copies']} total), "
        f"area {meta['area_mm2']:.4f} mm$^2$, h = {meta['h']} mm")
    ax3.set_title('fundamental cell (3-D)')
    fig.suptitle(title + sub, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ==========================================================================
# self-test
# ==========================================================================
def main(argv=None):
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    h = float(a[0]) if a else 0.020
    hb = float(a[1]) if len(a) > 1 else None
    geo = load_geometry()
    print('tiling check:', json.dumps(check_tiling(geo), indent=None))
    mr, metar = build_replica(h, hb, tower_subdiv=1, geo=geo)
    print(preview(mr, os.path.join(FIGDIR, 'mesh_replica.png'),
                  'DC BEM replica configuration (flatModel, printed pillar)',
                  metar))
    mp, metap = build_production(h, hb, geo=geo)
    print(preview(mp, os.path.join(FIGDIR, 'mesh_production.png'),
                  'DC BEM production configuration (optimised RF blade)',
                  metap))
    print(json.dumps({k: dict(n_panels=v['n_panels'], area_mm2=v['area_mm2'],
                              parts={p['part']: p['n_panels']
                                     for p in v['parts']})
                      for k, v in (('replica', metar),
                                   ('production', metap))}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
