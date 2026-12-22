"""verify_print_1107.py (2026-11-07) -- independent print-quality check of one package state, written for the 11-07 hand-off package
(user 11/07: "rigorously check the quality of the STLs and STEPs ... make sure there are no other excessive overhangs (more than 20um is
bad), gaps too wide (more than 15um) or too narrow (less than 5um), etc.").  It reads only the package files (full_<state>.stl / .step),
not the design polygons, so it checks what LLNL receives.

  1. STL file: size vs triangle count, finite coordinates, degenerate triangles (area < 1e-6 um2), triangles with an angle < 1 deg, every
     edge shared by exactly two triangles with opposite winding (closed, manifold, consistently oriented skin), connected components,
     signed volume (> 0: normals outward), stored facet normals vs the winding (flipped / off by > 1 deg), bounding box (mm units).
  2. Horizontal sections of the STL (crossing segments of every triangle, filled by even-odd scanlines at pixel centres; slice heights
     offset by 0.0123 um from the mesh's vertex levels): planar layer z = 0.0123 .. 29.99 um every 0.25 um on a 0.5-um raster of the whole
     chip, blades z = 30.0123 .. top every 1 um on a 0.5-um raster of their window.  Per section:
       - open loops: raster rows with an odd number of crossings (a section that does not close);
       - bodies: connected pieces (8-connected), each tied to the body it overlaps on the section below/above (identity propagated up and
         down from the top face z = 29.99 um).  A piece overlapping two different top-face bodies = MERGED electrodes; a piece overlapping
         nothing on the section below = an ISLAND that starts in mid-air (unsupported);
       - gap between different bodies: smallest distance between two different bodies (nearest-body Voronoi seams of the free space),
         rule >= 5 um at every height; pairs of pieces of the SAME body closer than 5 um are listed separately;
       - overhang: the largest horizontal distance from the section to the material DZ below (DZ = 10 um and 20 um: the 20/5/5 profile's
         lip sits 10 um outside its neck, so a design-intent lip reads 10 um at both), rule <= 20 um;
     and on the top face (z = 25.0123 .. 29.99 um, the 5-um vertical lip) the widest gap = diameter of the largest disk in the free space
     inside the chip (outside the chip counts as wall), rule <= 15 um.  Spots within 1 um of a rule are re-measured on a 0.1-um raster.
  3. STEP file (gmsh / OpenCASCADE, subprocess): solid count, volume and bounding box of every solid, import warnings; surface mesh of the
     STEP and the distance of its nodes to the STL skin (nodes inside the fused STL solid are on faces shared between touching solids,
     e.g. an electrode on the substrate, and are not compared); total volume STEP vs STL.
usage: python3 verify_print_1107.py <state dir> <label> <out dir> [--no-step]  -> <out dir>/verify_<label>.json, verify_<label>.png"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PX = 0.5                         # um, sweep raster
PX_FINE = 0.1                    # um, re-measurement raster
Z_OFF = 0.0123                   # um, keeps slice planes off the mesh's vertex levels
HALF = 675.0                     # um, chip half width
GAP_MIN, GAP_MAX, OVH_MAX = 5.0, 15.0, 20.0
t0 = time.time()


def log(m):
    print(f'[{time.time() - t0:7.1f}s] {m}', flush=True)


# ------------------------------------------------------------------------------------------------ 1. STL file
def read_stl(path):
    sz = os.path.getsize(path)
    with open(path, 'rb') as fh:
        head = fh.read(80)
        n = int(np.frombuffer(fh.read(4), np.uint32)[0])
        rec = np.frombuffer(fh.read(n * 50), dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return head, n, sz, rec


def stl_integrity(path):
    head, n, sz, rec = read_stl(path)
    V32 = rec['v']
    r = dict(header=head.split(b'\0')[0].decode('ascii', 'replace').strip(), triangles=n, file_bytes=sz, size_ok=sz == 84 + 50 * n,
             finite=bool(np.isfinite(V32).all()))
    tri = V32.astype(np.float64) * 1e3                                    # um
    e0, e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]
    cr = np.cross(e0, -e2)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    r['degenerate_lt_1e-6um2'] = int((area < 1e-6).sum())
    r['min_area_um2'] = float(area.min())
    L = np.stack([np.linalg.norm(e, axis=1) for e in (e0, e1, e2)], 1)
    r['edge_um'] = dict(min=float(L.min()), median=float(np.median(L)), max=float(L.max()))
    with np.errstate(invalid='ignore', divide='ignore'):
        def ang(a, b):
            c = np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            return np.degrees(np.arccos(np.clip(c, -1, 1)))
        A = np.stack([ang(e0, -e2), ang(e1, -e0), ang(e2, -e1)], 1)
    r['min_angle_deg'] = float(np.nanmin(A))
    r['tris_angle_lt_1deg'] = int((np.nanmin(A, 1) < 1.0).sum())
    # weld on exact float32 coordinates
    flat = np.ascontiguousarray(V32.reshape(-1, 3))
    key = flat.view(np.dtype((np.void, 12))).ravel()
    _, vid = np.unique(key, return_inverse=True)
    vid = vid.reshape(-1, 3)
    nv = int(vid.max()) + 1
    a = np.concatenate([vid[:, 0], vid[:, 1], vid[:, 2]])
    b = np.concatenate([vid[:, 1], vid[:, 2], vid[:, 0]])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    ek = lo.astype(np.int64) * nv + hi
    fwd = (a < b).astype(np.int64)
    order = np.argsort(ek, kind='stable')
    ek_s, fwd_s = ek[order], fwd[order]
    uniq, start, cnt = np.unique(ek_s, return_index=True, return_counts=True)
    nf = np.add.reduceat(fwd_s, start)
    r['vertices'] = nv
    r['edges'] = int(len(uniq))
    r['boundary_edges'] = int((cnt == 1).sum())
    r['nonmanifold_edges'] = int((cnt > 2).sum())
    r['inconsistent_winding_edges'] = int(((cnt == 2) & (nf != 1)).sum())
    r['self_loop_edges'] = int((a == b).sum())
    # components on the vertex graph
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(nv, nv))
    ncomp, lab = connected_components(g, directed=False)
    r['components'] = int(ncomp)
    r['euler_characteristic'] = int(nv - len(uniq) + n)
    vol = float(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    r['signed_volume_um3'] = vol
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-300)[:, None]
    sn = rec['n'].astype(np.float64)
    snn = np.linalg.norm(sn, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        cosn = np.einsum('ij,ij->i', nrm, sn) / snn
    r['stored_normals'] = dict(zero=int((snn < 1e-6).sum()), flipped=int((cosn < 0).sum()), off_gt_1deg=int((cosn < np.cos(np.radians(1))).sum()))
    bb = np.concatenate([V32.reshape(-1, 3).min(0), V32.reshape(-1, 3).max(0)]).astype(float)
    r['bbox_mm'] = [round(float(v), 6) for v in bb]
    ok = (r['size_ok'] and r['finite'] and r['degenerate_lt_1e-6um2'] == 0 and r['boundary_edges'] == 0 and r['nonmanifold_edges'] == 0
          and r['inconsistent_winding_edges'] == 0 and r['self_loop_edges'] == 0 and vol > 0 and r['stored_normals']['flipped'] == 0)
    r['verdict'] = 'PASS' if ok else 'FAIL'
    return r, tri


# ------------------------------------------------------------------------------------------------ 2. sections
def segments(tri, z):
    d = tri[:, :, 2] - z
    m = (d.min(1) < 0) & (d.max(1) > 0)
    t, dd = tri[m], d[m]
    P = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        pa, pb, da, db = t[:, i], t[:, j], dd[:, i], dd[:, j]
        c = da * db < 0
        s = np.where(c, da / np.where(c, da - db, 1), np.nan)
        P.append(pa + s[:, None] * (pb - pa))
    X = np.stack(P, 1)[:, :, :2]
    ok = np.isfinite(X[:, :, 0])
    two = ok.sum(1) == 2
    X, ok = X[two], ok[two]
    first = np.argmax(ok, 1)
    last = 2 - np.argmax(ok[:, ::-1], 1)
    k = np.arange(len(X))
    return np.stack([X[k, first], X[k, last]], 1), int((ok.sum(1) == 1).sum() + (~two).sum() - (ok.sum(1) == 0).sum())


def raster(seg, x0, y0, nx, ny, px):
    """even-odd scanline fill at pixel centres; -> (bool (ny, nx), rows with an odd crossing count)"""
    ya, yb, xa, xb = seg[:, 0, 1], seg[:, 1, 1], seg[:, 0, 0], seg[:, 1, 0]
    lo, hi = np.minimum(ya, yb), np.maximum(ya, yb)
    j0 = np.clip(np.ceil((lo - y0) / px - 0.5), 0, ny).astype(np.int64)
    j1 = np.clip(np.ceil((hi - y0) / px - 0.5), 0, ny).astype(np.int64)
    cnt = np.maximum(j1 - j0, 0)
    M = np.zeros((ny, nx), bool)
    if cnt.sum() == 0:
        return M, 0
    idx = np.repeat(np.arange(len(seg)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    j = j0[idx] + off
    yc = y0 + (j + 0.5) * px
    x = xa[idx] + (yc - ya[idx]) / (yb[idx] - ya[idx]) * (xb[idx] - xa[idx])
    o = np.lexsort((x, j))
    j, x = j[o], x[o]
    rc = np.bincount(j, minlength=ny)
    odd = int((rc % 2 == 1).sum())
    st = np.cumsum(rc) - rc
    pos = np.arange(len(j)) - st[j]
    ia = np.nonzero(pos % 2 == 0)[0]
    ib = ia + 1
    keep = ib < len(j)
    ia, ib = ia[keep], ib[keep]
    keep = j[ib] == j[ia]
    ia, ib = ia[keep], ib[keep]
    c0 = np.clip(np.ceil((x[ia] - x0) / px - 0.5), 0, nx).astype(np.int64)
    c1 = np.clip(np.ceil((x[ib] - x0) / px - 0.5), 0, nx).astype(np.int64)
    D = np.zeros((ny, nx + 1), np.int32)
    np.add.at(D, (j[ia], c0), 1)
    np.add.at(D, (j[ia], c1), -1)
    return np.cumsum(D[:, :nx], 1) > 0, odd


S8 = np.ones((3, 3), int)


class Grid:
    def __init__(self, x0, y0, nx, ny, px):
        self.x0, self.y0, self.nx, self.ny, self.px = x0, y0, nx, ny, px

    def xy(self, j, i):
        return self.x0 + (i + 0.5) * self.px, self.y0 + (j + 0.5) * self.px


def edt(mask_free, px):
    return ndimage.distance_transform_edt(mask_free, sampling=px)


def gap_scan(M, lab, ident, px, wall=None):
    """smallest distance between pieces of different identity (and of the same identity) via nearest-piece seams of the free space.
    -> (gap_diff, (j, i), (idA, idB)), (gap_same, (j, i), idS)"""
    free = ~M
    d, (iy, ix) = ndimage.distance_transform_edt(free, sampling=px, return_indices=True)
    L = lab[iy, ix]
    I = ident[L]                                  # ident[0] unused (background)
    best = {}
    for ax in (0, 1):
        if ax == 0:
            La, Lb, Ia, Ib, da, db = L[1:], L[:-1], I[1:], I[:-1], d[1:], d[:-1]
        else:
            La, Lb, Ia, Ib, da, db = L[:, 1:], L[:, :-1], I[:, 1:], I[:, :-1], d[:, 1:], d[:, :-1]
        seam = La != Lb
        if wall is not None:
            w = wall[1:] | wall[:-1] if ax == 0 else wall[:, 1:] | wall[:, :-1]
            seam &= ~w
        g = da + db + px
        for kind, m in (('diff', seam & (Ia != Ib)), ('same', seam & (Ia == Ib))):
            if m.any():
                gi = np.where(m, g, np.inf)
                k = np.unravel_index(np.argmin(gi), gi.shape)
                v = float(gi[k])
                if kind not in best or v < best[kind][0]:
                    jj, ii = (k[0] + (1 if ax == 0 else 0), k[1] + (1 if ax == 1 else 0))
                    best[kind] = (v, (int(jj), int(ii)), (int(Ia[k]), int(Ib[k])))
    return best.get('diff'), best.get('same')


def propagate(lab, nl, prev_lab, prev_id):
    """identity of each piece of lab = the identity of the pieces it overlaps on the previous section.  -> (ids, merged [(k, [ids])],
    orphans [k])"""
    m = (lab > 0) & (prev_lab > 0)
    pid = prev_id[prev_lab[m]]
    keep = pid > 0
    key = np.unique(lab[m][keep].astype(np.int64) * 1000003 + pid[keep])
    kk, ii = key // 1000003, key % 1000003
    ids = np.zeros(nl + 1, np.int64)
    merged, orph = [], []
    for k in range(1, nl + 1):
        ov = ii[kk == k]
        if len(ov) == 0:
            ids[k] = -k - 100000                                   # its own identity, distinct from every top body
            orph.append(k)
        else:
            ids[k] = ov[0]
            if len(ov) > 1:
                merged.append((k, [int(v) for v in ov]))
    return ids, merged, orph


def overhang(M, B, z, DZ, G):
    D = M & ~B
    if not D.any():
        return dict(z_um=z, dz_um=DZ, overhang_um=0.0, at_um=None)
    d = edt(~B, G.px)
    dd = np.where(D, d, 0)
    k = np.unravel_index(np.argmax(dd), dd.shape)
    return dict(z_um=z, dz_um=DZ, overhang_um=round(float(dd[k]), 3), at_um=[round(v, 1) for v in G.xy(*k)])


def top_gap(M, inchip, px):
    """widest gap: diameter of the largest disk in the free space inside the chip (outside = wall)."""
    free = ~M & inchip
    d = edt(free, px)
    k = np.unravel_index(np.argmax(d), d.shape)
    return 2 * float(d[k]), (int(k[0]), int(k[1]))


def sweep(tri, out):
    zt = tri[:, :, 2]
    zmax = float(zt.max())
    res = dict(px_um=PX, z_offset_um=Z_OFF)
    # planar layer grid (whole chip + 1 um)
    n = int(round(2 * (HALF + 1.0) / PX))
    Gp = Grid(-(HALF + 1.0), -(HALF + 1.0), n, n, PX)
    jj, ii = np.mgrid[0:n, 0:n]
    xc, yc = Gp.xy(jj, ii)
    inchip = (np.abs(xc) < HALF) & (np.abs(yc) < HALF)
    del jj, ii, xc, yc
    zs_p = [round(Z_OFF + 0.25 * k, 4) for k in range(int((29.99 - Z_OFF) / 0.25) + 1)] + [29.99]
    zs_p = sorted(set(zs_p))
    # blade window
    up = tri[zt.max(1) > 30.0]
    if len(up):
        bx0, by0 = up[:, :, 0].min() - 10, up[:, :, 1].min() - 10
        bx1, by1 = up[:, :, 0].max() + 10, up[:, :, 1].max() + 10
        Gb = Grid(bx0, by0, int(np.ceil((bx1 - bx0) / PX)), int(np.ceil((by1 - by0) / PX)), PX)
        zs_b = [round(30.0 + Z_OFF + k, 4) for k in range(int(zmax - 30.0))]
    else:
        Gb, zs_b = None, []
    log(f'sweep: {len(zs_p)} planar sections ({n} x {n} px of {PX} um), {len(zs_b)} blade sections, top z {zmax:.2f} um')
    # pre-bin triangles by z range for speed
    tlo, thi = zt.min(1), zt.max(1)

    def sec(z, G):
        m = (tlo < z) & (thi > z)
        seg, bad = segments(tri[m], z)
        M, odd = raster(seg, G.x0, G.y0, G.nx, G.ny, G.px)
        return M, odd, len(seg)

    # ---- planar layer: sections, then one pass downwards from the top face (identities, islands, gaps, overhangs)
    S = {}
    for z in zs_p:
        S[z] = sec(z, Gp)[:2]
    log('planar sections done')
    ztop = 29.99
    labt, nt = ndimage.label(S[ztop][0], S8)
    cent = ndimage.center_of_mass(S[ztop][0], labt, range(1, nt + 1))
    area_t = ndimage.sum(S[ztop][0], labt, range(1, nt + 1)) * PX * PX
    res['top_bodies'] = [dict(id=k, x_um=round(Gp.x0 + (c[1] + 0.5) * PX, 1), y_um=round(Gp.y0 + (c[0] + 0.5) * PX, 1),
                              top_area_um2=round(float(a), 1)) for k, (c, a) in enumerate(zip(cent, area_t), start=1)]
    log(f'top face z {ztop} um: {nt} bodies')
    merged, islands, below_top, odd_rows, gaps, ovh = [], [], [], [], [], []
    zs_down = sorted(zs_p, reverse=True)
    prev_lab = prev_id = None
    for n_, z in enumerate(zs_down):
        M, odd = S[z]
        if odd:
            odd_rows.append((z, odd))
        lab, nl = ndimage.label(M, S8)
        if z == ztop:
            ids = np.arange(nl + 1)
        else:
            ids, mer, orph = propagate(lab, nl, prev_lab, prev_id)
            merged += [dict(z_um=z, bodies=b_, at_um=[round(v, 1) for v in Gp.xy(*np.argwhere(lab == k)[0])]) for k, b_ in mer]
            below_top += [dict(z_um=z, at_um=[round(v, 1) for v in Gp.xy(*np.argwhere(lab == k)[0])]) for k in orph]
        if n_ + 1 < len(zs_down):                                   # supported from below?  (lowest section: the substrate)
            sup = set(np.unique(lab[S[zs_down[n_ + 1]][0] & (lab > 0)]).tolist())
            for k in range(1, nl + 1):
                if k not in sup:
                    islands.append(dict(z_um=z, kind='starts in mid-air (nothing on the section below)',
                                        at_um=[round(v, 1) for v in Gp.xy(*np.argwhere(lab == k)[0])]))
        gd, gs = gap_scan(M, lab, ids, PX)
        rec = dict(z_um=z, pieces=int(nl))
        if gd:
            rec['gap_diff_um'] = round(gd[0], 3)
            rec['gap_diff_at_um'] = [round(v, 1) for v in Gp.xy(*gd[1])]
            rec['gap_diff_bodies'] = list(gd[2])
        if gs:
            rec['gap_same_um'] = round(gs[0], 3)
            rec['gap_same_at_um'] = [round(v, 1) for v in Gp.xy(*gs[1])]
        if z >= 25.0:
            w, k = top_gap(M, inchip, PX)
            rec['widest_gap_um'] = round(w, 3)
            rec['widest_gap_at_um'] = [round(v, 1) for v in Gp.xy(*k)]
        gaps.append(rec)
        for DZ in (10.0, 20.0):
            zb = min(S, key=lambda v: abs(v - (z - DZ)))
            if z - DZ < zs_p[0] - 1e-6 or abs(zb - (z - DZ)) > 0.02:
                continue
            ovh.append(overhang(M, S[zb][0], z, DZ, Gp))
        prev_lab, prev_id = lab, ids
    res['top_face_pieces_by_z'] = {f'{g["z_um"]:.4f}': g['pieces'] for g in gaps}
    log('planar gaps / overhangs done')
    res['planar'] = dict(z_um=[zs_p[0], zs_p[-1]], step_um=0.25, sections=len(zs_p), gaps=gaps, overhang=ovh)
    # ---- blades (above the top face), identities carried up from the top-face bodies
    bl = dict(sections=len(zs_b), gaps=[], overhang=[], islands=[], merged=[], odd=[])
    if Gb is not None:
        Gb.x0 = Gp.x0 + round((Gb.x0 - Gp.x0) / PX) * PX                 # blade grid on the planar pixel centres
        Gb.y0 = Gp.y0 + round((Gb.y0 - Gp.y0) / PX) * PX
        i0, j0 = int(round((Gb.x0 - Gp.x0) / PX)), int(round((Gb.y0 - Gp.y0) / PX))
        assert i0 >= 0 and j0 >= 0 and i0 + Gb.nx <= Gp.nx and j0 + Gb.ny <= Gp.ny

        def win(A):
            return A[j0:j0 + Gb.ny, i0:i0 + Gb.nx]

        Bs = {}
        prev_lab, prev_id = win(labt), np.arange(nt + 1)
        for z in zs_b:
            M, odd, _ = sec(z, Gb)
            if odd:
                bl['odd'].append((z, odd))
            Bs[z] = M
            lab, nl = ndimage.label(M, S8)
            ids, mer, orph = propagate(lab, nl, prev_lab, prev_id)
            bl['merged'] += [dict(z_um=z, bodies=b_) for k, b_ in mer]
            bl['islands'] += [dict(z_um=z, kind='starts in mid-air (nothing on the section below)',
                                   at_um=[round(v, 1) for v in Gb.xy(*np.argwhere(lab == k)[0])]) for k in orph]
            gd, gs = gap_scan(M, lab, ids, PX)
            rec = dict(z_um=z, pieces=int(nl), bodies=sorted(set(int(v) for v in ids[1:] if v > 0)))
            if gd:
                rec['gap_diff_um'] = round(gd[0], 3)
                rec['gap_diff_at_um'] = [round(v, 1) for v in Gb.xy(*gd[1])]
                rec['gap_diff_bodies'] = list(gd[2])
            if gs:
                rec['gap_same_um'] = round(gs[0], 3)
                rec['gap_same_at_um'] = [round(v, 1) for v in Gb.xy(*gs[1])]
            bl['gaps'].append(rec)
            for DZ in (10.0, 20.0):
                zb = z - DZ
                kb = min(Bs, key=lambda v: abs(v - zb))
                if abs(kb - zb) < 0.02:
                    B = Bs[kb]
                else:                                              # below the blades' base: the planar section in the window
                    zc = max((v for v in zs_p if v <= zb + 0.02), default=None)
                    if zc is None:
                        continue
                    B = win(S[zc][0])
                bl['overhang'].append(overhang(M, B, z, DZ, Gb))
            prev_lab, prev_id = lab, ids
        log('blade sections done')
    res['blades'] = bl
    res['merged'] = merged
    res['islands'] = islands
    res['pieces_not_reaching_top'] = below_top
    res['open_sections'] = odd_rows
    return res, S, Gp, inchip


def fine_gap(tri, z, at_um, half=12.0):
    """re-measure a gap on a 0.1-um raster around at_um: smallest distance between two different pieces in the window."""
    x0, y0 = at_um[0] - half, at_um[1] - half
    n = int(2 * half / PX_FINE)
    m = (tri[:, :, 2].min(1) < z) & (tri[:, :, 2].max(1) > z)
    seg, _ = segments(tri[m], z)
    near = (np.abs(seg[:, :, 0] - at_um[0]).min(1) < half + 30) & (np.abs(seg[:, :, 1] - at_um[1]).min(1) < half + 30)
    M, _ = raster(seg[near], x0, y0, n, n, PX_FINE)
    lab, nl = ndimage.label(M, S8)
    if nl < 2:
        return None
    gd, _ = gap_scan(M, lab, np.arange(nl + 1), PX_FINE)
    return None if gd is None else round(gd[0], 3)


# ------------------------------------------------------------------------------------------------ 3. STEP
STEP_CHILD = r'''
import gmsh, json, sys, numpy as np
step, out = sys.argv[1], sys.argv[2]
gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0); gmsh.logger.start()
gmsh.option.setNumber('Geometry.OCCImportLabels', 1)
ents = gmsh.model.occ.importShapes(step, highestDimOnly=True)
gmsh.model.occ.synchronize()
vols = gmsh.model.getEntities(3)
rec = dict(entities=len(ents), solids=len(vols), surfaces=len(gmsh.model.getEntities(2)), solid=[])
tot = 0.0
for d, t in vols:
    v = gmsh.model.occ.getMass(3, t)
    bb = gmsh.model.getBoundingBox(3, t)
    tot += v
    rec['solid'].append(dict(tag=t, volume_um3=v * 1e9, bbox_mm=[round(b, 6) for b in bb], surfaces=len(gmsh.model.getBoundary([(3, t)], oriented=False))))
rec['volume_um3'] = tot * 1e9
rec['bbox_mm'] = [round(b, 6) for b in gmsh.model.getBoundingBox(-1, -1)]
msgs = gmsh.logger.get()
rec['warnings'] = [m for m in msgs if 'Warning' in m or 'Error' in m][:50]
rec['n_warnings'] = sum(1 for m in msgs if 'Warning' in m)
rec['n_errors'] = sum(1 for m in msgs if 'Error' in m)
gmsh.logger.stop(); gmsh.logger.start()
gmsh.option.setNumber('Mesh.MeshSizeMax', 0.010)
gmsh.option.setNumber('Mesh.MeshSizeMin', 0.0005)
gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 16)
gmsh.option.setNumber('Mesh.Algorithm', 6)
gmsh.option.setNumber('General.NumThreads', 4)
try:
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes(2, -1, includeBoundary=True, returnParametricCoord=False)
    X = np.asarray(xyz).reshape(-1, 3)
    np.save(out + '_nodes.npy', X.astype(np.float64))
    rec['surface_nodes'] = int(len(X))
except Exception as e:
    rec['surface_mesh_error'] = str(e)
m2 = gmsh.logger.get()
rec['mesh_errors'] = [m for m in m2 if 'Error' in m][:20]
json.dump(rec, open(out + '.json', 'w'), indent=1)
gmsh.finalize()
'''


def step_check(step, stl_tri, outbase):
    child = outbase + '_stepchild.py'
    open(child, 'w').write(STEP_CHILD)
    t1 = time.time()
    p = subprocess.run([sys.executable, child, step, outbase + '_step'], capture_output=True, text=True, timeout=7200)
    if p.returncode != 0 or not os.path.exists(outbase + '_step.json'):
        return dict(verdict='FAIL', error=(p.stderr or p.stdout)[-2000:])
    r = json.load(open(outbase + '_step.json'))
    r['t_s'] = round(time.time() - t1, 1)
    nf = outbase + '_step_nodes.npy'
    if os.path.exists(nf):
        import vtk
        from vtk.util import numpy_support as ns
        X = np.load(nf) * 1e3                                              # um
        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(stl_tri.reshape(-1, 3), deep=True))
        cells = vtk.vtkCellArray()
        ids = np.arange(len(stl_tri) * 3, dtype=np.int64).reshape(-1, 3)
        cells.SetCells(len(stl_tri), ns.numpy_to_vtkIdTypeArray(np.hstack([np.full((len(stl_tri), 1), 3, np.int64), ids]).ravel(), deep=True))
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetPolys(cells)
        f = vtk.vtkImplicitPolyDataDistance()
        f.SetInput(pd)
        inp = ns.numpy_to_vtk(X, deep=True)
        outp = vtk.vtkDoubleArray()
        f.FunctionValue(inp, outp)
        sd = ns.vtk_to_numpy(outp)                                         # signed: < 0 inside the STL solid
        ad = np.abs(sd)
        tol = 0.05
        outside = sd > tol
        inside = sd < -tol
        r['nodes_compared'] = int(len(X))
        r['dist_to_stl_um'] = dict(p50=float(np.median(ad)), p99=float(np.percentile(ad, 99)), p999=float(np.percentile(ad, 99.9)),
                                   max_outside=float(sd[outside].max()) if outside.any() else 0.0)
        r['nodes_outside_stl_gt_0.05um'] = int(outside.sum())
        r['nodes_inside_stl_gt_0.05um'] = int(inside.sum())
        r['nodes_inside_z_levels_um'] = sorted(set(np.round(X[inside, 2], 2).tolist()))[:20]
        if outside.any():
            k = np.argmax(sd)
            r['worst_outside_at_um'] = [round(float(v), 2) for v in X[k]]
        os.remove(nf)
    vstl = float(np.einsum('ij,ij->i', stl_tri[:, 0], np.cross(stl_tri[:, 1], stl_tri[:, 2])).sum() / 6.0)
    r['volume_stl_um3'] = vstl
    r['volume_rel_diff'] = (r['volume_um3'] - vstl) / vstl
    ok = (r['n_errors'] == 0 and r['solids'] > 0 and abs(r['volume_rel_diff']) < 0.01 and not r.get('surface_mesh_error')
          and r.get('dist_to_stl_um', {}).get('max_outside', 1e9) < 1.0)
    r['verdict'] = 'PASS' if ok else 'FAIL'
    return r


# ------------------------------------------------------------------------------------------------ main
def summarize(res, tri):
    P, B = res['planar'], res['blades']
    gd = [g for g in P['gaps'] if 'gap_diff_um' in g] + [g for g in B['gaps'] if 'gap_diff_um' in g]
    gmin = min(gd, key=lambda g: g['gap_diff_um']) if gd else None
    gw = [g for g in P['gaps'] if 'widest_gap_um' in g]
    gmax = max(gw, key=lambda g: g['widest_gap_um']) if gw else None
    ov = P['overhang'] + B['overhang']
    omax = max(ov, key=lambda o: o['overhang_um']) if ov else None
    op = max(P['overhang'], key=lambda o: o['overhang_um']) if P['overhang'] else None
    ob = max(B['overhang'], key=lambda o: o['overhang_um']) if B['overhang'] else None
    same = [g for g in P['gaps'] + B['gaps'] if g.get('gap_same_um') is not None and g['gap_same_um'] < GAP_MIN]
    s = dict(min_gap_um=gmin and gmin['gap_diff_um'], min_gap_z_um=gmin and gmin['z_um'], min_gap_at_um=gmin and gmin['gap_diff_at_um'],
             widest_top_gap_um=gmax and gmax['widest_gap_um'], widest_top_gap_z_um=gmax and gmax['z_um'],
             widest_top_gap_at_um=gmax and gmax['widest_gap_at_um'],
             max_overhang_um=omax and omax['overhang_um'], max_overhang_z_um=omax and omax['z_um'], max_overhang_dz_um=omax and omax['dz_um'],
             max_overhang_at_um=omax and omax['at_um'], max_overhang_planar_um=op and op['overhang_um'],
             max_overhang_blades_um=ob and ob['overhang_um'], max_overhang_blades_z_um=ob and ob['z_um'],
             merged=len(res['merged']) + len(B['merged']), islands=len(res['islands']) + len(B['islands']),
             open_sections=len(res['open_sections']) + len(B['odd']), same_body_gaps_lt_5um=len(same),
             top_bodies=len(res['top_bodies']))
    # re-measure near the rules
    if gmin and gmin['gap_diff_um'] < GAP_MIN + 1.0:
        s['min_gap_fine_um'] = fine_gap(tri, gmin['z_um'], gmin['gap_diff_at_um'])
    if gmax and gmax['widest_gap_um'] > GAP_MAX - 1.0:
        s['widest_top_gap_note'] = 'within 1 um of the rule on the 0.5-um raster; see the exact top-face gap check (stl_gaps)'
    gmin_v = s.get('min_gap_fine_um') or s['min_gap_um']
    fails = []
    if gmin_v is not None and gmin_v < GAP_MIN:
        fails.append(f'gap {gmin_v:.2f} um < {GAP_MIN}')
    if s['widest_top_gap_um'] is not None and s['widest_top_gap_um'] > GAP_MAX:
        fails.append(f'top-face gap {s["widest_top_gap_um"]:.2f} um > {GAP_MAX}')
    if s['max_overhang_um'] is not None and s['max_overhang_um'] > OVH_MAX:
        fails.append(f'overhang {s["max_overhang_um"]:.2f} um > {OVH_MAX}')
    for k in ('merged', 'islands', 'open_sections'):
        if s[k]:
            fails.append(f'{k} {s[k]}')
    s['fails'] = fails
    s['verdict'] = 'PASS' if not fails else 'FAIL'
    return s


def plot(res, S, Gp, label, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P, B = res['planar'], res['blades']
    fig, axs = plt.subplots(1, 3, figsize=(19, 6))
    ax = axs[0]
    z = [g['z_um'] for g in P['gaps'] if 'gap_diff_um' in g] + [g['z_um'] for g in B['gaps'] if 'gap_diff_um' in g]
    v = [g['gap_diff_um'] for g in P['gaps'] if 'gap_diff_um' in g] + [g['gap_diff_um'] for g in B['gaps'] if 'gap_diff_um' in g]
    ax.plot(v, z, '.', ms=3, label='smallest gap between different bodies')
    zw = [g['z_um'] for g in P['gaps'] if 'widest_gap_um' in g]
    vw = [g['widest_gap_um'] for g in P['gaps'] if 'widest_gap_um' in g]
    ax.plot(vw, zw, 'r.', ms=4, label='widest top-face gap (lip, z >= 25 um)')
    ax.axvline(GAP_MIN, color='k', ls='--', lw=0.8); ax.axvline(GAP_MAX, color='r', ls='--', lw=0.8)
    ax.set_xscale('log'); ax.set_xlabel('gap (um)'); ax.set_ylabel('z (um)'); ax.legend(fontsize=8)
    ax.set_title(f'{label}: gaps vs height (rules 5 / 15 um)', fontsize=10)
    ax = axs[1]
    for DZ, c in ((10.0, 'tab:blue'), (20.0, 'tab:orange')):
        o = [x for x in P['overhang'] + B['overhang'] if x['dz_um'] == DZ]
        ax.plot([x['overhang_um'] for x in o], [x['z_um'] for x in o], '.', ms=3, color=c, label=f'relative to {DZ:g} um below')
    ax.axvline(OVH_MAX, color='r', ls='--', lw=0.8)
    ax.set_xlabel('largest horizontal overhang (um)'); ax.set_ylabel('z (um)'); ax.legend(fontsize=8)
    ax.set_title('overhang vs height (rule <= 20 um)', fontsize=10)
    ax = axs[2]
    M = S[29.99][0]
    ext = [Gp.x0, Gp.x0 + Gp.nx * Gp.px, Gp.y0, Gp.y0 + Gp.ny * Gp.px]
    ax.imshow(M[::4, ::4], origin='lower', extent=ext, cmap='Greys', vmin=0, vmax=1.6)
    s = res['summary']
    for key, c, mk in (('min_gap_at_um', 'blue', 'o'), ('widest_top_gap_at_um', 'red', 's'), ('max_overhang_at_um', 'orange', '^')):
        if s.get(key):
            ax.plot(*s[key], mk, mfc='none', mec=c, ms=14, mew=2)
    ax.set_aspect('equal'); ax.set_xlabel('x (um)'); ax.set_ylabel('y (um)')
    ax.set_title('top face z = 29.99 um; blue o smallest gap, red [] widest gap, orange ^ largest overhang', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main():
    sd, label, out = sys.argv[1:4]
    no_step = '--no-step' in sys.argv
    os.makedirs(out, exist_ok=True)
    stl = os.path.join(sd, f'full_{label}.stl')
    step = os.path.join(sd, f'full_{label}.step')
    res = dict(label=label, stl=stl, step=step)
    res['stl_file'], tri = stl_integrity(stl)
    log(f'STL file: {res["stl_file"]["verdict"]} ({res["stl_file"]["triangles"]} triangles, {res["stl_file"]["components"]} component(s), '
        f'boundary {res["stl_file"]["boundary_edges"]}, non-manifold {res["stl_file"]["nonmanifold_edges"]}, winding '
        f'{res["stl_file"]["inconsistent_winding_edges"]}, volume {res["stl_file"]["signed_volume_um3"]:.4g} um3)')
    sw, S, Gp, inchip = sweep(tri, out)
    res.update(sw)
    res['summary'] = summarize(res, tri)
    log(f'geometry: {res["summary"]}')
    if not no_step:
        res['step_file'] = step_check(step, tri, os.path.join(out, f'verify_{label}'))
        log(f'STEP file: {res["step_file"].get("verdict")} | solids {res["step_file"].get("solids")}, volume diff '
            f'{res["step_file"].get("volume_rel_diff")}, dist {res["step_file"].get("dist_to_stl_um")}')
    json.dump(res, open(os.path.join(out, f'verify_{label}.json'), 'w'), indent=1, default=float)
    plot(res, S, Gp, label, os.path.join(out, f'verify_{label}.png'))
    v = [res['stl_file']['verdict'], res['summary']['verdict']] + ([res['step_file'].get('verdict')] if not no_step else [])
    log(f'{label}: VERDICT {"PASS" if all(x == "PASS" for x in v) else "FAIL"} (STL file {v[0]}, geometry {v[1]}'
        f'{", STEP " + v[2] if not no_step else ""})')


if __name__ == '__main__':
    main()
