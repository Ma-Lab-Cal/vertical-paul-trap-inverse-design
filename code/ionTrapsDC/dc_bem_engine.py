"""
dc_bem_engine.py -- C4-rotational-symmetry boundary-element electrostatics
(0 Hz Laplace with Dirichlet conductors), float64 torch, CPU. Units: mm.

Kernel: single-layer collocation with the STATIC Green function and no
1/(4*pi*eps0) factor: V(x) = sum_j sigma_j * int_{T_j} dA/|x-y|.  With the
RHS in volts sigma is in "code units"; the SI charge of a panel set is
    Q[C] = 4*pi*eps0 * 1e-3 * sum_j sigma_j A_j      (A_j in mm^2)
(the 1e-3 turns the mm-valued sum(sigma*A) into metres).  See Q_SI_PER_CODE.

Sector math.  The metal is C4 symmetric, Gamma = U_q R^q Gamma_0 (R = +90deg
about z, q = 0..3), but a single energised pad has no mirror symmetry, so we
use rotations only -- no image signs, no mirror plane.  Mesh Gamma_0 (N
panels); unknowns are the per-copy densities sigma_{q,j}, data the per-copy
voltages v_{j,q}.  Since |R^p c_m - R^q y| = |c_m - R^{q-p} y|, centroid
collocation on every copy yields a block-CIRCULANT system built from four
real N x N blocks
    G_r[m,j] = int_{R^r T_j} dA/|c_m - y|,    r = 0..3.
The per-panel DFT with the C4 characters i^{kq},
    v^(k) = (1/4) sum_q v_q i^{-kq},    sigma_q = sum_k i^{kq} sigma^(k),
block-diagonalises it into independent N x N solves K^(k) sigma^(k) = v^(k)
with K^(k) = sum_r i^{kr} G_r, i.e. K^(0) = G0+G1+G2+G3 and K^(2) =
G0-G1+G2-G3 (real), K^(1) = (G0-G2) + i(G1-G3) (complex) and K^(3) =
conj(K^(1)) -- for real drives sigma^(3) = conj(sigma^(1)), so k=3 is never
solved.  Zero-RHS sectors are skipped; a C4-invariant drive excites k=0 only.
The reconstruction sigma_q = sigma^(0) + (-1)^q sigma^(2) + 2 Re(i^q
sigma^(1)) is real by construction.  This is algebraically IDENTICAL to
meshing all 4N panels (unit test T5) at ~1/10 the cost and 1/4 the memory.

Condition at infinity.  By default (infinity='zero') the solve is the
ordinary exterior Dirichlet problem, V -> 0 at infinity.  With
infinity='neutral' the metal is instead treated as an ISOLATED, net-charge-
free system floating at an unknown constant potential c (this is what
COMSOL's `esbe` produces for flatModel: total surface charge is machine
zero and V plateaus at 0.5824 V far away).  The augmented problem is
    A sigma + c 1 = v,      sum_over_all_copies sigma_j A_j = 0,
    V(x) = sum_j sigma_j S_j(x) + c.
Because c is C4 invariant and sum_q sigma_q = 4 sigma^(0), the DFT sends
the extra column to the k=0 block only and the constraint to
sum_j A_j sigma_j^(0) = 0; the k=1,2 sectors are untouched (they carry zero
net charge identically).  The k=0 solve becomes the (N+1)-bordered system
    [ K^(0)  1 ; A^T  0 ] [ sigma^(0) ; c ] = [ v^(0) ; 0 ],
implemented by its Schur complement (two right-hand sides against the same
LU): y_v = K^-1 v^(0), y_1 = K^-1 1, c = (A.y_v)/(A.y_1), sigma^(0) =
y_v - c y_1.  For a single conductor at 1 V this returns sigma = 0 and
c = 1 bit-exactly (test T11a).  E() is unaffected by c; V() adds it.

G_r uses the centroid rule plus Wilton/Graglia analytic near-field
corrections for every pair closer than near_kfac * (source diameter),
including r != 0 (this is what stitches the sector to its images across the
cut seams) and the r = 0 self term.  With near_sym=True (default) a near
entry is the mean of the two transposed analytic integrals, which leaves the
O(h^2) consistency untouched but makes A*diag(A_j)^-1 exactly symmetric, so
the discrete capacitance matrix is reciprocal to solver precision (T4).

tri_potential, _subdivide, _grid_tris and the bucketed KD-tree near search
are copied (attribution inline) from rf_src/bem_engine.py, the validated RF
inverse-design engine.  No frequency parameter exists anywhere in this file.
"""
from __future__ import annotations

import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

DT = torch.float64
CDT = torch.complex128
EPS0 = 8.8541878128e-12                      # F/m
Q_SI_PER_CODE = 4.0 * np.pi * EPS0 * 1e-3    # C per (sum sigma*A) in mm
_CDIST_MODE = 'donot_use_mm_for_euclid_dist'  # exact distances (diag == 0)
_TINY = 1e-14
# exact C4 characters i^n (Python's 1j**2 carries a 1.2e-16 imaginary part,
# which would leak nonzero data into sectors that must be identically empty)
_IPOW = np.array([1 + 0j, 0 + 1j, -1 + 0j, 0 - 1j])


# ==========================================================================
# geometry helpers
# ==========================================================================
def rot_z(q: int) -> np.ndarray:
    """Exact (entries in {0,+-1}) rotation by q*90 deg about z."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][int(q) % 4]
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def grid_tris(nrow: int, ncol: int, wrap_cols: bool = False) -> np.ndarray:
    """Two triangles per quad of a (nrow x ncol) index grid.  [rf_src]"""
    idx = np.arange(nrow * ncol).reshape(nrow, ncol)
    if wrap_cols:
        idx = np.concatenate([idx, idx[:, :1]], axis=1)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, :-1].ravel()
    d = idx[1:, 1:].ravel()
    return np.concatenate([np.stack([a, b, d], 1),
                           np.stack([a, d, c], 1)], axis=0)


def subdivide(tris: torch.Tensor, levels: int = 1) -> torch.Tensor:
    """(N,3,3) -> (4^levels*N,3,3) midpoint subdivision.  [rf_src]

    Ordering guarantee used by the evaluators: the children of parent j sit
    at indices j, j+N, j+2N, ...  (reshape(4**levels, N, ...)).
    """
    T = tris
    for _ in range(levels):
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = torch.cat([
            torch.stack([a, ab, ca], dim=1),
            torch.stack([ab, b, bc], dim=1),
            torch.stack([ca, bc, c], dim=1),
            torch.stack([ab, bc, ca], dim=1)], dim=0)
    return T


def tri_potential(x, v0, v1, v2, eps=_TINY):
    """int_T dS/|x-y| for batches: x (B,3), v0/v1/v2 (B,3).  [rf_src, verbatim]

    Edge decomposition: I = sum_e t0_e*ln((Rp+sp)/(Rm+sm))
      - |h| * sum_e [atan2(t0*sp, R0^2+|h|*Rp) - atan2(t0*sm, R0^2+|h|*Rm)].
    Winding-invariant; valid for any observation point off the edge lines
    (guarded by eps), including x at the panel's own centroid (h = 0, the
    atan term drops and the log terms give the finite self integral).
    """
    e1 = v1 - v0
    e2 = v2 - v0
    nr = torch.linalg.cross(e1, e2, dim=-1)
    nn = torch.linalg.norm(nr, dim=-1, keepdim=True).clamp_min(eps)
    n = nr / nn
    h = ((x - v0) * n).sum(-1)
    ah = h.abs()
    total = torch.zeros_like(h)
    ang = torch.zeros_like(h)
    for a, b in ((v0, v1), (v1, v2), (v2, v0)):
        t = b - a
        tl = torch.linalg.norm(t, dim=-1, keepdim=True).clamp_min(eps)
        t = t / tl
        m = torch.linalg.cross(t, n, dim=-1)
        sm = ((a - x) * t).sum(-1)
        sp = ((b - x) * t).sum(-1)
        Rm = torch.linalg.norm(a - x, dim=-1)
        Rp = torch.linalg.norm(b - x, dim=-1)
        t0 = ((a - x) * m).sum(-1)
        R02 = t0 * t0 + h * h
        L = torch.log((Rp + sp).clamp_min(eps) / (Rm + sm).clamp_min(eps))
        total = total + t0 * L
        ang = ang + (torch.atan2(t0 * sp, R02 + ah * Rp)
                     - torch.atan2(t0 * sm, R02 + ah * Rm))
    return total - ah * ang


def _near_lists(cen_t: np.ndarray, cen_s: np.ndarray, diam_s: np.ndarray,
                k_fac: float, n_bucket: int = 8) -> Tuple[np.ndarray, ...]:
    """(target idx, source idx) with |c_t - c_s| < k_fac*diam_s.  [rf_src]

    Size-bucketed KD-tree queries: one radius per bucket, exact filter after.
    """
    from scipy.spatial import cKDTree
    if len(cen_t) == 0 or len(cen_s) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    tree = cKDTree(cen_t)
    order = np.argsort(diam_s)
    ti_all, si_all = [], []
    for bidx in np.array_split(order, min(n_bucket, max(1, len(order)))):
        if len(bidx) == 0:
            continue
        hits = tree.query_ball_point(cen_s[bidx], r=k_fac * diam_s[bidx].max())
        for j, hh in zip(bidx, hits):
            if not hh:
                continue
            hh = np.asarray(hh)
            d = np.linalg.norm(cen_t[hh] - cen_s[j], axis=1)
            sel = hh[d < k_fac * diam_s[j]]
            if len(sel):
                ti_all.append(sel)
                si_all.append(np.full(len(sel), j))
    if not ti_all:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return (np.concatenate(ti_all).astype(np.int64),
            np.concatenate(si_all).astype(np.int64))


# ==========================================================================
# 2D polygon mesher (shapely -> graded Delaunay); holes supported
# ==========================================================================
def _ring_pts(ring, spacing: float) -> np.ndarray:
    L = ring.length
    if L <= 0:
        return np.zeros((0, 2))
    n = max(3, int(np.ceil(L / max(spacing, 1e-12))))
    return np.array([ring.interpolate(i * L / n).coords[0] for i in range(n)])


def mesh_polygon(poly, h: float, z: float = 0.0, h_bnd: Optional[float] = None,
                 n_grade: int = 2, min_area: Optional[float] = None
                 ) -> np.ndarray:
    """Graded Delaunay triangulation of a shapely (Multi)Polygon -> (T,3,3).

    h        target interior edge length (mm)
    h_bnd    boundary sampling length (default h/2 -> refinement at the rim)
    n_grade  number of inward offset rings between h_bnd and h
    Holes (polygon interiors) are honoured: their rims are sampled and
    triangles whose centroid falls in a hole are dropped.
    """
    from shapely.geometry import MultiPolygon, Polygon
    from shapely import contains_xy
    from scipy.spatial import Delaunay

    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    geoms = [g for g in geoms if isinstance(g, Polygon) and not g.is_empty]
    if not geoms:
        return np.zeros((0, 3, 3))
    h_bnd = float(h_bnd if h_bnd is not None else 0.5 * h)
    min_area = float(min_area if min_area is not None else 1e-6 * h * h)

    pts = []
    for g in geoms:
        for ring in [g.exterior] + list(g.interiors):
            pts.append(_ring_pts(ring, h_bnd))
        # graded inward offsets: spacing ramps h_bnd -> h
        for i in range(1, n_grade + 1):
            f = i / (n_grade + 1.0)
            off = g.buffer(-(h_bnd + f * (h - h_bnd)) * 0.9)
            if off.is_empty:
                continue
            sp = h_bnd + f * (h - h_bnd)
            for sub in (list(off.geoms) if hasattr(off, 'geoms') else [off]):
                for ring in [sub.exterior] + list(sub.interiors):
                    pts.append(_ring_pts(ring, sp))
    # staggered triangular lattice inside the eroded region
    x0, y0, x1, y1 = poly.bounds
    dy = h * np.sqrt(3.0) / 2.0
    rows = []
    for k, yy in enumerate(np.arange(y0, y1 + dy, dy)):
        xs = np.arange(x0 + (0.5 * h if k % 2 else 0.0), x1 + h, h)
        rows.append(np.stack([xs, np.full(len(xs), yy)], axis=1))
    lat = np.concatenate(rows) if rows else np.zeros((0, 2))
    if len(lat):
        inner = poly.buffer(-0.65 * h)
        if not inner.is_empty:
            keep = contains_xy(inner, lat[:, 0], lat[:, 1])
            pts.append(lat[keep])
    P = np.unique(np.round(np.concatenate([p for p in pts if len(p)]), 10),
                  axis=0)
    if len(P) < 3:
        return np.zeros((0, 3, 3))
    tri = Delaunay(P)
    V = P[tri.simplices]                                    # (T,3,2)
    cen = V.mean(axis=1)
    a1, a2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    area = 0.5 * np.abs(a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0])
    keep = (area > min_area) & contains_xy(poly.buffer(1e-9),
                                           cen[:, 0], cen[:, 1])
    V = V[keep]
    out = np.zeros((len(V), 3, 3))
    out[:, :, :2] = V
    out[:, :, 2] = z
    return out


# ==========================================================================
# panel container
# ==========================================================================
class PanelMesh:
    """Flat-triangle panel set with integer electrode labels.

    tris      (N,3,3) float64 torch tensor, mm
    electrode (N,) int64 label into `names`
    """

    def __init__(self, tris, electrode=None, names: Optional[Sequence[str]] = None):
        t = torch.as_tensor(np.asarray(tris, dtype=float), dtype=DT)
        if t.ndim != 3 or t.shape[1:] != (3, 3):
            raise ValueError(f'tris must be (N,3,3), got {tuple(t.shape)}')
        self.tris = t
        if electrode is None:
            electrode = np.zeros(len(t), dtype=np.int64)
        self.electrode = np.asarray(electrode, dtype=np.int64).ravel()
        if len(self.electrode) != len(t):
            raise ValueError('electrode label length mismatch')
        self.names = list(names) if names is not None else ['e0']
        if len(self.names) and self.electrode.size:
            if self.electrode.max() >= len(self.names):
                raise ValueError('electrode label out of range of names')

    # ---- derived quantities ------------------------------------------
    @property
    def N(self) -> int:
        return int(self.tris.shape[0])

    @property
    def centroids(self) -> torch.Tensor:
        return self.tris.mean(dim=1)

    @property
    def areas(self) -> torch.Tensor:
        return 0.5 * torch.linalg.norm(
            torch.linalg.cross(self.tris[:, 1] - self.tris[:, 0],
                               self.tris[:, 2] - self.tris[:, 0], dim=-1),
            dim=1)

    @property
    def diameters(self) -> torch.Tensor:
        """Longest edge -- a true upper bound on the panel extent (the RF
        engine used sqrt(2*area), which under-sizes stretched polar cells)."""
        e = torch.stack([self.tris[:, 1] - self.tris[:, 0],
                         self.tris[:, 2] - self.tris[:, 1],
                         self.tris[:, 0] - self.tris[:, 2]], dim=1)
        return torch.linalg.norm(e, dim=-1).max(dim=1).values

    def index(self, name: str) -> int:
        return self.names.index(name)

    def mask(self, name: str) -> np.ndarray:
        return self.electrode == self.index(name)

    # ---- construction -------------------------------------------------
    @classmethod
    def from_polygon(cls, poly, h, z=0.0, name='e0', **kw) -> 'PanelMesh':
        """(a) 2D shapely polygon (holes ok) placed at height z."""
        return cls(mesh_polygon(poly, h, z=z, **kw), None, [name])

    @classmethod
    def from_faces(cls, verts, faces, name='e0') -> 'PanelMesh':
        """(b) raw vertex/face arrays, e.g. an extracted pillar surface."""
        V = np.asarray(verts, dtype=float).reshape(-1, 3)
        F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        return cls(V[F], None, [name])

    @classmethod
    def concat(cls, parts: Iterable['PanelMesh']) -> 'PanelMesh':
        parts = [p for p in parts if p.N > 0]
        if not parts:
            raise ValueError('nothing to concatenate')
        names: List[str] = []
        tris, lab = [], []
        for p in parts:
            remap = {}
            for k, nm in enumerate(p.names):
                if nm not in names:
                    names.append(nm)
                remap[k] = names.index(nm)
            tris.append(p.tris)
            lab.append(np.array([remap[int(e)] for e in p.electrode],
                                dtype=np.int64))
        return cls(torch.cat(tris, dim=0), np.concatenate(lab), names)

    def __add__(self, other: 'PanelMesh') -> 'PanelMesh':
        return PanelMesh.concat([self, other])

    def rotated(self, q: int) -> torch.Tensor:
        """The panels of copy q = R^q T (exact for 90 deg multiples)."""
        R = torch.as_tensor(rot_z(q), dtype=DT)
        return self.tris @ R.T

    def __repr__(self):
        return (f'PanelMesh(N={self.N}, electrodes={self.names}, '
                f'area={float(self.areas.sum()):.4g} mm^2)')


# ==========================================================================
# the C4 engine
# ==========================================================================
class C4BEM:
    """Assembles the four rotation blocks G_r and runs the sector solves."""

    def __init__(self, mesh: PanelMesh, near_kfac: float = 4.0, verbose: int = 1,
                 max_bytes: float = 2.0e9, near_sym: bool = True):
        self.mesh = mesh
        self.near_kfac = float(near_kfac)
        self.near_sym = bool(near_sym)
        self.verbose = int(verbose)
        self.max_bytes = float(max_bytes)
        self.N = mesh.N
        self.Rt = [torch.as_tensor(rot_z(q), dtype=DT) for q in range(4)]
        self.cen = mesh.centroids
        self.area = mesh.areas
        self.diam = mesh.diameters
        self.t_assemble = 0.0
        with torch.no_grad():
            self._build_near()
            self._assemble()

    # ------------------------------------------------------------------
    def _build_near(self):
        """Dynamic per-mesh near lists, one per rotation map (cross-sector
        pairs at the cut seams come out of the r != 0 maps)."""
        cen = self.cen.numpy()
        diam = self.diam.numpy()
        raw = []
        for q in range(4):
            ti, si = _near_lists(cen, cen @ rot_z(q).T, diam, self.near_kfac)
            if q == 0:                      # guarantee the self pairs
                d = np.arange(self.N)
                ti = np.concatenate([ti, d])
                si = np.concatenate([si, d])
            raw.append((ti, si))
        if self.near_sym:
            # the partner of pair (m,j) under map q is (j,m) under map -q;
            # unioning them makes the corrected operator exactly reciprocal
            raw = [(np.concatenate([raw[q][0], raw[-q % 4][1]]),
                    np.concatenate([raw[q][1], raw[-q % 4][0]]))
                   for q in range(4)]
        self.near = []
        for q in range(4):
            ti, si = raw[q]
            _, u = np.unique(ti * self.N + si, return_index=True)
            ti, si = ti[u], si[u]
            cen_s = cen @ rot_z(q).T
            # guard: no collocation point may sit on a foreign image centroid
            r = np.linalg.norm(cen[ti] - cen_s[si], axis=1)
            bad = (r < 1e-12)
            if q == 0:
                bad &= (ti != si)
            if bad.any():
                raise ValueError(
                    f'{int(bad.sum())} coincident centroid pairs at rotation '
                    f'q={q} (panel {int(ti[bad][0])} vs image of '
                    f'{int(si[bad][0])}) -- the mesh double-covers itself')
            self.near.append((torch.as_tensor(ti), torch.as_tensor(si)))
        if self.verbose:
            npair = sum(len(t) for t, _ in self.near)
            print(f'[c4bem] N={self.N} panels, {len(self.mesh.names)} '
                  f'electrodes, near pairs {npair} '
                  f'({[len(t) for t, _ in self.near]})', flush=True)

    # ------------------------------------------------------------------
    def _assemble(self):
        """G[r][m,j] = int_{R^r T_j} dA/|c_m - y|: centroid rule (chunked)
        + analytic Wilton/Graglia corrections on the near lists."""
        t0 = time.time()
        N = self.N
        cen, area = self.cen, self.area
        rot_cen = [cen @ R.T for R in self.Rt]
        self.G = [torch.empty(N, N, dtype=DT) for _ in range(4)]
        chunk = max(1, min(N, int(self.max_bytes / (8.0 * max(N, 1)))))
        for i0 in range(0, N, chunk):
            Xc = cen[i0:i0 + chunk]
            for q in range(4):
                r = torch.cdist(Xc, rot_cen[q],
                                compute_mode=_CDIST_MODE).clamp_min(_TINY)
                self.G[q][i0:i0 + chunk] = area[None, :] / r
        # the r=0 self entry is 1/0: zero it instead of letting the near
        # correction subtract a ~1e14 number away (catastrophic cancellation)
        self.G[0].fill_diagonal_(0.0)
        for q in range(4):
            ti, si = self.near[q]
            if len(ti) == 0:
                continue
            v = self.mesh.tris[si] @ self.Rt[q].T
            xt = cen[ti]
            exact = tri_potential(xt, v[:, 0], v[:, 1], v[:, 2])
            if self.near_sym:
                # 0.5*(I_q[m,j]/A_j + I_-q[j,m]/A_m)*A_j -- the transposed
                # integral I_-q[j,m] = int_{T_m} dA/|R^q c_j - y|.  Same O(h^2)
                # consistency, but A D^-1 becomes exactly symmetric, i.e. the
                # discrete capacitance matrix is reciprocal to solver precision
                w = self.mesh.tris[ti]
                ex2 = tri_potential(cen[si] @ self.Rt[q].T,
                                    w[:, 0], w[:, 1], w[:, 2])
                exact = 0.5 * (exact + (area[si] / area[ti]) * ex2)
            r = torch.linalg.norm(xt - rot_cen[q][si], dim=-1)
            base = area[si] / r.clamp_min(_TINY)
            if q == 0:
                base = torch.where(ti == si, torch.zeros_like(base), base)
            self.G[q].index_put_((ti, si), exact - base, accumulate=True)
        self.t_assemble = time.time() - t0
        if self.verbose:
            print(f'[c4bem] assembled 4 x {N}x{N} blocks in '
                  f'{self.t_assemble:.2f} s '
                  f'({4 * N * N * 8 / 2**30:.2f} GiB)', flush=True)

    # ------------------------------------------------------------------
    def sector_matrix(self, k: int):
        """K^(k) = sum_r i^{kr} G_r  (k = 0,2 real; k = 1 complex)."""
        G = self.G
        if k == 0:
            return G[0] + G[1] + G[2] + G[3]
        if k == 2:
            return G[0] - G[1] + G[2] - G[3]
        if k == 1:
            return torch.complex(G[0] - G[2], G[1] - G[3])
        if k == 3:
            return torch.complex(G[0] - G[2], G[3] - G[1])
        raise ValueError('k must be 0..3')

    # ------------------------------------------------------------------
    @staticmethod
    def drive_dft(drive: np.ndarray) -> np.ndarray:
        """(N,4) per-copy volts -> (N,4) complex sector data v^(k)."""
        d = np.asarray(drive, dtype=float).reshape(-1, 4)
        kq = np.outer(np.arange(4), np.arange(4))
        W = _IPOW[(-kq) % 4] / 4.0                       # i^{-kq}/4, exact
        return d @ W.T

    def solve(self, drive: np.ndarray, rtol_skip: float = 0.0,
              infinity: str = 'zero') -> 'C4Solution':
        """drive: (N,4) volts on copy q of fundamental panel j.

        infinity  'zero'    V -> 0 at infinity (ordinary exterior problem)
                  'neutral' isolated, net-charge-free metal floating at an
                            unknown constant c (COMSOL esbe convention) --
                            see the module docstring.  c lands on the
                            solution object and is added by V().
        """
        if infinity not in ('zero', 'neutral'):
            raise ValueError("infinity must be 'zero' or 'neutral'")
        t0 = time.time()
        d = np.asarray(drive, dtype=float).reshape(self.N, 4)
        v = self.drive_dft(d)
        scale = max(np.abs(d).max(), 1e-300)
        sig = {}
        used = []
        cval = 0.0
        with torch.no_grad():
            for k in (0, 2, 1):
                rhs = v[:, k]
                amp = np.abs(rhs).max()
                if amp <= rtol_skip * scale:
                    sig[k] = None
                    continue
                used.append(k)
                K = self.sector_matrix(k)
                if k == 0 and infinity == 'neutral':
                    # bordered system via its Schur complement: one LU, two
                    # RHS.  y_v = K^-1 v, y_1 = K^-1 1, c = (A.y_v)/(A.y_1),
                    # sigma = y_v - c y_1  (satisfies A.sigma = 0 exactly).
                    B = torch.empty(self.N, 2, dtype=DT)
                    B[:, 0] = torch.as_tensor(rhs.real.copy(), dtype=DT)
                    B[:, 1] = 1.0
                    Y = torch.linalg.solve(K, B)
                    den = float(self.area @ Y[:, 1])
                    if abs(den) < 1e-300:
                        raise RuntimeError('charge-neutral border is singular '
                                           '(A^T K^-1 1 = 0)')
                    cval = float(self.area @ Y[:, 0]) / den
                    sig[0] = Y[:, 0] - cval * Y[:, 1]
                elif k in (0, 2):
                    b = torch.as_tensor(rhs.real.copy(), dtype=DT)
                    sig[k] = torch.linalg.solve(K, b)
                else:
                    b = torch.as_tensor(rhs, dtype=CDT)
                    sig[k] = torch.linalg.solve(K, b)
                del K
        z = torch.zeros(self.N, dtype=DT)
        s0 = sig[0] if sig[0] is not None else z
        s2 = sig[2] if sig[2] is not None else z
        s1 = sig[1] if sig[1] is not None else torch.zeros(self.N, dtype=CDT)
        sigma = torch.empty(self.N, 4, dtype=DT)
        for q in range(4):
            iq = torch.as_tensor(complex(_IPOW[q]), dtype=CDT)
            sigma[:, q] = (s0 + ((-1.0) ** q) * s2 + 2.0 * (iq * s1).real)
        dt = time.time() - t0
        if self.verbose:
            extra = (f", V(inf) = c = {cval:.6f} V"
                     if infinity == 'neutral' else '')
            print(f'[c4bem] sectors {used} solved in {dt:.2f} s{extra}',
                  flush=True)
        return C4Solution(self, sigma, d, sectors=used, t_solve=dt, c=cval,
                          infinity=infinity)


# ==========================================================================
# solution object: evaluation + charge readout
# ==========================================================================
class C4Solution:
    def __init__(self, eng: C4BEM, sigma: torch.Tensor, drive: np.ndarray,
                 sectors: Sequence[int] = (), t_solve: float = 0.0,
                 c: float = 0.0, infinity: str = 'zero'):
        self.eng = eng
        self.mesh = eng.mesh
        self.sigma = sigma                    # (N,4) code units
        self.drive = drive                    # (N,4) volts
        self.sectors = list(sectors)
        self.t_solve = t_solve
        self.c = float(c)                     # V(infinity); 0 in 'zero' mode
        self.infinity = str(infinity)

    # ---- charges -------------------------------------------------------
    def panel_charges(self) -> np.ndarray:
        """(N,4) sigma_j*A_j in code units (multiply by Q_SI_PER_CODE for C)."""
        return (self.sigma * self.mesh.areas[:, None]).numpy()

    def electrode_charge(self, name: str, copy_q: Optional[int] = None,
                         si: bool = False) -> float:
        m = self.mesh.mask(name)
        qa = self.panel_charges()[m]
        val = float(qa[:, copy_q].sum() if copy_q is not None else qa.sum())
        return val * Q_SI_PER_CODE if si else val

    def total_charge(self, si: bool = False) -> float:
        val = float(self.panel_charges().sum())
        return val * Q_SI_PER_CODE if si else val

    def charges(self, si: bool = False) -> Dict[str, float]:
        return {n: self.electrode_charge(n, si=si) for n in self.mesh.names}

    def capacitance_matrix_row(self, v_drive: float = 1.0,
                               si: bool = True) -> Dict[str, float]:
        """Induced charge per electrode / v_drive.  With si=True the values
        are farads: C = 4*pi*eps0*1e-3 * sum(sigma*A) / V."""
        return {n: q / v_drive for n, q in self.charges(si=si).items()}

    # ---- evaluation ----------------------------------------------------
    def _chunks(self, Q: int, nsub: int, wide: int = 1) -> int:
        return max(1, int(4.0e8 / (8.0 * max(self.mesh.N * nsub * wide, 1))))

    def V(self, X, subdiv: int = 1, near_correct: bool = True) -> np.ndarray:
        """Potential (volts) at arbitrary points X (Q,3), mm.

        In 'neutral' mode the floating constant self.c is included."""
        Xt = torch.as_tensor(np.asarray(X, dtype=float).reshape(-1, 3), dtype=DT)
        N, nsub = self.mesh.N, 4 ** subdiv
        out = torch.full((Xt.shape[0],), self.c, dtype=DT)
        kf = self.eng.near_kfac
        diam = self.mesh.diameters.numpy()
        with torch.no_grad():
            for q in range(4):
                Tq = self.mesh.rotated(q)
                sub = subdivide(Tq, subdiv)
                cs = sub.mean(dim=1)
                As = 0.5 * torch.linalg.norm(
                    torch.linalg.cross(sub[:, 1] - sub[:, 0],
                                       sub[:, 2] - sub[:, 0], dim=-1), dim=1)
                sg = self.sigma[:, q]
                if near_correct:
                    cq = Tq.mean(dim=1).numpy()
                    ti, si = _near_lists(Xt.numpy(), cq, diam, kf)
                else:
                    ti = si = np.zeros(0, np.int64)
                step = self._chunks(Xt.shape[0], nsub)
                for i0 in range(0, Xt.shape[0], step):
                    Xc = Xt[i0:i0 + step]
                    r = torch.cdist(Xc, cs, compute_mode=_CDIST_MODE
                                    ).clamp_min(_TINY)
                    P = (As[None, :] / r).reshape(Xc.shape[0], nsub, N).sum(1)
                    out[i0:i0 + step] += P @ sg
                if len(ti):
                    tt = torch.as_tensor(ti)
                    ss = torch.as_tensor(si)
                    v = Tq[ss]
                    ex = tri_potential(Xt[tt], v[:, 0], v[:, 1], v[:, 2])
                    csr = cs.reshape(nsub, N, 3)[:, ss, :]      # (nsub,P,3)
                    Asr = As.reshape(nsub, N)[:, ss]
                    rr = torch.linalg.norm(Xt[tt][None] - csr, dim=-1
                                           ).clamp_min(_TINY)
                    approx = (Asr / rr).sum(dim=0)
                    out.index_put_((tt,), (ex - approx) * sg[ss],
                                   accumulate=True)
        return out.numpy()

    def E(self, X, subdiv: int = 1) -> np.ndarray:
        """Electric field (V/mm) at X (Q,3).  Centroid rule on the virtually
        subdivided panels (no analytic near correction -- keep evaluation
        points at least a panel diameter off the metal)."""
        Xt = torch.as_tensor(np.asarray(X, dtype=float).reshape(-1, 3), dtype=DT)
        nsub = 4 ** subdiv
        out = torch.zeros(Xt.shape[0], 3, dtype=DT)
        with torch.no_grad():
            for q in range(4):
                sub = subdivide(self.mesh.rotated(q), subdiv)
                cs = sub.mean(dim=1)
                As = 0.5 * torch.linalg.norm(
                    torch.linalg.cross(sub[:, 1] - sub[:, 0],
                                       sub[:, 2] - sub[:, 0], dim=-1), dim=1)
                w = As * self.sigma[:, q].repeat(nsub)
                step = self._chunks(Xt.shape[0], nsub, wide=3)
                for i0 in range(0, Xt.shape[0], step):
                    d = Xt[i0:i0 + step, None, :] - cs[None, :, :]
                    r2 = (d * d).sum(-1).clamp_min(1e-28)
                    out[i0:i0 + step] += torch.einsum(
                        'qna,n->qa', d / (r2 * r2.sqrt())[..., None], w)
        return out.numpy()


# ==========================================================================
# convenience drives
# ==========================================================================
def _engine(obj, **kw) -> C4BEM:
    return obj if isinstance(obj, C4BEM) else C4BEM(obj, **kw)


def solve_electrode(mesh_or_eng, electrode_name: str, copy_q: int = 0,
                    V: float = 1.0, infinity: str = 'zero', **kw) -> C4Solution:
    """1 V (or `V`) on copy `copy_q` of `electrode_name`; everything else
    -- including the other three copies of the SAME electrode -- grounded."""
    eng = _engine(mesh_or_eng, **kw)
    d = np.zeros((eng.N, 4))
    d[eng.mesh.mask(electrode_name), int(copy_q) % 4] = float(V)
    return eng.solve(d, infinity=infinity)


def solve_symmetric(mesh_or_eng, volts: Dict[str, float],
                    infinity: str = 'zero', **kw) -> C4Solution:
    """C4-invariant drive (same voltage on all four copies).  Only the k=0
    sector may be excited -- asserted."""
    eng = _engine(mesh_or_eng, **kw)
    d = np.zeros((eng.N, 4))
    for name, v in volts.items():
        d[eng.mesh.mask(name), :] = float(v)
    sol = eng.solve(d, rtol_skip=1e-13, infinity=infinity)
    assert sol.sectors == [0], (
        f'C4-invariant drive excited sectors {sol.sectors}, expected [0]')
    return sol
