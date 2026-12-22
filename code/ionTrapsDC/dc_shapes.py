"""dc_shapes.py -- differentiable closed-pad shape machinery (work package A3).

Torch (CPU, float64) parameterization of the DC pad outlines that live on the
gapless metal plane at z = Z_PLANE_MM = 0.030 mm.  Everything is in mm.

The single geometric primitive is :class:`PadSpline`: a closed *periodic cubic
spline* through ``n_cp`` control points.  Its dense polyline is a fixed linear
map of the control points,

    polyline = W @ cp,      W = _periodic_cubic_eval_matrix(tk, qu)

with ``tk = j/n_cp`` and ``qu = i/n_dense`` (n_dense = 256 by default).  ``W``
is a *constant* dense matrix, so the whole pipeline

    cp -> polyline -> signed distance -> soft coverage chi -> penalties

is differentiable in ``cp`` by plain torch autograd.  This is exactly what the
fixed-master-mesh patch model of DC_INVERSE_PLAN.md sec.4 needs:
``chi_p(y) = sigmoid(-sd_p(y)/tau)`` evaluated at fixed panel centroids.

``_periodic_cubic_eval_matrix`` is *reused* from the RF inverse-design code
(``rf_src/invdes_tools.py``).  It is imported from there when importable; a
byte-identical local fallback is kept so that ``dc_shapes`` never hard-depends
on the COMSOL-side ``trap_lib`` import chain.

Public API
----------
PadSpline                 polyline / signed_distance / coverage / area /
                          bending_energy / polygon
fit_polygon               least-squares fit of a PadSpline to a polygon
rot90                     exact q*90 deg rotation of 2-D points about origin
orbit_overlap             C4 self-overlap penalty
pair_overlap              pad-pad (and C4 images) overlap penalty
region_overlap            forbidden-region (blade foot) overlap penalty
containment               chip-boundary hinge^2 penalty on control points
min_area                  minimum-area hinge^2 penalty

Convenience helpers (additions to the A3 contract, used by the tests and handy
for the integration layer):

load_pad_polygons         kind=='full' island polygons from layout_polygons.npz
blade_foot_polygons       the 4 C4 copies of the +45 deg rotated blade foot
sample_polygon_interior   grid sample of points strictly inside a polygon
"""

from __future__ import annotations

import os
import sys
from typing import Sequence

import numpy as np
import torch

__all__ = [
    "DTYPE",
    "N_DENSE",
    "N_CP_DEFAULT",
    "Z_PLANE_MM",
    "PadSpline",
    "fit_polygon",
    "rot90",
    "orbit_overlap",
    "pair_overlap",
    "region_overlap",
    "containment",
    "min_area",
    "eval_matrix",
    "load_pad_polygons",
    "blade_foot_polygons",
    "sample_polygon_interior",
]

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
DTYPE = torch.float64
N_DENSE = 256          # dense polyline resolution (sec. 5 of the plan)
N_CP_DEFAULT = 12      # control points per pad family
Z_PLANE_MM = 0.030     # metal plane height (informational; all maths is 2-D)

_TINY = 1.0e-300
_REPO = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# periodic cubic spline evaluation matrix -- reused from the RF code
# --------------------------------------------------------------------------
_periodic_cubic_eval_matrix = None
try:                                                    # pragma: no cover
    _rf = os.path.join(_REPO, "rf_src")
    # appended (never prepended) so the RF tree cannot shadow anything
    if os.path.isdir(_rf) and _rf not in sys.path:
        sys.path.append(_rf)
    from invdes_tools import _periodic_cubic_eval_matrix  # type: ignore  # noqa: E402
except Exception:                                       # pragma: no cover
    _periodic_cubic_eval_matrix = None

if _periodic_cubic_eval_matrix is None:                 # pragma: no cover
    def _periodic_cubic_eval_matrix(t_knots, t_query):
        """Verbatim fallback copy of rf_src/invdes_tools._periodic_cubic_eval_matrix.

        Return matrix W (len(t_query) x len(t_knots)) such that the periodic
        cubic interpolating spline through values v at parameters t_knots
        evaluates at t_query as W @ v.  Periodic domain is [0, 1)."""
        from scipy.interpolate import CubicSpline
        n = len(t_knots)
        W = np.zeros((len(t_query), n))
        tk = np.concatenate([t_knots, [t_knots[0] + 1.0]])
        tq = np.mod(t_query, 1.0)
        for j in range(n):
            v = np.zeros(n + 1)
            v[j] = 1.0
            if j == 0:
                v[-1] = 1.0
            cs = CubicSpline(tk, v, bc_type="periodic")
            W[:, j] = cs(tq)
        return W


_W_CACHE: dict = {}


def eval_matrix(n_cp: int, n_dense: int = N_DENSE) -> np.ndarray:
    """Cached constant (n_dense, n_cp) periodic-cubic evaluation matrix for
    uniform knots tk = j/n_cp evaluated at uniform parameters qu = i/n_dense."""
    key = (int(n_cp), int(n_dense))
    W = _W_CACHE.get(key)
    if W is None:
        tk = np.arange(n_cp, dtype=float) / float(n_cp)
        qu = np.arange(n_dense, dtype=float) / float(n_dense)
        W = np.ascontiguousarray(_periodic_cubic_eval_matrix(tk, qu), dtype=float)
        _W_CACHE[key] = W
    return W


# --------------------------------------------------------------------------
# small tensor helpers
# --------------------------------------------------------------------------
def _as_tensor(P) -> torch.Tensor:
    """numpy / list / torch -> float64 torch tensor (graph preserved)."""
    if isinstance(P, torch.Tensor):
        return P if P.dtype == DTYPE else P.to(DTYPE)
    return torch.as_tensor(np.asarray(P, dtype=float), dtype=DTYPE)


def _as_points(P) -> torch.Tensor:
    """Coerce to a (npts, 2) float64 tensor; a bare (2,) point is allowed."""
    Q = _as_tensor(P)
    if Q.ndim == 1:
        if Q.numel() != 2:
            raise ValueError("point array must have shape (npts, 2) or (2,)")
        Q = Q.reshape(1, 2)
    if Q.ndim != 2 or Q.shape[1] != 2:
        raise ValueError(f"point array must have shape (npts, 2), got {tuple(Q.shape)}")
    return Q


def _shoelace(A: torch.Tensor) -> torch.Tensor:
    """Signed area of the closed polyline A (n,2); positive for CCW."""
    B = torch.roll(A, -1, dims=0)
    return 0.5 * (A[:, 0] * B[:, 1] - B[:, 0] * A[:, 1]).sum()


def rot90(P, q: int) -> torch.Tensor:
    """Rotate 2-D points by q*90 degrees about the origin (exact, torch).

    R = +90 deg about +z, matching DC_INVERSE_PLAN.md sec.4.  Only sign flips
    and coordinate swaps are used, so the result is bit-exact.

    Parameters
    ----------
    P : (..., 2) torch tensor / ndarray
    q : int (taken mod 4)
    """
    Q = _as_tensor(P)
    if Q.shape[-1] != 2:
        raise ValueError("rot90 expects a trailing dimension of size 2")
    q = int(q) % 4
    x = Q[..., 0]
    y = Q[..., 1]
    if q == 0:
        return torch.stack((x, y), dim=-1)
    if q == 1:
        return torch.stack((-y, x), dim=-1)
    if q == 2:
        return torch.stack((-x, -y), dim=-1)
    return torch.stack((y, -x), dim=-1)


# --------------------------------------------------------------------------
# PadSpline
# --------------------------------------------------------------------------
class PadSpline:
    """Closed periodic-cubic pad outline on the z = 0.030 mm plane.

    Parameters
    ----------
    cp : (n_cp, 2) array-like or torch tensor
        Control points.  If a torch tensor is passed it is used as-is (dtype
        cast to float64 if needed) so ``requires_grad`` set by the caller is
        honoured and gradients flow back to the caller's leaf.
    n_dense : int
        Dense polyline resolution (default 256).
    normalize_orientation : bool
        If True (default) the control-point order is reversed when the
        resulting polyline is clockwise, so that :meth:`area` is positive.
        NOTE: when a flip is needed ``self.cp`` becomes a *view* (``flip``) of
        the caller's tensor rather than the leaf itself; autograd still routes
        gradients to the leaf.  ``fit_polygon`` always produces CCW control
        points, so no flip happens for the standard workflow.
    name : str, optional
        Free-form label (e.g. 'E01').

    Attributes
    ----------
    cp : (n_cp, 2) torch tensor
    W  : (n_dense, n_cp) numpy constant evaluation matrix
    Wt : (n_dense, n_cp) torch constant evaluation matrix
    """

    def __init__(self, cp, n_dense: int = N_DENSE, normalize_orientation: bool = True,
                 name: str | None = None):
        C = _as_tensor(cp)
        if C.ndim != 2 or C.shape[1] != 2:
            raise ValueError(f"cp must have shape (n_cp, 2), got {tuple(C.shape)}")
        if C.shape[0] < 4:
            raise ValueError("a periodic cubic spline needs at least 4 control points")

        self.name = name
        self.n_cp = int(C.shape[0])
        self.n_dense = int(n_dense)
        self.W = eval_matrix(self.n_cp, self.n_dense)
        self.Wt = torch.as_tensor(self.W, dtype=DTYPE)

        if normalize_orientation:
            with torch.no_grad():
                a0 = _shoelace(self.Wt @ C.detach())
            if float(a0) < 0.0:
                C = torch.flip(C, dims=[0])
        self.cp = C

    # -- basic geometry ---------------------------------------------------
    def polyline(self) -> torch.Tensor:
        """(n_dense, 2) torch: the closed curve, cyclic (first point NOT repeated)."""
        return self.Wt @ self.cp

    def area(self) -> torch.Tensor:
        """Shoelace area of the polyline (scalar torch, positive for CCW)."""
        return _shoelace(self.polyline())

    def perimeter(self) -> torch.Tensor:
        """Closed-polyline perimeter (scalar torch)."""
        A = self.polyline()
        seg = torch.roll(A, -1, dims=0) - A
        return torch.sqrt((seg * seg).sum(dim=1)).sum()

    def bending_energy(self) -> torch.Tensor:
        """Mean squared discrete curvature of the polyline (scalar torch >= 0).

        kappa_i = |P_{i+1} - 2 P_i + P_{i-1}| / h^2 with h the mean segment
        length; the returned value is ``mean_i kappa_i^2``.  Implemented
        without any sqrt on the second difference so it stays smooth even at
        perfectly straight stretches (kappa = 0).
        """
        A = self.polyline()
        seg = torch.roll(A, -1, dims=0) - A
        h = torch.sqrt((seg * seg).sum(dim=1)).mean()
        d2 = torch.roll(A, -1, dims=0) - 2.0 * A + torch.roll(A, 1, dims=0)
        return (d2 * d2).sum(dim=1).mean() / h ** 4

    # -- signed distance --------------------------------------------------
    def signed_distance(self, P, chunk: int = 65536) -> torch.Tensor:
        """Signed distance from points ``P`` to the closed polyline.

        Negative INSIDE, positive outside, |value| = exact Euclidean distance
        to the 256-segment closed polygon.  Correct for non-convex curves.

        The *magnitude* is differentiable a.e. in the control points (and in
        ``P``): the nearest segment is selected under ``no_grad`` and only the
        winning point-segment distance is re-evaluated with autograd, which is
        mathematically identical to differentiating ``min`` but far cheaper in
        memory.  The *sign* comes from an even-odd crossing-number test and is
        piecewise constant (no gradient) -- the product sign*distance is still
        continuous across the boundary.

        Parameters
        ----------
        P : (npts, 2) torch tensor or ndarray
        chunk : int
            Points processed per block; bounds the transient (chunk, n_dense)
            work arrays at ~chunk*n_dense*16 bytes each.  The default (65536)
            keeps the production workload (~14k panel centroids) in a single
            block -- splitting it up costs more in thread dispatch than it
            saves in memory.

        Returns
        -------
        (npts,) torch tensor
        """
        Q = _as_points(P)
        A = self.polyline()
        B = torch.roll(A, -1, dims=0)
        out = []
        n = Q.shape[0]
        step = max(1, int(chunk))
        for i0 in range(0, n, step):
            out.append(self._signed_distance_block(Q[i0:i0 + step], A, B))
        if len(out) == 1:
            return out[0]
        return torch.cat(out, dim=0)

    def _signed_distance_block(self, Q: torch.Tensor, A: torch.Tensor,
                               B: torch.Tensor) -> torch.Tensor:
        d = B - A                                       # (n,2) segment vectors
        dd = (d * d).sum(dim=1)                         # (n,)

        # ---- nearest-segment selection + inside/outside test (no gradient)
        with torch.no_grad():
            Ad = A.detach()
            dd_d = dd.detach()
            d_d = d.detach()
            diff = Q.detach()[:, None, :] - Ad[None, :, :]        # (m,n,2)
            t = (diff * d_d[None, :, :]).sum(dim=2) / dd_d.clamp_min(_TINY)
            t = t.clamp(0.0, 1.0)
            w = diff - t[:, :, None] * d_d[None, :, :]
            dist2 = (w * w).sum(dim=2)                            # (m,n)
            jmin = dist2.argmin(dim=1)                            # (m,)
            inside = _crossing_inside(Q.detach(), Ad, B.detach())  # (m,) bool
            del diff, t, w, dist2

        # ---- differentiable re-evaluation on the winning segments only
        a = A.index_select(0, jmin)                     # (m,2)
        dv = d.index_select(0, jmin)                    # (m,2)
        ddv = dd.index_select(0, jmin)                  # (m,)
        rel = Q - a
        tt = ((rel * dv).sum(dim=1) / ddv.clamp_min(_TINY)).clamp(0.0, 1.0)
        wv = rel - tt[:, None] * dv
        dist = torch.sqrt((wv * wv).sum(dim=1).clamp_min(_TINY))
        return torch.where(inside, -dist, dist)

    def coverage(self, P, tau: float) -> torch.Tensor:
        """Soft indicator chi(P) = sigmoid(-sd(P)/tau); ~1 inside, ~0 outside."""
        if tau <= 0:
            raise ValueError("tau must be positive")
        return torch.sigmoid(-self.signed_distance(P) / tau)

    # -- interop ----------------------------------------------------------
    def polyline_np(self) -> np.ndarray:
        """(n_dense, 2) detached numpy copy of the polyline."""
        return self.polyline().detach().cpu().numpy()

    def polygon(self):
        """shapely Polygon of the current polyline (detached; validation/plots)."""
        from shapely.geometry import Polygon
        return Polygon(self.polyline_np())

    def clone(self, requires_grad: bool | None = None) -> "PadSpline":
        """Detached copy; ``requires_grad`` optionally set on the new leaf."""
        C = self.cp.detach().clone()
        if requires_grad is not None:
            C.requires_grad_(bool(requires_grad))
        return PadSpline(C, n_dense=self.n_dense, normalize_orientation=False,
                         name=self.name)

    def __repr__(self):  # pragma: no cover
        nm = f", name={self.name!r}" if self.name else ""
        return f"PadSpline(n_cp={self.n_cp}, n_dense={self.n_dense}{nm})"


def _crossing_inside(Q: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Even-odd crossing-number point-in-polygon test (vectorised, no grad).

    Q (m,2), polygon vertices A (n,2) with successors B = roll(A,-1).
    Returns a (m,) bool tensor, True for points strictly inside.  Valid for
    arbitrary (non-convex, but simple) closed polygons.
    """
    px = Q[:, 0:1]                    # (m,1)
    py = Q[:, 1:2]
    ay = A[None, :, 1]                # (1,n)
    by = B[None, :, 1]
    ax = A[None, :, 0]
    bx = B[None, :, 0]
    straddle = (ay > py) != (by > py)
    dy = by - ay
    dy_safe = torch.where(dy.abs() < 1e-300, torch.ones_like(dy), dy)
    xint = ax + (py - ay) * (bx - ax) / dy_safe
    crossings = (straddle & (px < xint)).sum(dim=1)
    return (crossings % 2) == 1


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def _boundary_ring(coords_or_wkt) -> np.ndarray:
    """Extract an (N,2) open ring (no repeated closing vertex) from a WKT
    string, a shapely geometry, or an (N,2) coordinate array."""
    from shapely import wkt as _swkt
    from shapely.geometry.base import BaseGeometry

    g = coords_or_wkt
    if isinstance(g, (str, bytes)):
        g = _swkt.loads(g.decode() if isinstance(g, bytes) else g)
    if isinstance(g, BaseGeometry):
        if g.geom_type == "Polygon":
            ring = np.asarray(g.exterior.coords, dtype=float)
        elif g.geom_type == "MultiPolygon":
            biggest = max(g.geoms, key=lambda p: p.area)
            ring = np.asarray(biggest.exterior.coords, dtype=float)
        elif g.geom_type in ("LinearRing", "LineString"):
            ring = np.asarray(g.coords, dtype=float)
        else:
            raise TypeError(f"cannot fit geometry of type {g.geom_type}")
    else:
        ring = np.asarray(g, dtype=float)
    ring = np.atleast_2d(ring)[:, :2]
    if ring.shape[0] > 1 and np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    if ring.shape[0] < 3:
        raise ValueError("need at least 3 boundary vertices")
    return np.ascontiguousarray(ring)


def resample_boundary(coords_or_wkt, n_dense: int = N_DENSE) -> np.ndarray:
    """Arclength-uniform resampling of a closed boundary.

    Orientation is normalised to counter-clockwise and the starting point is
    chosen deterministically as the lexicographically smallest vertex
    (min x, then min y) of the input ring.  Returns (n_dense, 2).
    """
    ring = _boundary_ring(coords_or_wkt)
    a = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1)
                     - np.roll(ring[:, 0], -1) * ring[:, 1])
    if a < 0:
        ring = ring[::-1].copy()
    i0 = int(np.lexsort((ring[:, 1], ring[:, 0]))[0])
    ring = np.roll(ring, -i0, axis=0)

    closed = np.vstack([ring, ring[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if not np.isfinite(total) or total <= 0:
        raise ValueError("degenerate boundary (zero perimeter)")
    q = np.arange(n_dense, dtype=float) / float(n_dense) * total
    x = np.interp(q, s, closed[:, 0])
    y = np.interp(q, s, closed[:, 1])
    return np.stack([x, y], axis=1)


def fit_polygon(coords_or_wkt, n_cp: int = N_CP_DEFAULT, n_dense: int = N_DENSE,
                requires_grad: bool = False, name: str | None = None) -> PadSpline:
    """Least-squares fit of a :class:`PadSpline` to a closed polygon boundary.

    The target boundary is resampled at ``n_dense`` arclength-uniform points
    (CCW, deterministic start vertex, see :func:`resample_boundary`) and the
    control points solve ``min_cp ||W cp - targets||_2``.

    Because the fitted curve is C^2, polygon corners are rounded: at
    ``n_cp = 12`` the two production pads (E01/E02) are reproduced to ~1.3-1.5%
    in area and ~18-26 um Hausdorff; the error falls below 10 um for
    ``n_cp >= 32``.  See tests/test_shapes.py::test_fit_real_pads.

    Parameters
    ----------
    coords_or_wkt : WKT string, shapely geometry, or (N,2) array
    n_cp : int
    n_dense : int
    requires_grad : bool
        Set on the returned control-point leaf tensor.
    name : str, optional
    """
    T = resample_boundary(coords_or_wkt, n_dense=n_dense)
    W = eval_matrix(n_cp, n_dense)
    cp, *_ = np.linalg.lstsq(W, T, rcond=None)
    C = torch.as_tensor(np.ascontiguousarray(cp), dtype=DTYPE)
    if _shoelace(torch.as_tensor(W, dtype=DTYPE) @ C) < 0:   # defensive
        C = torch.flip(C, dims=[0]).contiguous()
    C = C.clone()
    C.requires_grad_(bool(requires_grad))
    return PadSpline(C, n_dense=n_dense, normalize_orientation=False, name=name)


# --------------------------------------------------------------------------
# penalties -- all return a non-negative 0-dim torch tensor
# --------------------------------------------------------------------------
def orbit_overlap(spline: PadSpline, P, tau: float) -> torch.Tensor:
    """C4 self-overlap:  sum_{q=1..3} mean_j chi(y_j) * chi(R^q y_j).

    A pad must not overlap its own three rotated images.  ``P`` are the sample
    points (panel centroids in production).
    """
    Q = _as_points(P)
    chi0 = spline.coverage(Q, tau)
    tot = Q.new_zeros(())
    for q in (1, 2, 3):
        tot = tot + (chi0 * spline.coverage(rot90(Q, q), tau)).mean()
    return tot


def pair_overlap(spline_a: PadSpline, spline_b: PadSpline, P, tau: float) -> torch.Tensor:
    """Pad-pad overlap:  sum_{q=0..3} mean_j chi_a(y_j) * chi_b(R^q y_j)."""
    Q = _as_points(P)
    chi_a = spline_a.coverage(Q, tau)
    tot = Q.new_zeros(())
    for q in (0, 1, 2, 3):
        tot = tot + (chi_a * spline_b.coverage(rot90(Q, q), tau)).mean()
    return tot


def region_overlap(spline: PadSpline, poly_pts, tau: float) -> torch.Tensor:
    """Forbidden-region overlap: mean of chi over caller-supplied sample points.

    Used for the blade-foot keep-out (``poly_pts`` = points inside the four
    rotated foot rings, see :func:`blade_foot_polygons` /
    :func:`sample_polygon_interior`).
    """
    Q = _as_points(poly_pts)
    return spline.coverage(Q, tau).mean()


def containment(spline: PadSpline, lim: float = 0.48) -> torch.Tensor:
    """Chip containment: sum of hinge^2 of |cp| beyond +/- lim in either coord."""
    ex = torch.relu(spline.cp.abs() - float(lim))
    return (ex * ex).sum()


def min_area(spline: PadSpline, a_min: float) -> torch.Tensor:
    """Minimum-area penalty: hinge^2(a_min - area)."""
    ex = torch.relu(float(a_min) - spline.area())
    return ex * ex


# --------------------------------------------------------------------------
# convenience helpers (additions to the A3 contract)
# --------------------------------------------------------------------------
def load_pad_polygons(npz_path: str | None = None, kind: str = "full") -> dict:
    """Return {island_name: shapely Polygon} for the requested ``kind`` rows of
    ``dc_geometry/layout_polygons.npz`` (default the whole-island 'full' rows).
    Islands with several rows of that kind are unioned."""
    from shapely import wkt as _swkt
    from shapely.ops import unary_union

    if npz_path is None:
        npz_path = os.path.join(_REPO, "dc_geometry", "layout_polygons.npz")
    d = np.load(npz_path, allow_pickle=True)
    isl = np.asarray(d["island"]).astype(str)
    knd = np.asarray(d["kind"]).astype(str)
    wkts = np.asarray(d["wkt"]).astype(str)
    out: dict = {}
    for name in dict.fromkeys(isl[knd == kind]):
        geoms = [_swkt.loads(w) for w in wkts[(isl == name) & (knd == kind)]]
        out[name] = geoms[0] if len(geoms) == 1 else unary_union(geoms)
    return out


def blade_foot_polygons(npz_path: str | None = None, rot_deg: float = 45.0) -> list:
    """The four C4 copies of the blade-foot keep-out ring.

    ``blade_mesh.npz['foot_xy']`` stores the foot outline centred on the +x
    axis, BEFORE the +45 deg production rotation onto the diagonal
    (dc_mesh_builder.build_dc_geometry, blade_deg = 45).  This helper applies
    that rotation and returns ``[R^q foot for q in 0..3]`` as shapely polygons.
    """
    from shapely.geometry import Polygon
    from shapely.affinity import rotate as _rotate

    if npz_path is None:
        npz_path = os.path.join(_REPO, "dc_geometry", "blade_mesh.npz")
    fxy = np.asarray(np.load(npz_path, allow_pickle=True)["foot_xy"], dtype=float)
    th = np.deg2rad(float(rot_deg))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    foot0 = Polygon(fxy @ R.T)
    if not foot0.is_valid:                                   # pragma: no cover
        foot0 = foot0.buffer(0)
    return [_rotate(foot0, 90.0 * q, origin=(0, 0)) for q in range(4)]


def sample_polygon_interior(polys, spacing: float = 0.004,
                            shrink: float = 0.0) -> np.ndarray:
    """Grid-sample points strictly inside one or more shapely polygons.

    Parameters
    ----------
    polys : shapely geometry or iterable of geometries
    spacing : float, mm
    shrink : float, mm
        Negative buffer applied before sampling (use e.g. tau to keep samples
        away from the region boundary).

    Returns
    -------
    (npts, 2) float64 ndarray
    """
    from shapely import contains_xy
    from shapely.geometry.base import BaseGeometry
    from shapely.ops import unary_union

    if isinstance(polys, BaseGeometry):
        geoms: Sequence = [polys]
    else:
        geoms = list(polys)  # type: ignore[arg-type]
    U = unary_union(geoms)
    if shrink > 0:
        U = U.buffer(-float(shrink))
    if U.is_empty:
        return np.zeros((0, 2))
    x0, y0, x1, y1 = U.bounds
    nx = max(2, int(np.ceil((x1 - x0) / spacing)) + 1)
    ny = max(2, int(np.ceil((y1 - y0) / spacing)) + 1)
    gx = np.linspace(x0, x1, nx)
    gy = np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    m = contains_xy(U, X.ravel(), Y.ravel())
    return np.stack([X.ravel()[m], Y.ravel()[m]], axis=1)
