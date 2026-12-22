"""
dc_harmonics.py -- real solid harmonics, panel moment vectors, cylinder rms
weights and the C4 symmetry table for the DC pad inverse design (WP A2).

Units are the engine's: mm for lengths, volts for potentials.  The BEM kernel
of ``dc_bem_engine`` is the bare Laplace Green function

    Phi(x) = sum_j sigma_j int_{T_j} dA / |x - y|          (no 1/(4 pi eps0))

so a Dirichlet solve with volts on the metal returns sigma in "code units" and
every coefficient produced here is directly in volts.

CONVENTIONS
-----------
Real REGULAR solid harmonics, Racah / Schmidt semi-normalised, NO
Condon-Shortley phase:

    B_lm(u) = sqrt( (2 - delta_m0) (l-|m|)! / (l+|m|)! )
              * P_l^{|m|}(cos theta) * |u|^l * { cos(m phi)   m >= 0
                                               { sin(|m| phi) m <  0

with P_l^m the Ferrers function WITHOUT the (-1)^m phase.  Explicitly

    B_00 = 1
    B_10 = z,   B_11 = x,   B_1,-1 = y
    B_20 = z^2 - (x^2+y^2)/2,  B_21 = sqrt(3) x z,  B_2,-1 = sqrt(3) y z
    B_22 = (sqrt(3)/2)(x^2 - y^2),  B_2,-2 = sqrt(3) x y

Every B_lm is a homogeneous harmonic polynomial of degree l; they are built
here by a purely Cartesian recursion (no 1/r anywhere), so the evaluation is
exact at the origin and on the z axis.

    sectoral   B_mm  = d_m Re[(x+iy)^m],   B_m,-m = d_m Im[(x+iy)^m]
               d_0 = d_1 = 1,  d_m = d_{m-1} sqrt((2m-1)/(2m))  (m >= 2)
    vertical   B_lm  = (2l-1)/sqrt((l-m)(l+m)) * z * B_{l-1,m}
                       - sqrt((l-m-1)(l+m-1)/((l-m)(l+m))) * |u|^2 * B_{l-2,m}

THE IRREGULAR PARTNERS (derivation, not a remembered formula)
-------------------------------------------------------------
With a_lm = sqrt((2-delta_m0)(l-|m|)!/(l+|m|)!) the Legendre addition theorem

    P_l(cos gamma) = sum_{m=0}^{l} (2-delta_m0) (l-m)!/(l+m)!
                     P_l^m(cos th_1) P_l^m(cos th_2) cos(m(phi_1-phi_2))

and cos(m(phi_1-phi_2)) = cos m phi_1 cos m phi_2 + sin m phi_1 sin m phi_2
combine to the *unit-coefficient* identity

    sum_{m=-l}^{l} B_lm(x) B_lm(y) = |x|^l |y|^l P_l(cos gamma).

Feeding that into 1/|x-y| = sum_l |x|^l |y|^{-(l+1)} P_l(cos gamma) gives

    1/|x-y| = sum_{l,m} B_lm(x) * B_lm(y) / |y|^{2l+1}        (|x| < |y|)

i.e. the constant asked for in the interface is IDENTICALLY ONE:

    I_lm(y) = N_lm * B_lm(y)/|y|^{2l+1}   with   N_lm = 1 for all (l, m).

(That is the defining property of the Racah normalisation; it is what makes
this the convenient basis for a BEM multipole extraction.)  The tests verify
this numerically to ~1e-13 and check the geometric convergence rate.

MOMENT VECTORS
--------------
For a panel set {T_j} carrying densities sigma_j and an expansion centre x0
with length scale r0,

    Phi(x) = sum_j sigma_j int_{T_j} dA/|x-y|
           = sum_n [ r0^{l_n} sum_j sigma_j int_{T_j} I_n(y-x0) dA ] B_n(u),
      u = (x - x0)/r0,

by homogeneity B_n(x-x0) = r0^{l_n} B_n(u).  ``moment_vectors`` returns

    F[n, j] = r0^{l_n} * sum_{sub} I_n(y_sub - x0) * A_sub

(subdivided-centroid quadrature, ordering inherited from
``dc_bem_engine.subdivide``), so that  c = F @ sigma  with sigma the panel
charge DENSITY vector -- the areas are already inside F.

Because the same subdivided centroid rule is used by
``dc_bem_engine.C4Solution.V(..., near_correct=False)``, the truncated
reconstruction sum_n c_n B_n(u) reproduces that evaluator to the multipole
truncation error alone (test T-D).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    'X0_DEFAULT', 'R0_DEFAULT', 'UM',
    'ncoef', 'lm_index', 'index_of', 'degrees', 'orders', 'coeff_labels',
    'subdivide_np', 'rot_z_np',
    'solid_harmonics', 'irregular_solid_harmonics',
    'moment_vectors', 'moment_vectors_rotated', 'point_charge_moments',
    'rotation_matrix', 'cylinder_rms_weights', 'cylinder_points',
    'fit_coefficients', 'symmetry_table', 'sector_of_order', 'sector_mask',
]

# ----------------------------------------------------------------- constants
UM = 1.0e-3                                  # 1 micrometre in mm
R0_DEFAULT = 1.0e-3                          # r0 = 1 um, in mm
X0_DEFAULT = np.array([0.0, 0.0, 0.180])     # RF null of the design of record


# ================================================================= indexing
def ncoef(lmax: int) -> int:
    """Number of coefficients up to (and including) degree ``lmax``."""
    lmax = int(lmax)
    if lmax < 0:
        raise ValueError('lmax must be >= 0')
    return (lmax + 1) ** 2


def lm_index(lmax: int) -> List[Tuple[int, int]]:
    """Ordered [(l, m)], m = -l..l for l = 0..lmax.

    m < 0 is the sin(|m| phi) partner, m >= 0 the cos(m phi) one.  The flat
    index is n = l^2 + l + m (see :func:`index_of`).
    """
    lmax = int(lmax)
    if lmax < 0:
        raise ValueError('lmax must be >= 0')
    return [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]


def index_of(l: int, m: int) -> int:
    """Flat coefficient index of (l, m):  n = l^2 + l + m."""
    l = int(l)
    m = int(m)
    if l < 0 or abs(m) > l:
        raise ValueError(f'invalid (l, m) = ({l}, {m})')
    return l * l + l + m


def degrees(lmax: int) -> np.ndarray:
    """(ncoef,) int array of l for each flat index."""
    return np.array([l for l, _ in lm_index(lmax)], dtype=np.int64)


def orders(lmax: int) -> np.ndarray:
    """(ncoef,) int array of m for each flat index (signed)."""
    return np.array([m for _, m in lm_index(lmax)], dtype=np.int64)


def coeff_labels(lmax: int) -> List[str]:
    """['c00', 's11', 'c10', 'c11', ...] -- 'c' = cos(m phi), 's' = sin(|m|)."""
    out = []
    for l, m in lm_index(lmax):
        tag = 'c' if m >= 0 else 's'
        if l < 10 and abs(m) < 10:
            out.append(f'{tag}{l}{abs(m)}')
        else:
            out.append(f'{tag}{l},{abs(m)}')
    return out


def _r0_pow(lmax: int, r0: float) -> np.ndarray:
    """(ncoef,) array of r0**l."""
    return np.power(float(r0), degrees(lmax).astype(np.float64))


# ======================================================== geometry utilities
def rot_z_np(q: int) -> np.ndarray:
    """Exact (entries in {0, +-1}) rotation by q*90 deg about z.

    Bit-identical to ``dc_bem_engine.rot_z`` -- replicated so that this module
    stays a pure-numpy dependency of the optimisation stack.
    """
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][int(q) % 4]
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def subdivide_np(tris: np.ndarray, levels: int = 1) -> np.ndarray:
    """(N,3,3) -> (4^levels*N,3,3) midpoint subdivision.

    numpy replica of ``dc_bem_engine.subdivide`` (same arithmetic, same
    ordering: the children of parent j sit at indices j, j+N, j+2N, ...).
    """
    T = np.asarray(tris, dtype=np.float64)
    for _ in range(int(levels)):
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = np.concatenate([
            np.stack([a, ab, ca], axis=1),
            np.stack([ab, b, bc], axis=1),
            np.stack([ca, bc, c], axis=1),
            np.stack([ab, bc, ca], axis=1)], axis=0)
    return T


def _to_np(a) -> np.ndarray:
    if hasattr(a, 'detach'):                      # torch tensor
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


def _as_tris(tris) -> np.ndarray:
    T = _to_np(tris)
    if T.ndim == 2 and T.shape == (3, 3):
        T = T[None]
    if T.ndim != 3 or T.shape[1:] != (3, 3):
        raise ValueError(f'tris must be (N,3,3), got {tuple(T.shape)}')
    return T


def _as_pts(X) -> np.ndarray:
    A = _to_np(X)
    return np.ascontiguousarray(A.reshape(-1, 3))


# ================================================== regular solid harmonics
def solid_harmonics(X, lmax: int, out: Optional[np.ndarray] = None
                    ) -> np.ndarray:
    """Real regular solid harmonics B_lm at the points X.

    Parameters
    ----------
    X     : (P,3) or (3,) array-like, mm (or already in r0 units -- the
            routine is scale free and homogeneous of degree l).
    lmax  : maximum degree.

    Returns
    -------
    (P, ncoef) float64 array, column n = B_n(X) with n = index_of(l, m).

    Pure Cartesian recursion: no division by |X|, exact at the origin and on
    the z axis, and every column is an exactly homogeneous polynomial.
    """
    lmax = int(lmax)
    A = _as_pts(X)
    P = A.shape[0]
    nc = ncoef(lmax)
    B = np.zeros((P, nc), dtype=np.float64) if out is None else out
    if out is not None and B.shape != (P, nc):
        raise ValueError('out has the wrong shape')

    x, y, z = A[:, 0], A[:, 1], A[:, 2]
    r2 = x * x + y * y + z * z

    ux = np.ones(P)          # Re[(x+iy)^m]
    uy = np.zeros(P)         # Im[(x+iy)^m]
    dm = 1.0                 # sectoral normalisation d_m
    for m in range(lmax + 1):
        if m > 0:
            ux, uy = x * ux - y * uy, x * uy + y * ux
            dm = 1.0 if m == 1 else dm * np.sqrt((2.0 * m - 1.0) / (2.0 * m))

        Bc = dm * ux
        B[:, index_of(m, m)] = Bc
        Bc_pp = np.zeros(P)
        if m:
            Bs = dm * uy
            B[:, index_of(m, -m)] = Bs
            Bs_pp = np.zeros(P)

        for l in range(m + 1, lmax + 1):
            a = (2.0 * l - 1.0) / np.sqrt(float((l - m) * (l + m)))
            b = np.sqrt((l - m - 1.0) * (l + m - 1.0)
                        / float((l - m) * (l + m)))
            Bc_n = a * (z * Bc) - b * (r2 * Bc_pp)
            B[:, index_of(l, m)] = Bc_n
            Bc_pp, Bc = Bc, Bc_n
            if m:
                Bs_n = a * (z * Bs) - b * (r2 * Bs_pp)
                B[:, index_of(l, -m)] = Bs_n
                Bs_pp, Bs = Bs, Bs_n
    return B


def irregular_solid_harmonics(Y, lmax: int) -> np.ndarray:
    """Real IRREGULAR solid harmonics I_lm at the points Y.

    Derived (see module docstring) -- the Racah normalisation makes the
    addition-theorem constant unity:

        I_lm(y) = B_lm(y) / |y|^{2l+1},

        1/|x-y| = sum_{l,m} B_lm(x) I_lm(y)      for |x| < |y|.

    Returns (P, ncoef).  Singular at y = 0 (raises).
    """
    lmax = int(lmax)
    A = _as_pts(Y)
    B = solid_harmonics(A, lmax)
    r = np.linalg.norm(A, axis=1)
    if not np.all(r > 0.0):
        raise ValueError('irregular solid harmonics are singular at y = 0')
    inv = 1.0 / r
    inv2 = inv * inv
    s = inv.copy()                              # r^{-(2l+1)}, l = 0
    out = np.empty_like(B)
    for l in range(lmax + 1):
        lo, hi = l * l, (l + 1) * (l + 1)
        out[:, lo:hi] = B[:, lo:hi] * s[:, None]
        s = s * inv2
    return out


# ============================================================ moment vectors
def moment_vectors(tris, x0=X0_DEFAULT, lmax: int = 8, r0: float = R0_DEFAULT,
                   subdiv: int = 2) -> np.ndarray:
    """Panel moment vectors F (ncoef, T).

        F[n, j] = r0^{l_n} * sum_{sub of T_j} I_n(y_sub - x0) * A_sub

    so that for a BEM charge-DENSITY solution sigma (code units)

        c = F @ sigma           (volts)
        Phi(x) ~ sum_n c_n B_n((x - x0)/r0).

    The area factors are already inside F.  ``subdiv`` is the midpoint
    subdivision level (4**subdiv sub-triangles per panel) and reproduces the
    ordering/arithmetic of ``dc_bem_engine.subdivide``.
    """
    lmax = int(lmax)
    T = _as_tris(tris)
    nt = T.shape[0]
    x0 = _to_np(x0).reshape(3)
    nc = ncoef(lmax)
    F = np.zeros((nc, nt), dtype=np.float64)
    if nt == 0:
        return F
    S = subdivide_np(T, int(subdiv))
    nsub = S.shape[0] // nt
    for k in range(nsub):                       # chunk = one child slot
        Sk = S[k * nt:(k + 1) * nt]
        cen = Sk.mean(axis=1) - x0
        cr = np.cross(Sk[:, 1] - Sk[:, 0], Sk[:, 2] - Sk[:, 0])
        area = 0.5 * np.linalg.norm(cr, axis=1)
        I = irregular_solid_harmonics(cen, lmax)
        F += (I * area[:, None]).T
    F *= _r0_pow(lmax, r0)[:, None]
    return F


def moment_vectors_rotated(tris, x0=X0_DEFAULT, lmax: int = 8,
                           r0: float = R0_DEFAULT, q: int = 0,
                           subdiv: int = 2) -> np.ndarray:
    """Moment vectors of the panels rotated by R^q (+90 deg * q about z).

    The triangles really are rotated (exact +-1 rotation matrix), so this is
    the moment set of copy q of a C4 orbit.  x0 is expected on the z axis --
    then R^q x0 = x0 and the result equals ``rotation_matrix(lmax, q) @
    moment_vectors(tris, ...)`` exactly (verified in the tests).
    """
    R = rot_z_np(q)
    return moment_vectors(_as_tris(tris) @ R.T, x0, lmax, r0, subdiv)


def point_charge_moments(Y, x0=X0_DEFAULT, lmax: int = 8,
                         r0: float = R0_DEFAULT) -> np.ndarray:
    """Moment vectors of unit POINT charges sitting at Y (P,3).

    Returns (ncoef, P) with column p = r0^{l} I_n(y_p - x0); for charges q
    (code units, i.e. Phi = sum_p q_p/|x-y_p|) the coefficients are
    ``point_charge_moments(Y, ...) @ q``.
    """
    lmax = int(lmax)
    A = _as_pts(Y)
    x0 = _to_np(x0).reshape(3)
    I = irregular_solid_harmonics(A - x0, lmax)          # (P, nc)
    return I.T * _r0_pow(lmax, r0)[:, None]


# ================================================================= rotations
def rotation_matrix(lmax: int, q: int) -> np.ndarray:
    """(ncoef, ncoef) matrix D with B_n(R^q u) = sum_n' D[n,n'] B_n'(u).

    R^q is +90 deg * q about z, i.e. phi -> phi + q pi/2, so the only mixing
    is inside a fixed (l, |m|) pair:

        B_{l, m}(R u) = cos(m a) B_{l, m}(u) - sin(m a) B_{l,-m}(u)   (m > 0)
        B_{l,-m}(R u) = cos(m a) B_{l,-m}(u) + sin(m a) B_{l, m}(u)

    with a = q pi/2, so cos/sin are exactly 0, +-1 (integer table used).
    The same D applies to I_lm and hence to the moment vectors.
    """
    lmax = int(lmax)
    q = int(q) % 4
    nc = ncoef(lmax)
    C = (1, 0, -1, 0)
    S = (0, 1, 0, -1)
    D = np.zeros((nc, nc), dtype=np.float64)
    for l, m in lm_index(lmax):
        i = index_of(l, m)
        if m == 0:
            D[i, i] = 1.0
            continue
        mu = abs(m)
        t = (mu * q) % 4
        c, s = float(C[t]), float(S[t])
        if m > 0:
            D[i, index_of(l, m)] = c
            D[i, index_of(l, -m)] = -s
        else:
            D[i, index_of(l, m)] = c
            D[i, index_of(l, mu)] = s
    return D


# ============================================================ cylinder norms
def cylinder_rms_weights(lmax: int, radius: float = 1.0,
                         half_height: float = 1.0, n: int = 48) -> np.ndarray:
    """w[n] = rms of B_n over the cylinder |u_xy| <= radius, |u_z| <= h.

    u is in r0 units, so the defaults (1, 1) are the 1 um x 1 um region of
    interest when r0 = 1 um.  Tensor-product quadrature: Gauss-Legendre in
    r (with the r dr weight) and in z, uniform midpoint in phi (spectrally
    exact for the trigonometric factor).  w[0] = 1 exactly (B_00 = 1).
    """
    lmax = int(lmax)
    n = int(n)
    xr, wr = np.polynomial.legendre.leggauss(n)
    r = radius * 0.5 * (xr + 1.0)
    w_r = wr * (radius * 0.5) * r                      # r dr
    ph = 2.0 * np.pi * (np.arange(n) + 0.5) / n
    w_p = np.full(n, 2.0 * np.pi / n)
    xz, wz = np.polynomial.legendre.leggauss(n)
    z = half_height * xz
    w_z = wz * half_height

    Rg, Pg, Zg = np.meshgrid(r, ph, z, indexing='ij')
    U = np.stack([Rg * np.cos(Pg), Rg * np.sin(Pg), Zg], axis=-1).reshape(-1, 3)
    W = (w_r[:, None, None] * w_p[None, :, None] * w_z[None, None, :]).ravel()

    B = solid_harmonics(U, lmax)
    msq = (B * B * W[:, None]).sum(axis=0)
    msq = msq / msq[0]          # msq[0] == quadrature volume: w[0] = 1 exactly
    return np.sqrt(np.maximum(msq, 0.0))


def cylinder_points(x0=X0_DEFAULT, r0: float = R0_DEFAULT,
                    radius_um: float = 1.0, half_height_um: float = 1.0,
                    n: int = 6, n_r: Optional[int] = None,
                    n_phi: Optional[int] = None,
                    n_z: Optional[int] = None) -> np.ndarray:
    """Sample points (mm) filling the cylindrical region of interest.

    The cylinder has PHYSICAL radius ``radius_um`` micrometres and half height
    ``half_height_um`` micrometres about x0; r0 only sets the u-space extent
    (radius_um*1e-3/r0), so with the default r0 = 1 um the region is the unit
    u-cylinder of the plan.

    Grid: ``n_r`` radii (uniform, excluding 0), ``n_phi`` azimuths (uniform,
    default 4n+1 so that harmonics up to |m| = 2n are unaliased), ``n_z``
    heights (uniform, default 2n+1), plus the axis line.  Defaults give
    (4n+1)*n*(2n+1) + (2n+1) points; n = 6 -> 1963, enough to least-squares
    fit up to lmax = 12.
    """
    x0 = _to_np(x0).reshape(3)
    n = int(n)
    n_r = int(n_r) if n_r else n
    n_z = int(n_z) if n_z else 2 * n + 1
    n_phi = int(n_phi) if n_phi else 4 * n + 1
    rad = radius_um * UM / float(r0)
    hh = half_height_um * UM / float(r0)
    r = rad * np.arange(1, n_r + 1) / n_r
    ph = 2.0 * np.pi * np.arange(n_phi) / n_phi
    z = np.linspace(-hh, hh, n_z)
    Rg, Pg, Zg = np.meshgrid(r, ph, z, indexing='ij')
    U = np.stack([Rg * np.cos(Pg), Rg * np.sin(Pg), Zg], axis=-1).reshape(-1, 3)
    axis = np.stack([np.zeros(n_z), np.zeros(n_z), z], axis=-1)
    U = np.concatenate([U, axis], axis=0)
    return x0[None, :] + float(r0) * U


def fit_coefficients(points, values, x0=X0_DEFAULT, lmax: int = 8,
                     r0: float = R0_DEFAULT, rcond: Optional[float] = None,
                     return_info: bool = False):
    """Least-squares fit of c_n from sampled potential values (cross-check).

    Solves  min_c || B((points-x0)/r0) c - values ||_2 with per-column
    equilibration (the columns span 8+ orders of magnitude for a small
    region, and the scaling buys ~4 digits).

    Returns c (ncoef,), or (c, info) with info = dict(residual, rank, cond).
    """
    lmax = int(lmax)
    U = (_as_pts(points) - _to_np(x0).reshape(3)) / float(r0)
    v = _to_np(values).ravel()
    A = solid_harmonics(U, lmax)
    if A.shape[0] != v.size:
        raise ValueError('points and values length mismatch')
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0.0] = 1.0
    sol, *_ = np.linalg.lstsq(A / scale[None, :], v, rcond=rcond)
    c = sol / scale
    if not return_info:
        return c
    res = A @ c - v
    sv = np.linalg.svd(A / scale[None, :], compute_uv=False)
    info = dict(residual=float(np.linalg.norm(res)),
                max_abs_residual=float(np.abs(res).max() if res.size else 0.0),
                cond=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf)
    return c, info


# ============================================================ C4 selection
def sector_of_order(m: int) -> Tuple[int, ...]:
    """The C4 irrep(s) k in 0..3 that can excite azimuthal order m."""
    mm = abs(int(m)) % 4
    return tuple(k for k in range(4) if mm in (k % 4, (-k) % 4))


def symmetry_table(lmax: int) -> Dict[int, List[Tuple[int, int]]]:
    """k -> [(l, m)] excitable by a C4 irrep-k voltage pattern.

    A drive in irrep k (voltages ~ i^{k q} on copy q) produces only azimuthal
    orders m == +-k (mod 4):

        k = 0 : |m| in {0, 4, 8, ...}
        k = 1 : all odd |m|
        k = 2 : |m| in {2, 6, 10, ...}
        k = 3 : all odd |m|   (the conjugate of k = 1)

    Both signs of m (cos AND sin) appear -- the geometry is chiral, there is
    no mirror plane to kill the sin partners.
    """
    tab: Dict[int, List[Tuple[int, int]]] = {}
    for k in range(4):
        allowed = {k % 4, (-k) % 4}
        tab[k] = [(l, m) for l, m in lm_index(lmax) if abs(m) % 4 in allowed]
    return tab


def sector_mask(lmax: int, k: int) -> np.ndarray:
    """(ncoef,) bool mask of the coefficients a C4 irrep-k drive can excite."""
    allowed = {int(k) % 4, (-int(k)) % 4}
    return np.array([abs(m) % 4 in allowed for _, m in lm_index(lmax)],
                    dtype=bool)
