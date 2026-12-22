"""
trap_lib.py -- Extracted from openAM_electronTrapParameterization_newXparam.ipynb
Auto-generated; contains all function/class definitions needed to drive the
ion-trap inverse design workflow from scripts (no notebook required).
Source cells: [0, 3, 5, 7, 8, 9, 11, 13, 14, 15, 17, 19, 21, 26, 27, 28, 29, 30, 31, 32, 33, 40, 46, 47]
"""

# ============== notebook cell 0 ==============
import numpy as np
import os
import math
from matplotlib import pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
from copy import deepcopy
import re
from pathlib import Path
from datetime import datetime
import threading
import scipy
_COMSOL_LOCK = threading.Lock()
import mph  # pip install mph; requires COMSOL + LiveLink for MATLAB/Java API access
import pickle
from scipy.interpolate import RBFInterpolator,CloughTocher2DInterpolator,LinearNDInterpolator
from scipy.optimize import curve_fit
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
import shutil
def add_colorbar(fig,ax,im):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    return fig,ax
def fullprint(*args, **kwargs):
  from pprint import pprint
  import numpy
  opt = numpy.get_printoptions()
  numpy.set_printoptions(threshold=numpy.inf)
  pprint(*args, **kwargs)
  numpy.set_printoptions(**opt)

# ============== notebook cell 3 ==============
def inflateCurve(
    X, Y, distance, direction='left',
    normLine=((0.0, 0.0), (1.0, 1.0)),
    safety=0.99, eps=1e-12, neighbor_ignore=3,
    return_meta=False,
):
    """
    Inflate a 2D curve by an offset that is as close as possible to `distance`
    while avoiding self-intersections (on the discretized polyline).

    The reference 'left/right' side is defined relative to an arbitrary line
    given by two points normLine[0], normLine[1].

    Args
    ----
    X, Y : 1D torch tensors (length N)
        Base control points of the curve.
    distance : float or 0-D tensor
        Requested offset magnitude (in length units).
    direction : {'left', 'right'}
        'left'  = further from the reference line
        'right' = closer to the reference line
    normLine : array-like shape (2,2)
        [[x0, y0], [x1, y1]] defining the reference line.
        This argument is treated as constant (no gradients).
        For the old x=y behavior, use ((0,0),(1,1)).
    safety : float in (0, 1]
        Safety factor multiplying the geometric reach bound.
    neighbor_ignore : int
        How many neighbors along the curve to ignore in the global
        self-distance check.
    return_meta : bool
        If True, also return (effective_distance, reach_safe).

    Returns
    -------
    Xinflated, Yinflated : 1D tensors of length 2N
    (optional) dist_eff, reach_safe : 0-D tensors
    """
    if X.ndim != 1 or Y.ndim != 1:
        raise ValueError("X and Y must be 1D tensors")
    if X.shape != Y.shape:
        raise ValueError("X and Y must have the same shape")
    if direction not in ("left", "right"):
        raise ValueError("direction must be 'left' or 'right'")
    N = X.shape[0]
    if N < 2:
        raise ValueError("Need at least two points to define a curve")

    device = X.device
    dtype = X.dtype
    M = 2 * N

    # -------------------------------------------------------------
    # Reference line as constant tensor (no grad)
    # -------------------------------------------------------------
    line_t = torch.as_tensor(normLine, device=device, dtype=dtype)
    if line_t.shape != (2, 2):
        raise ValueError("normLine must have shape (2,2)")
    line = line_t.detach()              # ensure no grads
    p0 = line[0]                        # (2,)
    p1 = line[1]                        # (2,)
    d = p1 - p0                         # direction vector of line
    dd = (d * d).sum()
    if dd < eps:
        raise ValueError("normLine points must be distinct")

    # -------------------------------------------------------------
    # 1) Densify the base curve to 2N points (piecewise-linear)
    # -------------------------------------------------------------
    idxs = torch.linspace(0.0, float(N - 1), steps=M, device=device, dtype=dtype)
    idx0 = torch.floor(idxs).long()
    idx1 = torch.clamp(idx0 + 1, max=N - 1)
    t = idxs - idx0.to(dtype)

    X0 = X[idx0]
    X1 = X[idx1]
    Y0 = Y[idx0]
    Y1 = Y[idx1]

    X_base = (1.0 - t) * X0 + t * X1
    Y_base = (1.0 - t) * Y0 + t * Y1

    # -------------------------------------------------------------
    # 2) Tangents and base normals
    # -------------------------------------------------------------
    dX = torch.empty_like(X_base)
    dY = torch.empty_like(Y_base)

    dX[1:-1] = 0.5 * (X_base[2:] - X_base[:-2])
    dY[1:-1] = 0.5 * (Y_base[2:] - Y_base[:-2])
    dX[0]    = X_base[1]  - X_base[0]
    dY[0]    = Y_base[1]  - Y_base[0]
    dX[-1]   = X_base[-1] - X_base[-2]
    dY[-1]   = Y_base[-1] - Y_base[-2]

    tan_norm = torch.sqrt(dX * dX + dY * dY + eps)
    tx = dX / tan_norm
    ty = dY / tan_norm

    # Left-hand normal from tangent orientation
    n0x = -ty
    n0y =  tx

    # -------------------------------------------------------------
    # 3) Decide which side is "toward" vs "away" from reference line
    # -------------------------------------------------------------
    P = torch.stack([X_base, Y_base], dim=-1)  # (M,2)

    # Vector from p0 to each point
    w = P - p0                                 # (M,2)
    dd_line = dd + eps
    t_line = (w * d).sum(dim=-1) / dd_line     # (M,)
    P_proj = p0 + t_line.unsqueeze(-1) * d     # (M,2)

    # Vector from point toward the line
    v_to_line = P_proj - P                     # (M,2)
    v_norm = torch.sqrt((v_to_line * v_to_line).sum(dim=-1) + eps)
    n_toward_line = v_to_line / v_norm.unsqueeze(-1)  # (M,2)

    # Compare base normal field with toward-line direction
    cos0 = n0x * n_toward_line[:, 0] + n0y * n_toward_line[:, 1]
    toward_mask = cos0 > 0

    n_toward_x = torch.where(toward_mask, n0x, -n0x)
    n_toward_y = torch.where(toward_mask, n0y, -n0y)
    n_away_x   = -n_toward_x
    n_away_y   = -n_toward_y

    # -------------------------------------------------------------
    # 4) Geometric reach: curvature + global self-distance
    # -------------------------------------------------------------
    # 4a) Curvature-based radius via 3-point circles
    Pim1 = P[:-2]
    Pi   = P[1:-1]
    Pip1 = P[2:]

    a = torch.sqrt(((Pi   - Pim1)**2).sum(-1) + eps)
    b = torch.sqrt(((Pip1 - Pi  )**2).sum(-1) + eps)
    c = torch.sqrt(((Pip1 - Pim1)**2).sum(-1) + eps)

    v1 = Pi   - Pim1
    v2 = Pip1 - Pim1
    cross = torch.abs(v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0])

    radius_mid = (a * b * c) / (2.0 * cross + eps)
    maxR = torch.tensor(1e6, dtype=dtype, device=device)
    radius_mid = torch.clamp(radius_mid, max=maxR)

    radius = torch.empty(M, dtype=dtype, device=device)
    radius[1:-1] = radius_mid
    radius[0]    = radius_mid[0]
    radius[-1]   = radius_mid[-1]

    r_curv_min = radius.min()

    # 4b) Global self-distance (excluding local neighbors)
    XX = X_base.view(M, 1)
    YY = Y_base.view(M, 1)
    dXX = XX - XX.T
    dYY = YY - YY.T
    D = torch.sqrt(dXX * dXX + dYY * dYY + eps)

    idx = torch.arange(M, device=device)
    mask = torch.ones_like(D, dtype=torch.bool)
    for k in range(-neighbor_ignore, neighbor_ignore + 1):
        if k == 0:
            mask[idx, idx] = False
        elif k > 0:
            mask[idx[k:], idx[:-k]] = False
        else:
            kk = -k
            mask[idx[:-kk], idx[kk:]] = False

    D_masked = torch.where(mask, D, maxR)
    dist_min = D_masked.min()
    r_self_min = 0.5 * dist_min

    # Discrete reach ~ min(curvature radius, half self-distance)
    reach = torch.minimum(r_curv_min, r_self_min)
    reach_safe = safety * reach

    # -------------------------------------------------------------
    # 5) Clamp requested distance to reach_safe
    # -------------------------------------------------------------
    if not isinstance(distance, torch.Tensor):
        dist_req = torch.tensor(float(distance), device=device, dtype=dtype)
    else:
        dist_req = distance.to(device=device, dtype=dtype)

    dist_mag = torch.abs(dist_req)
    scale = torch.minimum(torch.ones_like(dist_mag), reach_safe / (dist_mag + eps))
    dist_eff_mag = dist_mag * scale

    if direction == "left":
        nx, ny = n_away_x, n_away_y      # further from line
    else:
        nx, ny = n_toward_x, n_toward_y  # closer to line

    sign = torch.sign(dist_req + eps)
    dist_eff = dist_eff_mag * sign
    dist_vec = dist_eff.expand_as(X_base)

    Xinflated = X_base + dist_vec * nx
    Yinflated = Y_base + dist_vec * ny

    if return_meta:
        return Xinflated, Yinflated, dist_eff, reach_safe
    else:
        return Xinflated, Yinflated

# ============== notebook cell 5 ==============
import torch

def dispalcement2coordinates(disp, Xbase, Ybase, normLine, eps=1e-12):
    """
    Move points (Xbase, Ybase) along the direction normal to a given line
    by a signed distance disp[i] for each point.

    The line is defined by two points normLine[0] and normLine[1].
    For each point, we:
        - project it onto the line,
        - take the vector from the projection to the point as the
          local normal direction (from line toward point),
        - move along that normal by disp[i].

    Positive disp moves the point further from the line.
    Negative disp moves it toward (and possibly across) the line.

    Args
    ----
    disp    : 1D tensor of length N
    Xbase   : 1D tensor of length N
    Ybase   : 1D tensor of length N
    normLine: array-like of shape (2, 2)
              [[x0, y0],
               [x1, y1]] defining the reference line

    Returns
    -------
    Xdisp, Ydisp : 1D tensors of length N
        Displaced coordinates.
    """
    # Basic checks
    if disp.ndim != 1 or Xbase.ndim != 1 or Ybase.ndim != 1:
        raise ValueError("disp, Xbase, and Ybase must all be 1D tensors")
    if not (disp.shape == Xbase.shape == Ybase.shape):
        raise ValueError("disp, Xbase, and Ybase must all have the same shape")

    device = Xbase.device
    dtype = Xbase.dtype

    # Make sure disp is on the same device/dtype
    disp = disp.to(device=device, dtype=dtype)

    # Convert normLine to a constant tensor (no gradient needed)
    line = torch.as_tensor(normLine, device=device, dtype=dtype)  # shape (2, 2)
    if line.shape != (2, 2):
        raise ValueError("normLine must have shape (2, 2)")

    p0 = line[0]           # (2,)
    p1 = line[1]           # (2,)
    d  = p1 - p0           # direction vector of the line, (2,)

    # Stack points into (N, 2)
    P = torch.stack([Xbase, Ybase], dim=-1)  # (N, 2)

    # Vector from p0 to each point
    w = P - p0  # (N, 2)

    # Project w onto the line direction d
    # t_i = (w_i · d) / (d · d)
    dd = (d * d).sum() + eps  # scalar
    t = (w * d).sum(dim=-1) / dd  # (N,)

    # Projection of P onto the line
    P_proj = p0 + t.unsqueeze(-1) * d  # (N, 2)

    # Perpendicular component: from line to point
    w_perp = P - P_proj  # (N, 2)

    # Unit normal from line toward point
    n_norm = torch.sqrt((w_perp * w_perp).sum(dim=-1) + eps)  # (N,)
    n = w_perp / n_norm.unsqueeze(-1)  # (N, 2)

    # Apply signed displacement along that normal
    disp_col = disp.view(-1, 1)  # (N, 1)
    P_disp = P + disp_col * n    # (N, 2)

    Xdisp = P_disp[:, 0]
    Ydisp = P_disp[:, 1]

    return Xdisp, Ydisp


# ============== notebook cell 7 ==============
def writeToInterpCurveFile(X,Y,fileName):
    X,Y=list(X),list(Y)
    with open(fileName,'w') as f:
        for i,(x,y) in enumerate(zip(X,Y)):
            try:
                x,y=x.item(),y.item()
            except:
                pass
            f.write(str(x)+' '+str(y)+ ' '+'off\n')
    return

# ============== notebook cell 8 ==============


def readInComsolFile(fileName):
    """
    Read a whitespace-separated COMSOL-exported .txt file and return a NumPy array.

    Features:
    - Drops all header lines beginning with '%'.
    - Handles real numbers and COMSOL complex format using 'i' as imaginary unit,
      e.g.  "1.23-4.5E-6i" or "3.0+0.2i".
    - NaN tokens are converted to np.nan.
    - Returns float array if all entries are real; complex array otherwise.

    Parameters
    ----------
    fileName : str or path-like
        Path to the COMSOL-exported text file.

    Returns
    -------
    np.ndarray
        Array of shape (N, ncols). dtype float or complex.
    """

    def _parse_token(tok: str):
        t = tok.strip()
        if not t:
            return np.nan

        tl = t.lower()
        if tl == "nan":
            return np.nan

        # COMSOL uses 'i' for imaginary unit. Convert to python's 'j'.
        if "i" in tl or "j" in tl:
            # handle bare +/- i
            if tl in ("i", "+i"):
                return 1j
            if tl == "-i":
                return -1j
            t_py = t.replace("I", "j").replace("i", "j")
            return complex(t_py)

        return float(t)

    rows = []
    any_complex = False

    with open(fileName, "r") as f:
        for line in f:
            s = line.strip()
            # Skip headers and blank lines
            if not s or s.startswith("%"):
                continue

            parts = s.split()
            vals = [_parse_token(p) for p in parts]
            if any(isinstance(v, complex) for v in vals):
                any_complex = True
            rows.append(vals)

    if not rows:
        return np.empty((0, 0), dtype=float)

    # Ensure rectangular array (pad short rows if any)
    ncols = max(len(r) for r in rows)
    for r in rows:
        if len(r) < ncols:
            r.extend([np.nan] * (ncols - len(r)))

    dtype = complex if any_complex else float
    return np.array(rows, dtype=dtype)


# ============== notebook cell 9 ==============
def writeOutComsolFile(fileName, data, header=None, delimiter=" ",
                       precision=15, uppercase_E=True, newline="\n"):
    """
    Write a NumPy array to a whitespace-separated COMSOL-style .txt file.

    Features:
    - Optional header lines, each prefixed with '%', matching COMSOL export style.
    - Writes real numbers and complex numbers in COMSOL complex format using 'i',
      e.g. "1.23-4.5E-6i" or "3.0+0.2i".
    - NaNs written as "NaN"; infinities written as "Inf"/"-Inf".
    - Accepts 1D or 2D arrays. 1D is written as a single-column table.

    Parameters
    ----------
    fileName : str or path-like
        Output path.
    data : array-like
        1D or 2D data to write.
    header : None, str, or list[str]
        If str, may contain newlines; each line will be written as a COMSOL header
        line prefixed by '% '.
    delimiter : str
        Token separator (default: single space).
    precision : int
        Significant digits for real/imag parts (default: 15).
    uppercase_E : bool
        If True, exponent marker will be 'E' instead of 'e'.
    newline : str
        Line ending to use (default: '\\n').

    Returns
    -------
    None
    """

    arr = np.asarray(data)

    if arr.ndim == 0:
        raise ValueError("data must be 1D or 2D (got scalar).")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"data must be 1D or 2D (got ndim={arr.ndim}).")

    def _fmt_real(x: float) -> str:
        # Normalize -0.0 to 0.0
        if x == 0.0:
            x = 0.0
        if np.isnan(x):
            return "NaN"
        if np.isposinf(x):
            return "Inf"
        if np.isneginf(x):
            return "-Inf"
        s = f"{x:.{precision}g}"
        if uppercase_E:
            s = s.replace("e", "E")
        return s

    def _fmt_token(v) -> str:
        # Handle numpy scalars / python scalars / object dtypes
        if isinstance(v, (np.generic,)):
            v = v.item()

        # Complex
        if isinstance(v, complex):
            a = float(v.real)
            b = float(v.imag)

            # If imag is exactly zero, write as real token (COMSOL exports often do this)
            if b == 0.0:
                return _fmt_real(a)

            # Pure imaginary
            if a == 0.0:
                if b == 1.0:
                    return "i"
                if b == -1.0:
                    return "-i"
                return _fmt_real(b) + "i"

            # General case: a +/- bi
            sign = "+" if b >= 0.0 else "-"
            bb = abs(b)
            if bb == 1.0:
                bstr = "i"
            else:
                bstr = _fmt_real(bb) + "i"
            return _fmt_real(a) + sign + bstr

        # Real (including ints/floats)
        try:
            x = float(v)
        except Exception:
            # As a fallback, write the string form (but this should be rare)
            s = str(v).strip()
            return s if s else "NaN"

        return _fmt_real(x)

    out_path = Path(fileName)
    with out_path.open("w", newline="") as f:
        # Header
        if header is not None:
            if isinstance(header, str):
                header_lines = header.splitlines()
            else:
                header_lines = list(header)
            for line in header_lines:
                f.write(f"% {line}{newline}")

        # Body
        for r in range(arr.shape[0]):
            row_tokens = [_fmt_token(arr[r, c]) for c in range(arr.shape[1])]
            f.write(delimiter.join(row_tokens) + newline)

# ============== notebook cell 11 ==============
def plotUnmeshedData(arr, ax,fig, cmap='magma',norm='linear',floor=-np.inf):
    """
    Plot unmeshed (x, y, z) data as a 2D interpolated image.

    Parameters
    ----------
    arr : np.ndarray
        Array of shape (N, 3). Columns are [x, y, z].
    figsize : tuple, optional
        Figure size passed to matplotlib, default (5, 5).
    cmap : str, optional
        Matplotlib colormap name, default 'magma'.

    Returns
    -------
    fig, ax, im
        Matplotlib figure, axes, and image object.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("arr must be a 2D array of shape (N, 3) with columns [x, y, z].")

    x = arr[:, 0]
    y = arr[:, 1]
    z = arr[:, 2]

    # Choose a grid resolution roughly matching sqrt(N), with some sane bounds
    n_points = len(arr)
    grid_n = int(np.sqrt(n_points))
    grid_n = max(50, min(grid_n, 800))  # clamp between 50 and 400
    # Regular grid over the data domain
    xi = np.linspace(np.nanmin(x), np.nanmax(x), grid_n)
    yi = np.linspace(np.nanmin(y), np.nanmax(y), grid_n)
    XI, YI = np.meshgrid(xi, yi)


    # Interpolate scattered data onto grid
    ZI = griddata((x, y), z, (XI, YI), method='linear')

    im = ax.imshow(
        np.maximum(ZI,floor*np.ones_like(ZI)),
        origin='lower',
        extent=[xi.min(), xi.max(), yi.min(), yi.max()],
        aspect='auto',
        cmap=cmap,
        norm=norm,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig,ax=add_colorbar(fig,ax,im)
    return ax,fig,np.stack([XI,YI,ZI])

# ============== notebook cell 13 ==============
def rotateXYvec(xVec,yVec,angle):
    rmat=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    combo=np.stack([xVec,yVec],axis=0)
    res=np.matmul(rmat,combo)
    return res[0],res[1]

# ============== notebook cell 14 ==============
def rotateXYmesh(X, Y, angle):
    """
    Rotate coordinate meshes X, Y by a given angle about the origin.

    Parameters
    ----------
    X, Y : np.ndarray
        Real numpy arrays of identical shape containing x and y coordinates.
    angle : float
        Rotation angle in radians (positive = CCW).

    Returns
    -------
    Xrot, Yrot : np.ndarray
        Rotated coordinate arrays with the same shape as X and Y.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have the same shape. Got {X.shape} vs {Y.shape}")

    c = np.cos(angle)
    s = np.sin(angle)

    Xrot = c * X - s * Y
    Yrot = s * X + c * Y

    return Xrot, Yrot


# ============== notebook cell 15 ==============
def reflectCloud(points, lineSlope, linePoint):
    """
    Reflect 2D points across the line y - y0 = m (x - x0).

    Parameters
    ----------
    points : array_like, shape (N, 2)
        Input points as (x, y) rows.
    lineSlope : float
        Slope m of the reflection line.
    linePoint : array_like, shape (2,)
        A point (x0, y0) that the line passes through.

    Returns
    -------
    np.ndarray, shape (N, 2)
        Reflected points, same order as input.
    """
    P = np.asarray(points, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")

    x0, y0 = np.asarray(linePoint, dtype=float)

    m = float(lineSlope)

    # Line in implicit form: a x + b y + c = 0
    # For y - y0 = m (x - x0)  ->  m x - y + (y0 - m x0) = 0
    a = m
    b = -1.0
    c = y0 - m * x0

    x = P[:, 0]
    y = P[:, 1]

    denom = a*a + b*b  # always > 0 for finite slope
    d = (a*x + b*y + c) / denom

    xr = x - 2.0 * a * d
    yr = y - 2.0 * b * d

    return np.column_stack([xr, yr])

# ============== notebook cell 17 ==============
def zoomData(arr, limits):
    """
    Filter rows of arr by per-column bounds.

    Parameters
    ----------
    arr : np.ndarray
        Array of shape (N, D). May be complex-valued.
    limits : list[tuple]
        List of (vmin, vmax) bounds for the first n columns.
        If n < D, remaining columns are not screened.
        You may pass None for vmin or vmax to disable that side.

    Returns
    -------
    arrNew : np.ndarray
        Filtered array of shape (M, D), M <= N.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"arr must be 2D, got shape {arr.shape}")

    N, D = arr.shape
    n = len(limits)
    if n == 0:
        return arr.copy()
    if n > D:
        raise ValueError(f"limits has length {n} but arr has only D={D} columns")

    mask = np.ones(N, dtype=bool)

    for d, (vmin, vmax) in enumerate(limits):
        col = arr[:, d].real  # compare on real part to support complex arrays
        if vmin is not None:
            mask &= (col >= vmin)
        if vmax is not None:
            mask &= (col <= vmax)

    return arr[mask, :]

# ============== notebook cell 19 ==============
def tileRotational(Xvec, Yvec, Zvec, direction):
    """
    Tile a 1/8 (45-degree) wedge of (x,y,z) data around full 360 degrees using
    alternating symmetric / antisymmetric mirrors, in either clockwise or
    counterclockwise order.

    The input wedge is assumed to lie between angles 135° and 90° (QII),
    where angle 0° is +x and angles increase counterclockwise.

    Rules:
    - Going from one 45° slice to the next, points are reflected across the
      shared boundary ray.
    - 'symmetric mirror'  => reflect spatially, keep z the same.
    - 'antisymmetric mirror' => reflect spatially, flip sign of z.
    - For clockwise tiling, first boundary (90°) is symmetric, then boundaries
      alternate antisym/sym/... up to the last.
    - For counterclockwise tiling, first boundary (135°) is symmetric, then
      boundaries alternate antisym/sym/... up to the last.

    Parameters
    ----------
    Xvec, Yvec : array_like, shape (N,)
        Coordinates in the base 45° wedge.
    Zvec : array_like, shape (N,)
        Values in the base wedge (real or complex).
    direction : str
        Either 'clockwise' or 'counterclockwise'.

    Returns
    -------
    Xall, Yall, Zall : np.ndarray
        Concatenated arrays of length 8N (unless you later deduplicate),
        giving the tiled full-domain data.
    """
    Xvec = np.asarray(Xvec, dtype=float).ravel()
    Yvec = np.asarray(Yvec, dtype=float).ravel()
    Zvec = np.asarray(Zvec).ravel()

    if not (Xvec.shape == Yvec.shape == Zvec.shape):
        raise ValueError("Xvec, Yvec, Zvec must be 1D arrays of the same length.")

    direction = direction.lower().strip()
    if direction not in ("clockwise", "counterclockwise"):
        raise ValueError("direction must be 'clockwise' or 'counterclockwise'.")

    # Boundary rays (degrees) encountered as we step slice-to-slice
    if direction == "clockwise":
        # Base slice [135, 90], then reflect across: 90, 45, 0, -45, -90, -135, -180
        boundary_deg = [90, 45, 0, -45, -90, -135, -180]
    else:
        # Base slice [90, 135], then reflect across: 135, 180, 225, 270, 315, 360, 405
        # (angles beyond 360 are fine; trig is periodic)
        boundary_deg = [135, 180, 225, 270, 315, 360, 405]

    boundary_rad = np.deg2rad(boundary_deg)

    # First boundary is symmetric (+1), then alternate antisymmetric (-1), etc.
    boundary_sign = np.array([1 if i % 2 == 0 else -1 for i in range(len(boundary_rad))])

    # Start with base wedge
    outX = [Xvec]
    outY = [Yvec]
    outZ = [Zvec]

    curX, curY, curZ = Xvec, Yvec, Zvec

    for i, alpha in enumerate(boundary_rad):
        c2 = np.cos(2 * alpha)
        s2 = np.sin(2 * alpha)

        # Reflect across line through origin at angle alpha:
        # M = [[cos2a, sin2a],
        #      [sin2a,-cos2a]]
        newX = c2 * curX + s2 * curY
        newY = s2 * curX - c2 * curY

        # Symmetric / antisymmetric z rule at this boundary
        newZ = boundary_sign[i] * curZ

        outX.append(newX)
        outY.append(newY)
        outZ.append(newZ)

        curX, curY, curZ = newX, newY, newZ

    Xall = np.concatenate(outX)
    Yall = np.concatenate(outY)
    Zall = np.concatenate(outZ)

    return Xall, Yall, Zall


# ============== notebook cell 21 ==============
def unstructuredData2mesh(dataArray, meshArray):
    """
    Interpolates unstructured 4D data onto a structured 3D mesh.

    Parameters:
    -----------
    dataArray : np.ndarray
        Shape (N, 4).
        Columns 0, 1, 2 are x, y, z coordinates.
        Column 3 is the data value.
    meshArray : np.ndarray
        Shape (3, Mx, My, Mz).
        meshArray[0] is X grid, meshArray[1] is Y grid, meshArray[2] is Z grid.

    Returns:
    --------
    grid_z : np.ndarray
        Shape (Mx, My, Mz).
        The interpolated values on the structured mesh.
    """

    # 1. Extract source coordinates and values
    # points shape: (N, 3)
    points = dataArray[:, 0:3]
    # values shape: (N,)
    values = dataArray[:, 3]

    # 2. Extract destination mesh coordinates
    # We assume meshArray is stacked (X, Y, Z) from np.meshgrid
    grid_x = meshArray[0]
    grid_y = meshArray[1]
    grid_z_coord = meshArray[2]

    # 3. Perform interpolation
    # method='cubic' provides a smooth interpolation (spline-like)
    # fill_value=0 (or np.nan) handles points outside the convex hull of dataArray
    interpolated_data = griddata(
        points,
        values,
        (grid_x, grid_y, grid_z_coord),
        method='cubic',
        fill_value=np.nan
    )

    return interpolated_data

# ============== notebook cell 26 ==============
#@title interp_grad
def _interp_grad_to_phi(
    phi_np: np.ndarray,
    grad_np: np.ndarray,
    method: str = "idw",
    k: int = 8,
    p: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Map COMSOL sensitivities (sampled at grad_np[:,0:3]) onto the phi points.

    method:
      - "nearest": nearest-neighbor assignment
      - "idw": inverse-distance weighted average over k nearest neighbors
    """
    Xp = np.asarray(phi_np, dtype=np.float64)
    Xg = np.asarray(grad_np[:, 0:3], dtype=np.float64)
    Gg = np.asarray(grad_np[:, 3:6], dtype=np.float64)

    if Xg.shape[0] < 1:
        raise ValueError("grad_np has no rows.")
    if method not in ("nearest", "idw"):
        raise ValueError(f"Unknown method={method!r}. Use 'nearest' or 'idw'.")

    # Prefer scipy's KD-tree if available; otherwise brute-force fallback.
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(Xg)
        kk = 1 if method == "nearest" else max(1, int(k))
        dists, idx = tree.query(Xp, k=kk, workers=-1)

        if method == "nearest":
            return Gg[idx].astype(np.float64)

        # Ensure 2D
        dists = np.atleast_2d(dists)
        idx = np.atleast_2d(idx)

        # Handle exact matches robustly: if any distance is 0, take that sample exactly.
        zero_mask = dists <= eps
        out = np.empty((Xp.shape[0], 3), dtype=np.float64)

        for i in range(Xp.shape[0]):
            z = np.where(zero_mask[i])[0]
            if z.size > 0:
                out[i] = Gg[idx[i, z[0]]]
            else:
                w = 1.0 / (dists[i] + eps) ** p
                w /= (w.sum() + eps)
                out[i] = (Gg[idx[i]] * w[:, None]).sum(axis=0)
        return out

    except Exception:
        # Brute force: O(N*M). Use only if N and M are modest.
        # Compute distances in chunks to limit memory.
        N = Xp.shape[0]
        M = Xg.shape[0]
        out = np.empty((N, 3), dtype=np.float64)

        chunk = 2048
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            Xpc = Xp[i0:i1]  # (C,3)
            # (C,M)
            d2 = ((Xpc[:, None, :] - Xg[None, :, :]) ** 2).sum(axis=2)
            if method == "nearest":
                nn = np.argmin(d2, axis=1)
                out[i0:i1] = Gg[nn]
            else:
                kk = min(max(1, int(k)), M)
                nn = np.argpartition(d2, kth=kk - 1, axis=1)[:, :kk]  # (C,kk)
                d = np.sqrt(np.take_along_axis(d2, nn, axis=1) + eps)  # (C,kk)
                # Exact hits
                zmask = d <= eps
                for j in range(i1 - i0):
                    if np.any(zmask[j]):
                        out[i0 + j] = Gg[nn[j, np.argmax(zmask[j])]]
                    else:
                        w = 1.0 / (d[j] + eps) ** p
                        w /= (w.sum() + eps)
                        out[i0 + j] = (Gg[nn[j]] * w[:, None]).sum(axis=0)

        return out

# ============== notebook cell 27 ==============
#@title ComsolSession
class ComsolSession:
    """
    Holds an mph client + loaded model so repeated calls do not relaunch COMSOL each iteration.
    """
    def __init__(self, mph_path: str, start_mph: bool = True, port: int | None = None, host: str = "localhost",verbose=1):
        self.mph_path = mph_path
        self._start_mph = start_mph
        self.port = port
        self.host = host
        self.client = None
        self.model = None
        self.verbose = verbose
        self.reginald = torch.nn.ReLU()
        self.target_index = 1
        self.device = None  # Will be set in runOpt
        self.dtype = None   # Will be set in runOpt

    def open(self):
        if self.model is not None:
            return
        flag = True
        while flag:
            flag = False
            if self._start_mph:
                try:
                    # Local managed session
                    self.client = mph.start()
                    if self.verbose > 0:
                        print('Client started.')            # usually 'localhost'
                except Exception:
                    if self.verbose > 0:
                        print('Client already exists. Attempting to connect to default port/host')
                    flag = True
                    self._start_mph = False
            else:
                if self.port is None:
                    raise ValueError("start_mph=False requires a server port, e.g. port=2036.")
                self.client = mph.Client(port=self.port, host=self.host)

        self.model = self.client.load(self.mph_path)
        return



    def close(self):
        # Keep conservative: some mph versions expose disconnect(), some don't.
        self.model = None
        if self.client is not None:
            try:
                self.client.disconnect()
            except Exception:
                pass
            self.client = None

    @staticmethod
    def _java(model):
        # mph Model wrappers commonly expose the underlying COMSOL Java object as .java
        return getattr(model, "java", model)

    @staticmethod
    def _run_export(j, tag: str):
        # Export execution entrypoints differ slightly across wrappers; try the common ones.
        try:
            j.result().export(tag).run()
            return
        except Exception as e:
            raise RuntimeError(f"Could not run COMSOL export '{tag}'.") from e

    def runComsol(self):
        j = self._java(self.model)
        geom = self.model.java.component("comp1").geom("geom1")
        for k in range(1, 44):
            geom.feature(f"ic{k}").importData()   # == ‘Rebuild with Current File’
        wpGeom=self.model.java.component("comp1").geom("geom1").feature("wp13").geom()
        for k in range(1,3):
            wpGeom.feature(f"ic{k}").importData()
            wpGeom.feature(f"pol{k}").importData()
        j.component("comp1").geom("geom1").run()
        mesh = j.component("comp1").mesh("mesh1")
        try:
            mesh.clear()
        except Exception:
            pass
        mesh.run()
        j.sol("sol3").runAll()
        gev = j.result().numerical("gev1")
        gev.setResult()
        j.result("pg4").run()
        j.result("pg10").run()
        self._run_export(j, "data1")
        self._run_export(j, "plot1")
        self._run_export(j, "tbl1")
        self._run_export(j, "data2")
        self._run_export(j, "data3")
        for i in range(2,14):
            self._run_export(j, "plot"+str(i))
        j.result().export("img1").set("pngfilename", self.saveName+"/diagView_it"+str(self.it)+".png");
        self._run_export(j,"img1")
        j.result().export("img2").set("pngfilename", self.saveName+"/gradView_it"+str(self.it)+".png");
        self._run_export(j,"img2")
        return

    def controlPoints2grad(self,controlPoints,assume_grad_is_descent_direction=False):
        self.exportPhi(controlPoints.numpy())
        self.runComsol()
        grad, fields, objVals = self.importGrad()
        grad_np = np.asarray(grad, dtype=float)
        grad_t = _to_torch(grad, device=self.device, dtype=self.dtype)
        if assume_grad_is_descent_direction:
            grad_t[:, 3:6]=-grad_t[:, 3:6]
        return grad_t, self.norms_np, fields, objVals



    def phi2grad(self, phi, zs, cs,assume_grad_is_descent_direction=False):

        device = self.device # Use self.device
        dtype = self.dtype
        Nz, Nc, _ = phi.shape
        zs_t = _to_torch(zs, device=device, dtype=dtype) # Use _to_torch
        cs_t = _to_torch(cs, device=device, dtype=dtype) # Use _to_torch
        Zs = zs_t.view(Nz, 1, 1).expand(Nz, Nc, 1)
        # Clone phi and ensure we can track gradients through it
        phi_in = phi.clone().requires_grad_(True)
        clips=torch.zeros_like(phi)
        clipLevel=torch.cat([torch.linspace(0,0.008,len(phi[0])//2),torch.linspace(0.008,0,(len(phi[0])+len(phi[0])%2)//2)])
        clips[:,:,:]=clipLevel[None,:,None]
        upperClip=phi-np.sqrt(2*0.05**2)
        upperClip[:,:,1]=upperClip[:,:,0]
        upperClip[:,:,0]=10
        lowerClip=torch.zeros_like(phi)
        lowerClip[:,:,1]=clips[:,:,0]
        lowerClip[:,:,0:1]=torch.where((Zs>=0.24) | (Zs<=0.12),0.02,torch.sqrt(0.06**2-(Zs-0.18)**2))
        lowerClip[:,0,1]=0
        upperClip[:,0,1]=0
        # 2. Repair inconsistent y bounds.
        upperClip[:, :, 1] = torch.maximum(
            upperClip[:, :, 1],
            lowerClip[:, :, 1]
        )

        # 3. Clip.
        original_bottom=phi[0,:,:].clone()
        phi_in = torch.clip(phi_in, min=lowerClip, max=upperClip).cpu()
        # ==========================================
        # 1. Differentiable Gaussian Filtering
        # ==========================================
        kernel_size = 5
        # 2026-06-23: sigma reduced 2.0->1.0 (env IONTRAP_SMOOTH_SIGMA) to keep
        # sharp design features; mirrors invdes_tools.SMOOTH_SIGMA (the lean path
        # uses forward_phi_map, not this legacy method, but keep them in sync).
        _sig = float(__import__('os').environ.get('IONTRAP_SMOOTH_SIGMA', 1.0))
        kernel = get_gaussian_kernel2d(kernel_size, sigma=_sig, device=device, dtype=dtype)
        kernel = kernel.expand(2, 1, kernel_size, kernel_size)
        phi_img = phi_in.permute(2, 0, 1).unsqueeze(0).cpu()
        pad = kernel_size // 2
        phi_padded = F.pad(phi_img, (pad, pad, pad, pad), mode='replicate')
        phi_smoothed_img = F.conv2d(phi_padded, kernel, groups=2)
        phi_smoothed_raw = phi_smoothed_img.squeeze(0).permute(1, 2, 0).cpu()
        # --- ANCHOR ENDPOINTS ---
        # Reconstruct the tensor out-of-place to preserve the autograd graph
        phi_smoothed = torch.cat([
            #phi_in[:, 0:1, :],              # Unmodified start anchors
            phi_smoothed_raw[:, :, :],   # Smoothed interior points (use 1:-1 to anchor endpoints)
            #phi_in[:, -1:, :]               # Unmodified end anchors
        ], dim=1).cpu()
        # ==========================================
        # 2. Construct Control Points
        # ==========================================
        phi_smoothed=torch.clip(phi_smoothed,min=lowerClip.cpu(),max=upperClip.cpu())
        phi_smoothed[0]=original_bottom
        controlPoints = torch.cat([phi_smoothed, Zs], dim=-1) # Shape: (Nz, Nc, 3)
        if self.model is None:
            self.open()
        j = self._java(self.model)
        with _COMSOL_LOCK:

            # ==========================================
            # 3. External Simulation (Detached)
            # ==========================================
            # controlPoints2grad is assumed to be available in the local namespace
            self._dbg_design_xyz_np = controlPoints.detach().cpu().numpy()
            shapeGrad, surfNorm, fields, objVals = self.controlPoints2grad(controlPoints.detach(),assume_grad_is_descent_direction)

            Xp = controlPoints.detach().cpu().numpy().reshape(-1, 3)
            g_idw = _interp_grad_to_phi(
                Xp,
                np.asarray(self.grad_np, dtype=np.float64),
                method=os.environ.get("INV_INTERP_METHOD", "idw"),
                k=int(os.environ.get("INV_INTERP_K", "8")),
                p=float(os.environ.get("INV_INTERP_P", "2.0")),
            )
            grad_phi = torch.as_tensor(
                g_idw[:, :2].reshape(Nz, Nc, 2), device=device, dtype=dtype
            )

        return grad_phi, fields, objVals


# ============== notebook cell 28 ==============
#@title Utility
import torch.nn.functional as F
def normalVectors2xy(norms,radialPositions,zs,slideFactor,stretchFactor):
    numCoords=norms.shape[0]*norms.shape[1]
    zPositions=torch.reshape(zs,(numCoords,))
    slideFactorArray=torch.tile(slideFactor[:,None],(1,radialPositions.shape[1]))
    stretchFactorArray=torch.tile(stretchFactor[:,None],(1,radialPositions.shape[1]))
    radPosScaled=slideFactorArray+0.1+(radialPositions-0.1)*stretchFactorArray
    zzArr=torch.ones_like(norms)
    zzArr[:,0]=0
    zzArr[:,-1]=0
    norms2=torch.reshape(norms*zzArr,(numCoords,))
    xPos=torch.reshape(radPosScaled,(numCoords,))
    return torch.stack([xPos,norms2,zPositions],dim=1)

def xy2normalVectors(phi, *, tol=1e-9, return_z_levels=False, reduce_radial="mean"):
    """
    Invert normalVectors2xy().

    Forward map (your code) implies:
        x = -r/sqrt(2) + n/sqrt(2)
        y =  r/sqrt(2) + n/sqrt(2)
        z = z

    Therefore:
        n = (x + y)/sqrt(2)
        r = (y - x)/sqrt(2)

    This function assumes phi was produced by normalVectors2xy(norms, radialPositions, zs)
    with row-major flattening, and that z is constant within each contiguous row/block.

    Parameters
    ----------
    phi : torch.Tensor
        Shape (P,3) where P = N*M, or (N,M,3).
    tol : float
        Tolerance for detecting z-block boundaries.
    return_z_levels : bool
        If True, returns zs as a length-N vector of unique z-levels (one per row).
        If False, returns zs as an (N,M) tensor (each row constant).
    reduce_radial : {"mean","median","first"}
        How to collapse per-row estimates of radialPositions to a single (M,) vector.

    Returns
    -------
    norms : torch.Tensor
        Shape (N,M)
    radialPositions : torch.Tensor
        Shape (M,)
    zs : torch.Tensor
        Either shape (N,M) (default) or shape (N,) if return_z_levels=True
    """

    if not isinstance(phi, torch.Tensor):
        raise TypeError("phi must be a torch.Tensor")

    device = phi.device
    dtype = phi.dtype

    # Accept (N,M,3) or (P,3)
    if phi.ndim == 3:
        if phi.shape[-1] != 3:
            raise ValueError(f"phi must have last dim = 3, got {phi.shape}")
        N, M = phi.shape[0], phi.shape[1]
        phi2 = phi.reshape(N * M, 3)
    elif phi.ndim == 2:
        if phi.shape[1] != 3:
            raise ValueError(f"phi must have shape (P,3), got {phi.shape}")
        phi2 = phi
        N, M = _infer_NM_from_contiguous_z(phi2[:, 2], tol=tol)
    else:
        raise ValueError(f"phi must have 2 or 3 dims, got {phi.ndim}")

    P = phi2.shape[0]
    if P != N * M:
        raise ValueError(f"Inferred N,M inconsistent with P: P={P}, N={N}, M={M}")

    x = phi2[:, 0].reshape(N, M)
    y = phi2[:, 1].reshape(N, M)
    z = phi2[:, 2].reshape(N, M)

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    norms = y#(x + y) * inv_sqrt2                   # (N,M)
    radial_grid = x#(y - x) * inv_sqrt2             # (N,M)

    # radialPositions should be invariant across rows; reduce across N
    #if reduce_radial == "mean":
    #    radialPositions = radial_grid.mean(dim=0)
    #elif reduce_radial == "median":
    #    radialPositions = radial_grid.median(dim=0).values
    #elif reduce_radial == "first":
    #    radialPositions = radial_grid[0, :]
    #else:
    #    raise ValueError("reduce_radial must be one of {'mean','median','first'}")

    # zs: either return (N,M) grid or length-N row levels
    if return_z_levels:
        zs_out = z[:, 0].clone()
    else:
        zs_out = z.clone()

    return norms.to(device=device, dtype=dtype), radial_grid.to(device=device, dtype=dtype), zs_out.to(device=device, dtype=dtype)


def _infer_NM_from_contiguous_z(z_flat: torch.Tensor, *, tol: float):
    """
    Infer (N,M) from a flattened z vector assuming contiguous blocks of constant z,
    all blocks same length, and total length P = N*M.
    """
    if z_flat.ndim != 1:
        z_flat = z_flat.reshape(-1)

    P = int(z_flat.numel())
    if P == 0:
        raise ValueError("Empty phi provided")

    # Work on CPU float64 for robust comparisons
    zc = z_flat.detach().to("cpu", dtype=torch.float64)

    # Find first change in z -> defines M (block length)
    dz = (zc[1:] - zc[:-1]).abs()
    change_idx = torch.nonzero(dz > tol, as_tuple=False).reshape(-1)

    if change_idx.numel() == 0:
        # Single z-level
        return 1, P

    M = int(change_idx[0].item() + 1)
    if M <= 0:
        raise ValueError("Failed to infer a positive block length M")

    if P % M != 0:
        raise ValueError(f"Total points P={P} not divisible by inferred M={M}\nIf phi is not ordered by contiguous z-blocks, pass phi already shaped (N,M,3) or reorder it.")

    N = P // M

    # Validate block structure: z should be constant within each block, and change between blocks
    z_blocks = zc.reshape(N, M)
    within = (z_blocks[:, 1:] - z_blocks[:, :-1]).abs().max().item()
    if within > tol:
        raise ValueError(
            f"z is not constant within inferred blocks (max intra-block |Δz|={within:g} > tol={tol:g}). "
            "If phi is not ordered by contiguous z-blocks, pass phi already shaped (N,M,3) or reorder it."
        )

    return N, M
def _to_torch(x, *, device, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    # numpy / list / scalar
    return torch.as_tensor(x, device=device, dtype=dtype)


def _knn_interpolate_vectors(query_xyz, sample_xyz, sample_vec, *, k=8, p=2.0, eps=1e-12):
    """
    Interpolate a vector field defined at sample_xyz onto query_xyz using kNN + inverse-distance weights.
    Runs on CPU. Uses SciPy cKDTree if available; otherwise falls back to torch.cdist (chunked).
    """
    q_np = query_xyz.detach().cpu().numpy()
    s_np = sample_xyz.detach().cpu().numpy()
    v_np = sample_vec.detach().cpu().numpy()

    # Try SciPy KDTree first (fast, low-memory)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(s_np)
        dists, idx = tree.query(q_np, k=min(k, s_np.shape[0]), workers=-1)

        if np.isscalar(dists) or dists.ndim == 1:
            # k==1 path: make it (P,1)
            dists = np.atleast_2d(dists).T
            idx = np.atleast_2d(idx).T

        w = 1.0 / np.power(dists + eps, p)  # (P,k)
        wsum = np.sum(w, axis=1, keepdims=True)  # (P,1)
        w = w / np.maximum(wsum, eps)

        vec_knn = v_np[idx]  # (P,k,3)
        out = np.sum(vec_knn * w[..., None], axis=1)  # (P,3)
        return torch.from_numpy(out).to(dtype=query_xyz.dtype, device=query_xyz.device)

    except Exception:
        # Fallback: chunked torch.cdist + topk (can be slower for large Ng)
        q = query_xyz
        s = sample_xyz
        v = sample_vec
        P = q.shape[0]
        Ng = s.shape[0]
        kk = min(k, Ng)

        out = torch.empty((P, 3), dtype=q.dtype, device=q.device)
        chunk = 2048  # adjust for memory/time if needed

        for start in range(0, P, chunk):
            end = min(P, start + chunk)
            qchunk = q[start:end]  # (C,3)

            d = torch.cdist(qchunk, s)  # (C,Ng)
            dvals, didx = torch.topk(d, k=kk, largest=False)  # (C,kk)

            w = 1.0 / torch.pow(dvals + eps, p)  # (C,kk)
            w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=eps)

            v_knn = v[didx]  # (C,kk,3)
            out[start:end] = (v_knn * w.unsqueeze(-1)).sum(dim=1)

        return out


def _knn_interpolate_scalars(query_xyz, sample_xyz, sample_vals, *, k=8, p=2.0, eps=1e-12):
    """
    Interpolate scalar values defined at sample_xyz onto query_xyz using kNN + inverse-distance weights.
    Returns 1D tensor of shape (P,) for P query points.
    """
    q_np = query_xyz.detach().cpu().numpy()
    s_np = sample_xyz.detach().cpu().numpy()
    v_np = np.asarray(sample_vals, dtype=np.float64).ravel()
    if v_np.shape[0] != s_np.shape[0]:
        raise ValueError("sample_vals length must match sample_xyz rows.")
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(s_np)
        dists, idx = tree.query(q_np, k=min(k, s_np.shape[0]), workers=-1)
        if np.isscalar(dists) or dists.ndim == 1:
            dists = np.atleast_2d(dists).T
            idx = np.atleast_2d(idx).T
        w = 1.0 / np.power(dists + eps, p)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), eps)
        out = (v_np[idx] * w).sum(axis=1)
        return torch.from_numpy(out).to(dtype=query_xyz.dtype, device=query_xyz.device)
    except Exception:
        q = query_xyz
        s = sample_xyz
        v = torch.as_tensor(sample_vals, dtype=q.dtype, device=q.device).ravel()
        P, Ng = q.shape[0], s.shape[0]
        kk = min(k, Ng)
        d = torch.cdist(q, s)
        dvals, didx = torch.topk(d, k=kk, largest=False)
        w = 1.0 / torch.pow(dvals + eps, p)
        w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=eps)
        out = (v[didx] * w).sum(dim=1)
        return out


def xy2s(points):
    """
    Calculates the normalized arc length along a curve defined by a set of points.

    Args:
        points: (N, 2) torch tensor of (x, y) coordinates.

    Returns:
        arcLengths: (N,) torch tensor of normalized arc lengths from 0.0 to 1.0.
    """
    # 1. Calculate the vectors between consecutive points
    # Shape: (N-1, 2)
    diffs = points[1:] - points[:-1]

    # 2. Calculate the Euclidean length of each segment
    # Shape: (N-1,)
    lengths = torch.norm(diffs, dim=1)

    # 3. Compute cumulative arc length
    # Prepend a 0 for the starting point
    zero_pad = torch.zeros((1,), device=points.device, dtype=points.dtype)
    cum_lengths = torch.cat([zero_pad, torch.cumsum(lengths, dim=0)])

    # 4. Normalize to [0, 1]
    total_length = cum_lengths[-1]

    # Protect against division by zero in case of a collapsed curve
    arcLengths = cum_lengths / torch.clamp(total_length, min=1e-8)

    return arcLengths

def smooth_norms(norms, iterations=12, kernel_type='gaussian'):
    """
    Smooths 2D norms (Nz, Nr) along both Nr and Nz dimensions independently.
    Retains the radial smoothing from the original scheme and applies
    axial smoothing to all columns across z-levels as requested.
    """
    if norms.ndim != 2:
        raise ValueError("norms must be (Nz, Nr)")

    Nz, Nr = norms.shape
    device = norms.device
    dtype = norms.dtype

    norms_output = norms.clone()

    # --- Step 0: Define the 1D kernel ---
    if kernel_type == 'gaussian':
        k = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=dtype)
    else:
        k = torch.tensor([1/3, 1/3, 1/3], device=device, dtype=dtype)
    kernel_1d = k.view(1, 1, 3) # Shape (out_channels, in_channels/groups, kernel_size)

    # --- Step 1: Apply fixed y-boundary conditions ---
    # Enforces the y-value of the first and last point to be artificially 0
    norms_output[:, 0] = 0.0
    if Nr > 1:
        norms_output[:, -1] = 0.0

    # --- Step 2: Radial smoothing (across Nr dimension) ---
    if Nr >= 3:
        rows_to_smooth_radially = norms_output.clone()
        Nz_radial_part = rows_to_smooth_radially.shape[0]

        inner_norms_r = rows_to_smooth_radially[:, 1:-1] # Only smooth interior radially
        input_tensor_r = inner_norms_r.unsqueeze(0)
        kernel_r_conv = kernel_1d.repeat(Nz_radial_part, 1, 1)

        curr_r = input_tensor_r
        for _ in range(iterations + 3):
            curr_r = F.pad(curr_r, (1, 1), mode='replicate')
            curr_r = F.conv1d(curr_r, kernel_r_conv, groups=Nz_radial_part)

        rows_to_smooth_radially[:, 1:-1] = curr_r.squeeze(0)

        # Re-apply radial boundary conditions
        rows_to_smooth_radially[:, 0] = 0.0
        if Nr > 1:
            rows_to_smooth_radially[:, -1] = 0.0

        norms_output = rows_to_smooth_radially

    # --- Step 3: Axial smoothing (across Nz dimension) ---
    # As requested, smoothing is implemented along the first and last points
    # across z-levels in the same way as the intermediate points.
    if Nz > 1:
        # Loop over ALL radial points (0 to Nr-1), including boundaries
        for j in range(Nr):
            col_to_smooth = norms_output[1:, j].clone()
            upper_boundary_val = norms_output[0, j]

            if len(col_to_smooth) >= 1:
                extended_col = torch.cat([upper_boundary_val.unsqueeze(0), col_to_smooth])

                # Prepare for conv1d: (Batch, Channel, Length)
                input_tensor_z = extended_col.unsqueeze(0).unsqueeze(0)

                curr_z = input_tensor_z
                for _ in range(iterations + 2):
                    curr_z = F.pad(curr_z, (1, 1), mode='replicate')
                    curr_z = F.conv1d(curr_z, kernel_1d)

                smoothed_col_part = curr_z.squeeze(0).squeeze(0)[1:]
                norms_output[1:, j] = smoothed_col_part

    # --- Step 4: Final boundary conditions ---
    # Since the y-values of the boundary points are artificially 0, we firmly re-enforce it.
    norms_output[:, 0] = 0.0
    if Nr > 1:
        norms_output[:, -1] = 0.0

    return norms_output

def flatness_constant(xs, ys, robust=False, scale="range"):
    xs = np.asarray(xs)
    ys = np.asarray(ys)

    if robust:
        c = np.median(ys)
        resid = ys - c
        mad = np.median(np.abs(resid))
        # consistent with std for Gaussian noise:
        sigma = 1.4826 * mad
        rmse = np.sqrt(np.mean(resid**2))  # still useful
    else:
        c = np.mean(ys)
        resid = ys - c
        sigma = np.std(ys, ddof=1)
        rmse = np.sqrt(np.mean(resid**2))

    # choose a normalization so the score is dimensionless
    if scale == "range":
        denom = np.ptp(ys)  # max-min
    elif scale == "meanabs":
        denom = np.mean(np.abs(ys))
    elif scale == "medianabs":
        denom = np.median(np.abs(ys))
    else:
        denom = 1.0

    denom = max(denom, 1e-12)
    return {
        "c_hat": c,
        "rmse": rmse,
        "std": sigma,
        "rmse_norm": rmse / denom,
        "std_norm": sigma / denom,
    }
def flatness_score(xs, ys, scale="range"):
    m = flatness_constant(xs, ys, robust=False, scale=scale)
    # 1 is perfectly flat, approaches 0 as non-flat grows
    score = 1.0 / (1.0 + m["rmse_norm"])
    return score, m

def filterGrad(g, percentile=0.98, l=0.0):
    """
    Post-process a control-point gradient by percentile clipping followed by smoothing.

    Parameters
    ----------
    g : np.ndarray
        Gradient array with shape (Nz, Ns, 2), where:
            Nz = number of z slices,
            Ns = number of spline control points per slice,
            2  = x/y gradient components.
    percentile : float
        Percentile used for clipping gradient magnitudes.

        If percentile = 1.0, no clipping is applied.
        If percentile = 0.98, clips to the 98th percentile of |g|.

        Must satisfy 0 < percentile <= 1.
    l : float
        Smoothing length scale in control-point index units.

        If l = 0, no smoothing is applied.
        Larger l gives stronger smoothing.

    Returns
    -------
    g_filtered : np.ndarray
        Filtered gradient with the same shape as g.
    """

    g = np.asarray(g, dtype=float)

    if g.ndim != 3 or g.shape[-1] != 2:
        raise ValueError("g must have shape (Nz, Ns, 2).")

    if not (0 < percentile <= 1.0):
        raise ValueError("percentile must satisfy 0 < percentile <= 1.")

    if l < 0:
        raise ValueError("l must be nonnegative.")

    g_filtered = g.copy()

    # ------------------------------------------------------------
    # 1. Percentile clipping by vector magnitude
    # ------------------------------------------------------------
    if percentile < 1.0:
        mag = np.linalg.norm(g_filtered, axis=-1)  # shape (Nz, Ns)

        g_clip = np.percentile(mag, 100.0 * percentile)

        scale = np.minimum(1.0, g_clip / (mag + 1e-30))
        g_filtered *= scale[..., None]

    # ------------------------------------------------------------
    # 2. Smooth gradient using Gaussian convolution
    # ------------------------------------------------------------
    if l > 0:
        g_filtered = _smoothGradGaussian(g_filtered, l)

    return g_filtered


def _smoothGradGaussian(g, l):
    """
    Smooth g over the (Nz, Ns) control lattice using a separable Gaussian kernel.

    The spline-point direction Ns is treated as periodic by default, because spline
    control points usually define a closed cross-section.

    The z direction is treated as non-periodic using edge padding.
    """

    Nz, Ns, Nc = g.shape

    # Kernel radius: 3 sigma is usually enough.
    radius = int(np.ceil(3.0 * l))

    if radius < 1:
        return g.copy()

    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / l) ** 2)
    kernel /= np.sum(kernel)

    out = g.copy()

    # ------------------------------------------------------------
    # Smooth along z using edge padding
    # ------------------------------------------------------------
    padded_z = np.pad(out, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    smoothed_z = np.zeros_like(out)

    for k, w in zip(offsets, kernel):
        smoothed_z += w * padded_z[radius + k : radius + k + Nz, :, :]

    out = smoothed_z

    # ------------------------------------------------------------
    # Smooth along spline index using periodic wrapping
    # ------------------------------------------------------------
    smoothed_s = np.zeros_like(out)

    for k, w in zip(offsets, kernel):
        smoothed_s += w * np.roll(out, shift=k, axis=1)

    return smoothed_s

# ============== notebook cell 29 ==============
#@title redistributePhi and get_gaussian_kernel
def get_gaussian_kernel2d(kernel_size=4, sigma=1.0, device='cpu', dtype=torch.float32):
    """Generates a simple 2D Gaussian kernel for differentiable smoothing."""
    x = torch.arange(-kernel_size // 2 + 1., kernel_size // 2 + 1., device='cpu', dtype=dtype)
    k1d = torch.exp(-0.5 * (x / sigma) ** 2)
    k1d = k1d / k1d.sum()
    k2d = k1d.view(-1, 1) @ k1d.view(1, -1)
    return k2d.view(1, 1, kernel_size, kernel_size)
'''
@torch.no_grad()
def redistributePhi(phi, zs, cs):
    """
    Redistributes the control points phi along each z-slice curve so that
    they are positioned at the exact fractional curve distances given by cs.

    This version computes the new positions and copies them IN-PLACE back into
    the original 'phi' object. This preserves the python object id() so that
    the optimizer continues to track and update the parameters correctly.
    """
    device = phi.device
    dtype = phi.dtype
    Nz, Nc, _ = phi.shape

    cs_t = torch.tensor(cs, device=device, dtype=dtype)

    # 1. Compute segment lengths
    diffs = phi[:, 1:, :] - phi[:, :-1, :]
    lengths = torch.norm(diffs, dim=-1)

    # 2. Compute cumulative arc length
    zero_pad = torch.zeros((Nz, 1), device=device, dtype=dtype)
    cum_lengths = torch.cat([zero_pad, torch.cumsum(lengths, dim=1)], dim=1)

    # 3. Normalize to [0, 1]
    total_lengths = cum_lengths[:, -1:]
    c_current = cum_lengths / torch.clamp(total_lengths, min=1e-8)

    # 4. Find where targets fall
    cs_target = cs_t.unsqueeze(0).expand(Nz, Nc)
    idx = torch.searchsorted(c_current, cs_target)
    idx = torch.clamp(idx, 1, Nc - 1)
    idx_prev = idx - 1

    # 5. Extract fractional bounds
    c_prev = torch.gather(c_current, 1, idx_prev)
    c_next = torch.gather(c_current, 1, idx)

    # 6. Extract physical bounds
    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, 2)
    idx_prev_expanded = idx_prev.unsqueeze(-1).expand(-1, -1, 2)

    phi_prev = torch.gather(phi[:], 1, idx_prev_expanded)
    phi_next = torch.gather(phi[:], 1, idx_expanded)

    # 7. Compute interpolation parameter 't'
    denom = torch.clamp(c_next - c_prev, min=1e-8)
    t = (cs_target - c_prev) / denom
    t = t.unsqueeze(-1)

    # 8. Interpolate to get new points
    phi_interpolated = phi_prev + t * (phi_next - phi_prev)
    phi_new = torch.cat([
        phi[:, 0:1, :],
        phi_interpolated[:, 1:-1, :],
        phi[:, -1:, :]
    ], dim=1)

    # Project symmetry endpoints after redistribution
    phi_new[:, 0, 1] = 0.0
    phi_new[:, -1, 1] = 0.0
    # The front/rear vertices live ON the symmetry plane (y=0) but must be free to
    # SLIDE in x (radially) under the gradient -- previously their x was hard-tied
    # to the neighbour's x every redistribution, pinning the symmetry point and
    # producing a notch. Keep their own (gradient-driven) x; clamp only to forbid a
    # CONCAVE dimple (the front vertex recessing behind / rear vertex ahead of its
    # neighbour). The reflection already guarantees a smooth (vertical) tangent for
    # any vertex x, so no tie is needed for smoothness.
    phi_new[:, 0, 0] = torch.minimum(phi_new[:, 0, 0], phi_new[:, 1, 0])
    phi_new[:, -1, 0] = torch.maximum(phi_new[:, -1, 0], phi_new[:, -2, 0])

    phi.copy_(phi_new)
    return phi
'''
@torch.no_grad()
def redistributePhi(phi, zs, cs, freeze_bottom=True):
    """
    Redistributes the control points phi along each z-slice curve so that
    they are positioned at the exact fractional curve distances given by cs.

    This version computes the new positions and copies them IN-PLACE back into
    the original 'phi' object. This preserves the python object id() so that
    the optimizer continues to track and update the parameters correctly.

    freeze_bottom (default True) keeps the foot row (index 0) untouched, as in
    the original campaign. With freeze_bottom=False the foot row is a design
    variable too and is redistributed along with the rest (used by the
    --unfreeze-bottom path so the moving foot doesn't bunch independently).
    """
    device = phi.device
    dtype = phi.dtype
    Nz, Nc, _ = phi.shape
    r0 = 1 if freeze_bottom else 0          # first row to redistribute
    sub = phi[r0:]                          # rows that get resampled
    nrow = sub.shape[0]

    cs_t = torch.tensor(cs, device=device, dtype=dtype)

    # 1. Compute segment lengths
    diffs = sub[:, 1:, :] - sub[:, :-1, :]
    lengths = torch.norm(diffs, dim=-1)

    # 2. Compute cumulative arc length
    zero_pad = torch.zeros((nrow, 1), device=device, dtype=dtype)
    cum_lengths = torch.cat([zero_pad, torch.cumsum(lengths, dim=1)], dim=1)

    # 3. Normalize to [0, 1]
    total_lengths = cum_lengths[:, -1:]
    c_current = cum_lengths / torch.clamp(total_lengths, min=1e-8)

    # 4. Find where targets fall
    cs_target = cs_t.unsqueeze(0).expand(nrow, Nc)
    idx = torch.searchsorted(c_current, cs_target)
    idx = torch.clamp(idx, 1, Nc - 1)
    idx_prev = idx - 1

    # 5. Extract fractional bounds
    c_prev = torch.gather(c_current, 1, idx_prev)
    c_next = torch.gather(c_current, 1, idx)

    # 6. Extract physical bounds
    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, 2)
    idx_prev_expanded = idx_prev.unsqueeze(-1).expand(-1, -1, 2)

    phi_prev = torch.gather(sub, 1, idx_prev_expanded)
    phi_next = torch.gather(sub, 1, idx_expanded)

    # 7. Compute interpolation parameter 't'
    denom = torch.clamp(c_next - c_prev, min=1e-8)
    t = (cs_target - c_prev) / denom
    t = t.unsqueeze(-1)

    # 8. Interpolate to get new points (preserve the on-axis endpoints)
    phi_interpolated = phi_prev + t * (phi_next - phi_prev)
    sub_new = torch.cat([
        sub[:, 0:1, :],
        phi_interpolated[:, 1:-1, :],
        sub[:, -1:, :]
    ], dim=1)
    phi_new = torch.cat([phi[:r0], sub_new], dim=0)

    # Project symmetry endpoints after redistribution
    phi_new[:, 0, 1] = 0.0
    phi_new[:, -1, 1] = 0.0
    # The front/rear vertices live ON the symmetry plane (y=0) but must be free to
    # SLIDE in x (radially) under the gradient -- previously their x was hard-tied
    # to the neighbour's x every redistribution, pinning the symmetry point and
    # producing a notch. Keep their own (gradient-driven) x; clamp only to forbid a
    # CONCAVE dimple (the front vertex recessing behind / rear vertex ahead of its
    # neighbour). The reflection already guarantees a smooth (vertical) tangent for
    # any vertex x, so no tie is needed for smoothness.
    phi_new[:, 0, 0] = torch.minimum(phi_new[:, 0, 0], phi_new[:, 1, 0])
    phi_new[:, -1, 0] = torch.maximum(phi_new[:, -1, 0], phi_new[:, -2, 0])

    phi.copy_(phi_new)
    return phi


# ============== notebook cell 30 ==============
#@title footprint2contour

def _resample_closed_polyline_xy(xy: np.ndarray, m: int) -> np.ndarray:
    """
    Resample a closed polyline (xy) to m points approximately uniformly spaced by arc length.
    xy: (K,2) NOT necessarily closed (first point need not equal last).
    returns: (m,2) NOT explicitly closed (first != last), but represents a closed loop.
    """
    if m < 3:
        raise ValueError("m must be >= 3 for a closed contour.")

    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy must have shape (K,2).")
    if len(xy) < 3:
        raise ValueError("Need at least 3 points to define a closed contour.")

    # Ensure closure for arc-length bookkeeping
    if not np.allclose(xy[0], xy[-1]):
        xy_closed = np.vstack([xy, xy[0]])
    else:
        xy_closed = xy

    seg = np.diff(xy_closed, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    L = seglen.sum()
    if L <= 0:
        raise ValueError("Degenerate contour (zero length).")

    s = np.concatenate([[0.0], np.cumsum(seglen)])
    targets = np.linspace(0.0, L, m + 1)[:-1]  # exclude endpoint

    out = np.empty((m, 2), dtype=float)
    j = 0
    for i, t in enumerate(targets):
        while j < len(seglen) - 1 and s[j + 1] < t:
            j += 1
        denom = (s[j + 1] - s[j])
        a = 0.0 if denom == 0 else (t - s[j]) / denom
        out[i] = xy_closed[j] * (1 - a) + xy_closed[j + 1] * a

    return out


def _polygon_area(xy: np.ndarray) -> float:
    """Signed area of a closed polygon represented by (m,2) points (implicitly closed)."""
    x = xy[:, 0]
    y = xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def _fft_smooth_closed_curve(xy: np.ndarray,
                            cutoff_frac: float = 0.12,
                            taper_frac: float = 0.04,
                            preserve_area: bool = True) -> np.ndarray:
    """
    Periodic smoothing of a closed curve using an FFT low-pass filter on x+iy.

    cutoff_frac: keep approximately this fraction of the lowest Fourier modes.
                 Smaller => smoother (more aggressive). Typical 0.08–0.20.
    taper_frac:  cosine taper fraction after cutoff to avoid ringing.
    preserve_area: rescale about centroid to preserve polygon area magnitude.
    """
    xy = np.asarray(xy, dtype=float)
    m = len(xy)
    if m < 8:
        return xy  # too few points to meaningfully smooth

    z = xy[:, 0] + 1j * xy[:, 1]
    Z = np.fft.rfft(z)  # length nfreq = m//2 + 1

    nfreq = len(Z)
    # Determine cutoff/taper counts in frequency bins
    k = int(np.clip(np.floor(cutoff_frac * nfreq), 3, nfreq - 1))
    t = int(np.clip(np.floor(taper_frac * nfreq), 0, nfreq - k - 1))

    w = np.zeros(nfreq, dtype=float)
    w[:k] = 1.0
    if t > 0:
        # Cosine taper from 1 to 0 over the next t bins
        j = np.arange(1, t + 1)
        w[k:k + t] = 0.5 * (1.0 + np.cos(np.pi * j / (t + 1)))

    Zf = Z * w
    z_smooth = np.fft.irfft(Zf, n=m)

    xy_s = np.column_stack([z_smooth.real, z_smooth.imag])

    if preserve_area:
        a0 = abs(_polygon_area(xy))
        a1 = abs(_polygon_area(xy_s))
        if a0 > 0 and a1 > 0:
            s = np.sqrt(a0 / a1)
            c = xy_s.mean(axis=0)  # robust centroid for scaling
            xy_s = c + s * (xy_s - c)

    return xy_s


def formExclusionZone(phi: np.ndarray,
                      R: float = 1.0,
                      M: int = 512,
                      simplify_tol: float | None = None,
                      join_style: str = "round",
                      ensure_ccw: bool = True,
                      buffer_quad_segs: int = 32,
                      smooth: bool = True,
                      smooth_cutoff_frac: float = 0.12,
                      smooth_taper_frac: float = 0.04,
                      smooth_preserve_area: bool = True) -> np.ndarray:
    """
    Create an exclusion/pad contour around a closed loop phi by offsetting it outward by radius R,
    then returning a smoothed, resampled contour suitable for export to COMSOL.

    Parameters
    ----------
    phi : (N,3) array
        Ordered points on the base cross-section loop. z is assumed constant (e.g., 0).
    R : float
        Pad radius (offset distance).
    M : int
        Number of output contour points.
    simplify_tol : float or None
        Optional simplification tolerance (units of geometry).
    join_style : {"round","mitre","bevel"}
        Buffer join style.
    ensure_ccw : bool
        If True, return contour in counterclockwise orientation.
    buffer_quad_segs : int
        Buffer circle resolution: higher => smoother arcs from shapely buffer.
        Typical 16–64.
    smooth : bool
        If True, apply periodic FFT smoothing to remove cusps / kinks.
    smooth_cutoff_frac : float
        Low-pass cutoff fraction (0.08–0.20 typical).
    smooth_taper_frac : float
        Taper fraction after cutoff (0.02–0.08 typical).
    smooth_preserve_area : bool
        If True, rescale after smoothing to preserve area magnitude.

    Returns
    -------
    contour : (M,3) array
        Smoothed contour points, z is constant (taken from phi[0,2]).
    """
    try:
        from shapely.geometry import LinearRing
    except Exception as e:
        raise ImportError("This function requires shapely. Install with: pip install shapely") from e

    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 2 or phi.shape[1] != 3:
        raise ValueError("phi must have shape (N,3).")
    if len(phi) < 3:
        raise ValueError("phi must contain at least 3 points.")
    if not np.isfinite(phi).all():
        raise ValueError("phi contains NaN/Inf.")
    if R <= 0:
        raise ValueError("R must be positive.")
    if M < 3:
        raise ValueError("M must be >= 3.")

    z0 = float(phi[0, 2])
    xy = phi[:, :2]

    ring = LinearRing(xy)

    js_map = {"round": 1, "mitre": 2, "bevel": 3}
    if join_style not in js_map:
        raise ValueError('join_style must be one of {"round","mitre","bevel"}.')

    # Buffer outward by R. Shapely 2.x uses quad_segs; older uses resolution.
    try:
        poly = ring.buffer(R, join_style=js_map[join_style], quad_segs=int(buffer_quad_segs))
    except TypeError:
        poly = ring.buffer(R, join_style=js_map[join_style], resolution=int(buffer_quad_segs))

    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda p: p.area)

    if simplify_tol is not None and simplify_tol > 0:
        poly = poly.simplify(simplify_tol, preserve_topology=True)

    exterior = np.asarray(poly.exterior.coords, dtype=float)  # (K,2), last==first
    exterior_xy = exterior[:-1]

    # Resample to M points
    exterior_xy = _resample_closed_polyline_xy(exterior_xy, M)

    # Enforce CCW if requested
    if ensure_ccw:
        if _polygon_area(exterior_xy) < 0:
            exterior_xy = exterior_xy[::-1]

    # Final smoothing step to remove cusps/kinks
    if smooth:
        exterior_xy = _fft_smooth_closed_curve(
            exterior_xy,
            cutoff_frac=float(smooth_cutoff_frac),
            taper_frac=float(smooth_taper_frac),
            preserve_area=bool(smooth_preserve_area),
        )

        # Re-enforce CCW (smoothing can flip if something degenerate happens)
        if ensure_ccw and _polygon_area(exterior_xy) < 0:
            exterior_xy = exterior_xy[::-1]

    contour = np.column_stack([exterior_xy, np.full((M,), z0, dtype=float)])
    return contour

# ============== notebook cell 31 ==============
#@title fetchControlPoints
def fetchControlPoints(path: str) -> np.ndarray:
    """
    Parse a COMSOL-generated .mphtxt export containing exactly ONE 3D interpolation curve,
    and return its control points as an (n, 3) float array with columns [x, y, z].

    This function looks for the section that begins with a line like:
        # control points
    and then reads subsequent numeric rows until a blank line or a new comment/section starts.

    Notes
    -----
    - If the curve is *rational*, COMSOL may include a 4th value (weight) per control point.
      In that case, this function still returns only x,y,z (first three columns).
    - If no "# control points" section is found, it falls back to the "Vertices" section
      (less preferred, but can be useful for some exports).

    Parameters
    ----------
    path : str
        Path to the .mphtxt file.

    Returns
    -------
    np.ndarray
        Array of shape (n, 3) containing control point coordinates.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If no points can be parsed, or the expected section is missing/malformed.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    def _parse_xyz_block(start_idx: int) -> list[list[float]]:
        pts: list[list[float]] = []
        for j in range(start_idx, len(lines)):
            s = lines[j].strip()
            if not s:
                break
            if s.startswith("#"):
                break

            parts = s.split()
            if len(parts) < 3:
                # Not a point row; stop if we hit a new section-like line
                break

            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                # If the row isn't parseable as floats, treat it as end of block
                break

            pts.append([x, y, z])
        return pts

    # 1) Preferred: "# control points" section
    cp_header_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "# control points":
            cp_header_idx = i
            break

    if cp_header_idx is not None:
        pts = _parse_xyz_block(cp_header_idx + 1)
        if pts:
            return np.asarray(pts, dtype=np.float64)

        raise ValueError(f'Found "# control points" in "{path}" but parsed 0 points.')

    # 2) Fallback: "Vertices" section (COMSOL often includes extra columns after xyz)
    #    We look for a line exactly "# Vertices" and then parse rows whose first 3 tokens are floats.
    vtx_header_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "# vertices":
            vtx_header_idx = i
            break

    if vtx_header_idx is not None:
        # Skip any immediate comment header lines like "# X Y Z dom tol"
        k = vtx_header_idx + 1
        while k < len(lines) and lines[k].lstrip().startswith("#"):
            k += 1

        pts: list[list[float]] = []
        for j in range(k, len(lines)):
            s = lines[j].strip()
            if not s:
                break
            if s.startswith("#"):
                break
            parts = s.split()
            if len(parts) < 3:
                break
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                break
            pts.append([x, y, z])

        if pts:
            return np.asarray(pts, dtype=np.float64)

        raise ValueError(f'Found "# Vertices" in "{path}" but parsed 0 vertices.')

    raise ValueError(
        f'Could not find a "# control points" section (or "# Vertices" fallback) in "{path}".'
    )
from scipy.interpolate import splprep, splev

def fit_closed_bspline(P, k=3, s=0.0, n_eval=400):
    """
    Fit a closed (periodic) parametric B-spline to planar points.

    Parameters
    ----------
    P : (N,2) array
        Input loop points, in order around the loop.
    k : int
        Spline degree (3 = cubic). Must satisfy 1 <= k <= 5 and k < N.
    s : float
        Smoothing factor. s=0 gives interpolation. Larger s smooths (still periodic).
    n_eval : int
        Number of points to sample on the fitted spline.

    Returns
    -------
    tck : tuple
        Spline representation (knots, coeffs, degree).
    u : (N,) array
        Parameter values for the input points.
    C : (n_eval,2) array
        Sampled points on the spline.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("P must have shape (N,2).")
    if len(P) < (k + 1):
        raise ValueError(f"Need N >= k+1 points; got N={len(P)}, k={k}.")

    # Ensure not explicitly duplicated endpoint (splprep(per=True) expects a loop without repeating last=first)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]

    x, y = P[:, 0], P[:, 1]

    # Optional: better parameterization than uniform (helps when points unevenly spaced)
    # chord-length parameterization
    d = np.sqrt(np.sum(np.diff(P, axis=0, append=P[:1])**2, axis=1))
    u0 = np.concatenate(([0.0], np.cumsum(d[:-1])))
    u0 /= u0[-1] if u0[-1] > 0 else 1.0

    tck, u = splprep([x, y], u=u0, k=k, s=s, per=True)

    uu = np.linspace(0, 1, n_eval, endpoint=False)
    xx, yy = splev(uu, tck)
    C = np.column_stack([xx, yy])
    return tck, u, C

# ============== notebook cell 32 ==============
#@title animateImages
def natural_sort_key(s):
    """Key function for natural sorting (e.g., 1, 2, 10 instead of 1, 10, 2)"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def animateImages(folder, framerate, haveSubstring='', name=None):
    """
    Generates a GIF from a directory of .png and .jpg images using natural sorting.
    """
    # 1. Determine the output name
    if name is None:
        folder_name = os.path.basename(os.path.normpath(folder))
        if not folder_name:
            folder_name = "animated"
        name = f"{folder_name}.gif"

    # 2. Filter and collect valid files
    valid_extensions = {'.png', '.jpg'}
    filepaths = []

    for filename in os.listdir(folder):
        if haveSubstring in filename:
            ext = os.path.splitext(filename)[1].lower()
            if ext in valid_extensions:
                filepaths.append(os.path.join(folder, filename))

    # 3. Sort files NATURALLY to fix flickering
    filepaths.sort(key=natural_sort_key)

    if not filepaths:
        print(f"No valid images found in {folder} matching the criteria.")
        return

    # 4. Process the images
    images = []
    for filepath in filepaths:
        try:
            img = Image.open(filepath).convert('RGB')
            images.append(img)
        except Exception as e:
            print(f"Error processing {filepath}: {e}")

    # 5. Generate and save the GIF
    if images:
        # Calculate duration per frame in milliseconds
        frame_duration = int(1000 / framerate)

        images[0].save(
            folder+'/'+name,
            save_all=True,
            append_images=images[1:],
            duration=frame_duration,
            loop=0  # 0 means loop infinitely
        )
        print(f"Successfully saved GIF as: {name}")
    else:
        print("Failed to generate GIF: No images could be processed.")

# ============== notebook cell 33 ==============
#@title comsolOpt
import json as _invdes_json

class comsolOpt(ComsolSession):
    def __init__(self, comsolFile, inputsFolder, outputsFolder, vertFileNames, port=None, host="localhost", verbose=1):
        self.comsolFile = comsolFile
        self.inputsFolder = inputsFolder
        self.outputsFolder = outputsFolder
        self.port = port
        self.host = host
        self.verbose = verbose
        self.evo=[]
        self.vertFileNames=vertFileNames
        self.radSlices={}
        self.zSlices={}
        super().__init__(self.comsolFile,start_mph=True,port=self.port,host=self.host,verbose=self.verbose)

    def initializeOpt(self,phi_init,zs,cs,clearEvo=True,phi_bounds = None,alpha_bounds= None,):
        if clearEvo:
            self.evo=[]
        self.phi_init=phi_init
        self.zs=zs
        self.cs=cs
        self.zLevels=np.array([30,55,80,105,130,155,180,205,230,255,280,305,330])
        self.phi_bounds=phi_bounds
        self.alpha_bounds=alpha_bounds
        return

    def exportPodium(self):
        j = self._java(self.model)
        geom = self.model.java.component("comp1").geom("geom1")
        geom.feature(f"ic1").importData()
        j.component("comp1").geom("geom1").run("ic1")
        j.component("comp1").geom("geom1").export().selection().init()
        j.component("comp1").geom("geom1").export().selection().set("ic1")
        j.component("comp1").geom("geom1").export(self.outputsFolder+'/horizInterpcurve.mphtxt')
        fff=fetchControlPoints(self.outputsFolder+'/horizInterpcurve.mphtxt')
        fff=np.concatenate([fff,fff[-1:]],axis=0)
        _,_,cs=fit_closed_bspline(fff[:,:2], k=3, s=0.0, n_eval=400)
        cs=np.concatenate([cs,np.zeros_like(cs[:,0:1])],axis=1)
        ez=formExclusionZone(phi= cs[:-1],R = 0.01,M = 212,smooth = False,)
        writeOutComsolFile(fileName=self.inputsFolder+'/ez_contour.txt',data=ez[:,:2])
        ez2=formExclusionZone(phi= cs[:-1],R = 0.02,M = 212,smooth = False,)
        writeOutComsolFile(fileName=self.inputsFolder+'/dc_contour.txt',data=ez2[:,:2])
        maxEZloc=np.argmax(ez[:,1])
        maxCoords=ez[maxEZloc:maxEZloc+1]
        minCoords=deepcopy(maxCoords)
        minCoords[0,1]=-minCoords[0,1]
        tracePoly=np.concatenate((maxCoords,minCoords,np.array([[0.6333362681,-maxCoords[0,1],0.03]]),np.array([[0.6333362681,maxCoords[0,1],0.03]])))
        writeOutComsolFile(fileName=self.inputsFolder+'/trace_contour.txt',data=tracePoly[:,:2])
        maxEZ2loc=np.argmax(ez2[:,1])
        maxCoords2=ez2[maxEZ2loc:maxEZ2loc+1]
        minCoords2=deepcopy(maxCoords2)
        minCoords2[0,1]=-minCoords2[0,1]
        tracePoly2=np.concatenate((np.array([[minCoords2[0,0],-0.2,0.03]]),maxCoords2,np.array([[2*0.3146625176-maxCoords2[0,1],maxCoords2[0,1],0.03]]),np.array([[0.3146625176-0.1,0.3146625176+0.1,0.03]]),
                                np.array([[0.8,0.3146625176+0.1,0.03]]),np.array([[0.8,-0.2,0.03]])))
        writeOutComsolFile(fileName=self.inputsFolder+'/dctrace_contour.txt',data=tracePoly2[:,:2])
        return

    def exportPhi(self,controlPoints) -> None:
        phi_split=[]
        for i,psh in enumerate(controlPoints):
            arrModRef=reflectCloud(psh[:,:2],0,np.array([0,0]))
            arrModRefB=np.zeros([len(arrModRef),3])
            arrModRefB[:,:2]=arrModRef
            arrModRefB[:,2]=psh[:,2]
            arrModRefB=np.flip(arrModRefB[1:-1],axis=0)
            phi_split.append(np.concatenate([psh,arrModRefB]))

        for zLevel,phiSet in zip(self.zLevels,phi_split):
            nm=self.inputsFolder+'/horiz_z'+str(zLevel).replace('.','p').replace('p0','')+'.txt'
            writeOutComsolFile(nm, phiSet, header=None, delimiter="\t",
                            precision=15, uppercase_E=True, newline="\n")
        for k,vertFileName in enumerate(self.vertFileNames):
            nm=self.inputsFolder+'/'+vertFileName
            phiSet=np.array([ps[k] for ps in phi_split])
            writeOutComsolFile(nm, phiSet, header=None, delimiter="\t",
                            precision=15, uppercase_E=True, newline="\n")
        self.exportPodium()
        return

    def importGrad(self):
        self.grad_np=readInComsolFile(self.outputsFolder+'/shapeGrad_DYN.txt')
        self.grad_np[:,3:]*=-1
        try:
            self.norms_np = readInComsolFile(self.outputsFolder+'/norms_DYN.txt')
        except Exception as e:
            raise e
        self.fields=readInComsolFile(self.outputsFolder+'/fieldTarget_DYN.txt')
        self.objStuff=readInComsolFile(self.outputsFolder+'/obj_DYN.txt')
        self.Cparams=readInComsolFile(self.outputsFolder+'/fitCoeffs_DYN.txt')
        for lvl in ['B','M','T']:
            for ang in ['90','112','135']:
                fName='RFS'+lvl+ang+'.txt'
                self.radSlices[lvl+ang]=readInComsolFile(self.outputsFolder+'/'+fName)
                if lvl=='B':
                    fName='ZFS'+ang+'.txt'
                    self.zSlices[ang]=readInComsolFile(self.outputsFolder+'/'+fName)
        return self.grad_np, self.fields, (self.objStuff[0,1],self.objStuff[0,2],self.objStuff[0,3],self.objStuff[0,4])


    def runOpt(
        self,
        maxIter: int,
        lr_phi: float = 1e-2,
        optimizer: str = "Adam",
        device: str | None = None,
        dtype: torch.dtype = torch.float32,
        interp_method: str = "idw",
        interp_k: int = 8,
        interp_p: float = 2.0,
        descent: bool = True,
        grad_clip: float | None = None,
        normalize_grad: bool = False,
        seed: int | None = None,
        saveEvo=None,
        filter_grad_percentile: float = 0.98,
        enable_redistribute_phi: bool = True,
    ):
        """Optimize phi; logs per-iteration JSON metrics next to pickle output."""
        if self.verbose > 0:
            print(f"Verbosity set to {self.verbose}. Beginning preoptimization.")
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.saveName = saveEvo.rstrip('.txt').rstrip('.pkl')
        evoName = saveEvo.split('/')[-1]
        try:
            os.mkdir(self.saveName)
        except FileExistsError:
            pass

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.phi_param = torch.nn.Parameter(torch.as_tensor(self.phi_init, dtype=dtype, device=device))

        opt_name = optimizer.lower()
        param_groups = [{"params": [self.phi_param], "lr": lr_phi}]
        if opt_name == "adam":
            opt = torch.optim.Adam(param_groups)
        elif opt_name == "sgd":
            opt = torch.optim.SGD(param_groups)
        elif opt_name == "rmsprop":
            opt = torch.optim.RMSprop(param_groups)
        else:
            raise ValueError("optimizer must be one of: Adam, SGD, RMSprop")
        self.evo=[]

        start=datetime.now()
        sign = -1.0 if descent else 1.0
        if self.verbose>0:
            print('Preopt completed. Beginning optimization. Time is '+str(datetime.now()))

        stopped_reason = None
        for it in range(int(maxIter)):
            self.it=it
            try:
                opt.zero_grad(set_to_none=True)
                phi_np = self.phi_param.detach()
                grad_np, fieldVal,objVals = self.phi2grad(phi_np,self.zs,self.cs)

                grad_np_before_filter = np.asarray(grad_np.cpu(), dtype=float)
                grad_flat_mag = float(np.linalg.norm(grad_np_before_filter.ravel()))

                grad_np = grad_np_before_filter
                grad_np = filterGrad(grad_np, percentile=filter_grad_percentile, l=0)

                flat_before = np.linalg.norm(grad_np_before_filter.ravel())
                flat_after = np.linalg.norm(grad_np.ravel())
                filt_cos = (
                    float((grad_np_before_filter.ravel() @ grad_np.ravel()) /
                          (flat_before * flat_after + 1e-30))
                    if flat_before > 0 and flat_after > 0
                    else 1.0
                )

                if normalize_grad:
                    norms = np.linalg.norm(grad_np, axis=1) + 1e-12
                    med = np.median(norms)
                    if med > 0:
                        grad_np = grad_np / med
                g = torch.as_tensor(sign * grad_np, dtype=dtype, device=device)
                g[0,:,:]=0
                if grad_clip is not None:
                    gn = torch.linalg.norm(g)
                    if gn > grad_clip:
                        g = g * (grad_clip / (gn + 1e-12))
                self.phi_param.grad = g

                self.evo.append({
                    'phi':deepcopy(phi_np.cpu().numpy()),
                    'grad':deepcopy(g.cpu().numpy()),
                    'fields':deepcopy(fieldVal),
                    'loss':deepcopy(objVals),
                    'time':(datetime.now()-start).total_seconds(),
                    'cs':deepcopy(self.cs),
                    'zs':deepcopy(self.zs),
                    'radSlices':deepcopy(self.radSlices),
                    'zSlices':deepcopy(self.zSlices),
                    'Cparams':deepcopy(self.Cparams[0,3:]),
                })
                opt.step()
                with torch.no_grad():
                    self.phi_param.data[:, 0, 1] = 0.0
                    self.phi_param.data[:, -1, 1] = 0.0
                    self.phi_param.data[:, 0, 0] = self.phi_param.data[:, 1, 0]
                    self.phi_param.data[:, -1, 0] = self.phi_param.data[:, -2, 0]
                if self.phi_bounds is not None:
                    lo, hi = self.phi_bounds
                    lo_t = torch.as_tensor(lo, dtype=dtype, device=device)
                    hi_t = torch.as_tensor(hi, dtype=dtype, device=device)
                    with torch.no_grad():
                        self.phi_param.data = torch.max(torch.min(self.phi_param.data, hi_t), lo_t)

                if self.verbose>0 and it%self.verbose==0:
                    print(str(datetime.now())+', it '+str(it)+', loss = '+str(objVals[0]+objVals[1]+objVals[2]+objVals[3])+', individual losses = '+str([objVals[0],objVals[1],objVals[2],objVals[3]]))


                if enable_redistribute_phi and it%4==0 and it!=0:
                    self.phi_param=redistributePhi(self.phi_param,self.zs,self.cs)
            except Exception as e:
                print(e)
                raise e

        if saveEvo is not None:
            with open(self.saveName+'/'+evoName,'wb') as f:
                pickle.dump(self.evo,f)
            self.model.save(self.saveName+'/'+evoName.rstrip('.txt').rstrip('.pkl')+'.mph')
        return self.evo


# ============== notebook cell 40 ==============
def multipoleFit(r,a0,a2,a3,a4):
    return a0+a2*r**2+a3*r**3+a4*r**4
def quadrupoleFit(r,a0,a2):
    return a0+a2*r**2
def yieldRow(fig,ax,ffr,ffz):
    returnPopt=[]
    nL_params=[0,0]
    j=0
    for (z,lvl) in zip([0.15,0.2,0.25],['B','M','T']):
        for (ang,angS) in zip([90,112.5,135],['90','112','135']):
            datax,datay=ffr[lvl+angS][:,0],ffr[lvl+angS][:,1]
            popt,pconv=curve_fit(multipoleFit,datax,datay,p0=[0,1e9,1e9,1e-4])
            if lvl+angS=='M112':
                returnPopt.append(deepcopy(popt))

            # 1. Center the data on the potential minimum
            # This prevents the fit from flattening the curvature to accommodate a DC/linear offset.
            min_idx = np.argmin(datay)
            r_phys = datax - datax[min_idx]
            V_phys = datay - datay[min_idx]

            # 2. Determine Scaling Factors for O(1)
            # Using the max absolute value in the scan range ensures values are ~[-1, 1]
            r_scale = np.max(np.abs(r_phys))
            V_scale = np.max(np.abs(V_phys))

            # Avoid division by zero if flat or single point (unlikely in sim, but safe)
            if r_scale == 0: r_scale = 1.0
            if V_scale == 0: V_scale = 1.0

            # 3. Create Normalized Arrays
            r_norm = r_phys / r_scale
            V_norm = V_phys / V_scale

            # 4. Fit to O(1) Data
            # p0 is now simple because the data is normalized: [offset=0, curvature=1, cubic=0, quartic=0]
            popt_norm, _ = curve_fit(multipoleFit, r_norm, V_norm, p0=[0, 1, 0, 0])
            c0_norm, c2_norm, c3_norm, c4_norm = popt_norm

            # 5. De-scale coefficients to Physical Units
            # Relation: c_phys = c_norm * (V_scale / r_scale^n)
            c2_phys = c2_norm * (V_scale / r_scale**2)
            c3_phys = c3_norm * (V_scale / r_scale**3)
            c4_phys = c4_norm * (V_scale / r_scale**4)

            # 6. Calculate a2 and a3 metrics (with **22 typo fixed to **2)
            # We use physical coefficients here so the units match the paper's definitions
            if c2_phys != 0:
                term1 = -15/16 * (c3_phys / c2_phys)**2  # Fixed **22 -> **2
                term2 = 3/4 * (c4_phys / c2_phys)
                a2u = term1 + term2
                a3u = (c3_phys / c2_phys) * a2u
            else:
                a2u, a3u = 0, 0
            A=110e-9
            popt2,pconv=curve_fit(quadrupoleFit,datax,datay)
            ax[j].plot(datax,datay)
            fitDat=quadrupoleFit(datax,*popt2)
            dataDiff=float(np.sum(np.abs(datay/np.max(datay)-fitDat/np.max(datay))**2)/len(datay))
            ax[j].plot(datax,fitDat,linestyle='--',alpha=0.7)
            ax[j].scatter(datax[::3],multipoleFit(datax[::3],*popt),c='C1',marker='o',s=8)
            ax[j].set_title('z='+str(z)+', ang='+str(ang)+f'\nFit-real resid = {dataDiff:.4E}\nT1={a2u*A**2:.3E},T2={a3u*A**3:.3E}',fontsize=7)
            nL_params[0]+=a2u*A**2
            nL_params[1]+=a3u*A**3
            nL_params[0]/=2
            nL_params[1]/=2
            j+=1
    for (ang,angS) in zip([90,112.5,135],['90','112','135']):
        datax,datay=ffz[angS][:,0],ffz[angS][:,1]
        ax[j].plot(datax,datay)
        ax[j].set_title('R=0.1, ang='+str(ang),fontsize=7)
        j+=1
    ax[0].set_ylabel('Pseudopotential',fontsize=7)
    return fig,ax,nL_params

# ============== notebook cell 46 ==============
#@title projectAlongDirection(pointA, pointB, stepSize), projectGrad(grad, pointA, pointB)
def projectAlongDirection(pointA, pointB, stepSize):
    """
    Return a point starting at pointA and moving toward pointB by an absolute
    distance stepSize.

    Parameters
    ----------
    pointA : np.ndarray
        1D array representing the starting point.
    pointB : np.ndarray
        1D array representing the target direction point.
    stepSize : float
        Absolute distance to move from pointA toward pointB.

    Returns
    -------
    pointC : np.ndarray
        Point located stepSize away from pointA in the direction of pointB.
    """
    origShape=deepcopy(pointA.shape)
    pointA = np.asarray(pointA, dtype=float).ravel()
    pointB = np.asarray(pointB, dtype=float).ravel()


    direction = pointB - pointA
    norm = np.linalg.norm(direction)

    if norm == 0:
        raise ValueError("pointA and pointB are identical, so the direction is undefined.")

    unit_direction = direction / norm
    pointC = pointA + stepSize * unit_direction

    return np.reshape(pointC,origShape)

def projectGrad(grad, pointA, pointB):
    """
    Return the scalar projection of `grad` along the direction pointA -> pointB.

    Computes:

        grad · unit_direction

    where

        unit_direction = (pointB - pointA) / ||pointB - pointA||

    Parameters
    ----------
    grad : torch.Tensor
        1D tensor representing the gradient vector.
    pointA : torch.Tensor
        1D tensor representing the starting point.
    pointB : torch.Tensor
        1D tensor representing the direction point.

    Returns
    -------
    scalar_projection : torch.Tensor
        Scalar projection of grad along the direction from pointA to pointB.
    """
    if not isinstance(grad, torch.Tensor):
        raise TypeError("grad must be a torch tensor.")
    if not isinstance(pointA, torch.Tensor) or not isinstance(pointB, torch.Tensor):
        raise TypeError("pointA and pointB must be torch tensors.")

    if grad.ndim != 1 or pointA.ndim != 1 or pointB.ndim != 1:
        raise ValueError("grad, pointA, and pointB must all be 1D tensors.")

    if grad.shape != pointA.shape or pointA.shape != pointB.shape:
        raise ValueError("grad, pointA, and pointB must all have the same shape.")

    direction = pointB - pointA
    norm = torch.linalg.norm(direction)

    if norm == 0:
        raise ValueError("pointA and pointB are identical, so the projection direction is undefined.")

    unit_direction = direction / norm
    scalar_projection = torch.dot(grad, unit_direction)

    return scalar_projection

# ============== notebook cell 47 ==============
#@title computeFD(objective, pointA, pointB)
def computeFD(objective, pointA, pointB):
    """
    Compute the finite-difference directional derivative of `objective`
    at `pointA` along the direction pointA -> pointB.

    This uses a right-handed / forward finite difference:

        directional_derivative ≈ [f(pointB) - f(pointA)] / ||pointB - pointA||

    Parameters
    ----------
    objective : callable
        Function accepting a single 1D torch tensor and returning a scalar.
    pointA : torch.Tensor
        1D tensor representing the base point x.
    pointB : torch.Tensor
        1D tensor representing the displaced point x + h.

    Returns
    -------
    fd : torch.Tensor
        Scalar finite-difference directional derivative of objective at pointA
        along the unit direction from pointA to pointB.
    """

    if not isinstance(pointA, torch.Tensor) or not isinstance(pointB, torch.Tensor):
        raise TypeError("pointA and pointB must be torch tensors.")

    if pointA.shape != pointB.shape:
        raise ValueError("pointA and pointB must have the same shape.")

    displacement = pointB.ravel() - pointA.ravel()
    stepSize = torch.linalg.norm(displacement)

    if stepSize == 0:
        raise ValueError("pointA and pointB are identical, so the finite difference direction is undefined.")

    with torch.no_grad():
        fA = objective(pointA)
        fB = objective(pointB)

    fd = (fB - fA) / stepSize

    return fd
