"""dc_bias_opt.py -- exact inner-loop DC bias QP (work package A4).

Implements the "inner problem" of DC_INVERSE_PLAN.md Sec.3: given a fixed
geometry, the map from the n_e electrode DC bias voltages a to the
normalized harmonic coefficients d is LINEAR, d = M @ a (M is (ncoef, n_e),
one column per electrode "basis solve" at 1 V, everything else grounded).
We want the bias set a, bounded elementwise by |a_i| <= vmax, that puts as
much amplitude as possible on one target coefficient (row t) while
punishing a chosen set of other coefficients (rows S, t not in S):

    maximize_a   J(a) = (M a)_t - lam * sum_{j in S} (M a)_j**2 - eps*||a||**2
    subject to   -vmax <= a_i <= vmax

This is a strictly concave quadratic program (for eps > 0):

    Hessian(J) = -2*(lam * M_S^T M_S + eps*I)  is negative definite

so J has a unique global maximizer on the box.  Equivalently f = -J is a
strictly convex quadratic and we minimize f over the box with an exact,
deterministic active-set method (n_e is small -- at most a couple dozen in
this project -- so a finite number of working-set changes suffices), and
every returned solution is independently re-certified against the KKT
conditions for box-constrained optimality:

    free coordinate i         (|a_i| < vmax):  dJ/da_i ~= 0
    coordinate pinned at +vmax:                 dJ/da_i >= 0  (still "wants"
                                                 to increase, blocked by bound)
    coordinate pinned at -vmax:                 dJ/da_i <= 0

No randomness is used anywhere -- solve_bias_qp is deterministic and two
calls with identical inputs return bit-identical output.

Also provided:
  - solve_bias_lp: diagnostic LP variant (scipy.optimize.linprog / HiGHS)
    that maximizes (M a)_t subject to a *subset* of coefficients being
    exactly zero (rather than softly punished) plus the box.
  - sweep_lambda: convenience wrapper tabulating the QP solution and the
    target/leakage tradeoff over a list of lambda values.
  - c4_pattern_projection: per-pad-family C4 character projection of an
    8-vector of biases (2 pad families x 4 copies), used to verify that an
    optimum which is only driven by punishing off-target harmonics is a
    pure irrep-k=2 pattern (DC_INVERSE_PLAN.md Sec.2).

Pure numpy/scipy, float64 throughout.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

__all__ = [
    "solve_bias_qp",
    "solve_bias_lp",
    "sweep_lambda",
    "c4_pattern_projection",
]

# ---------------------------------------------------------------------------
# internal: exact active-set solver for a strictly convex box-constrained QP
# ---------------------------------------------------------------------------
#
#   minimize   f(a) = 0.5 * a^T H a + c^T a
#   subject to lb_i <= a_i <= ub_i
#
# H must be symmetric positive (semi-)definite.  Classic primal active-set
# method for simple bounds (e.g. Nocedal & Wright Sec.16.2 specialized to
# box constraints): maintain a working set of coordinates pinned to a bound;
# at each outer iteration, exactly minimize f over the free coordinates
# (equality-constrained subspace solve); if the unconstrained subspace
# minimizer leaves the box, take the maximal feasible step along the way and
# add the first newly-hit bound to the working set (a "blocking" step); if
# the subspace minimizer is feasible, check the KKT multiplier sign on every
# pinned coordinate and release the most-violated one, or stop if none are
# violated.  For a strictly convex QP with simple-bound constraints (which
# trivially satisfy the linear independence constraint qualification) this
# terminates in a finite number of working-set changes.


def _solve_box_qp(H, c, lb, ub, tol=1e-10, max_iter=2000):
    n = H.shape[0]
    a = np.zeros(n, dtype=np.float64)
    a = np.clip(a, lb, ub)
    # status[i]: 0 = free, -1 = pinned at lb, +1 = pinned at ub
    status = np.zeros(n, dtype=np.int8)

    n_iter = 0
    converged = False
    for _ in range(max_iter):
        n_iter += 1
        free = status == 0
        fixed = ~free

        if np.any(free):
            H_ff = H[np.ix_(free, free)]
            if np.any(fixed):
                coupling = H[np.ix_(free, fixed)] @ a[fixed]
            else:
                coupling = 0.0
            rhs = -(c[free] + coupling)
            a_free_star = np.linalg.solve(H_ff, rhs)
        else:
            a_free_star = np.empty(0, dtype=np.float64)

        free_idx = np.where(free)[0]
        d = a_free_star - a[free_idx]

        # maximal feasible step alpha in [0, 1] along d before hitting a bound
        alpha = 1.0
        block_var = -1
        block_bound = 0
        for k, idx in enumerate(free_idx):
            dk = d[k]
            if dk > 1e-14:
                lim = (ub[idx] - a[idx]) / dk
                if lim < alpha:
                    alpha, block_var, block_bound = lim, idx, +1
            elif dk < -1e-14:
                lim = (lb[idx] - a[idx]) / dk
                if lim < alpha:
                    alpha, block_var, block_bound = lim, idx, -1
        alpha = max(0.0, alpha)

        if block_var >= 0 and alpha < 1.0 - 1e-12:
            # partial (blocking) step: move to the bound, pin that coordinate
            a[free_idx] = a[free_idx] + alpha * d
            a[block_var] = ub[block_var] if block_bound == +1 else lb[block_var]
            status[block_var] = block_bound
            continue

        # full subspace step accepted
        a[free_idx] = a_free_star

        # KKT multiplier check on the pinned coordinates
        grad = H @ a + c
        release_var = -1
        worst = tol
        for idx in np.where(fixed)[0]:
            s = status[idx]
            v = -grad[idx] if s == -1 else grad[idx]
            if v > worst:
                worst = v
                release_var = idx

        if release_var == -1:
            converged = True
            break
        status[release_var] = 0

    return a, status, n_iter, converged


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def solve_bias_qp(M, t, punish_idx, lam, vmax=10.0, ridge=1e-9,
                   tol=1e-10, max_iter=2000):
    """Exact solver for the inner bias QP (DC_INVERSE_PLAN.md Sec.3).

    maximize_a  (M a)_t - lam * sum_{j in punish_idx} (M a)_j**2 - ridge*||a||**2
    subject to  |a_i| <= vmax

    Parameters
    ----------
    M : (ncoef, n_e) array_like
        Linear map from electrode biases to normalized harmonic coefficients.
    t : int
        Row index of the target coefficient.
    punish_idx : array_like of int
        Row indices to punish (quadratically).  Must not contain t.
    lam : float
        Punishment strength lambda >= 0.
    vmax : float
        Box half-width (|a_i| <= vmax).
    ridge : float
        Ridge / tie-break regularizer eps >= 0 (eps > 0 guarantees strict
        concavity hence a unique global maximizer).
    tol : float
        Internal active-set KKT tolerance (multiplier release threshold).
    max_iter : int
        Safety cap on active-set outer iterations.

    Returns
    -------
    a : (n_e,) ndarray, float64
        The certified global maximizer.
    info : dict with keys
        'J'            : J(a) at the optimum
        'd'            : M @ a
        'active_set'   : {'free': [...], 'upper': [...], 'lower': [...]}
        'grad'         : gradient of J at a (dJ/da)
        'kkt_residual' : max KKT-condition violation (see module docstring)
        'n_iter'       : number of active-set outer iterations used
        'converged'    : whether the active-set loop terminated cleanly
        'certified'    : bool, True iff converged and kkt_residual < 1e-8
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("M must be 2-D (ncoef, n_e)")
    ncoef, n_e = M.shape
    t = int(t)
    if not (0 <= t < ncoef):
        raise ValueError(f"t={t} out of range for M with {ncoef} rows")

    S = np.asarray(punish_idx, dtype=np.int64).reshape(-1)
    if S.size and np.any(S == t):
        raise ValueError("punish_idx must not contain the target index t")
    if S.size and (np.any(S < 0) or np.any(S >= ncoef)):
        raise ValueError("punish_idx has an index out of range for M")

    lam = float(lam)
    if lam < 0:
        raise ValueError("lam must be >= 0")
    ridge = float(ridge)
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    vmax = float(vmax)
    if vmax <= 0:
        raise ValueError("vmax must be > 0")

    g = M[t, :].copy()
    if S.size:
        M_S = M[S, :]
        H = 2.0 * lam * (M_S.T @ M_S) + 2.0 * ridge * np.eye(n_e)
    else:
        H = 2.0 * ridge * np.eye(n_e)
    c = -g

    lb = -vmax * np.ones(n_e)
    ub = vmax * np.ones(n_e)

    a, status, n_iter, converged = _solve_box_qp(H, c, lb, ub, tol=tol,
                                                  max_iter=max_iter)

    d = M @ a
    S_vals = d[S] if S.size else np.zeros(0)
    J = float(d[t] - lam * np.sum(S_vals ** 2) - ridge * np.sum(a ** 2))

    grad = g - H @ a  # dJ/da = g - 2*lam*M_S^T M_S a - 2*ridge*a = g - H a

    # independent KKT re-certification (does not reuse the internal loop's
    # running tolerance bookkeeping)
    kkt_residual = 0.0
    for i in range(n_e):
        if status[i] == 0:
            kkt_residual = max(kkt_residual, abs(grad[i]))
        elif status[i] == +1:
            kkt_residual = max(kkt_residual, max(0.0, -grad[i]))
        else:
            kkt_residual = max(kkt_residual, max(0.0, grad[i]))
    # also fold in box feasibility (should be exact by construction)
    box_violation = float(np.max(np.maximum(0.0, np.abs(a) - vmax - 1e-12)))
    kkt_residual = max(kkt_residual, box_violation)

    active_set = {
        "free": np.where(status == 0)[0].tolist(),
        "upper": np.where(status == +1)[0].tolist(),
        "lower": np.where(status == -1)[0].tolist(),
    }

    info = {
        "J": J,
        "d": d,
        "active_set": active_set,
        "grad": grad,
        "kkt_residual": float(kkt_residual),
        "n_iter": int(n_iter),
        "converged": bool(converged),
        "certified": bool(converged and kkt_residual < 1e-8),
    }
    return a, info


def solve_bias_lp(M, t, zero_idx, vmax=10.0):
    """Diagnostic LP: maximize (M a)_t s.t. (M a)_j = 0 for j in zero_idx, box.

    Uses scipy.optimize.linprog with method='highs'.  Not the inner-loop
    solver (that is solve_bias_qp) -- this variant exactly zeroes a chosen
    coefficient subset instead of softly punishing it, useful as a
    feasibility/degeneracy diagnostic (an n_e-electrode set can zero at most
    n_e - 1 coefficients while still moving the target).

    Returns
    -------
    a : (n_e,) ndarray or None
        The maximizer, or None if infeasible.
    info : dict with keys 'feasible', 'status', 'message', 'J', 'd',
        'eq_residual' (max |zeroed coefficient|, only if feasible).
    """
    M = np.asarray(M, dtype=np.float64)
    ncoef, n_e = M.shape
    t = int(t)
    if not (0 <= t < ncoef):
        raise ValueError(f"t={t} out of range for M with {ncoef} rows")

    Z = np.asarray(zero_idx, dtype=np.int64).reshape(-1)
    if Z.size and np.any(Z == t):
        raise ValueError("zero_idx must not contain the target index t")

    g = M[t, :]
    vmax = float(vmax)
    bounds = [(-vmax, vmax)] * n_e

    if Z.size:
        A_eq = M[Z, :]
        b_eq = np.zeros(Z.size)
    else:
        A_eq = None
        b_eq = None

    res = linprog(c=-g, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    info = {
        "feasible": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
    }
    if res.success:
        a = np.asarray(res.x, dtype=np.float64)
        d = M @ a
        info["d"] = d
        info["J"] = float(d[t])
        info["eq_residual"] = float(np.max(np.abs(d[Z]))) if Z.size else 0.0
        return a, info
    return None, info


def sweep_lambda(M, t, punish_idx, lams, vmax=10.0, ridge=1e-9):
    """Tabulate solve_bias_qp over a list of lambda values.

    Returns a list of tuples (lam, a, target_value, leakage) where
    target_value = (M a)_t and leakage = sqrt(sum_{j in punish_idx} (M a)_j**2).
    """
    results = []
    S = np.asarray(punish_idx, dtype=np.int64).reshape(-1)
    for lam in lams:
        a, info = solve_bias_qp(M, t, punish_idx, lam, vmax=vmax, ridge=ridge)
        d = info["d"]
        leakage = float(np.sqrt(np.sum(d[S] ** 2))) if S.size else 0.0
        results.append((float(lam), a.copy(), float(d[t]), leakage))
    return results


def c4_pattern_projection(a):
    """Per-pad-family C4 character (DFT) projection of an 8-vector of biases.

    a is ordered [(p=0, q'=0..3), (p=1, q'=0..3)] (DC_INVERSE_PLAN.md Sec.2/5:
    p in {OUT, IN} pad family, q' in {0,1,2,3} the C4 copy index).

    Returns
    -------
    ahat : (2, 4) complex128 ndarray
        ahat[p, k] = 0.25 * sum_{q'=0}^{3} a[p, q'] * i**(-k*q')  for k=0..3.
        A drive is a pure irrep-k pattern iff ahat[:, k'] == 0 for all k' != k.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.shape[-1] != 8:
        raise ValueError("c4_pattern_projection expects a length-8 vector "
                          "(2 pad families x 4 copies)")
    a2 = a.reshape(2, 4)
    k = np.arange(4)
    qprime = np.arange(4)
    # W[k, q'] = i**(-k*q') = exp(-i*pi/2*k*q')
    W = np.exp(-1j * (np.pi / 2.0) * np.outer(k, qprime))
    ahat = 0.25 * (a2 @ W.T)
    return ahat
