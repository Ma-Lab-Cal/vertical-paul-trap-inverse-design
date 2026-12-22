"""torchphys/gate.py -- differentiable PyTorch port of the GGI effective-spectator Pino-gate channel (E2E5, 2026-10-02).

Reproduces genesis_gate_infidelity (pino_effective_budget.CompiledEffectiveSpectatorBudget, order-2 Gaussian-Wigner residual
series, pino_semianalytic / _gaussian_polynomial) for the configuration used by the e2e objective: only the gate mode is driven
(direct spectator drive excluded by the effective route), all modes enter the Debye-Waller residual words, the nominal phase of
the undriven modes is applied as a fixed XX rotation, position/laser phase noise as a Gaussian channel average, the effective
spectator error as a post-gate depolariser.  Everything is a torch function of (frequencies, ZPF, nbar, heating rates, T, phase
statistics): gradients by autograd, no finite differences.

Exact reduction of GGI's propagate_block (validated against GGI to 3e-13 on c2, see E2E5_AUTOGRAD_PLAN.md):
  * Gaussian means mu, normalisation Z: dmu/dt = v - i V dc, dlnZ/dt = -i dc.mu, V = V0 + D t   (closed system)
  * order-1 polynomial p1 lives in the degree-3 basis (165 coefficients for 4 modes): dp1/dt = A(t) p1 + Q(1, h1)(t)
  * c_k = Z(T) int_0^T E_{m(t),V(t)}[src_k(t)] dt with the backward Gaussian mean m(t) = V(t) (mu_T / V_T + G_T - G(t)),
    G' = a / V, a = -v + D mu / V (the moment functional conserved by the homogeneous dynamics), src_1 = Q(1,h1),
    src_2 = Q(p1,h1) + Q(1,h2).  No degree-6 propagation is needed.
  * Bopp ladders act on one mode's two variables and the Gaussians factorise over modes, so every word is evaluated with
    per-mode two-variable polynomial tables.
Integration: RK4 on a grid aligned with the sin^2 ramp edges, composite Simpson for the c_k integrals (both 4th order).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

RT = torch.float64
CT = torch.complex128
SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
BLOCKS = ((0, 1), (0, 2), (0, 3), (1, 2))          # coherences propagated; (1,3),(2,3) follow by global motional parity


# ----------------------------------------------------------------------------------------------- polynomial bases (GGI order)
def _compositions(total, n):
    if n == 1:
        yield (total,)
    else:
        for a in range(total + 1):
            for tail in _compositions(total - a, n - 1):
                yield (a,) + tail


@lru_cache(maxsize=16)
def basis(nvar, degree):
    return PolyBasis(nvar, degree)


class PolyBasis:
    """GGI _gaussian_polynomial.Basis: monomials ordered by total degree then compositions; torch index tables."""

    def __init__(self, nvar, degree):
        exps = np.array([e for k in range(degree + 1) for e in _compositions(k, nvar)], dtype=int)
        self.exponents, self.nvar, self.degree, self.size = exps, nvar, degree, len(exps)
        lookup = {tuple(e): i for i, e in enumerate(exps)}
        eye = np.eye(nvar, dtype=int)
        self.lower, self.upper = [], []
        for k in range(nvar):
            src = np.flatnonzero(exps[:, k] > 0)
            dst = np.array([lookup[tuple(e - eye[k])] for e in exps[src]], dtype=np.int64)
            self.lower.append((torch.as_tensor(src, dtype=torch.long), torch.as_tensor(dst, dtype=torch.long),
                               torch.as_tensor(exps[src, k], dtype=RT)))
            src = np.flatnonzero(exps.sum(1) < degree)
            dst = np.array([lookup[tuple(e + eye[k])] for e in exps[src]], dtype=np.int64)
            self.upper.append((torch.as_tensor(src, dtype=torch.long), torch.as_tensor(dst, dtype=torch.long)))
        self.exp_t = torch.as_tensor(exps, dtype=torch.long)

    def derivative(self, p, k):
        src, dst, f = self.lower[k]
        return torch.zeros_like(p).index_add(-1, dst, p[..., src] * f)

    def multiply(self, p, k):
        src, dst = self.upper[k]
        return torch.zeros_like(p).index_add(-1, dst, p[..., src])

    def ladder(self, p, mode, dagger, side, mean, var):
        """Bopp ladder action on p W0 / W0 (GGI Basis.ladder); mean (..., nvar) complex, var (..., nvar) real."""
        q, r = 2 * mode, 2 * mode + 1
        phase = -1j if dagger else 1j
        sign = 1.0 if side == 'left' else -1.0
        o = (sign * 0.5j * (mean[..., r] / var[..., r] - phase * mean[..., q] / var[..., q]))[..., None] * p
        o = o + (1 + sign * 0.5j * phase / var[..., q])[..., None] * self.multiply(p, q)
        o = o + (phase - sign * 0.5j / var[..., r])[..., None] * self.multiply(p, r)
        o = o + (-sign * 0.5j * phase) * self.derivative(p, q) + (sign * 0.5j) * self.derivative(p, r)
        return o / math.sqrt(2.0)

    def thermal_moments(self, mean, var):
        """E[x^e] for independent Gaussians N(mean_k, var_k), all monomials e of the basis: (..., size)."""
        mom = [torch.ones_like(mean), mean]
        for k in range(2, self.degree + 1):
            mom.append(mean * mom[k - 1] + (k - 1) * var * mom[k - 2])
        mom = torch.stack(mom[: self.degree + 1], dim=-1)                              # (..., nvar, degree+1)
        out = None
        for k in range(self.nvar):
            f = mom[..., k, :][..., self.exp_t[:, k]]
            out = f if out is None else out * f
        return out


# ----------------------------------------------------------------------------------------------- residual words (GGI)
def _number(k):
    return ((k, True), (k, False))


def _falling2(k):
    return ((k, True), (k, True), (k, False), (k, False))


def _dagger(word):
    return tuple((m, not d) for m, d in reversed(word))


def residual_words(M, driven):
    """Static structure of GGI residual_terms: lists of (m, word, j, kind, k, other); coefficients built in residual_coeffs."""
    h1, h2 = {}, {}
    for m in driven:
        lead = ((m, True),)
        for k in range(M):
            h1.setdefault((m, lead + _number(k)), []).append(('n', k, None))
            h2.setdefault((m, lead + _falling2(k)), []).append(('f', k, None))
        for k in range(M):
            for other in range(k + 1, M):
                h2.setdefault((m, lead + _number(k) + _number(other)), []).append(('nn', k, other))
    return h1, h2


def residual_coeffs(table, eta, couplings):
    """(m, word) -> c (2,) complex torch, exactly GGI residual_terms (x = eta_j^2)."""
    out = []
    for (m, word), parts in table.items():
        c = []
        for j in range(2):
            x = eta[j] ** 2
            g = couplings[j, m]
            tot = 0.0
            for kind, k, other in parts:
                if kind == 'n':
                    tot = tot + (-g) * x[k] * (0.5 if k == m else 1.0)
                elif kind == 'f':
                    tot = tot + g * x[k] ** 2 / (12.0 if k == m else 4.0)
                else:
                    tot = tot + g * x[k] * x[other] * (0.5 if m in (k, other) else 1.0)
            c.append(tot)
        out.append((m, word, torch.stack([torch.as_tensor(ci, dtype=CT) for ci in c])))
    return out


def _mode_seq(word, side, k):
    seq = tuple(reversed(word)) if side == 'left' else word
    return tuple(d for (mm, d) in seq if mm == k)


class ModeWordTables:
    """Per-mode 2-variable algebra for words acting on (a) the constant 1 and (b) monomials of degree <= 3."""

    def __init__(self, M):
        self.M = M
        self.b2 = {d: basis(2, d) for d in range(0, 9)}
        self.b3 = basis(2 * M, 3)                                                    # the p1 basis
        e = self.b3.exponents
        low = basis(2, 3)
        lk = {tuple(x): i for i, x in enumerate(low.exponents)}
        self.pair_idx = [torch.as_tensor([lk[(int(r[2 * k]), int(r[2 * k + 1]))] for r in e], dtype=torch.long) for k in range(M)]
        self.n_low = low.size

    def apply_seq(self, p, seq, deg_in, side, mean2, var2):
        """apply the per-mode ladder sequence (already in application order) to 2-var polynomials p (..., size(2,deg_in))."""
        d = deg_in
        for dag in seq:
            d += 1
            B = self.b2[d]
            pad = torch.zeros(p.shape[:-1] + (B.size,), dtype=CT)
            pad[..., : p.shape[-1]] = p
            p = B.ladder(pad, 0, dag, side, mean2, var2)
        return p, d

    def word_on_one(self, word, side, mu, V):
        """word(1) as the per-mode factor list [(k, poly (..., size(2,deg)), deg)] (modes without ladders omitted)."""
        out = []
        for k in range(self.M):
            seq = _mode_seq(word, side, k)
            if not seq:
                continue
            one = torch.ones(mu.shape[:-1] + (1,), dtype=CT)
            p, d = self.apply_seq(one, seq, 0, side, mu[..., 2 * k: 2 * k + 2], V[..., 2 * k: 2 * k + 2])
            out.append((k, p, d))
        return out

    def to_b3(self, factors, batch_shape):
        """product of per-mode polynomials (each of degree <= 3 in total) -> coefficients in the 8-var degree-3 basis."""
        coef = torch.ones(batch_shape + (self.b3.size,), dtype=CT)
        e = self.b3.exponents
        for k in range(self.M):
            fk = [f for f in factors if f[0] == k]
            mask = torch.as_tensor((e[:, 2 * k] + e[:, 2 * k + 1]) == 0)
            if not fk:
                coef = coef * mask.to(CT)                                             # this mode's factor is the constant 1
                continue
            _, p, d = fk[0]
            pl = torch.zeros(batch_shape + (self.n_low,), dtype=CT)
            n = min(p.shape[-1], self.n_low)
            pl[..., :n] = p[..., :n]
            coef = coef * pl[..., self.pair_idx[k]]
        return coef

    def expect_on_one(self, word, side, mu, V, m, Vb):
        """E_{m,Vb}[word(1)] (scalar per batch): product over modes of the 2-var expectations."""
        val = None
        for k, p, d in self.word_on_one(word, side, mu, V):
            w = self.b2[d].thermal_moments(m[..., 2 * k: 2 * k + 2], Vb[..., 2 * k: 2 * k + 2])
            ek = (w * p).sum(-1)
            val = ek if val is None else val * ek
        return torch.ones(mu.shape[:-1], dtype=CT) if val is None else val

    def expect_on_p(self, word, side, p1, mu, V, m, Vb):
        """E_{m,Vb}[word(p1)] for p1 (..., 165): sum_e p1_e prod_k T_k[pair_k(e)], T_k[j] = E[w_k(x_k^{e_j})]."""
        batch = p1.shape[:-1]
        prod = None
        for k in range(self.M):
            seq = _mode_seq(word, side, k)
            low = self.b2[3]
            units = torch.eye(low.size, dtype=CT).expand(batch + (low.size, low.size))
            mean2, var2 = mu[..., 2 * k: 2 * k + 2].unsqueeze(-2), V[..., 2 * k: 2 * k + 2].unsqueeze(-2)
            p, d = self.apply_seq(units, seq, 3, side, mean2, var2) if seq else (units, 3)
            w = self.b2[d].thermal_moments(m[..., 2 * k: 2 * k + 2], Vb[..., 2 * k: 2 * k + 2]).unsqueeze(-2)
            Tk = (w[..., : p.shape[-1]] * p).sum(-1)                                  # (..., 10)
            f = Tk[..., self.pair_idx[k]]
            prod = f if prod is None else prod * f
        return (prod * p1).sum(-1)


# ----------------------------------------------------------------------------------------------- A operator on degree-3 p1
class DriftOp:
    """A(p) = sum_k alpha_k d_k p + beta_k x_k d_k p + gamma_k d_k^2 p on the 8-var degree-3 basis (GGI propagate_block A),
    as one stacked real sparse matrix (3 nvar x size, size) applied to real and imaginary parts."""

    def __init__(self, B):
        n, N = B.nvar, B.size
        rows, cols, vals = [], [], []
        eye = np.eye(N)
        mats = []
        for k in range(n):
            D1 = np.zeros((N, N)); src, dst, f = (x.numpy() for x in B.lower[k]); D1[dst, src] = f
            Mu = np.zeros((N, N)); s2, d2 = (x.numpy() for x in B.upper[k]); Mu[d2, s2] = 1.0
            mats += [D1, Mu @ D1, D1 @ D1]
        S = np.concatenate(mats, axis=0)                                             # (3 n N, N)
        r, c = np.nonzero(S)
        self.S = torch.sparse_coo_tensor(np.vstack([r, c]), S[r, c], S.shape, dtype=RT).coalesce()
        self.n, self.N = n, N

    def apply(self, p, alpha, beta, gamma):
        """p (B, N) complex; alpha/beta/gamma (B, n) -> (B, N)."""
        Bn = p.shape[0]
        pr = torch.sparse.mm(self.S, p.real.T).T.reshape(Bn, self.n, 3, self.N)
        pi = torch.sparse.mm(self.S, p.imag.T).T.reshape(Bn, self.n, 3, self.N)
        q = torch.complex(pr, pi)
        coef = torch.stack([alpha, beta.to(CT), gamma.to(CT)], dim=-1)               # (B, n, 3)
        return (coef[..., None] * q).sum(dim=(1, 2))


# ----------------------------------------------------------------------------------------------- envelope / controls
@lru_cache(maxsize=64)
def _leggauss_cached(n):
    return np.polynomial.legendre.leggauss(n)


def _leggauss(n):
    """Gauss-Legendre nodes / weights, cached per order (E2E8 / fastloop R8: identical arrays, returned as copies)."""
    x, w = _leggauss_cached(int(n))
    return x.copy(), w.copy()


def envelope(t, tau):
    """sin^2 ramp on [0, tau] and [1 - tau, 1] (dimensionless time; GGI SineSquaredRampEnvelope)."""
    up = torch.sin(math.pi * t / (2 * tau)) ** 2
    dn = torch.sin(math.pi * (1 - t) / (2 * tau)) ** 2
    return torch.where(t < tau, up, torch.where(t > 1 - tau, dn, torch.ones_like(t)))


def magnus_area(delta, duration, ramp, n_scale=4.0):
    """GGI multimode_gate_objective._phase_integrals (signed Magnus area, s^2) by Gauss-Legendre quadrature of the exact
    piecewise primitives (same as ggi_bridge2._gl_phase_integrals); delta rad/s, duration/ramp s (torch scalars)."""
    pi = math.pi
    w_r = pi / ramp
    pieces = [
        (0.0 * duration, ramp, [(0.5, delta), (-0.25, delta + w_r), (-0.25, delta - w_r)]),
        (ramp, duration - ramp, [(1.0, delta)]),
        (duration - ramp, duration, [(0.5, delta), (-0.25 * torch.exp(-1j * pi * duration / ramp), delta + w_r),
                                     (-0.25 * torch.exp(1j * pi * duration / ramp), delta - w_r)]),
    ]
    acc = torch.zeros((), dtype=CT)
    area = torch.zeros((), dtype=RT)
    for lo, hi, terms in pieces:
        def primitive(t, lo=lo, terms=terms):
            s = 0
            for a, w in terms:
                s = s + a * torch.exp(1j * w * lo) * (t - lo) * torch.sinc(w * (t - lo) / (2 * pi)) * torch.exp(1j * w * (t - lo) / 2)
            return s
        wmax = max(abs(float(w)) for _, w in terms)
        n = int(n_scale * (2 * wmax * float(hi - lo) / (2 * pi) + 1)) + 64
        x, wt = _leggauss(n)
        x, wt = torch.as_tensor(x, dtype=RT), torch.as_tensor(wt, dtype=RT)
        t = lo + 0.5 * (hi - lo) * (x + 1.0)
        force = sum(a * torch.exp(1j * w * t) for a, w in terms)
        area = area + 0.5 * (hi - lo) * torch.sum(wt * torch.imag(force * torch.conj(acc + primitive(t))))
        acc = acc + primitive(hi)
    return area, acc


def pulse_integrals(delta, duration, ramp, n_scale=4.0):
    """Exact Appendix-A pulse integrals of one mode (GGI docs/PROPOSED_OBJECTIVE_AUDIT.md): alpha(T) = int_0^T g e^{i delta t} dt (s),
    the signed Magnus area P (s^2, = magnus_area) and J = int_0^T |alpha(T) - alpha(t)|^2 dt (s^3), by Gauss-Legendre quadrature of
    the exact piecewise primitives (same pieces and node rule as magnus_area)."""
    pi = math.pi
    w_r = pi / ramp
    pieces = [
        (0.0 * duration, ramp, [(0.5, delta), (-0.25, delta + w_r), (-0.25, delta - w_r)]),
        (ramp, duration - ramp, [(1.0, delta)]),
        (duration - ramp, duration, [(0.5, delta), (-0.25 * torch.exp(-1j * pi * duration / ramp), delta + w_r),
                                     (-0.25 * torch.exp(1j * pi * duration / ramp), delta - w_r)]),
    ]
    acc = torch.zeros((), dtype=CT)
    area = torch.zeros((), dtype=RT)
    i_a = torch.zeros((), dtype=CT)
    i_aa = torch.zeros((), dtype=RT)
    for lo, hi, terms in pieces:
        def primitive(t, lo=lo, terms=terms):
            s = 0
            for a, w in terms:
                s = s + a * torch.exp(1j * w * lo) * (t - lo) * torch.sinc(w * (t - lo) / (2 * pi)) * torch.exp(1j * w * (t - lo) / 2)
            return s
        wmax = max(abs(float(w)) for _, w in terms)
        n = int(n_scale * (2 * wmax * float(hi - lo) / (2 * pi) + 1)) + 64
        x, wt = _leggauss(n)
        x, wt = torch.as_tensor(x, dtype=RT), torch.as_tensor(wt, dtype=RT)
        t = lo + 0.5 * (hi - lo) * (x + 1.0)
        force = sum(a * torch.exp(1j * w * t) for a, w in terms)
        al = acc + primitive(t)
        area = area + 0.5 * (hi - lo) * torch.sum(wt * torch.imag(force * torch.conj(al)))
        i_a = i_a + 0.5 * (hi - lo) * torch.sum(wt * al)
        i_aa = i_aa + 0.5 * (hi - lo) * torch.sum(wt * (al.real ** 2 + al.imag ** 2))
        acc = acc + primitive(hi)
    J = duration * (acc.real ** 2 + acc.imag ** 2) - 2 * torch.real(acc * torch.conj(i_a)) + i_aa
    return acc, area, J


def linear_blocks(drive, eta, det_hz, nbar, gamma, T, tau_r, driven):
    """Exact linear (order-0) kernel of the BLOCKS (Appendix A: open loops, symmetric heating, Magnus phases) for the driven modes:
    K_st = exp{i(Phi_s - Phi_t) - D^2 sum_m (q_sm - q_tm)^2 [(nbar_m + 1/2)|alpha_m(T)|^2 + gamma_m J_m]},  Phi_s = D^2 sum_m q_sm^2 P_m,
    q_sm = eta_1m s_1 + eta_2m s_2.  -> (4,) complex, the GateCore Z (validated against the converged RK4 Z, test_direct_spectator.py)."""
    sg = torch.as_tensor(SIGNS, dtype=RT)                                                # (4 sectors, 2 qubits)
    chi = torch.zeros(4, 4, dtype=RT)
    phi = torch.zeros(4, dtype=RT)
    for m in driven:
        al, P, J = pulse_integrals(2 * math.pi * det_hz[m], T, tau_r)
        q = sg @ eta[:, m]
        dq2 = (q[:, None] - q[None, :]) ** 2
        chi = chi + drive ** 2 * dq2 * ((nbar[m] + 0.5) * (al.real ** 2 + al.imag ** 2) + gamma[m] * J)
        phi = phi + drive ** 2 * q ** 2 * P
    return torch.stack([torch.exp(1j * (phi[i] - phi[j]) - chi[i, j]) for i, j in BLOCKS])


def pulse_integrals_b(delta, duration, ramp, n_scale=4.0):
    """pulse_integrals for a batch of detunings delta (B,) rad/s -> alpha(T) (B,) complex, P (B,), J (B,) (E2E7: quadrature nodes x modes)."""
    pi = math.pi
    delta = torch.as_tensor(delta)
    w_r = pi / ramp
    pieces = [
        (0.0 * duration, ramp, [(0.5, 0.0), (-0.25, w_r), (-0.25, -w_r)]),
        (ramp, duration - ramp, [(1.0, 0.0)]),
        (duration - ramp, duration, [(0.5, 0.0), (-0.25 * torch.exp(-1j * pi * duration / ramp), w_r),
                                     (-0.25 * torch.exp(1j * pi * duration / ramp), -w_r)]),
    ]
    B = delta.shape[0]
    acc = torch.zeros(B, dtype=CT)
    area = torch.zeros(B, dtype=RT)
    i_a = torch.zeros(B, dtype=CT)
    i_aa = torch.zeros(B, dtype=RT)
    for lo, hi, terms in pieces:
        ws = [(a, delta + off) for a, off in terms]                                         # (B,) frequencies per term

        def primitive(t, lo=lo, ws=ws):                                                      # t (n,) -> (B, n)
            s = 0
            for a, w in ws:
                wt_ = w[:, None] * (t[None, :] - lo)
                s = s + a * torch.exp(1j * w[:, None] * lo) * (t[None, :] - lo) * torch.sinc(wt_ / (2 * pi)) * torch.exp(1j * wt_ / 2)
            return s
        wmax = max(float(w.abs().max()) for _, w in ws)
        n = int(n_scale * (2 * wmax * float(hi - lo) / (2 * pi) + 1)) + 64
        x, wt = _leggauss(n)
        x, wt = torch.as_tensor(x, dtype=RT), torch.as_tensor(wt, dtype=RT)
        t = lo + 0.5 * (hi - lo) * (x + 1.0)
        force = sum(a * torch.exp(1j * w[:, None] * t[None, :]) for a, w in ws)
        al = acc[:, None] + primitive(t)
        area = area + 0.5 * (hi - lo) * (wt[None, :] * torch.imag(force * torch.conj(al))).sum(1)
        i_a = i_a + 0.5 * (hi - lo) * (wt[None, :] * al).sum(1)
        i_aa = i_aa + 0.5 * (hi - lo) * (wt[None, :] * (al.real ** 2 + al.imag ** 2)).sum(1)
        acc = acc + primitive(torch.as_tensor(hi, dtype=RT).reshape(1))[:, 0]
    J = duration * (acc.real ** 2 + acc.imag ** 2) - 2 * torch.real(acc * torch.conj(i_a)) + i_aa
    return acc, area, J


def linear_blocks_b(drive, eta, det_hz, nbar, gamma, T, tau_r):
    """linear_blocks for all modes driven and a batch of detuning sets det_hz (B, M) -> (B, 4) complex (quadrature nodes)."""
    Bn, M = det_hz.shape
    al, P, J = pulse_integrals_b((2 * math.pi * det_hz).reshape(-1), T, tau_r)
    al, P, J = al.reshape(Bn, M), P.reshape(Bn, M), J.reshape(Bn, M)
    sg = torch.as_tensor(SIGNS, dtype=RT)
    q = sg @ eta                                                                              # (4 sectors, M)
    dq2 = (q[:, None, :] - q[None, :, :]) ** 2                                                # (4, 4, M)
    w = (nbar + 0.5)[None, :] * (al.real ** 2 + al.imag ** 2) + gamma[None, :] * J            # (B, M)
    chi = drive ** 2 * torch.einsum('stm,bm->bst', dq2, w)
    phi = drive ** 2 * torch.einsum('sm,bm->bs', q ** 2, P)
    return torch.stack([torch.exp(1j * (phi[:, i] - phi[:, j]) - chi[:, i, j]) for i, j in BLOCKS], 1)


def adaptive_steps(det_hz_max, T, tau_r, per_cycle=2.8, base=(40, 160, 40)):
    """RK4 grid of the all-modes-driven core sized to the fastest spectator oscillation: ~per_cycle steps per cycle on the flat top
    (DIRECT_STEPS (80,320,80) = 2.75 steps/cycle at E2E6 it 150 gave 3e-7 rel vs GGI); ramps n_flat / 4."""
    flat = float(T - 2 * tau_r)
    nf = max(base[1], 2 * int(math.ceil(0.5 * per_cycle * float(det_hz_max) * flat)))
    nr = max(base[0], 2 * int(math.ceil(nf / 8)))
    return (nr, nf, nr)


def controls(freqs_hz, eta, gi, T, tau_r, convention='mode_minus_beatnote'):
    """GGI calibrate_common_drive: first positive closure root 1/(T - tau_r), signed common drive for -XX, mode pair phases."""
    root = 1.0 / (T - tau_r)
    sign = 1.0 if convention == 'beatnote_minus_mode' else -1.0
    beat = freqs_hz[gi] + sign * root
    det = sign * (beat - freqs_hz)                                                       # Hz, per mode
    areas = torch.stack([magnus_area(2 * math.pi * det[n], T, tau_r)[0] for n in range(freqs_hz.shape[0])])
    coef = (2 * eta[0] * eta[1] * areas).sum()
    if float(coef) >= 0:
        raise ValueError('signed Magnus phase cannot reach negative XX with real drive (infeasible controls)')
    drive = torch.sqrt((-math.pi / 4) / coef)
    pair = 2 * drive ** 2 * eta[0] * eta[1] * areas
    return dict(root=root, beatnote=beat, det_hz=det, areas=areas, drive=drive, pair_phases=pair)


# ----------------------------------------------------------------------------------------------- the channel core
def _forces(t, couplings, detunings, tau, s, tt):
    """v, dc (B, 2M) at times t (B,) for spin sectors s, tt (B, 2): GGI propagate_block rhs."""
    f = envelope(t, tau)                                                                  # (B,)
    phase = f[:, None] * torch.exp(1j * detunings[None, :] * t[:, None])                  # (B, M)
    g = couplings[None, :, :] * phase[:, None, :]                                         # (B, 2, M)
    gs = (s[:, :, None] * g).sum(1)
    gt = (tt[:, :, None] * g).sum(1)
    cs = torch.stack([gs.real, gs.imag], -1).reshape(t.shape[0], -1) * math.sqrt(2.0)
    ct = torch.stack([gt.real, gt.imag], -1).reshape(t.shape[0], -1) * math.sqrt(2.0)
    dc = cs - ct
    avg = (cs + ct) / 2
    v = torch.stack([avg[:, 1::2], -avg[:, ::2]], -1).reshape(t.shape[0], -1)
    return v.to(CT), dc.to(CT), phase


class GateCore:
    """Order-2 Gaussian-Wigner residual channel for M modes: gate mode gi only driven (effective route) or all modes driven (direct)."""

    def __init__(self, M=4, steps=(40, 160, 40)):
        self.M = M
        self.tab = ModeWordTables(M)
        self.B3 = self.tab.b3
        self.A = DriftOp(self.B3)
        self.steps = steps

    def blocks(self, couplings, detunings, eta, means, heating, tau, gi, driven=None, Z_exact=None):
        """kernel coefficients c0, c1, c2 for the 4 coherence blocks (B=4): tensors (4,) complex each.  tau = tau_r / T (tensor).
        driven: modes with a direct force (default [gi] = the effective route; all modes = GGI's direct spectator route, E2E6).
        Z_exact: the exact linear kernel (linear_blocks) used for Z(T) in place of the RK4 value (GGI independent_linear_reference: the
        order-0 term is integrated independently; c1, c2 keep the RK4 Gaussian means, whose error enters only through the residuals)."""
        M, nv = self.M, 2 * self.M
        tau = torch.as_tensor(tau, dtype=RT)
        h1t, h2t = residual_words(M, [gi] if driven is None else list(driven))
        h1 = residual_coeffs(h1t, eta, couplings)
        h2 = residual_coeffs(h2t, eta, couplings)
        s = torch.as_tensor([SIGNS[i] for i, _ in BLOCKS], dtype=RT)
        tt = torch.as_tensor([SIGNS[j] for _, j in BLOCKS], dtype=RT)
        Bn = s.shape[0]
        D = heating.repeat_interleave(2)                                                    # (nv,)
        V0 = (means + 0.5).repeat_interleave(2)
        N3 = self.B3.size
        one, zero = torch.ones((), dtype=RT), torch.zeros((), dtype=RT)
        edges = [zero, tau, one - tau, one]
        # ---- time nodes: grid points and RK4 midpoints, differentiable in tau
        grid, hs, segs = [], [], []
        for a_, b_, n_ in zip(edges[:-1], edges[1:], self.steps):
            h = (b_ - a_) / n_
            for i in range(n_):
                grid.append(a_ + i * h); hs.append(h); segs.append((i, n_))
        grid.append(one)
        tg = torch.stack(grid)                                                              # (n+1,)
        hstep = torch.stack(hs)                                                             # (n,)
        nst = hstep.shape[0]
        tmid = tg[:-1] + 0.5 * hstep
        # ---- forces at all nodes (state independent)
        def forces_at(t):
            n = t.shape[0]
            v, dc, phase = _forces(t.repeat_interleave(Bn), couplings, detunings, tau, s.repeat(n, 1), tt.repeat(n, 1))
            return v.reshape(n, Bn, nv), dc.reshape(n, Bn, nv), phase.reshape(n, Bn, M)
        vg, dcg, phg = forces_at(tg)
        vm, dcm, phm = forces_at(tmid)
        Vg = (V0[None, :] + D[None, :] * tg[:, None])[:, None, :].expand(-1, Bn, nv)
        Vm = (V0[None, :] + D[None, :] * tmid[:, None])[:, None, :].expand(-1, Bn, nv)
        # ---- loop 1: RK4 for (mu, lnZ, G) (independent of p1), stage states kept for the p1 sources
        mu = torch.zeros(Bn, nv, dtype=CT); lnZ = torch.zeros(Bn, dtype=CT); G = torch.zeros(Bn, nv, dtype=CT)
        def f(v, dc, V, mu_):
            return v - 1j * V * dc, -1j * (dc * mu_).sum(-1), (-v + D * mu_ / V) / V
        MU_grid, G_grid, MU_st = [mu], [G], []
        for n in range(nst):
            h = hstep[n]
            k1 = f(vg[n], dcg[n], Vg[n], mu); m2 = mu + 0.5 * h * k1[0]
            k2 = f(vm[n], dcm[n], Vm[n], m2); m3 = mu + 0.5 * h * k2[0]
            k3 = f(vm[n], dcm[n], Vm[n], m3); m4 = mu + h * k3[0]
            k4 = f(vg[n + 1], dcg[n + 1], Vg[n + 1], m4)
            MU_st.append(torch.stack([mu, m2, m3, m4]))
            mu = mu + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            lnZ = lnZ + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            G = G + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            MU_grid.append(mu); G_grid.append(G)
        MU_st = torch.stack(MU_st)                                                          # (n, 4, B, nv)
        MUg = torch.stack(MU_grid); GG = torch.stack(G_grid)                                # (n+1, B, nv)
        # ---- p1 sources and drift coefficients at all stages, vectorised
        st_v = torch.stack([vg[:-1], vm, vm, vg[1:]], 1)                                    # (n, 4, B, nv)
        st_V = torch.stack([Vg[:-1], Vm, Vm, Vg[1:]], 1)
        st_ph = torch.stack([phg[:-1], phm, phm, phg[1:]], 1)                               # (n, 4, B, M)
        alpha = -st_v + D * MU_st / st_V
        beta = (-D / st_V).real if torch.is_complex(st_V) else -D / st_V
        src = torch.zeros(nst, 4, Bn, N3, dtype=CT)
        sS, tS = s.to(CT)[None, None], tt.to(CT)[None, None]
        for m, w, c in h1:
            cs0 = (sS * c).sum(-1) * st_ph[..., m]
            ct0 = (tS * c).sum(-1) * st_ph[..., m]
            wd = _dagger(w)
            for word, side, cf in ((w, 'left', -1j * cs0), (wd, 'left', -1j * torch.conj(cs0)), (w, 'right', 1j * ct0), (wd, 'right', 1j * torch.conj(ct0))):
                src = src + cf[..., None] * self.tab.to_b3(self.tab.word_on_one(word, side, MU_st, st_V), (nst, 4, Bn))
        gamma = (0.5 * D)[None, :].expand(Bn, nv)
        # ---- loop 2: RK4 for p1 (linear, precomputed coefficients)
        p1 = torch.zeros(Bn, N3, dtype=CT)
        P1 = [p1]
        A = self.A
        for n in range(nst):
            h = hstep[n]
            k1 = A.apply(p1, alpha[n, 0], beta[n, 0], gamma) + src[n, 0]
            k2 = A.apply(p1 + 0.5 * h * k1, alpha[n, 1], beta[n, 1], gamma) + src[n, 1]
            k3 = A.apply(p1 + 0.5 * h * k2, alpha[n, 2], beta[n, 2], gamma) + src[n, 2]
            k4 = A.apply(p1 + h * k3, alpha[n, 3], beta[n, 3], gamma) + src[n, 3]
            p1 = p1 + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            P1.append(p1)
        P1 = torch.stack(P1)                                                                # (n+1, B, N3)
        # ---- c_k integrals over the grid (composite Simpson per segment)
        VT = (V0 + D)[None, :]
        ZT = torch.exp(lnZ) if Z_exact is None else Z_exact
        mg = Vg * (mu / VT + G)[None] - Vg * GG                                             # backward Gaussian mean
        wts = []
        for k_, (i, n_) in enumerate(segs):
            wts.append(hstep[k_] / 3 * (1.0 if i == 0 else (4.0 if i % 2 else 2.0)))
        wsimp = torch.zeros(nst + 1, dtype=RT)
        wsimp = wsimp + torch.cat([torch.stack(wts), zero[None]])
        # segment ends: add h/3 to each segment's last point (the next segment's first point carries its own h/3)
        idx, add = 0, []
        endw = torch.zeros(nst + 1, dtype=RT)
        for (a_, b_, n_) in zip(edges[:-1], edges[1:], self.steps):
            idx += n_
            endw = endw + torch.nn.functional.one_hot(torch.tensor(idx), nst + 1).to(RT) * ((b_ - a_) / n_ / 3)
        wsimp = wsimp + endw
        I1 = torch.zeros(nst + 1, Bn, dtype=CT); I2 = torch.zeros(nst + 1, Bn, dtype=CT)
        sN, tN = s.to(CT)[None], tt.to(CT)[None]
        for wl, kind in ((h1, 1), (h2, 2)):
            for m, w, c in wl:
                cs0 = (sN * c).sum(-1) * phg[..., m]
                ct0 = (tN * c).sum(-1) * phg[..., m]
                wd = _dagger(w)
                for word, side, cf in ((w, 'left', -1j * cs0), (wd, 'left', -1j * torch.conj(cs0)), (w, 'right', 1j * ct0), (wd, 'right', 1j * torch.conj(ct0))):
                    e1 = self.tab.expect_on_one(word, side, MUg, Vg, mg, Vg)
                    if kind == 1:
                        I1 = I1 + cf * e1
                        I2 = I2 + cf * self.tab.expect_on_p(word, side, P1, MUg, Vg, mg, Vg)
                    else:
                        I2 = I2 + cf * e1
        c1 = ZT * (wsimp[:, None] * I1).sum(0)
        c2 = ZT * (wsimp[:, None] * I2).sum(0)
        return ZT, c1, c2


# ----------------------------------------------------------------------------------------------- channel algebra (GGI)
_H = torch.as_tensor([[1.0, 1.0], [1.0, -1.0]], dtype=RT) / math.sqrt(2.0)
_W = torch.kron(_H, _H).to(CT)
_X = torch.as_tensor([[0.0, 1.0], [1.0, 0.0]], dtype=RT)
_XX = torch.kron(_X, _X).to(CT)
_I4 = torch.eye(4, dtype=CT)
_Z = torch.as_tensor([[1.0, 0.0], [0.0, -1.0]], dtype=RT)
_UZZ = ((torch.eye(4, dtype=RT) - 1j * torch.kron(_Z, _Z)) / math.sqrt(2.0)).to(CT)


def kernel_from_blocks(c):
    """c (4,) complex totals for BLOCKS -> 4x4 kernel (populations 1; parity reuse (1,3)<-(0,2), (2,3)<-(0,1))."""
    K = [[None] * 4 for _ in range(4)]
    one = torch.ones((), dtype=CT)
    for i in range(4):
        K[i][i] = one
    for b, (i, j) in enumerate(BLOCKS):
        K[i][j] = c[b]; K[j][i] = torch.conj(c[b])
    K[1][3] = torch.conj(c[1]); K[3][1] = c[1]
    K[2][3] = torch.conj(c[0]); K[3][2] = c[0]
    return torch.stack([torch.stack(r) for r in K])


def channel_from_kernel(K):
    return torch.einsum('ac,cd,ic,jd,bd->abij', _W, K, _W, _W, _W)


def compose(after, before):
    return torch.einsum('abkl,klij->abij', after, before)


def xx_phase_unitary_channel(phi):
    U = torch.cos(phi) * _I4 + 1j * torch.sin(phi) * _XX
    return torch.einsum('ai,bj->abij', U, torch.conj(U))


def gaussian_phase_average(C, mean, cov):
    q = torch.as_tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=RT) / 2
    d = q[:, None, None, None, :] - q[None, :, None, None, :] - q[None, None, :, None, :] + q[None, None, None, :, :]
    fac = torch.exp(-1j * (d @ mean.to(RT)) - 0.5 * torch.einsum('...k,kl,...l->...', d, cov.to(RT), d))
    return C * fac


def xx_to_zz(C):
    b = _W
    return torch.einsum('ac,bd,cdkl,ki,lj->abij', b, b, C, b, b)


def depolarizer(p):
    ident = torch.einsum('ai,bj->abij', _I4, _I4)
    mixed = torch.einsum('ab,ij->abij', _I4 / 4, _I4)
    return (1 - p) * ident + p * mixed


def average_infidelity(C):
    Fe = torch.einsum('ai,abij,bj->', torch.conj(_UZZ), C, _UZZ) / 16
    return 1.0 - (4 * Fe.real + 1) / 5
