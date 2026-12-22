"""
c4gpu.py -- device (CUDA / CPU) port of dc_bem_engine.C4BEM for the rich-DC
inverse-design campaign.  float64 throughout.  Units: mm, volts.

Same discretisation and the same sector algebra as the reference engine
(see the dc_bem_engine module docstring for the C4 DFT and the 'neutral'
infinity condition); the differences are purely in how the work is laid out:

  * the three sector matrices K0 = G0+G1+G2+G3, K2 = G0-G1+G2-G3 (real) and
    K1 = (G0-G2) + i(G1-G3) (complex128) are assembled DIRECTLY, chunked
    over rows, so the four rotation blocks G_r are never stored.  Peak
    device memory ~ 4 N^2 x 8 bytes (K0, K2, K1) plus one row chunk of the
    four rotated cdist blocks;
  * the near (Wilton/Graglia) corrections are evaluated on the device with
    the reference `tri_potential` and the same reciprocity symmetrisation as
    C4BEM._assemble (near_sym), then added into the sector matrices with the
    i^{kr} weights;
  * every sector matrix is LU-factorised ONCE, in place (F-contiguous
    storage, torch.linalg.lu_factor(..., out=(K, piv))), and all E
    right-hand sides of a drive (N,4,E) go through one lu_solve per sector;
  * the 'neutral' condition is the same bordered k=0 system via its Schur
    complement, with the ones column appended to the multi-RHS block.

The near lists come from the reference code (C4BEM._build_near through a
no-assemble subclass), moment vectors from dc_harmonics, and V(X) from the
reference C4Solution.V code path (CPU) on a per-RHS solution object.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

_REF_DIR = os.environ.get('IONTRAPS_DC_DIR', '/home/openam/Desktop/Nate/ionTrapsDC')
for _p in (_REF_DIR, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dc_bem_engine import (C4BEM, C4Solution, PanelMesh, rot_z,   # noqa: E402
                           tri_potential, _CDIST_MODE, _TINY, _IPOW, DT, CDT)
import dc_harmonics as DH                                          # noqa: E402

# i^{k r} weights of block r in sector k, exact
_W0 = [1.0, 1.0, 1.0, 1.0]           # k = 0
_W2 = [1.0, -1.0, 1.0, -1.0]         # k = 2
_W1 = [1 + 0j, 0 + 1j, -1 + 0j, 0 - 1j]   # k = 1 (complex)


class _NearOnly(C4BEM):
    """C4BEM that builds the near lists but never assembles G_r."""

    def _assemble(self):        # pragma: no cover - trivially empty
        self.G = None


class C4GPU:
    """Device-resident C4 sector solver with pre-factorised sector matrices.

    Parameters
    ----------
    mesh_tris   (N,3,3) float64 numpy, mm.  Fundamental-domain panels.
    labels      optional (N,) int electrode labels (only used by the charge
                helper and the V() evaluator's PanelMesh).
    near_kfac   near-field radius in source diameters (reference default 4).
    near_sym    reciprocity symmetrisation of the near entries (reference
                default True).
    device      'cuda' or 'cpu'.
    max_bytes   byte budget for one temporary row chunk (the four rotated
                cdist blocks + accumulators are ~6 chunk x N x 8 bytes) and
                for the near-correction batches.
    factor      LU-factorise the sector matrices in __init__ (default).
    """

    def __init__(self, mesh_tris: np.ndarray, labels: Optional[np.ndarray] = None,
                 near_kfac: float = 4.0, near_sym: bool = True,
                 device: str = 'cuda', max_bytes: float = 2.0e9,
                 verbose: int = 1, factor: bool = True, assemble: bool = True):
        tris = np.ascontiguousarray(np.asarray(mesh_tris, dtype=np.float64))
        if tris.ndim != 3 or tris.shape[1:] != (3, 3):
            raise ValueError(f'mesh_tris must be (N,3,3), got {tris.shape}')
        self.tris_np = tris
        self.N = int(tris.shape[0])
        self.labels = (np.zeros(self.N, np.int64) if labels is None
                       else np.asarray(labels, np.int64).ravel())
        self.near_kfac = float(near_kfac)
        self.near_sym = bool(near_sym)
        self.device = torch.device(device)
        self.max_bytes = float(max_bytes)
        self.verbose = int(verbose)
        names = [f'e{i}' for i in range(int(self.labels.max()) + 1)]
        self.mesh = PanelMesh(tris, self.labels, names)
        # reference near lists (CPU numpy / scipy), incl. the coincidence guard
        self._ref = _NearOnly(self.mesh, near_kfac=self.near_kfac,
                              verbose=self.verbose, near_sym=self.near_sym)
        self.near = [(t.numpy(), s.numpy()) for t, s in self._ref.near]
        self.area_np = self.mesh.areas.numpy()
        self.t_assemble = 0.0
        self.t_factor = 0.0
        self.t_solve = 0.0
        self.K: Dict[int, torch.Tensor] = {}
        self.piv: Dict[int, torch.Tensor] = {}
        self.factored = False
        with torch.no_grad():
            if assemble:
                self._assemble()
                if factor:
                    self.factor()

    # ------------------------------------------------------------------
    def _sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def _fmat(self, dtype) -> torch.Tensor:
        """N x N F-contiguous (column-major) matrix -- what LAPACK/cuSOLVER
        getrf wants, so the in-place LU needs no hidden transposed copy."""
        return torch.empty(self.N, self.N, dtype=dtype, device=self.device).mT

    def _assemble(self):
        t0 = time.time()
        N, dev = self.N, self.device
        tris = torch.as_tensor(self.tris_np, dtype=DT, device=dev)
        cen = tris.mean(dim=1)
        area = torch.as_tensor(self.area_np, dtype=DT, device=dev)
        Rt = [torch.as_tensor(rot_z(q), dtype=DT, device=dev) for q in range(4)]
        rot_cen = [cen @ R.T for R in Rt]
        self.tris_d, self.cen_d, self.area_d = tris, cen, area

        K0 = self._fmat(DT)
        K2 = self._fmat(DT)
        K1 = self._fmat(CDT)
        # one chunk holds 4 blocks + re/im accumulators (~6 x rows x N x 8)
        chunk = max(1, min(N, int(self.max_bytes / (6 * 8.0 * max(N, 1)))))
        for i0 in range(0, N, chunk):
            rows = min(chunk, N - i0)
            Xc = cen[i0:i0 + rows]
            blk = []
            for q in range(4):
                r = torch.cdist(Xc, rot_cen[q],
                                compute_mode=_CDIST_MODE).clamp_min(_TINY)
                b = area[None, :] / r
                if q == 0:                       # drop the 1/0 self entry
                    lr = torch.arange(rows, device=dev)
                    b[lr, i0 + lr] = 0.0
                blk.append(b)
                del r
            K0[i0:i0 + rows] = (blk[0] + blk[1]) + (blk[2] + blk[3])
            K2[i0:i0 + rows] = (blk[0] - blk[1]) + (blk[2] - blk[3])
            K1[i0:i0 + rows] = torch.complex(blk[0] - blk[2], blk[1] - blk[3])
            del blk, b
        # analytic near corrections, batched; pairs are unique within one
        # rotation map, so plain gather/scatter (no atomics) is exact
        pair_budget = max(1024, int(self.max_bytes / (64 * 8)))
        for q in range(4):
            ti_np, si_np = self.near[q]
            if len(ti_np) == 0:
                continue
            for p0 in range(0, len(ti_np), pair_budget):
                ti = torch.as_tensor(ti_np[p0:p0 + pair_budget], device=dev)
                si = torch.as_tensor(si_np[p0:p0 + pair_budget], device=dev)
                v = tris[si] @ Rt[q].T
                xt = cen[ti]
                exact = tri_potential(xt, v[:, 0], v[:, 1], v[:, 2])
                if self.near_sym:
                    w = tris[ti]
                    ex2 = tri_potential(cen[si] @ Rt[q].T,
                                        w[:, 0], w[:, 1], w[:, 2])
                    exact = 0.5 * (exact + (area[si] / area[ti]) * ex2)
                    del w, ex2
                r = torch.linalg.norm(xt - rot_cen[q][si], dim=-1)
                base = area[si] / r.clamp_min(_TINY)
                if q == 0:
                    base = torch.where(ti == si, torch.zeros_like(base), base)
                corr = exact - base
                K0[ti, si] = K0[ti, si] + _W0[q] * corr
                K2[ti, si] = K2[ti, si] + _W2[q] * corr
                K1[ti, si] = K1[ti, si] + _W1[q] * corr
                del v, xt, exact, r, base, corr, ti, si
        self.K = {0: K0, 2: K2, 1: K1}
        self._sync()
        self.t_assemble = time.time() - t0
        if self.verbose:
            gib = 4 * N * N * 8 / 2**30
            print(f'[c4gpu] assembled K0,K2,K1 ({N}x{N}, {gib:.2f} GiB) on '
                  f'{dev} in {self.t_assemble:.2f} s', flush=True)

    # ------------------------------------------------------------------
    def _assemble_sector(self, k: int) -> torch.Tensor:
        """Assemble ONE sector matrix K_k (k in 0,2,1) with the centroid rule
        + near corrections, using ~1 (k=0,2) or 2 (k=1) N^2 words of device
        memory plus one row chunk of the four rotated blocks.  Used by the
        low-memory path (sectors processed one after another)."""
        N, dev = self.N, self.device
        if not hasattr(self, 'tris_d'):
            tris = torch.as_tensor(self.tris_np, dtype=DT, device=dev)
            self.tris_d = tris
            self.cen_d = tris.mean(dim=1)
            self.area_d = torch.as_tensor(self.area_np, dtype=DT, device=dev)
        tris, cen, area = self.tris_d, self.cen_d, self.area_d
        Rt = [torch.as_tensor(rot_z(q), dtype=DT, device=dev) for q in range(4)]
        rot_cen = [cen @ R.T for R in Rt]
        W = {0: _W0, 2: _W2, 1: _W1}[k]
        K = self._fmat(CDT if k == 1 else DT)
        chunk = max(1, min(N, int(self.max_bytes / (6 * 8.0 * max(N, 1)))))
        for i0 in range(0, N, chunk):
            rows = min(chunk, N - i0)
            Xc = cen[i0:i0 + rows]
            blk = []
            for q in range(4):
                r = torch.cdist(Xc, rot_cen[q],
                                compute_mode=_CDIST_MODE).clamp_min(_TINY)
                b = area[None, :] / r
                if q == 0:
                    lr = torch.arange(rows, device=dev)
                    b[lr, i0 + lr] = 0.0
                blk.append(b)
                del r
            if k == 0:
                K[i0:i0 + rows] = (blk[0] + blk[1]) + (blk[2] + blk[3])
            elif k == 2:
                K[i0:i0 + rows] = (blk[0] - blk[1]) + (blk[2] - blk[3])
            else:
                K[i0:i0 + rows] = torch.complex(blk[0] - blk[2], blk[1] - blk[3])
            del blk, b
        pair_budget = max(1024, int(self.max_bytes / (64 * 8)))
        for q in range(4):
            ti_np, si_np = self.near[q]
            if len(ti_np) == 0:
                continue
            for p0 in range(0, len(ti_np), pair_budget):
                ti = torch.as_tensor(ti_np[p0:p0 + pair_budget], device=dev)
                si = torch.as_tensor(si_np[p0:p0 + pair_budget], device=dev)
                v = tris[si] @ Rt[q].T
                xt = cen[ti]
                exact = tri_potential(xt, v[:, 0], v[:, 1], v[:, 2])
                if self.near_sym:
                    w = tris[ti]
                    ex2 = tri_potential(cen[si] @ Rt[q].T,
                                        w[:, 0], w[:, 1], w[:, 2])
                    exact = 0.5 * (exact + (area[si] / area[ti]) * ex2)
                    del w, ex2
                r = torch.linalg.norm(xt - rot_cen[q][si], dim=-1)
                base = area[si] / r.clamp_min(_TINY)
                if q == 0:
                    base = torch.where(ti == si, torch.zeros_like(base), base)
                corr = exact - base
                K[ti, si] = K[ti, si] + W[q] * corr
                del v, xt, exact, r, base, corr, ti, si
        self._sync()
        return K

    def solve_lowmem(self, drive: np.ndarray, infinity: str = 'zero'
                     ) -> Tuple[np.ndarray, np.ndarray]:
        """Same result as factor() + solve_multi(), but one sector at a time
        (assemble -> LU -> solve -> free): peak device memory ~2 N^2 words
        instead of 4.  Timings accumulate into t_assemble / t_factor /
        t_solve."""
        if infinity not in ('zero', 'neutral'):
            raise ValueError("infinity must be 'zero' or 'neutral'")
        N, dev = self.N, self.device
        d = np.asarray(drive, dtype=np.float64)
        if d.ndim == 2:
            d = d[:, :, None]
        E = d.shape[2]
        v = self.drive_dft(d)
        self.t_assemble = self.t_factor = self.t_solve = 0.0
        sol = {}
        c = torch.zeros(E, dtype=DT, device=dev)
        with torch.no_grad():
            for k in (0, 2, 1):
                t0 = time.time()
                K = self._assemble_sector(k)
                self.t_assemble += time.time() - t0
                t0 = time.time()
                piv = torch.empty(N, dtype=torch.int32, device=dev)
                try:
                    torch.linalg.lu_factor(K, out=(K, piv))
                except Exception:
                    LU, piv = torch.linalg.lu_factor(K)
                    del K
                    K = LU
                self._sync()
                self.t_factor += time.time() - t0
                t0 = time.time()
                if k == 0:
                    b0 = torch.as_tensor(np.ascontiguousarray(v[:, 0, :].real),
                                         dtype=DT, device=dev)
                    if infinity == 'neutral':
                        B = torch.empty(N, E + 1, dtype=DT, device=dev)
                        B[:, :E] = b0
                        B[:, E] = 1.0
                        Y = torch.linalg.lu_solve(K, piv, B)
                        den = self.area_d @ Y[:, E]
                        if float(den.abs()) < 1e-300:
                            raise RuntimeError('charge-neutral border is singular')
                        c = (self.area_d @ Y[:, :E]) / den
                        sol[0] = Y[:, :E] - Y[:, E:E + 1] * c[None, :]
                        del B, Y
                    else:
                        sol[0] = torch.linalg.lu_solve(K, piv, b0)
                elif k == 2:
                    b2 = torch.as_tensor(np.ascontiguousarray(v[:, 2, :].real),
                                         dtype=DT, device=dev)
                    sol[2] = torch.linalg.lu_solve(K, piv, b2)
                else:
                    b1 = torch.as_tensor(np.ascontiguousarray(v[:, 1, :]),
                                         dtype=CDT, device=dev)
                    sol[1] = torch.linalg.lu_solve(K, piv, b1)
                self._sync()
                self.t_solve += time.time() - t0
                del K, piv
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()
            sigma = torch.empty(N, 4, E, dtype=DT, device=dev)
            for q in range(4):
                iq = torch.as_tensor(complex(_IPOW[q]), dtype=CDT, device=dev)
                sigma[:, q, :] = sol[0] + ((-1.0) ** q) * sol[2] + 2.0 * (iq * sol[1]).real
            self._sync()
            sig_np = sigma.cpu().numpy()
            c_np = c.cpu().numpy()
        if self.verbose:
            print(f'[c4gpu] lowmem: {E} RHS solved ({infinity}); assemble '
                  f'{self.t_assemble:.1f}s factor {self.t_factor:.1f}s', flush=True)
        return sig_np, c_np

    # ------------------------------------------------------------------
    def factor(self):
        """LU-factorise K0, K2, K1 once, in place where the backend allows."""
        if self.factored:
            return
        t0 = time.time()
        for k in (0, 2, 1):
            K = self.K[k]
            piv = torch.empty(self.N, dtype=torch.int32, device=self.device)
            try:
                torch.linalg.lu_factor(K, out=(K, piv))
            except Exception:                    # backend refuses aliasing
                LU, piv = torch.linalg.lu_factor(K)
                self.K[k] = K = LU
            self.piv[k] = piv
        self.factored = True
        self._sync()
        self.t_factor = time.time() - t0
        if self.verbose:
            print(f'[c4gpu] LU of 3 sectors in {self.t_factor:.2f} s',
                  flush=True)

    # ------------------------------------------------------------------
    @staticmethod
    def drive_dft(drive: np.ndarray) -> np.ndarray:
        """(N,4,E) per-copy volts -> (N,4,E) complex sector data v^(k)
        (same exact i^{-kq}/4 table as C4BEM.drive_dft)."""
        d = np.asarray(drive, dtype=np.float64)
        kq = np.outer(np.arange(4), np.arange(4))
        W = _IPOW[(-kq) % 4] / 4.0                       # W[k, q]
        return np.einsum('kq,nqe->nke', W, d)

    def solve_multi(self, drive: np.ndarray, infinity: str = 'zero'
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """drive (N,4,E) volts on copy q of panel j, E independent RHS.

        Returns sigma (N,4,E) float64 numpy (code units) and c (E,) the
        V(infinity) constants (zeros in 'zero' mode).  Mirrors C4BEM.solve
        for each column; zero sector data gives exactly zero sector output,
        so no skip logic is needed.
        """
        if infinity not in ('zero', 'neutral'):
            raise ValueError("infinity must be 'zero' or 'neutral'")
        if not self.factored:
            self.factor()
        t0 = time.time()
        N, dev = self.N, self.device
        d = np.asarray(drive, dtype=np.float64)
        if d.ndim == 2:
            d = d[:, :, None]
        if d.shape[:2] != (N, 4):
            raise ValueError(f'drive must be (N,4,E) with N={N}, got {d.shape}')
        E = d.shape[2]
        v = self.drive_dft(d)                               # (N,4,E) complex
        with torch.no_grad():
            # ---- k = 0 (real), optionally bordered ----
            b0 = torch.as_tensor(np.ascontiguousarray(v[:, 0, :].real),
                                 dtype=DT, device=dev)
            if infinity == 'neutral':
                B = torch.empty(N, E + 1, dtype=DT, device=dev)
                B[:, :E] = b0
                B[:, E] = 1.0
                Y = torch.linalg.lu_solve(self.K[0], self.piv[0], B)
                den = self.area_d @ Y[:, E]
                if float(den.abs()) < 1e-300:
                    raise RuntimeError('charge-neutral border is singular '
                                       '(A^T K^-1 1 = 0)')
                c = (self.area_d @ Y[:, :E]) / den               # (E,)
                s0 = Y[:, :E] - Y[:, E:E + 1] * c[None, :]
                del B, Y
            else:
                s0 = torch.linalg.lu_solve(self.K[0], self.piv[0], b0)
                c = torch.zeros(E, dtype=DT, device=dev)
            # ---- k = 2 (real) ----
            b2 = torch.as_tensor(np.ascontiguousarray(v[:, 2, :].real),
                                 dtype=DT, device=dev)
            s2 = torch.linalg.lu_solve(self.K[2], self.piv[2], b2)
            # ---- k = 1 (complex) ----
            b1 = torch.as_tensor(np.ascontiguousarray(v[:, 1, :]),
                                 dtype=CDT, device=dev)
            s1 = torch.linalg.lu_solve(self.K[1], self.piv[1], b1)
            # ---- reconstruction sigma_q = s0 + (-1)^q s2 + 2 Re(i^q s1) ----
            sigma = torch.empty(N, 4, E, dtype=DT, device=dev)
            for q in range(4):
                iq = torch.as_tensor(complex(_IPOW[q]), dtype=CDT, device=dev)
                sigma[:, q, :] = s0 + ((-1.0) ** q) * s2 + 2.0 * (iq * s1).real
            self._sync()
            sig_np = sigma.cpu().numpy()
            c_np = c.cpu().numpy()
        self.t_solve = time.time() - t0
        if self.verbose:
            print(f'[c4gpu] {E} RHS solved ({infinity}) in {self.t_solve:.2f} s',
                  flush=True)
        return sig_np, c_np

    # ------------------------------------------------------------------
    def moment_matrix(self, x0, lmax: int, r0: float, subdiv: int = 2
                      ) -> np.ndarray:
        """F (4, ncoef, N): F[q] = moment_vectors_rotated(tris, x0, lmax, r0,
        q, subdiv).  CPU numpy; cached per (x0, lmax, r0, subdiv)."""
        key = (tuple(np.asarray(x0, float).ravel().tolist()), int(lmax),
               float(r0), int(subdiv))
        cache = getattr(self, '_Fcache', None)
        if cache is None or cache[0] != key:
            F = np.stack([DH.moment_vectors_rotated(self.tris_np, np.asarray(x0, float),
                                                    int(lmax), float(r0), q,
                                                    int(subdiv))
                          for q in range(4)], axis=0)
            self._Fcache = (key, F)
        return self._Fcache[1]

    def moments(self, sigma: np.ndarray, x0, lmax: int, r0: float,
                subdiv: int = 2, c_inf: Optional[np.ndarray] = None
                ) -> np.ndarray:
        """Coefficient matrix C (ncoef, E) = sum_q F_q @ sigma[:, q, :].

        c_inf (E,) may be passed to add the floating constant of a
        'neutral' solve to the (l,m) = (0,0) row (B_00 = 1); by default it
        is NOT added, matching `F @ sigma` on the reference solution."""
        sig = np.asarray(sigma, dtype=np.float64)
        if sig.ndim == 2:
            sig = sig[:, :, None]
        F = self.moment_matrix(x0, lmax, r0, subdiv)
        C = np.zeros((F.shape[1], sig.shape[2]))
        for q in range(4):
            C += F[q] @ sig[:, q, :]
        if c_inf is not None:
            C[0] += np.asarray(c_inf, dtype=np.float64).ravel()
        return C

    def solve_moments(self, drive, x0, lmax, r0, infinity='zero', subdiv=2):
        """Convenience: solve_multi + moments.  Returns (C, c_inf, sigma)."""
        sigma, c = self.solve_multi(drive, infinity=infinity)
        return self.moments(sigma, x0, lmax, r0, subdiv), c, sigma

    # ------------------------------------------------------------------
    def panel_charges(self, sigma: np.ndarray) -> np.ndarray:
        """sigma (N,4,E) -> sigma*A (N,4,E), code units."""
        sig = np.asarray(sigma, dtype=np.float64)
        return sig * self.area_np.reshape((-1,) + (1,) * (sig.ndim - 1))

    def electrode_charges(self, sigma: np.ndarray, labels: Optional[np.ndarray] = None
                          ) -> np.ndarray:
        """Per-label, per-copy charge Q (L,4,E) = sum_{j in label} sigma*A
        (code units; multiply by dc_bem_engine.Q_SI_PER_CODE for coulombs)."""
        lab = self.labels if labels is None else np.asarray(labels, np.int64)
        qa = self.panel_charges(sigma)
        if qa.ndim == 2:
            qa = qa[:, :, None]
        L = int(lab.max()) + 1
        out = np.zeros((L, 4, qa.shape[2]))
        np.add.at(out, lab, qa)
        return out

    # ------------------------------------------------------------------
    def solution(self, sigma: np.ndarray, drive: np.ndarray, e: int = 0,
                 c: float = 0.0, infinity: str = 'zero') -> C4Solution:
        """Reference C4Solution object for RHS column e (CPU evaluation)."""
        sig = np.asarray(sigma, dtype=np.float64)
        d = np.asarray(drive, dtype=np.float64)
        if sig.ndim == 3:
            sig = sig[:, :, e]
        if d.ndim == 3:
            d = d[:, :, e]
        return C4Solution(self._ref, torch.as_tensor(sig, dtype=DT), d,
                          sectors=[0, 2, 1], c=float(c), infinity=infinity)

    def V(self, X, sigma: np.ndarray, drive: np.ndarray, c=None,
          infinity: str = 'zero', subdiv: int = 1, near_correct: bool = True
          ) -> np.ndarray:
        """Potential (volts) at points X (Q,3) for every RHS -> (Q,E).

        Runs the reference C4Solution.V code path on the CPU (subdiv=1,
        near_correct=True by default).  c (E,) is added in 'neutral' mode."""
        sig = np.asarray(sigma, dtype=np.float64)
        if sig.ndim == 2:
            sig = sig[:, :, None]
        E = sig.shape[2]
        cc = np.zeros(E) if c is None else np.asarray(c, float).ravel()
        X = np.asarray(X, float).reshape(-1, 3)
        out = np.zeros((X.shape[0], E))
        for e in range(E):
            sol = self.solution(sig, drive, e, cc[e], infinity)
            out[:, e] = sol.V(X, subdiv=subdiv, near_correct=near_correct)
        return out

    # ------------------------------------------------------------------
    def memory_bytes(self) -> int:
        """Bytes held by the three sector matrices."""
        return 4 * self.N * self.N * 8

    def free(self):
        self.K.clear()
        self.piv.clear()
        self.factored = False
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


# ======================================================================
# payload helpers (shared by test / Modal wrapper)
# ======================================================================
def pack_npz(**arrays) -> bytes:
    import io
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    return bio.getvalue()


def unpack_npz(blob: bytes) -> Dict[str, np.ndarray]:
    import io
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def random_wedge_mesh(n: int, seed: int = 0, size: float = 0.01,
                      xlo: float = 0.05, xhi: float = 0.45,
                      zhi: float = 0.3, nlab: int = 3
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Random generic triangles of edge ~size inside the C4 fundamental
    wedge {x > |y|}, centroids spread in z in [0, zhi] (like the c4_lean
    validation mesh).  Returns (tris (n,3,3), labels (n,))."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(xlo, xhi, n)
    y = rng.uniform(-1, 1, n) * (x - size) * 0.98
    z = rng.uniform(0.0, zhi, n)
    cen = np.stack([x, y, z], axis=1)
    # orthonormal in-plane frame (a, b), mildly tilted out of the xy plane
    a = rng.normal(size=(n, 3)) * np.array([1.0, 1.0, 0.3])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.normal(size=(n, 3)) * np.array([1.0, 1.0, 0.3])
    b -= (a * b).sum(1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    s = size * rng.uniform(0.7, 1.3, (n, 1))
    ang = rng.uniform(0, 2 * np.pi, (n, 1)) + np.array([[0.0, 2.1, 4.2]])
    rad = s * rng.uniform(0.45, 0.65, (n, 3))
    tris = np.empty((n, 3, 3))
    for k in range(3):
        tris[:, k] = cen + rad[:, k:k + 1] * (np.cos(ang[:, k:k + 1]) * a
                                              + np.sin(ang[:, k:k + 1]) * b)
    lab = rng.integers(0, nlab, n).astype(np.int64)
    return tris, lab
