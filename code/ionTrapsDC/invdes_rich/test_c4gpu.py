"""test_c4gpu.py -- validate C4GPU (device='cpu') against the reference
dc_bem_engine.C4BEM on a random ~1500-panel C4-cell mesh, 3 electrode
labels, 3 right-hand sides, both infinity modes.  Prints PASS / FAIL.

    /home/openam/anaconda3/envs/comsolEnv/bin/python test_c4gpu.py [N]
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c4gpu import C4GPU, random_wedge_mesh              # noqa: E402
from dc_bem_engine import C4BEM, PanelMesh              # noqa: E402
import dc_harmonics as DH                               # noqa: E402

TOL = 1e-10


def make_case(n=1500, seed=1, E=3):
    tris, lab = random_wedge_mesh(n, seed=seed, size=0.01, nlab=3)
    drive = np.zeros((n, 4, E))
    drive[lab == 0, 0, 0] = 1.0                 # label 0, copy 0
    drive[lab == 1, 2, 1] = 1.0                 # label 1, copy 2
    drive[lab == 2, :, 2] = [0.3, -1.0, 0.7, 0.2]   # label 2, generic
    return tris, lab, drive


def reference(tris, lab, drive, infinity, near_kfac=4.0, near_sym=True):
    mesh = PanelMesh(tris, lab, ['e0', 'e1', 'e2'])
    eng = C4BEM(mesh, near_kfac=near_kfac, verbose=0, near_sym=near_sym)
    sols = [eng.solve(drive[:, :, e], infinity=infinity)
            for e in range(drive.shape[2])]
    sigma = np.stack([s.sigma.numpy() for s in sols], axis=2)
    c = np.array([s.c for s in sols])
    return eng, sols, sigma, c


def relmax(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def run(n=1500, device='cpu', near_sym=True, max_bytes=2e6):
    # max_bytes=2e6 forces ~27-row assembly chunks and ~4k-pair near batches
    # at n=1500, so the chunked code paths are exercised, not just the maths
    tris, lab, drive = make_case(n)
    x0, lmax, r0 = np.array([0.0, 0.0, 0.18]), 6, 1.0e-3
    F = np.stack([DH.moment_vectors_rotated(tris, x0, lmax, r0, q, 2)
                  for q in range(4)])
    rng = np.random.default_rng(5)
    X = np.stack([rng.uniform(-0.1, 0.1, 20), rng.uniform(-0.1, 0.1, 20),
                  rng.uniform(0.05, 0.4, 20)], axis=1)
    t0 = time.time()
    gpu = C4GPU(tris, lab, near_kfac=4.0, near_sym=near_sym, device=device,
                max_bytes=max_bytes, verbose=1)
    print(f'C4GPU build {time.time() - t0:.2f} s (assemble {gpu.t_assemble:.2f}, '
          f'factor {gpu.t_factor:.2f})')
    ok = True
    for infinity in ('zero', 'neutral'):
        eng, sols, sig_ref, c_ref = reference(tris, lab, drive, infinity,
                                              near_sym=near_sym)
        sig, c = gpu.solve_multi(drive, infinity=infinity)
        C_ref = sum(F[q] @ sig_ref[:, q, :] for q in range(4))
        C = gpu.moments(sig, x0, lmax, r0, subdiv=2)
        e_sig = relmax(sig, sig_ref)
        e_C = relmax(C, C_ref)
        e_c = float(np.abs(c - c_ref).max() / max(np.abs(c_ref).max(), 1e-300)) \
            if infinity == 'neutral' else float(np.abs(c).max())
        V_ref = np.stack([s.V(X, subdiv=1, near_correct=True) for s in sols], 1)
        V = gpu.V(X, sig, drive, c=c, infinity=infinity)
        e_V = relmax(V, V_ref)
        # charge neutrality / consistency of the neutral mode
        Q = gpu.electrode_charges(sig).sum(axis=(0, 1))
        print(f'[{infinity:7s}] sigma rel {e_sig:.2e} | moments rel {e_C:.2e} '
              f'| c_inf rel {e_c:.2e} (c={c}) | V rel {e_V:.2e} '
              f'| total charge {Q}')
        good = (e_sig < TOL) and (e_C < TOL) and (e_c < TOL) and (e_V < TOL)
        if infinity == 'neutral':
            good &= bool(np.abs(Q).max() < 1e-9 * np.abs(gpu.panel_charges(sig)).max())
        ok &= good
    # sanity: sector data with a C4-invariant drive excites k=0 only
    d_sym = np.zeros((n, 4, 1)); d_sym[lab == 1, :, 0] = 1.0
    v = gpu.drive_dft(d_sym)
    ok &= bool(np.abs(v[:, 1:, :]).max() == 0.0)
    print('PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    ok = run(n, near_sym=True)
    print('--- near_sym=False, single-chunk assembly ---')
    ok &= run(n, near_sym=False, max_bytes=2e9)
    print('OVERALL', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)
