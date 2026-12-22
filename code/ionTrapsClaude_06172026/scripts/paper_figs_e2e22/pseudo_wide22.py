"""pseudo_wide22.py -- RF pseudopotential of the rational design (loop iterate E2E22 it -1) in the horizontal plane through the ion over
the whole 1-mm cell (+-500 um), for Fig. 1e (2026-11-16, user request: same scale as the design-variable panel).
Mesh: the loop's own BEM surface model (render_e2e18.loop_mesh, as the Fig. 2 renders); solve: C4GPU low-memory solve on the CPU with
neutral infinity (as paper_figs_kr3/pseudo_slices.py); |grad phi_RF|^2 per V^2 by central differences of the near-corrected potential.
Points inside an RF blade (blade/cap/strip panels within 12 um of the plane) are masked.
usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate): python3 pseudo_wide22.py -> out/pseudo_wide_seed.npz"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/e2e_fidelity/E2E18_CAMPAIGNS_2026-10-23/scripts')
sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich')
import render_e2e18 as RE                                              # noqa: E402
from c4gpu import C4GPU                                                # noqa: E402
from shapely.geometry import Polygon                                   # noqa: E402
from shapely.ops import unary_union                                    # noqa: E402
from shapely.vectorized import contains                                # noqa: E402

jm, info = RE.loop_mesh('E2E22', -1)
z0 = info['z_ion_um'] * 1e-3
t0 = time.time()
eng = C4GPU(jm.tris, near_kfac=4.0, near_sym=True, device='cpu', max_bytes=4e9, verbose=1, factor=False, assemble=False)
drv = jm.drive_rf()
sigma, c = eng.solve_lowmem(drv, infinity='neutral')
sol = eng.solution(sigma, drv, 0, float(c[0]), 'neutral')
print(f'solve {time.time() - t0:.0f} s, N {jm.N}', flush=True)

n, L, h = int(os.environ.get('PW_N', '161')), 0.5, 0.5e-3
x = np.linspace(-L, L, n)
XX, YY = np.meshgrid(x, x, indexing='ij')
X = np.stack([XX.ravel(), YY.ravel(), np.full(XX.size, z0)], 1)
E = np.zeros((len(X), 3))
t0 = time.time()
for a in range(3):
    dp = np.zeros(3)
    dp[a] = h
    E[:, a] = (sol.V(X + dp, subdiv=1, near_correct=True) - sol.V(X - dp, subdiv=1, near_correct=True)) / (2 * h)
print(f'grid {time.time() - t0:.0f} s', flush=True)
G2 = (E * E).sum(1).reshape(n, n)                                       # (V/mm)^2 per V^2


def rot(T, q):
    th = np.pi / 2 * q
    Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    return T @ Rm.T


tags = np.asarray(jm.tag).astype(str)
Tb = jm.tris[np.isin(tags, ['BLADE', 'CAP', 'STRIP'])]
T4 = np.concatenate([rot(Tb, q) for q in range(4)])
slab = T4[np.abs(T4[:, :, 2].mean(1) - z0) < 0.012]
poly = unary_union([Polygon(t[:, :2]).buffer(1e-6) for t in slab if Polygon(t[:, :2]).area > 1e-12]).buffer(3e-3).buffer(-3e-3)
mask = contains(poly, XX, YY)
np.savez_compressed(f'{HERE}/out/pseudo_wide_seed.npz', x_um=x * 1e3, G2_Vmm2=G2, mask=mask, z_ion_um=z0 * 1e3, N=jm.N)
print('wrote', f'{HERE}/out/pseudo_wide_seed.npz', 'masked', int(mask.sum()))
