"""paths.py -- locations, environment and imports shared by the surrogate3d package.

Importing this module puts the co-design package (which in turn sets the RF forward-map env
vars and the DC repo paths) on sys.path.  Import it before anything else from the RF/DC repos.
"""
from __future__ import annotations

import os
import sys

# single-threaded BLAS / torch: geometry builds are forked into watchdog children (an OpenMP pool
# inherited across fork deadlocks) and run many-per-machine in a process pool anyway
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # ionTrapsSurrogate
DATA = os.path.join(REPO, 'data3d')
SAMPLES = os.path.join(DATA, 'samples')
MODELS = os.path.join(REPO, 'models3d')
REPORT = os.path.join(REPO, 'report3d')

RF_REPO = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026'
DC_REPO = '/home/openam/Desktop/Nate/ionTrapsDC'
CODESIGN = os.path.join(RF_REPO, 'erNewXparam_invDes_results', 'codesign')
CO_PKG = os.path.join(CODESIGN, 'pkg')
CO_RUNS = os.path.join(CODESIGN, 'runs')
CAD_PKG = os.path.join(RF_REPO, 'erNewXparam_invDes_results/cad_init_study/lr3e4_activeset/modal/pkg')

# RF active-set protocol constants of the CAD campaign (cad_protocol2 reads them at import)
for _k, _v in dict(CAD_LR='3e-4', CAD_WALL_MODE='activeset', CAD_WALL_TOL_NM='5', CAD_NORMAL_ONLY='1',
                   CAD_MIN_SPACING_UM='0.8', CAD_STEP_PROJECT='1', CAD_R_REQ_MM='0.0750').items():
    os.environ.setdefault(_k, _v)
for _p in (CO_PKG, CAD_PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                   # noqa: E402
torch.set_num_threads(1)
import co_geom as G            # noqa: E402,F401  (sets IONTRAP_* env vars, RF/DC sys.path)
import co_objective as CO      # noqa: E402,F401

# campaign normalisation (runs/A_coupled/log.txt:2) -- pinned for comparability
OBJ_SPEC = dict(C22_0=0.566701, V_0=0.427358, d_ref=3.785782e-05, w_rf=2.0, w_dc=2.0)
CAP3, CAP4 = 6.3540395829648445e-06, 9.14557753906621e-05
H_PAD = 0.006            # production DC mesh size (mm)
N_U, N_V = 80, 40        # production blade grid
GRAD_NAMES = ['C22', 'C32', 'C42', 'Ex', 'Ez', 'V']     # + Fj (always returned in joint mode)
MODAL_APP = 'surrogate-bem'
