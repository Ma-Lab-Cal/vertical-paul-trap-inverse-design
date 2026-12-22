"""e2e3_bem.py -- helpers for one-off BEM evaluations of stored designs with the E2E3 surface-noise tensor (2026-09-30):
build the joint mesh of a run iterate (flush pedestals as in E2E2/E2E3), call the Lambda server with want_Q, return C, Q and maps.
Import from the ionTrapsSurrogate folder (the driver's imports need that cwd)."""
from __future__ import annotations
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CO, 'anh_run'))
sys.path.insert(0, HERE)
import anh_driver as AD                                  # noqa: E402
import kr3_driver as K                                   # noqa: E402,F401  (flush RF pedestals in build_jm)
import co_geom as G                                      # noqa: E402
import co_eval                                           # noqa: E402
from shapely import wkt as _wkt                          # noqa: E402
from surrogate3d import seed as SD, mesh_v2 as MV        # noqa: E402
from surrogate3d.invdes_api import FastWedge             # noqa: E402

URL_GPU, URL_CPU = 'http://127.0.0.1:8765/', 'http://127.0.0.1:8766/'


def load_state(run_dir, it):
    """(phi, spec, podium) of iterate `it` of a run folder (it = 'final' for the *_final files)."""
    if it == 'final':
        phi = np.loadtxt(os.path.join(run_dir, 'phi_final.txt')).reshape(13, 30, 2)
        spec = G.PadSpec.from_npz(os.path.join(run_dir, 'spec_final.npz'))
        pod = _wkt.loads(open(os.path.join(run_dir, 'podium_final.wkt')).read())
    else:
        phi = np.loadtxt(os.path.join(run_dir, f'phi_it{it}.txt')).reshape(13, 30, 2)
        spec = G.PadSpec.from_npz(os.path.join(run_dir, f'spec_gen{it}.npz'))
        pod = _wkt.loads(open(os.path.join(run_dir, f'podium_it{it}.wkt')).read())
    return phi, spec, pod


def build(phi, spec, pod, res='prod'):
    if res == 'prod':
        bld, h = SD.builder_res(80, 40), 0.006
    elif res == 'fine':
        bld, h = SD.builder_fine(), MV.RES['fine']['h_pad']
    else:
        nu, nv, h = res
        bld = SD.builder_res(nu, nv)
    W = FastWedge(pod, spec, h_pad=h)
    return AD.build_jm(W, bld, phi, pod, h)


def solve(jm, url=URL_GPU, spec=None, maps=True, scale=None, x0=None):
    """Forward BEM with the Q tensor; scale = uniform geometric scale factor about the ion (validation only)."""
    ev = co_eval.Evaluator(local=True, verbose=False)
    ev.local = False
    ev.fn = AD._HttpFn(url)
    sp = dict(mode='chain', G_list=[], want_Q=True, want_Q_maps=bool(maps))
    if spec:
        sp.update(spec)
    tris = np.asarray(jm.tris, float)
    if scale is not None:
        from adjoint import X0
        c = np.asarray(X0 if x0 is None else x0, float)
        tris = c + scale * (tris - c)
    t0 = time.time()
    r = ev._run(tris, jm.drive(), sp, 'all', np.arange(jm.N), False)
    r['t_wall'] = time.time() - t0
    r['tris'] = tris
    return r
