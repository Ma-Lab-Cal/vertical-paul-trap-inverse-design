"""co_eval.py -- client-side evaluation of the shared BEM (Modal H200 or local CPU): builds the
payload from a JointMesh, calls the generalised adjoint, and chains the returned dF/dx to
  * phi  (RF block): VJP through the blade spline (BladeBuilder.vjp), and
  * a    (DC block): contraction with the wedge's affine field W.Phi (movable DC panels).
"""
from __future__ import annotations

import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import co_geom as G                                     # noqa: E402
from adjoint import X0, R0, LMAX                        # noqa: E402


def pack(**arrays) -> bytes:
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    return bio.getvalue()


def unpack(blob: bytes) -> dict:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        out = {}
        for k in z.files:
            a = z[k]
            out[k] = a.item() if a.ndim == 0 else a
    if 'values' in out and isinstance(out['values'], str):
        out['values'] = json.loads(out['values'])
    return out


class Evaluator:
    def __init__(self, local=False, near_kfac=4.0, verbose=True):
        self.local = local
        self.near_kfac = near_kfac
        self.verbose = verbose
        self.fn = None
        if not local:
            import modal
            self.fn = modal.Function.from_name('codesign-bem', 'solve_joint')
        self.n_calls = 0

    def _run(self, tris, drive, spec, sectors, sel_idx, want_grad):
        if self.local:
            from co_adjoint import joint_adjoint
            r = joint_adjoint(tris, drive, spec, sel_idx=sel_idx, sectors=sectors, infinity='neutral',
                              x0=X0, lmax=LMAX, r0=R0, near_kfac=self.near_kfac, device='cpu', max_bytes=1e9,
                              verbose=0, want_grad=want_grad)
            return r
        payload = pack(tris=np.asarray(tris, np.float64), drive=np.asarray(drive, np.float64),
                       obj_spec=json.dumps(spec), sectors=str(sectors), infinity='neutral',
                       x0=np.asarray(X0, float), lmax=int(LMAX), r0=float(R0), near_kfac=float(self.near_kfac),
                       sel_idx=np.asarray(sel_idx, np.int64), want_grad=int(bool(want_grad)))
        for attempt in range(2):
            try:
                return unpack(self.fn.remote(payload))
            except Exception as ex:
                print(f'[modal] call failed ({str(ex)[:200]}); retry {attempt+1}/2', flush=True)
                time.sleep(20)
        raise RuntimeError('Modal call failed 2 times')

    def evaluate(self, jm: G.JointMesh, mode: str, spec: dict, want=None, want_grad=True):
        """mode 'rf' (k2 sector, RF drive) | 'dc' | 'joint' (all sectors, DC drive).
        Returns dict(values, g_phi[name], g_a[name], t)."""
        t0 = time.time()
        spec = dict(spec)
        spec['mode'] = mode
        if want is not None:
            spec['want'] = list(want)
        if mode == 'rf':
            drive, sectors = jm.drive_rf(), 'k2'
        else:
            drive, sectors = jm.drive(), 'all'
        sel = np.arange(jm.N)                       # full dFdx back (cheap: N x 9 doubles per objective)
        r = self._run(jm.tris, drive, spec, sectors, sel, want_grad)
        self.n_calls += 1
        out = dict(values=r['values'], t=time.time() - t0, t_server=float(r.get('t_total', np.nan)),
                   N=int(r['N']), g_phi={}, g_a={}, dFdx={}, C=np.asarray(r['C']))
        if want_grad:
            names = [str(n) for n in np.atleast_1d(r.get('obj_names', []))]
            Phi = jm.W.Phi.reshape(-1, 3, jm.W.n_par)
            for nm in names:
                dx = r[f'dx_{nm}']
                out['dFdx'][nm] = dx
                out['g_phi'][nm] = jm.g_phi(dx[jm.tow_idx])
                gx = dx[jm.dc_idx].reshape(-1, 3)
                out['g_a'][nm] = np.einsum('vc,vcp->p', gx, Phi)
        if self.verbose:
            v = out['values']
            msg = ' '.join(f'{k}={v[k]:.5g}' for k in ('C22', 'C32', 'C42', 'F', 'V', 'd22', 'Ex', 'Ez', 'Fj') if k in v)
            print(f'    [eval {mode}] N={out["N"]} {msg} ({out["t"]:.0f}s, server {out["t_server"]:.0f}s)', flush=True)
        return out
