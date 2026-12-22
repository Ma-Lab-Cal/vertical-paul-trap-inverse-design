"""
modal_solver.py -- Modal (H100) front end for c4gpu.C4GPU.

    modal run    modal_solver.py        # remote validation (N=1500) + timing (N=30000)
    modal deploy modal_solver.py        # then, from any process:
        f = modal.Function.from_name("invdes-rich-bem", "solve_moments")
        result = unpack_npz(f.remote(payload))          # or f.map([...])

Payload (npz bytes, see `make_payload`):
    tris (N,3,3) mm, drive (N,4,E) volts, x0 (3,), lmax int, r0 float,
    infinity 'zero'|'neutral', near_kfac float, [near_sym 1], [subdiv 2],
    [want_sigma 0|1], [labels (N,)]
Result (npz bytes):
    C (ncoef,E) = sum_q F_q sigma_q  (no c_inf added), c_inf (E,),
    sigma_area (N,4,E) if want_sigma, t_near, t_assemble, t_factor,
    t_solve, t_total, N, near_pairs, peak_gpu_bytes
"""
from __future__ import annotations

import io
import os
import sys
import time

import numpy as np
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.dirname(HERE)                 # .../ionTrapsDC
APP_NAME = "invdes-rich-bem"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy", "scipy")
    .add_local_file(os.path.join(REF_DIR, "dc_bem_engine.py"), "/root/dc_bem_engine.py")
    .add_local_file(os.path.join(REF_DIR, "dc_harmonics.py"), "/root/dc_harmonics.py")
    .add_local_file(os.path.join(HERE, "c4gpu.py"), "/root/c4gpu.py")
    .add_local_file(os.path.join(REF_DIR, "dc_bias_opt.py"), "/root/dc_bias_opt.py")
    .add_local_file(os.path.join(HERE, "adjoint.py"), "/root/adjoint.py")
)
app = modal.App(APP_NAME, image=image)


# ----------------------------------------------------------------- payloads
def pack_npz(**arrays) -> bytes:
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    return bio.getvalue()


def unpack_npz(blob: bytes) -> dict:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        out = {}
        for k in z.files:
            a = z[k]
            out[k] = a.item() if a.ndim == 0 else a
        return out


def make_payload(tris, drive, x0, lmax, r0, infinity='zero', near_kfac=4.0,
                 near_sym=True, subdiv=2, want_sigma=False, labels=None) -> bytes:
    tris = np.asarray(tris, np.float64)
    drive = np.asarray(drive, np.float64)
    if drive.ndim == 2:
        drive = drive[:, :, None]
    kw = dict(tris=tris, drive=drive, x0=np.asarray(x0, np.float64).reshape(3),
              lmax=int(lmax), r0=float(r0), infinity=str(infinity),
              near_kfac=float(near_kfac), near_sym=int(bool(near_sym)),
              subdiv=int(subdiv), want_sigma=int(bool(want_sigma)))
    if labels is not None:
        kw['labels'] = np.asarray(labels, np.int64)
    return pack_npz(**kw)


# ------------------------------------------------------------ the GPU kernel
def _solve_payload(payload: bytes, device: str) -> bytes:
    import torch
    sys.path.insert(0, '/root')
    sys.path.insert(0, HERE)
    from c4gpu import C4GPU
    p = unpack_npz(payload)
    t_all = time.time()
    N = int(p['tris'].shape[0])
    max_bytes = 4.0e9
    if device == 'cuda':
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free, _ = torch.cuda.mem_get_info()
        need = 4 * N * N * 8                         # K0 + K2 + K1
        lowmem = need > 0.90 * free
        if lowmem:
            need = 2 * N * N * 8                     # one sector at a time
            print(f'[solver] N={N}: {free / 2**30:.1f} GiB free -> low-memory '
                  f'path (peak ~{need / 2**30:.1f} GiB)', flush=True)
        if need > 0.97 * free:
            # a warm container in a bad state (leaked GPU memory from a
            # cancelled input): kill the container so Modal retries this
            # input on a fresh one (see retries= on the function)
            print(f'[solver] N={N}: need {need / 2**30:.1f} GiB, only '
                  f'{free / 2**30:.1f} GiB free -> exiting container', flush=True)
            sys.stdout.flush()
            os._exit(3)
        # temporaries (row chunk of 4 blocks + accumulators, near batches)
        # take what is left, capped at 4 GB and floored at 256 MB
        max_bytes = float(min(4.0e9, max(2.56e8, 0.5 * (free - need) - 1.0e9)))
    t0 = time.time()
    eng = None
    if device != 'cuda':
        lowmem = bool(int(p.get('force_lowmem', 0)))
    try:
        eng = C4GPU(p['tris'], p.get('labels'), near_kfac=float(p['near_kfac']),
                    near_sym=bool(int(p.get('near_sym', 1))), device=device,
                    max_bytes=max_bytes, verbose=1, factor=False,
                    assemble=not lowmem)
        t_near = time.time() - t0 - eng.t_assemble
        if lowmem:
            sigma, c = eng.solve_lowmem(p['drive'], infinity=str(p['infinity']))
        else:
            eng.factor()
            sigma, c = eng.solve_multi(p['drive'], infinity=str(p['infinity']))
        C = eng.moments(sigma, p['x0'], int(p['lmax']), float(p['r0']),
                        subdiv=int(p.get('subdiv', 2)))
        peak = torch.cuda.max_memory_allocated() if device == 'cuda' else 0
        out = dict(C=C, c_inf=c, N=eng.N, t_near=t_near, t_assemble=eng.t_assemble,
                   t_factor=eng.t_factor, t_solve=eng.t_solve,
                   t_total=time.time() - t_all, peak_gpu_bytes=int(peak),
                   near_pairs=int(sum(len(t) for t, _ in eng.near)))
        if int(p.get('want_sigma', 0)):
            out['sigma_area'] = eng.panel_charges(sigma)
    finally:
        if eng is not None:
            eng.free()
        del eng
        if device == 'cuda':
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    return pack_npz(**out)


@app.function(gpu="H100", timeout=3600, memory=64 * 1024, cpu=8,
              retries=modal.Retries(max_retries=3, initial_delay=5.0),
              max_containers=1)
def solve_moments(payload: bytes) -> bytes:
    """Map-friendly: one npz payload in, one npz result out (H100)."""
    return _solve_payload(payload, 'cuda')


@app.function(gpu="H100", timeout=3600, memory=64 * 1024, cpu=8,
              retries=modal.Retries(max_retries=3, initial_delay=5.0),
              max_containers=1)
def solve_grad(payload: bytes) -> bytes:
    """Adjoint gradient of the campaign objective (adjoint.py) on the H100:
    payload npz {tris, drive, Phi, mov_idx, x0, lmax, r0, infinity, d_ref
    (<0 = fix at this geometry), kappa, shim_min, w_shim, near_kfac}."""
    import gc
    import torch
    sys.path.insert(0, '/root')
    sys.path.insert(0, HERE)
    from adjoint import adjoint_gradient
    p = unpack_npz(payload)
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    N = int(p['tris'].shape[0])
    need = 4 * N * N * 8
    if need > 0.95 * free:
        print(f'[solve_grad] N={N}: need {need/2**30:.1f} GiB, only {free/2**30:.1f} GiB '
              'free -> exiting container', flush=True)
        sys.stdout.flush()
        os._exit(3)
    max_bytes = float(min(4.0e9, max(2.56e8, 0.5 * (free - need) - 1.0e9)))
    d_ref = float(p['d_ref'])
    res = adjoint_gradient(p['tris'], p['drive'], p['Phi'], p['mov_idx'],
                           x0=p['x0'], lmax=int(p['lmax']), r0=float(p['r0']),
                           infinity=str(p['infinity']),
                           d_ref=(None if d_ref <= 0 else d_ref),
                           kappa=float(p['kappa']), shim_min=float(p['shim_min']),
                           w_shim=float(p['w_shim']), near_kfac=float(p['near_kfac']),
                           device='cuda', max_bytes=max_bytes, verbose=1,
                           extra_grads=bool(int(p['extra_grads'])) if 'extra_grads' in p else False)
    out = {k: np.asarray(v) for k, v in res.items()
           if k in ('C', 'F', 'J', 'V', 'd22', 'anh', 'Ex', 'Ez', 'pen', 'a_bias',
                    'd_ref', 'grad', 'grad_Ex', 'grad_Ez', 'N', 't_forward', 't_adjoint', 't_geometry',
                    't_total', 'S', 'T') or k.startswith('nonfinite') or k.startswith('bad_idx')}
    gc.collect()
    torch.cuda.empty_cache()
    return pack_npz(**out)


# ------------------------------------------------------- local-caller helper
def remote_moments(tris, drive, x0, lmax, r0, infinity='zero', near_kfac=4.0,
                   near_sym=True, subdiv=2, want_sigma=False, labels=None,
                   fn=None) -> dict:
    """Call the DEPLOYED function from any local process (after
    `modal deploy modal_solver.py`).  For fan-out build payloads with
    `make_payload` and use `fn.map(payloads)` / `[unpack_npz(r) for r in ...]`.
    """
    if fn is None:
        fn = modal.Function.from_name(APP_NAME, "solve_moments")
    payload = make_payload(tris, drive, x0, lmax, r0, infinity, near_kfac,
                           near_sym, subdiv, want_sigma, labels)
    return unpack_npz(fn.remote(payload))


# ------------------------------------------------------------------ driver
@app.local_entrypoint()
def main(n_time: int = 30000, e_time: int = 10, skip_validate: bool = False):
    sys.path.insert(0, HERE)
    sys.path.insert(0, REF_DIR)
    from c4gpu import random_wedge_mesh
    import dc_harmonics as DH
    x0, lmax, r0 = np.array([0.0, 0.0, 0.18]), 6, 1.0e-3

    if not skip_validate:
        from test_c4gpu import make_case, reference, relmax
        tris, lab, drive = make_case(1500)
        F = np.stack([DH.moment_vectors_rotated(tris, x0, lmax, r0, q, 2)
                      for q in range(4)])
        areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                              tris[:, 2] - tris[:, 0]), axis=1)
        ok = True
        for infinity in ('zero', 'neutral'):
            _, _, sig_ref, c_ref = reference(tris, lab, drive, infinity)
            C_ref = sum(F[q] @ sig_ref[:, q, :] for q in range(4))
            res = unpack_npz(solve_moments.remote(make_payload(
                tris, drive, x0, lmax, r0, infinity, 4.0, True, 2, True, lab)))
            sig = res['sigma_area'] / areas[:, None, None]
            e_sig, e_C = relmax(sig, sig_ref), relmax(res['C'], C_ref)
            e_c = (float(np.abs(res['c_inf'] - c_ref).max() / np.abs(c_ref).max())
                   if infinity == 'neutral' else float(np.abs(res['c_inf']).max()))
            print(f'[remote H100 validate, N=1500, {infinity:7s}] sigma rel '
                  f'{e_sig:.2e} | moments rel {e_C:.2e} | c_inf rel {e_c:.2e} '
                  f'| t_total {res["t_total"]:.2f} s')
            ok &= (e_sig < 1e-10) and (e_C < 1e-10) and (e_c < 1e-10)
        print('REMOTE VALIDATION', 'PASS' if ok else 'FAIL')

    # ---- timing run: synthetic ~10 um triangles in a 0.5 mm wedge ----
    tris, lab = random_wedge_mesh(int(n_time), seed=3, size=0.010,
                                  xlo=0.02, xhi=0.5, zhi=0.3, nlab=8)
    rng = np.random.default_rng(0)
    drive = np.zeros((len(tris), 4, int(e_time)))
    for e in range(int(e_time)):
        drive[lab == (e % 8), e % 4, e] = 1.0
    payload = make_payload(tris, drive, x0, lmax, r0, 'neutral', 4.0)
    print(f'payload {len(payload) / 2**20:.1f} MiB, N={len(tris)}, E={e_time}')
    t0 = time.time()
    res = unpack_npz(solve_moments.remote(payload))
    wall = time.time() - t0
    print(f'[remote H100 timing] N={res["N"]}  near pairs {res["near_pairs"]}  '
          f'near-list (CPU) {res["t_near"]:.1f} s | assemble {res["t_assemble"]:.2f} s '
          f'| factor {res["t_factor"]:.2f} s | solve {res["t_solve"]:.2f} s '
          f'| remote total {res["t_total"]:.1f} s | wall incl. transfer {wall:.1f} s '
          f'| peak GPU {res["peak_gpu_bytes"] / 2**30:.2f} GiB '
          f'(sector matrices alone {4 * res["N"] ** 2 * 8 / 2**30:.2f} GiB)')
    print('c_inf', res['c_inf'])
    print('C[:4, :3]', res['C'][:4, :3])
