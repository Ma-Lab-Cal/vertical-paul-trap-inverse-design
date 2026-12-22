"""srv_locked_lambda.py -- srv_locked.py (codesign/modal_e2e20) for two campaign servers on the Lambda A100-40GB (user 10/27: "The lambda
instance should be used preferentially over the modal instances").  Same solve (lambda_server.solve_joint -> co_adjoint.joint_adjoint,
unchanged, imported) under the same host-wide GPU lock, with two admission fixes that only matter when two servers share 40 GB:
  * a chain call (obj_spec use_cache: reuses this process's cached forward factors, ~1 GB extra) is not refused for lacking the full
    4 N^2 x 8 B that a new factorisation needs -- lambda_server's check assumes every call factorises; for chain calls it is told that
    the factors already exist (free + need), so its chunk budget max_bytes becomes min(4e9, 0.5 free - 1e9);
  * a caching forward (obj_spec cache, no use_cache) frees this process's previous cached state BEFORE allocating instead of after
    (co_adjoint replaces it at the end of such a forward anyway), so a state left by a failed evaluation never doubles the footprint.
Physics and results are unchanged apart from the chunk size of the chain call's geometry pass (summation order only).
Usage (Lambda, server folder): /home/ubuntu/claude_venv/bin/python srv_locked_lambda.py --port 8767"""
import argparse, fcntl, gc, io, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                               # noqa: E402
import lambda_server as LS                                       # noqa: E402
import co_adjoint as CA                                          # noqa: E402
from http.server import HTTPServer                               # noqa: E402
import torch                                                     # noqa: E402
_solve = LS.solve_joint
_mem_get_info = torch.cuda.mem_get_info


def _spec_and_need(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        spec = json.loads(str(z['obj_spec']))
        N = int(z['tris'].shape[0]); sectors = str(z['sectors']) if 'sectors' in z.files else 'all'
    return spec, (1 if sectors == 'k2' else 4) * N * N * 8


def solve_locked(payload):
    spec, need = _spec_and_need(payload)
    chain = bool(spec.get('use_cache', False))
    with open('/tmp/gpu_solve.lock', 'w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            if spec.get('cache', False) and not chain:
                CA.cache_clear(); gc.collect(); torch.cuda.empty_cache()
            if chain:
                torch.cuda.mem_get_info = lambda *a: (lambda f, t: (min(f + need, t), t))(*_mem_get_info(*a))
            return _solve(payload)
        finally:
            torch.cuda.mem_get_info = _mem_get_info
            fcntl.flock(fh, fcntl.LOCK_UN)


LS.solve_joint = solve_locked                                    # H.do_POST looks the name up in the module at call time
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8767); a = ap.parse_args()
    LS.DEVICE = 'cuda'
    print(f'[srv_locked_lambda] torch {torch.__version__} cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}; '
          f'serving on 127.0.0.1:{a.port} (GPU lock /tmp/gpu_solve.lock; chain-call admission and early stale-cache release)', flush=True)
    HTTPServer(('127.0.0.1', a.port), LS.H).serve_forever()
