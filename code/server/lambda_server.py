"""lambda_server.py -- Lambda (A100) replacement for the Modal function codesign-anh::solve_joint: the same payload/result bytes
over a local HTTP endpoint (bind 127.0.0.1; reach it through an ssh tunnel).  Run on the instance from the server folder:
    /home/ubuntu/claude_venv/bin/python lambda_server.py --port 8765
The request body is the npz payload; the response body is the npz result (or HTTP 500 with the traceback)."""
import io, json, os, sys, time, gc, argparse, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ['IONTRAPS_DC_DIR'] = HERE
import torch
DEVICE = 'cuda'
from co_adjoint import joint_adjoint


def pack(**arrays) -> bytes:
    bio = io.BytesIO(); np.savez(bio, **arrays); return bio.getvalue()


def solve_joint(payload: bytes) -> bytes:
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        p = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    gc.collect()
    N = int(p['tris'].shape[0]); sectors = str(p.get('sectors', 'all'))
    need = (1 if sectors == 'k2' else 4) * N * N * 8
    if DEVICE == 'cuda':
        torch.cuda.empty_cache(); free, _ = torch.cuda.mem_get_info()
        if need > 0.95 * free:
            raise MemoryError(f'N={N}: need {need/2**30:.1f} GiB, only {free/2**30:.1f} GiB free')
        max_bytes = float(min(4.0e9, max(2.56e8, 0.5 * (free - need) - 1.0e9)))
    else:
        free = 150 * 2 ** 30; max_bytes = 4.0e9
    spec = json.loads(str(p['obj_spec']))
    t0 = time.time()
    res = joint_adjoint(p['tris'], p['drive'], spec, Phi=p.get('Phi'), mov_idx=p.get('mov_idx'), sel_idx=p.get('sel_idx'), sectors=sectors,
                        infinity=str(p.get('infinity', 'neutral')), x0=p['x0'], lmax=int(p['lmax']), r0=float(p['r0']), near_kfac=float(p['near_kfac']),
                        device=DEVICE, max_bytes=max_bytes, verbose=1, want_grad=bool(int(p.get('want_grad', 1))))
    out = {}
    for k, v in res.items():
        if k == 'values':
            out['values'] = json.dumps({kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()})
        elif k == 'obj_names':
            out['obj_names'] = np.array(v)
        else:
            out[k] = np.asarray(v)
    out['t_wall'] = time.time() - t0
    out['peak_gpu_gb'] = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == 'cuda' else 0.0
    print(f'[lambda_server] N={N} sectors={sectors} grad={p.get("want_grad", 1)} : {out["t_wall"]:.1f} s, peak GPU {out["peak_gpu_gb"]:.1f} GB, need {need/2**30:.1f} GiB of {free/2**30:.1f} free', flush=True)
    gc.collect()
    if DEVICE == 'cuda': torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return pack(**out)


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0)); body = self.rfile.read(n)
        try:
            out = solve_joint(body); code = 200
        except Exception:
            out = traceback.format_exc().encode(); code = 500
            print(out.decode(), flush=True)
        self.send_response(code); self.send_header('Content-Length', str(len(out))); self.end_headers(); self.wfile.write(out)

    def do_GET(self):
        msg = b'lambda_server alive\n'; self.send_response(200); self.send_header('Content-Length', str(len(msg))); self.end_headers(); self.wfile.write(msg)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8765); ap.add_argument('--device', default='cuda'); a = ap.parse_args()
    DEVICE = a.device
    if DEVICE == 'cpu': torch.set_num_threads(28)
    print(f'[lambda_server] torch {torch.__version__} device {DEVICE}; serving on 127.0.0.1:{a.port}', flush=True)
    HTTPServer(('127.0.0.1', a.port), H).serve_forever()
