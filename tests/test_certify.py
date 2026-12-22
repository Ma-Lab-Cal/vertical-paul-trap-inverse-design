"""test_certify.py -- redo the fine-mesh evaluation of a design's iteration 199 and compare with the stored one.

The evaluation (codesign/e2e/kerr/e2e23s_certify.py, with the wrappers the stored evaluation used) does four things:
  1. it closes the printable geometry (written to closed_it199.wkt.json);
  2. it builds the fine BEM mesh;
  3. it solves that mesh on the BEM server (closed_it199.npz);
  4. it searches the axial curvature a2 and the pulse duration T for the lowest gate infidelity r in each environment (k12 = 12 K,
     rt = room temperature), writing certify10_it199.json.
It writes into the run folder, so the run is first copied to runs/TEST_CERT_<design>, without its stored closure and evaluations; the
copy and the output are moved to tests/out/certify/<design>/ at the end.

Two modes:
  full (default)  steps 1-4 against a BEM server.  The comparison with the stored certify10_it199.json covers the ion height and r, a2
                  and T at every point (best@k12, best@rt, iterate@k12, iterate@rt).  The server needs >= 48 GB of memory, because
                  the fine mesh (N ~ 36,000 panels) makes a 41 GB dense matrix; it is given by E2E3_CERT_URL or CODESIGN_LAMBDA_URL
                  (default http://127.0.0.1:8765/).  The evaluation itself needs ~20 GB of RAM.  About an hour with a GPU server.
  --mesh-only     steps 1-2 only: a stand-in server records the mesh sent for the solve and refuses it, and the evaluation is
                  stopped there.  The closure must be identical to the stored closed_it199.wkt.json, and the mesh identical to
                  'tris' in the stored closed_it199.npz.  Step 3's output (the stored C, Q) is what tests/test_budgets.py re-evaluates.
                  No server needed; a few minutes.
usage: python3 tests/test_certify.py [E2E23B2|E2E23R] [--mesh-only]"""
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                         # noqa: E402

SETUP = {'E2E23B2': dict(env='k12', others='rt', cert='cert_global', wrappers=['with_tipmargin40.py']),
         'E2E23R': dict(env='rt', others='k12', cert='cert_it199', wrappers=['with_tipmargin40.py', 'with_crumb40.py'])}
IT = 199
TOL = 1e-3


class _StandIn(http.server.BaseHTTPRequestHandler):
    """answers 'alive'; stores the payload of a solve request and refuses it (--mesh-only)."""

    def do_GET(self):
        msg = b'lambda_server alive (mesh-only test stand-in)\n'
        self.send_response(200)
        self.send_header('Content-Length', str(len(msg)))
        self.end_headers()
        self.wfile.write(msg)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        k = len([f for f in os.listdir(self.server.dump) if f.startswith('payload_')])
        with open(os.path.join(self.server.dump, f'payload_{k}.npz'), 'wb') as fh:
            fh.write(body)
        msg = b'mesh-only test: no BEM solve'
        self.send_response(503)
        self.send_header('Content-Length', str(len(msg)))
        self.end_headers()
        self.wfile.write(msg)

    def log_message(self, *a):
        pass


def compare_full(new_fn, ref_fn):
    new, ref = json.load(open(new_fn)), json.load(open(ref_fn))
    bad = []
    d = C.rel(new['z_ion_um'], ref['z_ion_um'])
    print(f'  ion height {new["z_ion_um"]:.6g} um (stored {ref["z_ion_um"]:.6g}), relative difference {d:.1e}')
    if d > TOL:
        bad.append('z_ion_um')
    for lab, p in ref['points'].items():
        q = new['points'].get(lab)
        if q is None:
            bad.append(lab)
            print(f'  {lab}: missing')
            continue
        d = max(C.rel(q[k], p[k]) for k in ('r_lin', 'a2', 'T_us'))
        print(f'  {lab}: r {q["r_lin"]:.6e} (stored {p["r_lin"]:.6e}), a2 {q["a2"]:.6g} ({p["a2"]:.6g}), T {q["T_us"]:.4f} us '
              f'({p["T_us"]:.4f}); largest relative difference {d:.1e}')
        if d > TOL:
            bad.append(lab)
    return bad


def compare_mesh(dump, run_copy, src):
    bad = []
    wn, wr = os.path.join(run_copy, f'closed_it{IT}.wkt.json'), os.path.join(src, f'closed_it{IT}.wkt.json')
    same = os.path.exists(wn) and json.load(open(wn)) == json.load(open(wr))
    print(f'  closure (closed_it{IT}.wkt.json): {"identical" if same else "DIFFERS or missing"}')
    if not same:
        bad.append('closure')
    pl = os.path.join(dump, 'payload_0.npz')
    ref = np.load(os.path.join(src, f'closed_it{IT}.npz'))['tris']
    if not os.path.exists(pl):
        print('  no solve request was made')
        return bad + ['mesh']
    with np.load(pl, allow_pickle=False) as z:
        tris = np.asarray(z['tris'], float)
    if tris.shape == ref.shape and np.array_equal(tris, ref):
        print(f'  fine BEM mesh: N = {len(tris)} panels, identical to the stored mesh')
    else:
        d = float(np.abs(tris - ref).max()) if tris.shape == ref.shape else float('nan')
        print(f'  fine BEM mesh: N = {len(tris)} (stored {len(ref)}), largest coordinate difference {d:.3g}')
        bad.append('mesh')
    return bad


def main():
    C.check_paths()
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    mesh_only = '--mesh-only' in sys.argv
    design = args[0] if args else 'E2E23B2'
    s = SETUP[design]
    tag = f'TEST_CERT_{design}'
    src, run_dir, link = os.path.join(C.RUNS, design), os.path.join(C.RUNS, tag), os.path.join(C.RUNS_ANH, tag)
    out = os.path.join(C.OUT, 'certify', design)
    if os.path.islink(link):
        os.remove(link)
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, 'scratch'))
    if mesh_only:
        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _StandIn)
        srv.dump = out
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{srv.server_address[1]}/'
    else:
        os.environ.setdefault('E2E3_CERT_URL', os.environ.get('CODESIGN_LAMBDA_URL', 'http://127.0.0.1:8765/'))
        url = C.server_url('E2E3_CERT_URL')
    shutil.copytree(src, run_dir, symlinks=True,
                    ignore=shutil.ignore_patterns(f'closed_it{IT}*', 'cert_*', 'checkpoint.pkl', 'C_it*.npy', 'scratch'))
    shutil.copy2(os.path.join(src, f'C_it{IT}.npy'), run_dir)
    os.symlink(os.path.relpath(run_dir, C.RUNS_ANH), link)
    K = C.K
    cmd = [sys.executable] + [os.path.join(K, 'drc40', w) for w in s['wrappers']] + [
        os.path.join(K, 'e2e23s_certify.py'), tag, str(IT), '--env', s['env'], '--others', s['others'], '--a2T-global', '--out', out]
    env = dict(os.environ, DRC40_TIP_UM2='25', E2E3_CERT_URL=url, E2E_SCRATCH=os.path.join(out, 'scratch'),
               MESHER_TINY_LOG=os.path.join(out, 'tiny_pieces.tsv'), RICH_MESH_MEM_GB='12', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    C.log(f'fine-mesh evaluation of {design} it {IT} as {tag} ({"mesh only" if mesh_only else "BEM server " + url}); '
          f'log tests/out/certify/{design}/certify.log')
    with open(os.path.join(out, 'certify.log'), 'w') as fh:
        p = subprocess.Popen(cmd, cwd=C.SUR, env=env, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if mesh_only and os.path.exists(os.path.join(out, 'payload_0.npz')):
                time.sleep(2)
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                break
            time.sleep(5)
        rc = p.wait()
    if os.path.islink(link):
        os.remove(link)
    copy = os.path.join(out, tag)
    shutil.move(run_dir, copy)
    if mesh_only:
        bad = compare_mesh(out, copy, src)
    else:
        fn = os.path.join(out, f'certify10_it{IT}.json')
        if rc or not os.path.exists(fn):
            sys.exit(f'the evaluation failed (exit {rc}); see tests/out/certify/{design}/certify.log')
        bad = compare_full(fn, os.path.join(src, s['cert'], f'certify10_it{IT}.json'))
    print('PASS' if not bad else f'FAIL: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
