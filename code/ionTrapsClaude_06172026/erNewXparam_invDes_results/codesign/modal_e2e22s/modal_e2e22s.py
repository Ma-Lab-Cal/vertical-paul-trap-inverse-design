"""modal_e2e22s.py (2026-11-06) -- the E2E22S (12 K) / E2E22SR (RT) drc40 tuning of the E2E22 / E2E22R designs of record from it 199
(user 11/06: "Add some more tuning steps on the E2E22 and E2E22R designs to just get rid of the unsupported segments, starting from
it199" ... "Do the tuning on two concurrent B200s, I also want that done fast").  One container per campaign, each with its own B200
and its own BEM server (srv_locked_lambda.py = the Lambda server wrapper the E2E22 campaigns ran on; lambda_server / co_adjoint /
ionTrapsDC code md5-identical to the Lambda server folder), the driver run_e2e23.sh <tag> <iters> resume (e2e23_driver.py: E2E22
objective + the LLNL 40-um support rule in the loop) on the derived run folder (drc40/make_tune_run.py: copy of the campaign at it 199),
restarts <= 3 from the checkpoint, Volume commits every COMMIT_S.  Image: as modal_e2e20.py (driver python 3.12 with the workstation
package versions); the server venv carries torch 2.7.0 built for CUDA 12.8 (B200 = sm_100 needs cu128), numpy 1.26.4, scipy 1.13.1
as the Lambda server venv.  Run folders on Volume 'e2e22s-runs' (/vol/runs/<tag>), uploaded before the launch.
Probe:   modal run modal_e2e22s.py --probe-only
Launch:  modal run --detach modal_e2e22s.py --tags E2E22S:12K,E2E22SR:RT --iters 260
Fetch:   modal volume get e2e22s-runs runs/<tag> <local dir>"""
import os
import subprocess
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
R = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results'
X = R + '/e2e_fidelity/E2E20_2026-10-27'
SRV = ['codesign/modal_anh/lambda_server.py', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich/adjoint.py', '/home/openam/Desktop/Nate/ionTrapsDC/invdes_rich/c4gpu.py',
       '/home/openam/Desktop/Nate/ionTrapsDC/dc_bem_engine.py', '/home/openam/Desktop/Nate/ionTrapsDC/dc_bias_opt.py', '/home/openam/Desktop/Nate/ionTrapsDC/dc_harmonics.py',
       'codesign/pkg/anh_objective.py', 'codesign/pkg/co_adjoint.py', 'codesign/pkg/co_objective.py', 'codesign/pkg/fp_objective.py', 'codesign/pkg/fp_tensors.npz']
GPU = os.environ.get('E2E22S_GPU', 'B200')
PORT = 8767
COMMIT_S = 120

image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('procps', 'time', 'curl')
         .pip_install('numpy==1.26.4', 'scipy==1.17.1', 'shapely==2.1.2', 'matplotlib==3.10.9', 'pillow', 'triangle==20250106', 'osqp==1.1.3', 'mph==1.3.1')
         .pip_install('torch==2.11.0', index_url='https://download.pytorch.org/whl/cpu')
         .run_commands('python3 -m venv /opt/srv', '/opt/srv/bin/pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1',
                       '/opt/srv/bin/pip install --no-cache-dir torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128'))
for p in SRV:
    src = p if p.startswith('/') else os.path.join(R, p)
    image = image.add_local_file(src, '/root/server/' + os.path.basename(p), copy=True)
image = (image.add_local_file(os.path.join(HERE, 'srv_locked_lambda.py'), '/root/server/srv_locked_lambda.py', copy=True)
         .add_local_file(os.path.join(HERE, 'bundle.tar.gz'), '/root/bundle.tar.gz', copy=True)
         .run_commands('tar -xzf /root/bundle.tar.gz -C / && rm /root/bundle.tar.gz',
                       f'mkdir -p {R}/codesign/runs_anh {R}/e2e_fidelity/runs'))
vol = modal.Volume.from_name('e2e22s-runs', create_if_missing=True)
app = modal.App('e2e22s-tuning', image=image)


def _alive(port):
    import urllib.request
    try:
        return b'alive' in urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=5).read()
    except Exception:
        return False


def _server(tag):
    log = open(f'/vol/runs/server_{tag}.log', 'a')
    p = subprocess.Popen(['/opt/srv/bin/python', '/root/server/srv_locked_lambda.py', '--port', str(PORT)], stdout=log, stderr=subprocess.STDOUT,
                         cwd='/root/server', env=dict(os.environ, IONTRAPS_DC_DIR='/root/server'))
    t0 = time.time()
    while time.time() - t0 < 600 and not _alive(PORT):
        time.sleep(3)
    if not _alive(PORT):
        raise RuntimeError(f'BEM server for {tag} did not come up')
    return p


@app.function(gpu=GPU, cpu=16, memory=128 * 1024, timeout=24 * 3600, volumes={'/vol': vol}, max_containers=2)
def campaign(tag: str, envn: str, iters: int, foot_margin: str = '1.0', restarts: int = 3):
    vdir = f'/vol/runs/{tag}'
    if not os.path.exists(f'{vdir}/checkpoint.pkl'):
        raise RuntimeError(f'{vdir}/checkpoint.pkl missing: upload the derived run folder first')
    for link in (f'{R}/e2e_fidelity/runs/{tag}', f'{R}/codesign/runs_anh/{tag}'):
        if not os.path.lexists(link):
            os.symlink(vdir, link)
    srv = _server(tag)

    def start():
        e = dict(os.environ, ENVN=envn, CFG=f'{vdir}/v6_config.json', CODESIGN_LAMBDA_URL=f'http://127.0.0.1:{PORT}/', GUARD='0',
                 PY='python3', OMP_NUM_THREADS='8', MEM_LIMIT_GB='100', DRC40_FOOT_MARGIN_UM=foot_margin)
        return subprocess.Popen(['bash', f'{X}/scripts/run_e2e23.sh', tag, str(iters), 'resume'], env=e)
    p, n, last = start(), 0, time.time()
    while True:
        time.sleep(20)
        if p.poll() is not None:
            rc = p.returncode
            if rc != 0 and n < restarts:
                n += 1
                print(f'[{tag}] driver exit {rc}: resume {n}/{restarts}', flush=True)
                vol.commit()
                if not _alive(PORT):
                    srv.terminate()
                    srv = _server(tag)
                time.sleep(30)
                p = start()
            else:
                print(f'[{tag}] done (exit {rc})', flush=True)
                break
        if srv.poll() is not None:
            print(f'[server {tag}] died (exit {srv.returncode}): restarting', flush=True)
            srv = _server(tag)
        if time.time() - last > COMMIT_S:
            vol.commit()
            last = time.time()
    vol.commit()
    srv.terminate()
    return {tag: rc}


@app.function(gpu=GPU, cpu=4, memory=16 * 1024, timeout=1800)
def probe() -> str:
    """image check: the GPU, both python environments, a CUDA LU on the server torch (sm_100 kernels), the server import, the driver import."""
    out = subprocess.run(['bash', '-lc', 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; '
                          '/opt/srv/bin/python -c "import torch, time; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0)); '
                          'A = torch.randn(20000, 20000, dtype=torch.float64, device=\'cuda\'); torch.cuda.synchronize(); t = time.time(); '
                          'LU = torch.linalg.lu_factor(A); torch.cuda.synchronize(); print(\'fp64 LU N=20000:\', round(time.time() - t, 2), \'s\')"; '
                          'python3 -c "import torch, scipy, numpy, shapely, triangle, osqp; print(torch.__version__, scipy.__version__, numpy.__version__, shapely.__version__)"; '
                          'cd /root/server && /opt/srv/bin/python -c "import srv_locked_lambda; print(\'server import ok\')"; '
                          f'cd /home/openam/Desktop/Nate/ionTrapsSurrogate && python3 -c "import sys; sys.path.insert(0, \'{R}/codesign/e2e/kerr\'); '
                          f'sys.path.insert(0, \'{R}/codesign/e2e/kerr/drc40\'); import e2e23_driver, rows40, objective_e2e22 as O; print(\'driver import ok\', O.VERSION)"; nproc; free -g'],
                         capture_output=True, text=True)
    return out.stdout + out.stderr


@app.local_entrypoint()
def main(tags: str = 'E2E22S:12K,E2E22SR:RT', iters: int = 260, foot_margin: str = '1.0', probe_only: bool = False):
    if probe_only:
        print(probe.remote())
        return
    for tv in tags.split(','):
        tag, envn = tv.split(':')
        c = campaign.spawn(tag, envn, iters, foot_margin)
        print(f'campaign {tag} ({envn}, {GPU}, iters {iters}): function call {c.object_id}', flush=True)
