"""common.py -- paths and helpers shared by the tests (run each test with python3 from any folder)."""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(ROOT, 'code')
IC = os.path.join(CODE, 'ionTrapsClaude_06172026')
R = os.path.join(IC, 'erNewXparam_invDes_results')
E2E = os.path.join(R, 'e2e_fidelity')
RUNS = os.path.join(E2E, 'runs')
RUNS_ANH = os.path.join(R, 'codesign', 'runs_anh')
X = os.path.join(E2E, 'E2E20_2026-10-27')
K = os.path.join(R, 'codesign', 'e2e', 'kerr')
PF22 = os.path.join(IC, 'scripts', 'paper_figs_e2e22')
SUR = os.path.join(CODE, 'ionTrapsSurrogate')
REF = os.path.join(ROOT, 'reference')
OUT = os.path.join(HERE, 'out')


def check_paths():
    """the code names its folders by absolute path: setup_paths.py must have pointed them at this checkout."""
    st = os.path.join(CODE, '.paths_state.json')
    if not (os.path.exists(st) and json.load(open(st))['prefix'] == CODE):
        sys.exit('run "python3 setup_paths.py" in the repository root first')


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def run(cmd, cwd, logfile, env=None, timeout=None):
    """run cmd (list) in cwd with os.environ + env, output to logfile; returns the exit code."""
    e = dict(os.environ, **(env or {}))
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    with open(logfile, 'w') as fh:
        p = subprocess.run(cmd, cwd=cwd, env=e, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode


def server_url(var='CODESIGN_LAMBDA_URL'):
    """the BEM server (code/server/lambda_server.py or srv_locked_lambda.py) the test talks to; exits if it does not answer."""
    url = os.environ.get(var, 'http://127.0.0.1:8765/')
    url = url if url.endswith('/') else url + '/'
    try:
        ok = b'alive' in urllib.request.urlopen(url, timeout=10).read()
    except Exception:
        ok = False
    if not ok:
        sys.exit(f'no BEM server at {url}: start one (README, "BEM server") and set {var}')
    return url


def rel(a, b):
    a, b = float(a), float(b)
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b), 1e-300)
