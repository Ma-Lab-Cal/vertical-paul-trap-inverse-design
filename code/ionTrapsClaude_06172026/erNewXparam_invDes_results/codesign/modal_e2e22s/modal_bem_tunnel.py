"""modal_bem_tunnel.py (2026-11-06) -- one B200 BEM server per campaign on Modal, reachable from the workstation through a Modal tunnel,
for the E2E22S / E2E22SR tuning (user 11/06: "Do the tuning on two concurrent B200s, I also want that done fast").  The first launch ran
the whole campaign in the container (modal_e2e22s.py): the B200 cut the BEM calls (14.7 + 9.6 s -> 11 + 3.5 s per iteration) but the
container CPUs ran the driver's CPU work (DC rows, OSQP projection, re-meshing, the torch objective) about 2x slower than the workstation
(i9-14900KF): 360-480 s per iteration against ~200 s.  So the drivers run on the workstation and only the BEM solve runs on the B200:
same image and server as modal_e2e22s.py (srv_locked_lambda.py on lambda_server / co_adjoint, torch 2.7.0 cu128), port PORT exposed with
modal.forward; the tunnel URL is put in the modal.Dict 'e2e22s-tunnels' under the tag.  The server lives until the call is cancelled or
HOURS pass.
Launch:  modal run --detach modal_bem_tunnel.py --tags E2E22S,E2E22SR
URL:     python3 -c "import modal; print(modal.Dict.from_name('e2e22s-tunnels')['E2E22S'])\""""
import os
import subprocess
import time

import modal

from modal_e2e22s import GPU, PORT, image, _alive

image = image.add_local_python_source('modal_e2e22s')        # the container imports this module too
app = modal.App('e2e22s-bem-tunnels', image=image)
urls = modal.Dict.from_name('e2e22s-tunnels', create_if_missing=True)
HOURS = 20


SERVE = ("import sys; sys.path.insert(0, '/root/server'); import srv_locked_lambda as S; from http.server import HTTPServer; S.LS.DEVICE = 'cuda'; "
         "print('[srv_tunnel] srv_locked_lambda on 0.0.0.0:%d' % {port}, flush=True); HTTPServer(('0.0.0.0', {port}), S.LS.H).serve_forever()")


def _start():
    """srv_locked_lambda (imported: same solve + GPU lock + admission fixes) served on 0.0.0.0, which the Modal tunnel needs (its own
    __main__ binds 127.0.0.1)."""
    return subprocess.Popen(['/opt/srv/bin/python', '-c', SERVE.format(port=PORT)], cwd='/root/server', env=dict(os.environ, IONTRAPS_DC_DIR='/root/server'))


@app.function(gpu=GPU, cpu=4, memory=64 * 1024, timeout=24 * 3600, max_containers=2)
def serve(tag: str, hours: float = HOURS):
    p = _start()
    t0 = time.time()
    while time.time() - t0 < 600 and not _alive(PORT):
        time.sleep(3)
    if not _alive(PORT):
        raise RuntimeError(f'BEM server for {tag} did not come up')
    with modal.forward(PORT) as tunnel:
        urls[tag] = dict(url=tunnel.url, started=time.strftime('%Y-%m-%d %H:%M:%S'))
        print(f'[{tag}] BEM server on {GPU}: {tunnel.url}', flush=True)
        while time.time() - t0 < hours * 3600:
            if p.poll() is not None:
                print(f'[{tag}] server exited {p.returncode}: restarting', flush=True)
                p = _start()
            time.sleep(20)
    p.terminate()


@app.local_entrypoint()
def main(tags: str = 'E2E22S,E2E22SR', hours: float = HOURS):
    for tag in tags.split(','):
        try:
            urls.pop(tag)
        except KeyError:
            pass
        c = serve.spawn(tag, hours)
        print(f'BEM tunnel {tag} ({GPU}): function call {c.object_id}', flush=True)
