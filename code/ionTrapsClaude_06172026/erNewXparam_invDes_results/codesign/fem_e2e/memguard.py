"""memguard.py -- memory safety for the FEM campaign (user rule: at least 30 GB must stay available on this shared machine).

Two independent layers for every heavy child process we start (COMSOL server, TetGen):
  1. a hard cgroup cap: the child runs in its own systemd user scope with MemoryMax = (MemAvailable at launch - reserve
     - margin) and MemorySwapMax = 0, so a spike inside the child is killed by the kernel inside that scope only;
  2. a watchdog thread polling /proc/meminfo every POLL s: if the system's MemAvailable drops below reserve + margin
     (other users' jobs grow too), the child is killed by its PID (never by a name pattern).
Peak tracking: the watchdog records the system's minimum MemAvailable and the child's peak RSS (whole process tree), so a
mesh-density ramp can read the true peaks.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time

RESERVE_GB = 30.0          # the user's rule
MARGIN_GB = 2.0            # trip a little early (a 0.25 s poll can miss the last ~1 GB of a fast spike)
POLL = 0.25


def meminfo():
    d = {}
    with open('/proc/meminfo') as f:
        for line in f:
            k, v = line.split(':', 1)
            d[k] = float(v.split()[0]) / 1024 ** 2          # GB
    return d


def available_gb():
    return meminfo()['MemAvailable']


def tree_rss_gb(pid):
    """RSS of pid and all its descendants (GB)."""
    try:
        import psutil
        p = psutil.Process(pid)
        tot = p.memory_info().rss
        for c in p.children(recursive=True):
            try:
                tot += c.memory_info().rss
            except Exception:
                pass
        return tot / 1024 ** 3
    except Exception:
        return 0.0


def cap_for_launch(reserve=RESERVE_GB, margin=MARGIN_GB, max_cap=None):
    cap = available_gb() - reserve - margin
    if max_cap is not None:
        cap = min(cap, max_cap)
    return cap


def scoped(cmd, cap_gb, unit=None):
    """the command wrapped in a transient systemd user scope with a hard memory cap."""
    unit = unit or f'fem-{os.getpid()}-{int(time.time() * 1000) % 10 ** 9}'
    return ['systemd-run', '--user', '--scope', '--quiet', f'--unit={unit}', '-p', f'MemoryMax={max(cap_gb, 1.0):.1f}G',
            '-p', 'MemorySwapMax=0'] + list(cmd), unit


class Watchdog:
    """kills `pid` (and its process group) when the system's MemAvailable < reserve + margin; records peaks."""

    def __init__(self, pid, reserve=RESERVE_GB, margin=MARGIN_GB, poll=POLL, log=None, name='child'):
        self.pid, self.reserve, self.margin, self.poll, self.log, self.name = pid, reserve, margin, poll, log, name
        self.min_avail = available_gb()
        self.peak_rss = 0.0
        self.tripped = False
        self.trace = []
        self.stop_ = False
        self.t0 = time.time()
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        k = 0
        while not self.stop_:
            try:
                a = available_gb()
            except Exception:
                a = 1e9
            self.min_avail = min(self.min_avail, a)
            if k % 4 == 0:
                r = tree_rss_gb(self.pid)
                self.peak_rss = max(self.peak_rss, r)
                self.trace.append((round(time.time() - self.t0, 2), round(a, 2), round(r, 2)))
            k += 1
            if a < self.reserve + self.margin and not self.tripped:
                self.tripped = True
                msg = (f'MEMORY GUARD: system MemAvailable {a:.1f} GB < {self.reserve + self.margin:.0f} GB -> killing '
                       f'{self.name} pid {self.pid}')
                if self.log:
                    self.log(msg)
                else:
                    print(msg, flush=True)
                kill_tree(self.pid)
            time.sleep(self.poll)

    def stop(self):
        self.stop_ = True
        self.th.join(timeout=2)
        return dict(min_avail_gb=self.min_avail, peak_rss_gb=self.peak_rss, tripped=self.tripped)


def kill_tree(pid):
    """SIGKILL pid and its descendants (by PID only)."""
    try:
        import psutil
        p = psutil.Process(pid)
        kids = p.children(recursive=True)
        for c in kids:
            try:
                c.kill()
            except Exception:
                pass
        p.kill()
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def wait_for_memory(need_gb, reserve=RESERVE_GB, margin=MARGIN_GB, poll=30.0, max_wait=None, log=None):
    """block until MemAvailable >= need + reserve + margin (other users' jobs may hold memory for a while)."""
    t0 = time.time()
    said = False
    while True:
        a = available_gb()
        if a >= need_gb + reserve + margin:
            return a
        if not said and log:
            log(f'waiting for memory: available {a:.1f} GB, need {need_gb:.1f} + {reserve + margin:.0f} GB reserve')
            said = True
        if max_wait is not None and time.time() - t0 > max_wait:
            raise TimeoutError(f'memory not available after {max_wait:.0f} s (available {a:.1f} GB)')
        time.sleep(poll)


def run_guarded(cmd, need_gb=None, max_cap=None, log=None, name='child', timeout=None, **popen_kw):
    """run a command under both layers; returns (CompletedProcess-like dict, guard stats)."""
    if need_gb is not None:
        wait_for_memory(need_gb, log=log)
    cap = cap_for_launch(max_cap=max_cap)
    full, unit = scoped(cmd, cap)
    p = subprocess.Popen(full, **popen_kw)
    wd = Watchdog(p.pid, log=log, name=name)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(p.pid)
        out, err = p.communicate()
    st = wd.stop()
    st.update(cap_gb=cap, returncode=p.returncode)
    return dict(returncode=p.returncode, stdout=out, stderr=err), st


# ------------------------------------------------------------------ systemd scopes (whole process trees under one cgroup)
CG_BASE = '/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice'


def scope_dir(unit):
    return os.path.join(CG_BASE, unit + '.scope')


def scope_mem_gb(unit, key='memory.current'):
    try:
        return float(open(os.path.join(scope_dir(unit), key)).read().split()[0]) / 1024 ** 3
    except Exception:
        return 0.0


def scope_pids(unit):
    try:
        return [int(x) for x in open(os.path.join(scope_dir(unit), 'cgroup.procs')).read().split()]
    except Exception:
        return []


def scope_set_cap(unit, cap_gb):
    subprocess.run(['systemctl', '--user', 'set-property', '--runtime', unit + '.scope', f'MemoryMax={max(cap_gb, 1.0):.1f}G'],
                   capture_output=True)


def scope_kill(unit):
    subprocess.run(['systemctl', '--user', 'kill', '--signal=SIGKILL', unit + '.scope'], capture_output=True)
    subprocess.run(['systemctl', '--user', 'stop', unit + '.scope'], capture_output=True)


class ScopeWatchdog(Watchdog):
    """Watchdog on a whole systemd scope: peak = the scope's cgroup memory; trip -> SIGKILL every process of the scope."""

    def __init__(self, unit, **kw):
        self.unit = unit
        super().__init__(pid=-1, **kw)

    def run(self):
        k = 0
        while not self.stop_:
            try:
                a = available_gb()
            except Exception:
                a = 1e9
            self.min_avail = min(self.min_avail, a)
            r = scope_mem_gb(self.unit)
            self.peak_rss = max(self.peak_rss, r)
            if k % 4 == 0:
                self.trace.append((round(time.time() - self.t0, 2), round(a, 2), round(r, 2)))
            k += 1
            if a < self.reserve + self.margin and not self.tripped:
                self.tripped = True
                msg = (f'MEMORY GUARD: system MemAvailable {a:.1f} GB < {self.reserve + self.margin:.0f} GB -> killing scope '
                       f'{self.unit} ({self.name}, {r:.1f} GB)')
                (self.log or print)(msg)
                scope_kill(self.unit)
            time.sleep(self.poll)


def start_process_guard(log=print, reserve=RESERVE_GB, margin=1.0, code=3):
    """this Python process: if the system's MemAvailable drops below reserve + margin, kill this process's COMSOL scopes and
    exit with `code` (used by the campaign driver, the density ramp and the certification)."""
    import glob

    def loop():
        while True:
            a = available_gb()
            if a < reserve + margin:
                log(f'[guard] SYSTEM MemAvailable {a:.1f} GB < {reserve + margin:.0f} GB: stopping COMSOL scopes and exiting (code {code})')
                for d in glob.glob(os.path.join(CG_BASE, f'fem-comsol-{os.getpid()}-*.scope')):
                    scope_kill(os.path.basename(d)[:-len('.scope')])
                os._exit(code)
            time.sleep(0.25)
    threading.Thread(target=loop, daemon=True).start()
