"""studies22.py -- the evaluation-layer verification studies of the E2E22 designs of record (2026-11-04, NCS manuscript update; fork A
of PLAN.md).  Analogues of the previous Supplementary studies (scripts/paper_figs_e2e: seed_oppoint, a2_scan, vnoise_study, noise_map,
inventory_designs, validation a06), evaluated with si22.py (= the E2E22 certifier's objective and inputs, validated against every
stored certificate point).

Designs: seed = closed CAD seed (geom_vs_tuning_fab/seed_z180.npz, ion height z 180 um; other heights: paper_figs_e2e/out/bem/
seed_z<z>_cert.npz, same mesh); E2E22 = 12 K design (it 199, certified closed geometry); E2E22R = room-temperature (RT) design (it 199).
Environments: k12 (heating anchor Gamma0 = 1e3 /s for one Yb+ at 0.97 MHz, radial occupation n_rad 0.3), rt (1e5 /s, n_rad 3).
Symbols: r = r_lin = sum of the channel infidelities; a2 = axial curvature (C2ref = 9.7095e-5 V/um^2, the seed's); T = MS-pulse duration;
tau = sin^2 ramp time; t_w = wrapper length; t_g = wrapper-MS gap; rho = Raman detuning ratio Delta / Delta0 (Delta0 = -15.3 THz at
376.6 nm; loop rule rho = min(5.672, cap / (1.05 s D)), 5.672 = 400 nm); z = ion height; Hx, Hz = shim heads (V/m); ZZ = zigzag margin.
Conventional protocol (the cited starting point): a2 = C2ref, T = 15.94085 us, tau = 1.5 us, t_w = 2 us, t_g = 0, rho = 1, z = 180 um.

Stages (each writes out/verify_eval/<stage>.json, resumable; SHARD=i/n splits the heavy ones):
  budgets   channel budgets + operating parameters: conventional seed, seed (loop detuning rule), certified seed / design points
  gaindec   gain decomposition: seed protocol co-optimised (z grid x coarse (a2, T), then autograd Adam over ln a2, ln T, ln tau, ln t_w,
            t_g) and the designs with the conventional protocol
  a2scan    r vs a2 with T re-optimised per a2 (grid + log-parabola refinement), feasibility flags
  sens      sensitivity to the assumed inputs (fixed (a2, T) and, for the large changes, local (a2, T) re-optimisation)
  envmap    Gamma0 x n_rad map of E2E22 / E2E22R at their best (a2, T) (+ conventional seed)
  pruned    the inputs removed by the E2E20 / E2E21R2 pruning restored at the certified design points
  grad      autograd vs central finite differences at the certified design points
  traces    per-iteration traces and timing of the two campaigns (metrics.csv, log.txt)
usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate): python3 studies22.py <stage> [...]"""
import copy
import csv
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import si22 as S                                                          # noqa: E402

OUT = S.OUT
C2 = S.C2REF
CONV = dict(a2=C2, T=15.94085e-6, tau=1.5e-6, t_w=2e-6, t_gap=0.0)
SEEDZ = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/scripts/paper_figs_e2e/out/bem/seed_z{}_cert.npz'
SHARD = tuple(int(x) for x in os.environ.get('SHARD', '0/1').split('/'))


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def rd(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def slim(v, D=None, f=None):
    """what is kept of one evaluation: r, channels, subterms, operating parameters."""
    keep = dict(r=float(v['r_lin']), ok=bool(v['ok']), channels=v['channels'],
                sub={k: float(v[k]) for k in S.PA.SUBTERMS if k in v and v[k] is not None},
                op=S.op_params(v, D, f))
    for k in ('nbar', 'Gamma', 'nbar_rad', 'f_rad_MHz'):
        if k in v:
            keep[k] = v[k]
    return keep


SEEDZ_B = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/scripts/paper_figs_e2e22/out/verify_bem/seed_z/seed_z{}_cert.npz'


def seed_file(z):
    for p in (SEEDZ.format(int(round(z))), SEEDZ_B.format(int(round(z)))):
        if os.path.exists(p):
            return p
    return None


def seed_at(z):
    """the seed design dict with the BEM solution at ion height z (um)."""
    D = S.load('seed')
    if int(round(z)) != 180:
        zf = np.load(seed_file(z))
        D = dict(D, C=np.asarray(zf['C'], float)[:81], Q=np.asarray(zf['Q'], float), z=float(zf['z_ion']), name=f'seed_z{int(round(z))}')
    return D


# ======================================================================================================================== budgets
def stage_budgets():
    fn = os.path.join(OUT, 'budgets.json')
    R = rd(fn, dict(doc='channel budgets + operating parameters (si22 = E2E22 certifier objective)', channel_labels=S.CH_LABEL,
                    channels=S.CHANNELS, points={}))
    seed = S.load('seed')
    jobs = []
    for env in ('k12', 'rt'):
        jobs.append((f'seed_conventional@{env}', seed, env, dict(CONV, rho=1.0),
                     'conventional starting point: a2 = C2ref, T 15.94 us, tau 1.5 us, t_w 2 us, t_g 0, rho = 1 (376.6 nm), z 180 um'))
        jobs.append((f'seed_conventional_looprho@{env}', seed, env, dict(CONV, rho='loop'),
                     'conventional protocol with the loop detuning rule (rho from the laser power) = the loop start (it -1)'))
    for name in os.environ.get('VPT_BUDGET_DESIGNS', 'seed E2E22 E2E22R E2E23B2 E2E23R').split():   # 12/16: + the printed E2E23 designs (release: list settable; the release ships seed, E2E23B2, E2E23R)
        D = seed if name == 'seed' else S.load(name)
        for lab, p in D['cert']['points'].items():
            if lab.startswith('iterate') and name == 'seed':
                continue
            env = lab.split('@')[1]
            jobs.append((f"{name}_{lab.replace('best', 'cert').replace('iterate', 'loopop')}", D, env,
                         dict(a2=p['a2'], T=p['T_us'] * 1e-6, tau=None, t_w=None, t_gap=None, rho='loop'),
                         'certified point: (a2, T) best in this environment (higher-resolution mesh)' if lab.startswith('best') else
                         "the campaign's own final (a2, T) on the certified mesh"))
    for key, D, env, pr, what in jobs:
        if key in R['points']:
            continue
        t0 = time.time()
        v = S.evaluate(D, env, pr['a2'], pr['T'], tau=pr['tau'], t_w=pr['t_w'], t_gap=pr['t_gap'], rho=pr['rho'])
        f = S.feas(D, pr['a2'], env)
        R['points'][key] = dict(design=D['name'], env=env, what=what, **slim(v, D, f), feasible=bool(f['ok'] and v['ok']))
        S.jdump(R, fn)
        log(f"budgets {key}: r {v['r_lin']:.4e} ({time.time() - t0:.0f} s)")
    log('budgets done')


# ======================================================================================================================== optimisers
def T_ok(T, tau):
    return T <= S.T_MAX * (1 + 1e-9) and T > 2.5 * tau


def adam_protocol(D, env, x0, iters=30, lr=0.04, log_tag='', overrides=None, free=('a2', 'T', 'tau', 't_w', 't_gap')):
    """Adam on the protocol scalars with autograd gradients from the objective's own backward pass (dJ_dlna2, dJ_dlnT, dJ_dlntau,
    dJ_dlntw, dJ_dtgap; one forward + one backward per step, no finite differences).  Variables ln a2, ln T, ln tau, ln t_w and t_g (us);
    bounds t_w 1-6 us, t_g 0-5 us, tau 0.5-10 us, T <= 100 us and T > 2.5 tau; a step to an infeasible a2 (heads / zigzag / C22) is
    halved in a2 until feasible.  rho follows the loop rule.  Returns the best feasible point and the history."""
    u = np.array([math.log(x0['a2']), math.log(x0['T']), math.log(x0['tau']), math.log(x0['t_w']), x0['t_gap'] * 1e6])
    mask = np.array([k in free for k in ('a2', 'T', 'tau', 't_w', 't_gap')], float)
    lrs = np.array([lr, lr, lr, lr, 0.25]) * mask
    m = np.zeros(5)
    s = np.zeros(5)
    b1, b2 = 0.9, 0.999
    hist, best = [], None

    def unpack(u_):
        return dict(a2=math.exp(u_[0]), T=math.exp(u_[1]), tau=math.exp(u_[2]), t_w=math.exp(u_[3]), t_gap=max(u_[4], 0.0) * 1e-6)

    for it in range(iters):
        x = unpack(u)
        try:
            v = S.evaluate(D, env, x['a2'], x['T'], tau=x['tau'], t_w=x['t_w'], t_gap=x['t_gap'], want_grad=True, overrides=overrides)
        except Exception as ex:                                            # noqa: BLE001
            log(f'{log_tag} adam it {it}: evaluation failed ({ex}); stop')
            break
        ok = v['ok'] and S.feas(D, x['a2'], env, overrides)['ok']
        r = float(v['r_lin'])
        g = np.array([v.get('dJ_dlna2', 0.0), v.get('dJ_dlnT', 0.0), v.get('dJ_dlntau', 0.0), v.get('dJ_dlntw', 0.0),
                      v.get('dJ_dtgap', 0.0) * 1e-6]) * mask
        hist.append(dict(it=it, r=r, ok=ok, a2_C2ref=x['a2'] / C2, T_us=x['T'] * 1e6, tau_us=x['tau'] * 1e6, t_w_us=x['t_w'] * 1e6,
                         t_gap_us=x['t_gap'] * 1e6, rho=v.get('rho_raman'), grad=g.tolist()))
        if ok and (best is None or r < best['r']):
            best = dict(r=r, x=dict(x), v=slim(v, D, S.feas(D, x['a2'], env, overrides)))
        log(f"{log_tag} adam it {it}: r {r:.5e} ok {ok} a2 {x['a2'] / C2:.4f} T {x['T'] * 1e6:.3f} tau {x['tau'] * 1e6:.3f} "
            f"t_w {x['t_w'] * 1e6:.3f} t_g {x['t_gap'] * 1e6:.3f} rho {v.get('rho_raman', float('nan')):.3f}")
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * g * g
        mh, sh = m / (1 - b1 ** (it + 1)), s / (1 - b2 ** (it + 1))
        step = -lrs * mh / (np.sqrt(sh) + 1e-12)
        un = u + step
        un[3] = min(max(un[3], math.log(1e-6)), math.log(6e-6))
        un[4] = min(max(un[4], 0.0), 5.0)
        un[2] = min(max(un[2], math.log(0.5e-6)), math.log(10e-6))
        un[1] = min(un[1], math.log(S.T_MAX))
        if math.exp(un[1]) <= 2.5 * math.exp(un[2]):
            un[2] = un[1] - math.log(2.6)
        for _ in range(6):                                                 # keep a2 feasible
            if S.feas(D, math.exp(un[0]), env, overrides)['ok']:
                break
            un[0] = 0.5 * (un[0] + u[0])
        u = un
    return best, hist


def quick_aT(D, env, a2, T, tau=None, t_w=None, t_gap=None, overrides=None, rho='loop', da=0.05, dT=0.10, sweeps=2):
    """local re-optimisation of (a2, T) without gradients: per sweep, a three-point parabola in ln a2 (feasible a2 only), then in ln T,
    each followed by one evaluation at the vertex (clipped to two steps); the best feasible evaluated point is kept.  About 6 evaluations
    per sweep.  Returns (best row, number of evaluations)."""
    cache = {}
    tau_ = D['tau'] if tau is None else tau

    def ev(a2_, T_):
        k = (round(a2_ / C2, 6), round(T_ * 1e9, 3))
        if k not in cache:
            if not S.feas(D, a2_, env, overrides)['ok'] or not T_ok(T_, tau_):
                cache[k] = dict(a2=a2_, T=T_, r=float('inf'), ok=False)
            else:
                try:
                    v = S.evaluate(D, env, a2_, T_, tau=tau, t_w=t_w, t_gap=t_gap, overrides=overrides, rho=rho)
                    cache[k] = dict(a2=a2_, T=T_, r=float(v['r_lin']) if v['ok'] else float('inf'), ok=bool(v['ok']), v=v)
                except Exception as ex:                                    # noqa: BLE001
                    cache[k] = dict(a2=a2_, T=T_, r=float('inf'), ok=False, err=str(ex)[:100])
        return cache[k]

    c = ev(a2, T)
    for sw in range(sweeps):
        for ax, h in (('a2', da / (sw + 1)), ('T', dT / (sw + 1))):
            pts = [ev(c['a2'] * math.exp(s_ * h), c['T']) if ax == 'a2' else ev(c['a2'], c['T'] * math.exp(s_ * h)) for s_ in (-1, 0, 1)]
            if all(p['ok'] for p in pts):
                y = np.log([p['r'] for p in pts])
                curv = y[0] - 2 * y[1] + y[2]
                if curv > 0:
                    t = float(np.clip(0.5 * (y[0] - y[2]) / curv, -2, 2))
                    ev(c['a2'] * math.exp(t * h), c['T']) if ax == 'a2' else ev(c['a2'], c['T'] * math.exp(t * h))
            c = min(cache.values(), key=lambda r_: r_['r'])
    return c, len(cache)


# ======================================================================================================================== gaindec
ZS = (150, 165, 180, 195, 210, 225, 240)
A_COARSE = tuple(np.round(np.arange(0.6, 2.21, 0.2), 2))
T_COARSE = tuple(x * 1e-6 for x in (12, 16, 20, 25, 32, 45, 64))


def stage_gaindec_coarse():
    """seed protocol, coarse: every ion height of ZS x feasible a2 of A_COARSE x T_COARSE, t_w 6 us (the designs' value, wrapper
    leakage falls with t_w), tau 1.5 us, t_g 0, loop detuning rule; both environments.  Shards split the heights."""
    i, n = SHARD
    fn = os.path.join(OUT, f'gaindec_coarse_s{i}.json')
    R = rd(fn, dict(rows=[]))
    done = {(r_['z'], r_['a2_C2ref'], r_['T_us'], r_['env']) for r_ in R['rows']}
    for z in ZS[i::n]:
        D = seed_at(z)
        for ar in A_COARSE:
            f = S.feas(D, ar * C2, 'k12')
            if not f['ok']:
                if (z, ar, None, 'any') not in done:
                    R['rows'].append(dict(z=z, a2_C2ref=ar, T_us=None, env='any', ok=False, why='infeasible a2', Hx=f['Hx'], Hz=f['Hz'],
                                          ZZ=f['ZZ'], C22=f['C22']))
                    done.add((z, ar, None, 'any'))
                    S.jdump(R, fn)
                continue
            for T in T_COARSE:
                for env in ('k12', 'rt'):
                    if (z, ar, round(T * 1e6, 3), env) in done:
                        continue
                    try:
                        v = S.evaluate(D, env, ar * C2, T, tau=1.5e-6, t_w=6e-6, t_gap=0.0)
                        row = dict(z=z, a2_C2ref=ar, T_us=round(T * 1e6, 3), env=env, r=float(v['r_lin']), ok=bool(v['ok']),
                                   rho=float(v['rho_raman']), channels=v['channels'], Hx=f['Hx'], Hz=f['Hz'])
                    except Exception as ex:                                # noqa: BLE001
                        row = dict(z=z, a2_C2ref=ar, T_us=round(T * 1e6, 3), env=env, ok=False, err=str(ex)[:160])
                    R['rows'].append(row)
                    done.add((z, ar, round(T * 1e6, 3), env))
                    S.jdump(R, fn)
                    log(f"coarse z {z} a2 {ar} T {T * 1e6:.0f} {env}: r {row.get('r', float('nan')):.4e} ok {row['ok']}")
    open(os.path.join(OUT, f'gaindec_coarse_s{i}of{n}.done'), 'w').write(time.strftime('%c'))
    log('gaindec coarse shard done', SHARD)


def stage_gaindec_reverse():
    """the designs with the conventional protocol (a2 = C2ref, T 15.94 us, tau 1.5 us, t_w 2 us, t_g 0; rho = 1 and the loop rule),
    at the design's own ion height (the ion height is part of the geometry's BEM solution)."""
    fn = os.path.join(OUT, 'gaindec_reverse.json')
    R = rd(fn, dict(doc=stage_gaindec_reverse.__doc__, rows={}))
    for name in ('E2E22', 'E2E22R', 'seed'):
        D = S.load(name)
        f = S.feas(D, C2, 'k12')
        for env in ('k12', 'rt'):
            for rho in (1.0, 'loop'):
                key = f'{name}@{env}_rho{rho}'
                if key in R['rows']:
                    continue
                v = S.evaluate(D, env, CONV['a2'], CONV['T'], tau=CONV['tau'], t_w=CONV['t_w'], t_gap=CONV['t_gap'], rho=rho)
                R['rows'][key] = dict(design=name, env=env, rho_rule=rho, feasible_geom=f, **slim(v, D, f))
                S.jdump(R, fn)
                log(f"reverse {key}: r {v['r_lin']:.4e} feasible a2 {f['ok']} (Hx {f['Hx']:.0f}, Hz {f['Hz']:.0f})")


def stage_gaindec_adam():
    """seed protocol, refined: from the best coarse points (best height per environment, the second best too when its coarse r is within
    25 %) Adam over (ln a2, ln T, ln tau, ln t_w, t_g)
    at fixed z, then the neighbouring heights of the winner from its protocol.  Shards split the environments."""
    i, n = SHARD
    rows = []
    for f_ in sorted(os.listdir(OUT)):
        if f_.startswith('gaindec_coarse_s') and f_.endswith('.json'):
            rows += json.load(open(os.path.join(OUT, f_)))['rows']
    fn = os.path.join(OUT, f'gaindec_adam_s{i}.json')
    R = rd(fn, dict(doc=stage_gaindec_adam.__doc__, runs={}))
    for env in ('k12', 'rt')[i::n]:
        ok = [r_ for r_ in rows if r_.get('env') == env and r_.get('ok') and 'r' in r_]
        byz = {}
        for r_ in ok:
            if r_['z'] not in byz or r_['r'] < byz[r_['z']]['r']:
                byz[r_['z']] = r_
        starts = sorted(byz.values(), key=lambda r_: r_['r'])[:2]
        starts = [st for st in starts if st['r'] <= 1.25 * starts[0]['r']]   # second height only when competitive (memory: ~21 GB per backward)
        for st in starts:
            key = f"{env}_z{st['z']}"
            if key in R['runs'] and R['runs'][key].get('done'):
                continue
            D = seed_at(st['z'])
            best, hist = adam_protocol(D, env, dict(a2=st['a2_C2ref'] * C2, T=st['T_us'] * 1e-6, tau=1.5e-6, t_w=6e-6, t_gap=0.0),
                                       iters=int(os.environ.get('ADAM_ITERS', '30')), log_tag=f'seed {key}')
            R['runs'][key] = dict(env=env, z=st['z'], start=st, best=best, hist=hist, done=True)
            S.jdump(R, fn)
        # neighbouring heights of the winner, from its protocol
        win = min((r_ for r_ in R['runs'].values() if r_['env'] == env and r_.get('best')), key=lambda r_: r_['best']['r'], default=None)
        if win is None:
            continue
        zs = sorted(set(ZS) | {190, 200, 205})
        k = zs.index(win['z'])
        for z in zs[max(0, k - 1):k + 2]:
            key = f'{env}_z{z}_from{win["z"]}'
            if z == win['z'] or key in R['runs']:
                continue
            if not os.path.exists(SEEDZ.format(z)) and z != 180:
                continue
            D = seed_at(z)
            x = win['best']['x']
            if not S.feas(D, x['a2'], env)['ok']:
                R['runs'][key] = dict(env=env, z=z, best=None, why='winner a2 infeasible at this height', done=True)
                S.jdump(R, fn)
                continue
            best, hist = adam_protocol(D, env, x, iters=int(os.environ.get('ADAM_ITERS2', '15')), log_tag=f'seed {key}')
            R['runs'][key] = dict(env=env, z=z, start=x, best=best, hist=hist, done=True)
            S.jdump(R, fn)
    log('gaindec adam shard done', SHARD)


XB = dict(a2=(None, None), T=(None, S.T_MAX), tau=(0.5e-6, 10e-6), t_w=(1e-6, 6e-6), t_gap=(0.0, 5e-6))


def cd_protocol(D, env, x0, sweeps=3, h0=None, log_tag='', hist=None, feas_ok=None):
    """derivative-free coordinate search of the protocol (no gradients of any kind): per sweep and per variable (ln a2, ln T, ln tau,
    ln t_w, t_g) evaluate the two neighbours at +-h (inside the bounds XB, a2 feasible, T > 2.5 tau), fit a parabola through the three
    values of ln r when all exist, evaluate its vertex (clipped to +-2h), move to the best point; h halves after each sweep.  rho follows
    the loop rule.  Used instead of the autograd Adam because one backward pass needs ~1 GB per us of T (20.7 GB at T = 19.75 us), and
    the 12 K seed optimum lies at T > 30 us."""
    h = dict(a2=0.06, T=0.12, tau=0.3, t_w=0.3, t_gap=0.5e-6) if h0 is None else dict(h0)
    hist = [] if hist is None else hist
    cache = {}

    def ev(x):
        k = tuple(round(x[q] * 1e9, 4) for q in ('a2', 'T', 'tau', 't_w', 't_gap'))
        if k in cache:
            return cache[k]
        bad = (not T_ok(x['T'], x['tau'])) or any((lo is not None and x[q] < lo * (1 - 1e-9)) or (hi is not None and x[q] > hi * (1 + 1e-9))
                                                   for q, (lo, hi) in XB.items())
        if bad or not (feas_ok or (lambda a2_: S.feas(D, a2_, env)['ok']))(x['a2']):
            cache[k] = dict(x=dict(x), r=float('inf'), ok=False)
            return cache[k]
        try:
            v = S.evaluate(D, env, x['a2'], x['T'], tau=x['tau'], t_w=x['t_w'], t_gap=x['t_gap'])
            row = dict(x=dict(x), r=float(v['r_lin']) if v['ok'] else float('inf'), ok=bool(v['ok']), v=v)
        except Exception as ex:                                            # noqa: BLE001
            row = dict(x=dict(x), r=float('inf'), ok=False, err=str(ex)[:120])
        cache[k] = row
        hist.append(dict(n=len(hist), r=row['r'], a2_C2ref=x['a2'] / C2, T_us=x['T'] * 1e6, tau_us=x['tau'] * 1e6, t_w_us=x['t_w'] * 1e6,
                         t_gap_us=x['t_gap'] * 1e6, rho=(row.get('v') or {}).get('rho_raman')))
        log(f"{log_tag} cd eval {len(hist)}: r {row['r']:.5e} a2 {x['a2'] / C2:.4f} T {x['T'] * 1e6:.3f} tau {x['tau'] * 1e6:.3f} "
            f"t_w {x['t_w'] * 1e6:.3f} t_g {x['t_gap'] * 1e6:.3f}")
        return row

    def mv(x, q, t):
        y = dict(x)
        y[q] = x[q] + t * h[q] if q == 't_gap' else x[q] * math.exp(t * h[q])
        if q in ('t_w', 't_gap', 'tau'):
            lo, hi = XB[q]
            y[q] = min(max(y[q], lo), hi)
        return y

    c = ev(dict(x0))
    for sw in range(sweeps):
        for q in ('a2', 'T', 'tau', 't_w', 't_gap'):
            pts = [ev(mv(c['x'], q, -1)), c, ev(mv(c['x'], q, 1))]
            if all(p['ok'] for p in pts) and len({round(p['x'][q] * 1e12) for p in pts}) == 3:
                y = np.log([p['r'] for p in pts])
                curv = y[0] - 2 * y[1] + y[2]
                if curv > 0:
                    ev(mv(c['x'], q, float(np.clip(0.5 * (y[0] - y[2]) / curv, -2, 2))))
            c = min(cache.values(), key=lambda r_: r_['r'])
        h = {q: x / 2 for q, x in h.items()}
    best = None if not c['ok'] else dict(r=c['r'], x=c['x'], v=slim(c['v'], D, S.feas(D, c['x']['a2'], env)))
    return best, hist


def stage_gaindec_cd():
    """seed protocol, refined without gradients (cd_protocol): from the best coarse point (best height) 3 sweeps; then the neighbouring
    heights of the seed BEM set (190, 200, 205 um around 195) from the winner, 2 sweeps (a2 moved to the nearest feasible value on a
    0.02 C2ref grid when the winner's a2 is infeasible there).  SHARD splits the environments."""
    i, n = SHARD
    rows = []
    for f_ in sorted(os.listdir(OUT)):
        if f_.startswith('gaindec_coarse_s') and f_.endswith('.json'):
            rows += json.load(open(os.path.join(OUT, f_)))['rows']
    fn = os.path.join(OUT, f'gaindec_cd_s{i}.json')
    R = rd(fn, dict(doc=stage_gaindec_cd.__doc__ + '\n' + cd_protocol.__doc__, runs={}))
    for env in ('k12', 'rt')[i::n]:
        ok = [r_ for r_ in rows if r_.get('env') == env and r_.get('ok') and 'r' in r_]
        st = min(ok, key=lambda r_: r_['r'])
        key = f"{env}_z{st['z']}"
        if not R['runs'].get(key, {}).get('done'):
            best, hist = cd_protocol(seed_at(st['z']), env, dict(a2=st['a2_C2ref'] * C2, T=st['T_us'] * 1e-6, tau=1.5e-6, t_w=6e-6, t_gap=0.0),
                                     sweeps=3, log_tag=f'seed {key}')
            R['runs'][key] = dict(env=env, z=st['z'], start=st, best=best, hist=hist, done=True)
            S.jdump(R, fn)
        win = R['runs'][key]
        for z in (190, 200, 205):
            k2 = f"{env}_z{z}_from{win['z']}"
            if R['runs'].get(k2, {}).get('done') or not win.get('best'):
                continue
            D = seed_at(z)
            x = dict(win['best']['x'])
            if not S.feas(D, x['a2'], env)['ok']:
                cand = [x['a2'] * (1 + 0.02 * j * sg) for j in range(1, 16) for sg in (-1, 1)]
                cand = [a for a in cand if S.feas(D, a, env)['ok']]
                if not cand:
                    R['runs'][k2] = dict(env=env, z=z, best=None, why='no feasible a2 within +-30 % of the winner', done=True)
                    S.jdump(R, fn)
                    continue
                x['a2'] = cand[0]
            best, hist = cd_protocol(D, env, x, sweeps=2, h0=dict(a2=0.03, T=0.06, tau=0.15, t_w=0.15, t_gap=0.25e-6), log_tag=f'seed {k2}')
            R['runs'][k2] = dict(env=env, z=z, start=x, best=best, hist=hist, done=True)
            S.jdump(R, fn)
    log('gaindec cd shard done', SHARD)


def stage_gaindec_polish():
    """seed protocol, final polish: from the best refined point of each environment (gaindec_cd / gaindec_adam), two more coordinate
    sweeps at its ion height with small steps (cd_protocol, no gradients)."""
    fn = os.path.join(OUT, 'gaindec_polish.json')
    R = rd(fn, dict(doc=stage_gaindec_polish.__doc__, runs={}))
    runs = {}
    for f_ in sorted(os.listdir(OUT)):
        if (f_.startswith('gaindec_cd_s') or f_.startswith('gaindec_adam_s')) and f_.endswith('.json'):
            runs.update({f'{f_}:{k}': x for k, x in json.load(open(os.path.join(OUT, f_)))['runs'].items()})
    for env in ('k12', 'rt'):
        c = [x for x in runs.values() if x.get('env') == env and x.get('best')]
        if not c or R['runs'].get(env, {}).get('done'):
            continue
        w = min(c, key=lambda x: x['best']['r'])
        best, hist = cd_protocol(seed_at(w['z']), env, dict(w['best']['x']), sweeps=2,
                                 h0=dict(a2=0.015, T=0.03, tau=0.08, t_w=0.08, t_gap=0.12e-6), log_tag=f"seed polish {env}_z{w['z']}")
        R['runs'][env] = dict(env=env, z=w['z'], start=w['best']['x'], r_start=w['best']['r'], best=best, hist=hist, done=True)
        S.jdump(R, fn)
    log('gaindec polish done')


def stage_gaindec_zext():
    """seed protocol, ion-height extension (coordinator request 11/04 19:30): the seed's |C22| falls with z and crosses the floor 0.5655
    between 200 um (0.56604) and 205 um (0.56547), so 200 um was the highest feasible height of the seed BEM set.  (1) strict: the
    intermediate heights 202 / 203 / 204 um (solved on request by fork B's seed-z watcher) with the full feasibility rule, warm-started
    from the z = 200 um optimum (gaindec_polish), 2 coordinate sweeps; (2) diagnostic only: z = 205, 210, 225, 240 um with the C22 floor
    relaxed (heads >= 600 V/m and ZZ >= 0.25 still enforced), warm-started from the previous height, stopping when r rises.
    SHARD splits the environments."""
    i, n = SHARD
    fn = os.path.join(OUT, f'gaindec_zext_s{i}.json')
    R = rd(fn, dict(doc=stage_gaindec_zext.__doc__, runs={}))
    P = json.load(open(os.path.join(OUT, 'gaindec_polish.json')))['runs']
    h0 = dict(a2=0.03, T=0.06, tau=0.15, t_w=0.15, t_gap=0.25e-6)

    def relaxed(D, env):
        def ok(a2_):
            f = S.feas(D, a2_, env)
            return min(f['Hx'], f['Hz']) >= S.HEAD_MIN and f['ZZ'] >= S.ZZ_MIN
        return ok

    def run(env, z, x, strict):
        key = f"{env}_z{z}_{'strict' if strict else 'C22relaxed'}"
        if R['runs'].get(key, {}).get('done'):
            return R['runs'][key]
        D = seed_at(z)
        fo = (lambda a2_: S.feas(D, a2_, env)['ok']) if strict else relaxed(D, env)
        x = dict(x)
        if not fo(x['a2']):
            cand = [a for a in (x['a2'] * (1 + 0.02 * j * sg) for j in range(1, 16) for sg in (-1, 1)) if fo(a)]
            if not cand:
                R['runs'][key] = dict(env=env, z=z, strict=strict, best=None, why='no feasible a2 within +-30 % of the start', done=True,
                                      C22=S.feas(D, x['a2'], env)['C22'])
                S.jdump(R, fn)
                return R['runs'][key]
            x['a2'] = cand[0]
        best, hist = cd_protocol(D, env, x, sweeps=2, h0=h0, log_tag=f'seed zext {key}', feas_ok=fo)
        f = S.feas(D, best['x']['a2'], env) if best else None
        R['runs'][key] = dict(env=env, z=z, strict=strict, start=x, best=best, hist=hist, feas=f, done=True)
        S.jdump(R, fn)
        return R['runs'][key]

    for env in ('k12', 'rt')[i::n]:
        x0 = P[env]['best']['x']
        r5 = run(env, 205, x0, False)                      # diagnostic first (no file wait)
        for z in (202, 203, 204):                          # strict, as the requested files appear (wait up to 40 min in total)
            t0 = time.time()
            while seed_file(z) is None and time.time() - t0 < 2400:
                time.sleep(30)
            if seed_file(z) is not None:
                run(env, z, x0, True)
        prev = r5
        for z in (210, 225, 240):
            if not prev.get('best'):
                break
            cur = run(env, z, prev['best']['x'], False)
            if not cur.get('best') or cur['best']['r'] >= prev['best']['r']:
                break
            prev = cur
    log('gaindec zext shard done', SHARD)


# ======================================================================================================================== a2 scan
A_SCAN = tuple(np.round(np.arange(0.6, 2.21, 0.1), 2))
T_SCAN = tuple(x * 1e-6 for x in (10, 13, 16, 20, 25, 32, 40, 56, 80))


def stage_a2scan():
    """r vs a2 for the seed, E2E22 and E2E22R geometries in both environments: T re-optimised per a2 on T_SCAN (or, once a neighbouring
    a2 is done, on a bracket 0.8 / 1 / 1.25 x its best T, extended while the minimum is at an end), refined by a parabola in
    ln T through the best grid point and its neighbours (one more evaluation); tau, t_w, t_g at the certified values of each design
    (seed: tau 1.5 us, t_w 2 us, t_g 0), loop detuning rule.  Feasibility flags per a2.  SHARD splits the six (design, env) pairs."""
    i, n = SHARD
    pairs = [(d, e) for d in ('E2E22', 'E2E22R', 'seed') for e in ('k12', 'rt')][i::n]
    for name, env in pairs:
        fn = os.path.join(OUT, f'a2scan_{name}_{env}.json')
        R = rd(fn, dict(doc=stage_a2scan.__doc__, design=name, env=env, rows={}))
        D = S.load(name)
        for ar in A_SCAN:
            k = f'{ar:.2f}'
            if k in R['rows'] and R['rows'][k].get('done'):
                continue
            f = S.feas(D, ar * C2, env)
            row = dict(a2_C2ref=ar, feas=f, grid=[], done=False)
            if not f['ok']:
                row.update(done=True, best=None)
                R['rows'][k] = row
                S.jdump(R, fn)
                continue
            def evT(T):
                if not T_ok(T, D['tau']):
                    return
                try:
                    v = S.evaluate(D, env, ar * C2, T)
                    row['grid'].append(dict(T_us=T * 1e6, r=float(v['r_lin']) if v['ok'] else None, channels=v['channels']))
                except Exception as ex:                                    # noqa: BLE001
                    row['grid'].append(dict(T_us=T * 1e6, r=None, err=str(ex)[:120]))
            prev = [x['best'] for x in R['rows'].values() if x.get('best') and abs(x['a2_C2ref'] - ar) < 0.101]
            if prev:                                    # warm start (11/04, speed): bracket around the neighbouring a2's best T
                T0 = min(prev, key=lambda b: b['r'])['T_us'] * 1e-6
                for fT in (0.8, 1.0, 1.25):
                    evT(T0 * fT)
                for _ in range(4):                      # extend while the minimum sits at an end of the bracket
                    g = sorted([x for x in row['grid'] if x.get('r')], key=lambda x: x['T_us'])
                    if not g:
                        break
                    j = min(range(len(g)), key=lambda j_: g[j_]['r'])
                    if 0 < j < len(g) - 1:
                        break
                    Tn = g[j]['T_us'] * 1e-6 * (0.8 if j == 0 else 1.25)
                    if Tn > S.T_MAX or not T_ok(Tn, D['tau']):
                        break
                    evT(Tn)
            else:
                for T in T_SCAN:
                    evT(T)
            g = sorted([x for x in row['grid'] if x.get('r')], key=lambda x: x['T_us'])
            if g:
                j = min(range(len(g)), key=lambda j_: g[j_]['r'])
                best = dict(g[j])
                if 0 < j < len(g) - 1:                                     # parabola in ln T through the three points
                    xs = np.log([g[j - 1]['T_us'], g[j]['T_us'], g[j + 1]['T_us']])
                    ys = np.log([g[j - 1]['r'], g[j]['r'], g[j + 1]['r']])
                    a, b, _ = np.polyfit(xs, ys, 2)
                    if a > 0:
                        Tp = float(np.exp(-b / (2 * a)))
                        try:
                            v = S.evaluate(D, env, ar * C2, Tp * 1e-6)
                            if v['ok'] and v['r_lin'] < best['r']:
                                best = dict(T_us=Tp, r=float(v['r_lin']), channels=v['channels'], refined=True)
                        except Exception:                                  # noqa: BLE001
                            pass
                row['best'] = best
            else:
                row['best'] = None
            row['done'] = True
            R['rows'][k] = row
            S.jdump(R, fn)
            log(f"a2scan {name} {env} a2 {ar}: best r {row['best']['r'] if row['best'] else float('nan'):.4e}")
    log('a2scan shard done', SHARD)


# ======================================================================================================================== sensitivity
def variants():
    """(name, symbol, description, overrides, reopt).  Factor-of-2 changes of each assumed input (also x0.1 / x10 for Gamma0, S_V,
    S_phi).  p_ev (error per scattering event) enters only as the product kappa p_ev, so its variation equals that of kappa."""
    V = []

    def add(nm, sym, desc, ovs, reopt=False):
        V.append((nm, sym, desc, ovs, reopt))
    for fct in (0.1, 0.5, 2.0, 10.0):
        add(f'Gamma0_x{fct:g}', 'Gamma0', f'heating anchor x {fct:g}', [('anchor', None, fct)], fct in (0.1, 10.0))
    for al in (0.5, 2.0):
        add(f'alpha_{al:g}', 'alpha', f'surface-noise exponent {al:g} (anchor kept at 0.97 MHz)', [('alpha', None, al)])
    for fct in (0.1, 0.5, 2.0, 10.0):
        add(f'S_V_x{fct:g}', 'S_V^1/2', f'DAC white-noise density x {fct:g}', [('params', 'electrode.white', ('x', fct))], fct in (0.1, 10.0))
    for fct in (0.5, 2.0):
        add(f'f_LP_x{fct:g}', 'f_LP', f'DC-line filter corner x {fct:g}', [('params', 'electrode.fLP', ('x', fct))])
    add('n_LP_2', 'n_LP', 'DC-line filter order 2', [('params', 'electrode.order', 2)])
    for fct in (0.5, 2.0):
        add(f'c_min_x{fct:g}', 'c_min', f'cooling floor x {fct:g}', [('cal', 'cool.c_min', ('x', fct))])
        add(f'W0_x{fct:g}', 'W0', f'cooling rate x {fct:g}', [('cal', 'cool.W0', ('x', fct))])
        add(f'n_rad_x{fct:g}', 'n_rad', f'radial occupation x {fct:g}', [('params', 'kerr.nbar_radial', ('x', fct))], True)
    for fct in (0.1, 0.5, 2.0, 10.0):
        add(f'S_phi_x{fct:g}', 'S_phi', f'DDS phase floor x {fct:g}', [('params', 'laser.white', ('x', fct))], fct == 10.0)
    for fct in (0.5, 2.0):
        add(f'eps_x{fct:g}', 'epsilon', f'intensity noise x {fct:g}', [('params', 'intensity.eps', ('x', fct))])
        add(f'kappa_x{fct:g}', 'kappa (= p_ev)', f'scattering per radian x {fct:g} (same as p_ev x {fct:g})',
            [('cal', 'se.kappa', ('x', fct))], fct == 2.0)
    for vm in (75.0, 300.0):
        add(f'V_rf_max_{vm:g}', 'V_rf,max', f'RF amplitude limit {vm:g} V (Omega_rf at the new q = 0.4 corner)', [('cfg', 'e2e22.V_max', vm)], True)
    for q in (0.2, 0.5):
        add(f'q_max_{q:g}', 'q_max', f'Mathieu q limit {q:g}', [('e2e', 'rf.q_max', q)], True)
    return V


def sens_points():
    seed = S.load('seed')
    P = [('seed_conventional@k12', seed, 'k12', dict(CONV, rho=1.0)), ('seed_conventional@rt', seed, 'rt', dict(CONV, rho=1.0))]
    for name, envs in (('E2E22', ('k12', 'rt')), ('E2E22R', ('rt', 'k12'))):
        D = S.load(name)
        for env in envs:
            p = D['cert']['points'][f'best@{env}']
            P.append((f'{name}_cert@{env}', D, env, dict(a2=p['a2'], T=p['T_us'] * 1e-6, tau=None, t_w=None, t_gap=None, rho='loop')))
    return P


def stage_sens():
    i, n = SHARD
    fn = os.path.join(OUT, f'sensitivity_s{i}.json')
    R = rd(fn, dict(doc='sensitivity to the assumed inputs: r at fixed (a2, T) and (reopt) at locally re-optimised (a2, T)', rows={}))
    pts = sens_points()
    allv = [('baseline', '-', 'no change', [], False)] + variants()
    for vi, (nm, sym, desc, ovs, reopt) in enumerate(allv):
        if vi % n != i:
            continue
        for key, D, env, pr in pts:
            k = f'{nm}|{key}'
            if k in R['rows'] and ('reopt' in R['rows'][k] or not reopt or key.startswith('seed') or not key.endswith(
                    'k12' if key.startswith('E2E22_') else 'rt')):
                continue
            row = R['rows'].get(k) or dict(variant=nm, symbol=sym, desc=desc, point=key, env=env)
            if 'r' not in row:
                try:
                    v = S.evaluate(D, env, pr['a2'], pr['T'], tau=pr['tau'], t_w=pr['t_w'], t_gap=pr['t_gap'], rho=pr['rho'], overrides=ovs)
                    f = S.feas(D, pr['a2'], env, ovs)
                    row.update(r=float(v['r_lin']), ok=bool(v['ok'] and f['ok']), channels=v['channels'], f_rf_MHz=v.get('f_rf_MHz'),
                               rho=v.get('rho_raman'))
                except Exception as ex:                                    # noqa: BLE001
                    row.update(r=None, err=str(ex)[:160])
                R['rows'][k] = row
                S.jdump(R, fn)
                log(f"sens {k}: r {row.get('r')}")
            own = (key == 'E2E22_cert@k12') or (key == 'E2E22R_cert@rt')
            if reopt and own and 'reopt' not in row:
                b, ne = quick_aT(D, env, pr['a2'], pr['T'], overrides=ovs, sweeps=2)
                row['reopt'] = dict(r=b['r'] if b['ok'] else None, a2_C2ref=b['a2'] / C2, T_us=b['T'] * 1e6, n_eval=ne,
                                    channels=b['v']['channels'] if 'v' in b else None)
                R['rows'][k] = row
                S.jdump(R, fn)
                log(f"sens {k} reopt: r {row['reopt']['r']} ({ne} evals)")
    log('sens shard done', SHARD)


# ======================================================================================================================== env map
G0 = (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6)
NRAD = (0.1, 0.3, 1.0, 3.0, 10.0)


def stage_envmap():
    """Gamma0 x n_rad map: E2E22 and E2E22R at their best (a2, T) per grid point (quick_aT: coordinate parabolas warm-started from the previous
    Gamma0 of the same n_rad, first from the certified best of the nearer environment); conventional seed at its fixed protocol.
    Environment = k12 inputs with the anchor scaled to Gamma0 and n_rad replaced (k12 and rt differ only in these two inputs).
    SHARD splits n_rad."""
    i, n = SHARD
    tag = os.environ.get('ENV_TAG', f's{i}')               # helpers (11/04): ENV_NRAD subset, ENV_REV = descending Gamma0, own file tag
    fn = os.path.join(OUT, f'env_map_{tag}.json')
    R = rd(fn, dict(doc=stage_envmap.__doc__, rows={}))
    seed = S.load('seed')
    Ds = {nm: S.load(nm) for nm in ('E2E22', 'E2E22R')}
    nrads = [float(x) for x in os.environ['ENV_NRAD'].split(',')] if os.environ.get('ENV_NRAD') else NRAD[i::n]
    g0s = G0[::-1] if os.environ.get('ENV_REV') else G0

    def done_elsewhere(k):
        for f_ in os.listdir(OUT):
            if f_.startswith('env_map_') and f_.endswith('.json') and f_ != os.path.basename(fn):
                try:
                    x = json.load(open(os.path.join(OUT, f_)))['rows'].get(k)
                except (ValueError, OSError):
                    continue
                if x and all(q in x for q in ('seed_conv', 'E2E22', 'E2E22R')):
                    return x
        return None
    for nr in nrads:
        warm = {}
        for g0 in g0s:
            ovs = [('anchor', None, g0 / 1e3), ('params', 'kerr.nbar_radial', nr)]
            k = f'{g0:g}|{nr:g}'
            other = None if k in R['rows'] else done_elsewhere(k)
            if other:
                warm = {nm: (other[nm]['a2'], other[nm]['T']) for nm in Ds}
                continue
            row = R['rows'].get(k) or dict(Gamma0=g0, n_rad=nr)
            if 'seed_conv' not in row:
                v = S.evaluate(seed, 'k12', CONV['a2'], CONV['T'], tau=CONV['tau'], t_w=CONV['t_w'], t_gap=CONV['t_gap'], rho=1.0, overrides=ovs)
                row['seed_conv'] = float(v['r_lin'])
            for nm, D in Ds.items():
                if nm in row:
                    warm[nm] = (row[nm]['a2'], row[nm]['T'])
                    continue
                if nm in warm:
                    a2, T = warm[nm]
                else:
                    p = D['cert']['points']['best@k12' if g0 <= 1e4 else 'best@rt']
                    a2, T = p['a2'], p['T_us'] * 1e-6
                b, ne = quick_aT(D, 'k12', a2, T, overrides=ovs, sweeps=1)
                row[nm] = dict(r=b['r'] if b['ok'] else None, a2=b['a2'], T=b['T'], a2_C2ref=b['a2'] / C2, T_us=b['T'] * 1e6, n_eval=ne,
                               channels=b['v']['channels'] if 'v' in b else None)
                warm[nm] = (b['a2'], b['T'])
                R['rows'][k] = row
                S.jdump(R, fn)
                log(f"envmap G0 {g0:g} n_rad {nr:g} {nm}: r {row[nm]['r']} ({ne} evals)")
            R['rows'][k] = row
            S.jdump(R, fn)
    log('envmap shard done', SHARD)


# ======================================================================================================================== pruned inputs
def pruned_cases(env):
    """the inputs removed from the E2E20 objective (case prune_v2, 28 inputs) and, at RT, the four RT-only extras removed on 10/29
    (E2E21R2), restored one at a time with their pre-pruning values (cfg/E2E20_<env>.json params / calibration; RT extras from
    cfg/E2E21_RT.json)."""
    X = S.X
    full = json.load(open(os.path.join(X, 'cfg', f"E2E20_{'12K' if env == 'k12' else 'RT'}.json")))
    P = full['params']
    C = []

    def p(path):
        d = P
        for k in path.split('.'):
            d = d[k]
        return d

    def add(nm, desc, ovs):
        C.append((nm, desc, ovs))
    add('dac_flicker', 'DAC 1/f noise', [('params', 'electrode.flicker1k', p('electrode.flicker1k'))])
    add('dac_line', 'pickup field line', [('params', 'electrode.lines', p('electrode.lines'))])
    add('dac_drift', 'DAC offset drift', [('params', 'electrode.drift_V_per_h', p('electrode.drift_V_per_h'))])
    add('gain_h1', 'DAC gain 1/f', [('params', 'prop_independent.h1', p('prop_independent.h1'))])
    add('gain_drift', 'DAC gain drift', [('params', 'prop_independent.drift_per_h', p('prop_independent.drift_per_h'))])
    add('bias_field', 'cancelled static field (shim voltages)', [('params', 'static_field.E_cancel_Vpm', p('static_field.E_cancel_Vpm'))])
    add('ref_h0', 'reference white', [('params', 'prop_shared.h0', p('prop_shared.h0'))])
    add('ref_h1', 'reference 1/f', [('params', 'prop_shared.h1', p('prop_shared.h1'))])
    add('ref_drift', 'reference drift', [('params', 'prop_shared.drift_per_h', p('prop_shared.drift_per_h'))])
    add('axial_field', 'static axial field (reference noise)', [('params', 'static_field.E_axial_Vpm', p('static_field.E_axial_Vpm'))])
    add('fcal_sigma', 'mode-frequency calibration residual', [('params', 'freqcal.sigma_cal_Hz', p('freqcal.sigma_cal_Hz'))])
    add('fcal_hold', 'recalibration interval (t_F terms restored)', [('cfg', 'e2e20.drop', [])])
    add('stray_drift', 'stray-field drift', [('params', 'stray.drift_Vpm_per_h', p('stray.drift_Vpm_per_h'))])
    add('vib_A100', 'vibration below 100 Hz', [('params', 'vibration.A100', p('vibration.A100'))])
    add('vib_Ahf', 'vibration floor', [('params', 'vibration.Ahf', p('vibration.Ahf'))])
    add('vib_line', 'vibration line', [('params', 'vibration.lines', p('vibration.lines'))])
    add('vib_all', 'vibration (below 100 Hz, roll-off, floor, cut-off, line)',
        [('params', 'vibration.' + k, p('vibration.' + k)) for k in ('A100', 'a', 'Ahf', 'fhf', 'lines')])
    add('las_S0', 'GHz-reference pedestal (with its corner and roll-off)',
        [('params', 'laser.pedestal.' + k, p('laser.pedestal.' + k)) for k in ('S0', 'ffl', 'fbw')])
    add('las_Snu', 'laser frequency noise x path mismatch', [('params', 'laser.Snu', p('laser.Snu')), ('params', 'laser.dL', p('laser.dL'))])
    add('las_line', 'acoustic mirror line', [('params', 'laser.lines', p('laser.lines'))])
    add('las_h2', 'beam-path phase wander (with its roll-off)', [('params', 'laser.h2_free', p('laser.h2_free')), ('params', 'laser.fac', p('laser.fac'))])
    add('se_geom', 'wrapper scattering geometry factor 1.5', [('params', 'wrapper.se_geom_factor', p('wrapper.se_geom_factor'))])
    add('rwa', 'RWA-breakdown residual', [('cfg', 'e2e20.rwa_residual', True), ('e2e', 'rwa', True)])
    if env == 'rt':
        r2c = json.load(open(os.path.join(X, 'cfg', 'E2E21_RT.json')))
        r2 = r2c['params']
        add('rt_sigma_cal', 'RT extra: calibration residual 30 Hz', [('params', 'freqcal.sigma_cal_Hz', r2['freqcal']['sigma_cal_Hz'])])
        add('rt_t_F', 'RT extra: recalibration interval 15 s', [('cfg', 'e2e20.drop', [])])
        add('rt_stray_drift', 'RT extra: stray drift 1 V/m/h (with its stray sigma)', [('params', 'stray.drift_Vpm_per_h', r2['stray']['drift_Vpm_per_h']),
                                                                                    ('e2e', 'stray_sigma', float(r2c['cli']['stray']))])
        add('rt_line31k', 'RT extra: 31 kHz pickup line', [('params', 'electrode.lines', r2['electrode']['lines'])])
        add('rt_extras_all', 'RT extras together', [('params', 'freqcal.sigma_cal_Hz', r2['freqcal']['sigma_cal_Hz']), ('cfg', 'e2e20.drop', []),
                                                     ('params', 'stray.drift_Vpm_per_h', r2['stray']['drift_Vpm_per_h']),
                                                     ('e2e', 'stray_sigma', float(r2c['cli']['stray'])),
                                                     ('params', 'electrode.lines', r2['electrode']['lines'])])
    allov = []
    seen = set()
    for nm, desc, ovs in C:
        if nm in ('vib_A100', 'vib_Ahf', 'vib_line', 'rt_extras_all') or nm.startswith('rt_'):
            continue
        for o in ovs:
            if (o[0], o[1]) not in seen:
                allov.append(o)
                seen.add((o[0], o[1]))
    add('all_e2e20', 'all E2E20-pruned inputs restored together', allov)
    if env == 'rt':
        add('all_plus_rt', 'all pruned inputs + RT extras', allov + [o for o in C if o[0] == 'rt_extras_all'][0][2])
    return C


def stage_pruned():
    fn = os.path.join(OUT, 'pruned_at_designs.json')
    R = rd(fn, dict(doc=pruned_cases.__doc__, rows={}, base={}))
    pts = [('E2E22', 'k12'), ('E2E22R', 'rt'), ('seed_conventional', 'k12'), ('seed_conventional', 'rt'), ('E2E22', 'rt'), ('E2E22R', 'k12'),
           ('E2E23B2', 'k12'), ('E2E23R', 'rt')]                         # 12/16: the printed designs, own environment only
    if os.environ.get('PRUNED_ONLY'):
        pts = [p for p in pts if p[0] in os.environ['PRUNED_ONLY'].split(',')]
    for name, env in pts:
        if name == 'seed_conventional':
            D, pr = S.load('seed'), dict(CONV, rho=1.0)
        else:
            D = S.load(name)
            p = D['cert']['points'][f'best@{env}']
            pr = dict(a2=p['a2'], T=p['T_us'] * 1e-6, tau=None, t_w=None, t_gap=None, rho='loop')
        key = f'{name}@{env}'
        if key not in R['base']:
            v = S.evaluate(D, env, pr['a2'], pr['T'], tau=pr['tau'], t_w=pr['t_w'], t_gap=pr['t_gap'], rho=pr['rho'])
            R['base'][key] = dict(r=float(v['r_lin']), channels=v['channels'])
            S.jdump(R, fn)
        r0 = R['base'][key]['r']
        for nm, desc, ovs in pruned_cases(env):
            k = f'{nm}|{key}'
            if k in R['rows']:
                continue
            try:
                v = S.evaluate(D, env, pr['a2'], pr['T'], tau=pr['tau'], t_w=pr['t_w'], t_gap=pr['t_gap'], rho=pr['rho'], overrides=ovs)
                R['rows'][k] = dict(case=nm, desc=desc, point=key, r=float(v['r_lin']), dr_rel=float(v['r_lin']) / r0 - 1, channels=v['channels'])
            except Exception as ex:                                        # noqa: BLE001
                R['rows'][k] = dict(case=nm, desc=desc, point=key, err=str(ex)[:200])
            S.jdump(R, fn)
            log(f"pruned {k}: dr/r {R['rows'][k].get('dr_rel', float('nan')) * 100:+.4f} %")
    log('pruned done')


# ======================================================================================================================== gradient check
def stage_grad():
    """autograd (one forward + one backward of the objective) vs central finite differences of J = ln r at the certified point of each
    design in its own environment: ln a2, ln T, ln tau, ln t_w (t_w = 6 us is the top node of the wrapper-filter table: one-sided from
    below), random directions of C and Q (elementwise relative), the pure-c22 direction (moves Omega_rf)."""
    import torch
    from torchphys import objective3 as O3
    fn = os.path.join(OUT, 'grad_check_designs.json')
    R = rd(fn, dict(doc=stage_grad.__doc__, designs={}))
    for name, env in (('E2E22', 'k12'), ('E2E22R', 'rt')):
        if R['designs'].get(name, {}).get('done'):
            continue
        D = S.load(name)
        p = D['cert']['points'][f'best@{env}']
        a2, T = p['a2'], p['T_us'] * 1e-6
        base = dict(a2=a2, T=T, tau=D['tau'], t_w=D['t_w'], t_gap=D['t_gap'])
        v0 = S.evaluate(D, env, a2, T, want_grad=True)
        J0 = float(v0['J_dc'])
        rows = []

        def J(**kw):
            x = dict(base, **kw)
            return float(S.evaluate(D, env, x['a2'], x['T'], tau=x['tau'], t_w=x['t_w'], t_gap=x['t_gap'], C=kw.get('C'), Q=kw.get('Q'))['J_dc'])

        def add(nm, h, ad, fd):
            rows.append(dict(name=nm, h=h, autograd=ad, fd=fd, rel=abs(ad - fd) / max(abs(fd), 1e-300)))
            log(f'grad {name} {nm} h {h:g}: autograd {ad:+.6e} FD {fd:+.6e} rel {rows[-1]["rel"]:.1e}')
            R['designs'][name] = dict(env=env, J=J0, rows=rows, done=False)
            S.jdump(R, fn)
        for nm, k, key in (('ln a2', 'a2', 'dJ_dlna2'), ('ln T', 'T', 'dJ_dlnT'), ('ln tau (ramp)', 'tau', 'dJ_dlntau')):
            h = 1e-4
            add(nm, h, float(v0[key]), (J(**{k: base[k] * math.exp(h)}) - J(**{k: base[k] * math.exp(-h)})) / (2 * h))
        h = 1e-4
        add('ln t_w (one-sided below the 6-us node)', h, float(v0['dJ_dlntw']), -(J(t_w=base['t_w'] * math.exp(-h)) - J0) / h)
        h = 1e-8
        add('t_gap (one-sided above the 0 bound; per s)', h, float(v0['dJ_dtgap']), (J(t_gap=base['t_gap'] + h) - J0) / h)
        objs, dFdQ = v0['_objs'], v0['_dFdQ']
        C0, Q0 = D['C'], D['Q']
        gC = -np.asarray(dict(objs)['Fj'], float).reshape(np.shape(C0))
        gQ = -np.asarray(dFdQ, float).reshape(4, 4)
        rng = np.random.default_rng(28)
        u = rng.standard_normal(np.shape(C0)) * np.asarray(C0, float)
        w = rng.standard_normal((4, 4))
        w = 0.5 * (w + w.T) * np.asarray(Q0, float).reshape(4, 4)
        h = 1e-5
        add('multipoles C, random direction', h, float((gC * u).sum()), (J(C=C0 + h * u) - J(C=C0 - h * u)) / (2 * h))
        add('noise tensor Q, random direction', h, float((gQ * w).sum()), (J(Q=Q0 + h * w) - J(Q=Q0 - h * w)) / (2 * h))
        Ct = torch.tensor(np.asarray(C0, float), dtype=torch.float64, requires_grad=True)
        c22 = O3.P.rf_coeffs(Ct)['C22'].abs() / O3.KAPPA2
        (gc,) = torch.autograd.grad(c22, Ct)
        gc = gc.numpy()
        d = gc * float(c22) / float((gc ** 2).sum())
        h = 1e-4
        add('ln c22 (RF strength, moves Omega_rf)', h, float((gC * d).sum()), (J(C=C0 + h * d) - J(C=C0 - h * d)) / (2 * h))
        R['designs'][name] = dict(env=env, point=f'best@{env}', J=J0, rows=rows, max_rel=max(r_['rel'] for r_ in rows), done=True,
                                  scalars={k: float(v0[k]) for k in v0 if k.startswith('dJ_')})
        S.jdump(R, fn)
    log('grad done')


# ======================================================================================================================== traces
def stage_traces():
    import re
    E = S.E2E
    RUNS_T = tuple(os.environ.get('TRACE_RUNS', 'E2E23B2,E2E23R').split(','))      # 12/16: the manuscript campaigns (were E2E22, E2E22R)
    out = dict(doc=f'per-iteration traces of the {RUNS_T[0]} (12 K) and {RUNS_T[1]} (RT) campaigns (loop mesh, raw; metrics.csv + scalars18)', runs={})
    tim = dict(doc='per-iteration wall time of the campaigns (metrics.csv t_iter, Lambda driver) and the breakdown printed in log.txt', runs={})
    cols = ('it', 'r_lin', 'a2', 'T_us', 'tau_us', 'rho_raman', 'z_ion_um', 'C22', 'f_gate_MHz', 'V_rf_star', 'q_Ba_star', 'f_rad_Yb_MHz',
            'Hx', 'Hz', 'ZZ', 'r_pos', 'r_heat', 'r_dw', 'r_laser', 'r_se', 'r_spec', 'r_freq', 'r_kerr', 'r_rwa', 'sigE_Vm', 'Gam_gate',
            'nbar_gate', 'eta_g', 'N', 't_iter', 'dmin_um', 'gap_max_um', 'pad_w_min_um', 'drc_ok', 'policy_feasible')
    for run in RUNS_T:
        rows = list(csv.DictReader(open(os.path.join(E, 'runs', run, 'metrics.csv'))))
        tr = {c: [] for c in cols}
        for r_ in rows:
            for c in cols:
                x = r_.get(c, '')
                try:
                    tr[c].append(float(x))
                except ValueError:
                    tr[c].append(None if x in ('', 'nan') else x)
        tr['a2_C2ref'] = [None if a is None else a / C2 for a in tr['a2']]
        tr['lambda_nm'] = [None if r_ is None else S.lam_nm(r_) for r_ in tr['rho_raman']]
        d = os.path.join(S.CO, 'runs_anh', run)
        tw, tg = [], []
        for it in tr['it']:
            f = os.path.join(d, f'scalars18_it{int(it)}.json')
            if os.path.exists(f):
                s = json.load(open(f))
                tw.append(s['t_w'] * 1e6)
                tg.append(s['t_gap'] * 1e6)
            else:
                tw.append(None)
                tg.append(None)
        tr['t_w_us'], tr['t_gap_us'] = tw, tg
        frf = {}
        lg = os.path.join(E, 'runs', run, 'stdout.txt')
        if os.path.exists(lg):
            it_cur = None
            for line in open(lg, errors='ignore'):
                m = re.search(r'\bit\s+(-?\d+)\b', line)
                if m:
                    it_cur = int(m.group(1))
                m2 = re.search(r'f_rf[ _=:]*([0-9.]+)\s*MHz', line)
                if m2 and it_cur is not None:
                    frf[it_cur] = float(m2.group(1))
        tr['f_rf_MHz'] = [frf.get(int(it)) for it in tr['it']]
        out['runs'][run] = tr
        ti = [x for x in tr['t_iter'][1:] if isinstance(x, float)]
        tim['runs'][run] = dict(n=len(ti), median_s=float(np.median(ti)) if ti else None, mean_s=float(np.mean(ti)) if ti else None,
                                total_h=float(np.sum(ti)) / 3600 if ti else None, breakdown_median_s={})
        for c in ('t_obj', 'fab_t_s', 'jn_t_s', 'tie_t_s'):   # objective fwd + bwd, fabrication closure, Jacobian / adjoint, tie (metrics.csv)
            xs = []
            for r_ in rows[1:]:
                try:
                    xs.append(float(r_.get(c, '')))
                except ValueError:
                    pass
            xs = [x for x in xs if math.isfinite(x)]
            if xs:
                tim['runs'][run]['breakdown_median_s'][c] = float(np.median(xs))
        nb = [float(r_['n_bem_fwd']) for r_ in rows if r_.get('n_bem_fwd') not in (None, '', 'nan')]
        tim['runs'][run]['bem_forward_solves_per_iteration'] = (nb[-1] - nb[0]) / (len(nb) - 1) if len(nb) > 1 else None
    S.jdump(out, os.path.join(OUT, 'traces.json'))
    S.jdump(tim, os.path.join(OUT, 'timing.json'))
    log('traces done', {k: v['median_s'] for k, v in tim['runs'].items()})


if __name__ == '__main__':
    st = sys.argv[1]
    dict(budgets=stage_budgets, gaindec_coarse=stage_gaindec_coarse, gaindec_reverse=stage_gaindec_reverse, gaindec_adam=stage_gaindec_adam, gaindec_cd=stage_gaindec_cd, gaindec_polish=stage_gaindec_polish, gaindec_zext=stage_gaindec_zext,
         a2scan=stage_a2scan, sens=stage_sens, envmap=stage_envmap, pruned=stage_pruned, grad=stage_grad, traces=stage_traces)[st]()
