"""head_guard.py (2026-11-06) -- the certifier's feasibility floors held by the loop itself: shim headroom (heads >= 600 V/m) and C22.
E2E22S it 204 and E2E22S2 it 204 (drc40 tuning of E2E22 it 199): heads 603/646 -> 461/368 and 611/678 -> 517/486 V/m in one iteration,
then <= 415/253 V/m, below the certifier's 600 V/m at every a2.  Mechanism: two of the four DC bias groups sit on the +-12 V box (OUT +12,
TOW -12), the bias policy then fixes IN and GND by d10 = 0, d20 = a2, and the drc40 forcing moved v_IN 6.7 -> 10.2 -> 11.6 V (IN toward its
rail) in two steps.  The head rows are linear in the step and the headroom is not (rail approach, LP-vertex and policy active-set switches):
predicted 611/673, evaluated 517/486 V/m.  E2E7's scalar block then held a2, because every trial move failed its feasibility test on the C22
floor, which a2 does not change (C22 0.5650 < 0.5655 from it 203), although a2 is a lever (it 203: heads 603/646 at 1.233 C2ref, 717/724 at
1.30; it 204: 786/661 at 1.60).  The same tuning ran C22 down to the RF rows' target 0.999 x c22_floor = 0.56494 (E2E22SR its 201-220:
0.56497), below the certifier's hard floor 0.5655: the loop's C22 floor norm['C22_0'] is raised to C22_LOOP = 0.5665 at run start (RF rows
0.999 x 0.5665 = 0.56593, restore band 0.998 x 0.5665 = 0.56537); the C32 / C42 caps keep their --c22-floor 0.5655 values (set at init).
Parts (installed by e2e23g_driver.py):
  1. a2 restore, after the scalar block: if both heads at the current (a2, z) are not >= head_min + head_margin with ZZ >= zz_target and a
     feasible bias policy, the scalar block's a2 move is undone when the previous a2 meets that, else a2 moves to the nearest point of a log
     grid on [a2 / A2_SPAN, a2 x A2_SPAN] within [a2_min, a2_hi] that meets it (a point whose grid neighbours meet it too is preferred).
     Heads / ZZ are LP / eigenvalue functions of this iteration's C: no physics evaluation.  The a2 Adam moments are reset on a restore.
  2. step guard (trust region): an evaluated candidate with min(Hx, Hz) < head_min, or |C22| < C22_GUARD, is REJECTED unless the kept
     iterate is itself below that floor and the candidate improves on it.  Rejection = the loop's failed-evaluation path (state kept, DC lr
     halved, DC Adam moments restored, no re-simulation) + the RF Adam state, scalars, z, wrapper-timing and lambda states restored to the
     kept iterate's + the evaluator's fallbacks pointed back at the kept evaluation + the candidate persisted (cand_it<it>.pkl: phi,
     podium, DC spec, values, C, Q, scalars) + the next proposal scaled by S (x0.5 per rejection, >= S_MIN; x2 per accepted iteration up
     to 1).  The scaled RF step is phi + S (phi_new - phi) and the scaled DC step S x the projected knot move: convex combinations of the
     kept geometry and the proposal, so linear rows met at both stay met.
  3. stall stop (revs 1-3; removed in rev 4, item 7): N_STALL consecutive rejections -> marker HEAD_GUARD_STALL and RuntimeError.
  4. (11/06 rev 2) step-scale model.  E2E22S3 its 205-210: the heads fall superlinearly with the step scale (same proposal: min head
     -11 V/m at S 0.25, -66 at 0.5, -388 at 1; the linear head rows predicted 1/2 to 1/10 of that), so "x2 per accepted iteration" made
     every second proposal fail.  Each evaluation now fits drop = c S^2 (drop = min head at the RF step, after the a2 restore, minus the
     candidate's min head) and the next step uses S = min(policy S, sqrt(SAFETY x (min head at that step - head_min) / c)), within
     [S_MIN, 1]; the policy S is x2 (<= 1) after an accepted and x0.5 after a rejected evaluation, of the scale actually used.  A
     candidate whose heads did not fall clears the model.
  5. (11/06 rev 2) loop-to-fine head offset: the fine certification mesh gives lower heads than the loop mesh (feas_mon.py, E2E22S3 its
     204 / 209 at a2 1.297 C2ref: loop 671/679 and 625/603, fine 575/577 and 507/473 V/m), so the a2 restore can aim at head_min +
     head_margin + head_extra (run folder head_guard_cfg.json {"head_extra_vm": ...}, default 0): the loop then sits at an a2 the
     certifier can use, with that much more slack for the step.  The head rows and the step guard keep head_min (+ head_margin).
  6. (11/06 rev 3) heads restore.  E2E22S3 its 214-217 (drc40 closure PASS from it 214, forcing rows idle): every objective step still
     lowered the heads at all a2 (best min head 786 -> 600 V/m in four accepted steps; the linear head rows predicted ~0), until no a2
     met 640 V/m and the step scale sat at S_MIN.  When the a2 restore finds no a2 meeting its target and the min head is below
     head_min + head_margin (and the C22 restore is not active), the iteration is a heads restore: the RF step descends
     g_clean = -dH/dphi of the binding head (RF Adam moments reset, as the loop's C22 restore) and the DC step is the normalised
     +dH/da of that head (HR_DC_STEP max knot move, as the loop's C2max restore), both under the iteration's rows, scaled by S_restore
     (x2 per accepted, x0.5 per rejected restore; the drop model is not used or refitted).  A restore candidate is accepted only if it
     raises the kept iterate's min head (and passes the step guard).
  7. (11/06 rev 4) heads restore OFF by default (head_guard_cfg.json {"heads_restore": true} re-enables it) and no stall stop.
     E2E22S3 its 221-223: restore candidates 361/323 and 671/599 V/m (from 629) rejected, the third +53 V/m; objective steps at
     S 0.06-0.08 (its 228-230) raised the min head as often.  Column swap of cand_it221 / cand_it222 into C_it220 (one column at a time):
     C changes <= 0.3 % move the heads 661/632 -> 361/323 V/m, so neither the head rows nor -dH/dphi give a reliable direction.  After
     N_STALL consecutive rejections the run goes on (state kept, step at S_MIN; logged, recorded kind='stall'), so the run reaches its
     last iterate; a stall marker would stop it with no final iterate.
State in head_guard_state.json, one line per evaluation in head_guard.jsonl."""
import copy
import json
import math
import os
import pickle
import sys
import time

import numpy as np

S_MIN = 1.0 / 32
N_STALL = 6
C22_GUARD = 0.5655          # e2e7_certify.C22_FLOOR (the certifier's hard floor), applied on the loop mesh
C22_LOOP = 0.5665           # the loop's C22 floor (norm['C22_0']): rows and restore band above C22_GUARD
A2_SPAN = 1.6               # a2 restore grid: [a2 / A2_SPAN, a2 x A2_SPAN] within [a2_min, a2_hi]
N_GRID = 41
SAFETY = 0.8                # step-scale model: use at most this fraction of the head slack (min head - head_min) per step
ST = dict(S=1.0, consec=0, rejected=0, accepted=0, ready=False, keep=None, phi_new=None, rf_state=None, built=None, dc_armed=False,
          c=None, h_pre=None, S_used=None, h_rows=None, S_restore=0.5, restore_failed=False, hrestore=None, mode='step')
SAVED = ('S', 'consec', 'rejected', 'accepted', 'c', 'S_restore')
HR_DC_STEP = 2e-3           # heads restore: max DC knot move (mm) of the normalised head-gradient step, before S_restore
CFG = dict(head_extra_vm=0.0, heads_restore=False)


def _log(self, m):
    self._log(m)


def _save_state(self):
    s = {k: ST[k] for k in SAVED}
    json.dump(s, open(os.path.join(self.outdir, 'head_guard_state.json'), 'w'), indent=1)


def _record(self, **kw):
    with open(os.path.join(self.outdir, 'head_guard.jsonl'), 'a') as f:
        f.write(json.dumps(dict(t=time.strftime('%Y-%m-%d %H:%M:%S'), **kw)) + '\n')


def _next_it(self):
    rows = getattr(self, 'rows', None) or []
    return int(rows[-1]['it']) + 1 if rows else int(getattr(self, 'it0', 0))


def _snap(self):
    m18, m19 = sys.modules.get('e2e18_driver'), sys.modules.get('e2e19_driver')
    return dict(scal=dict(self.scal), z=float(getattr(self, 'z', self.scal.get('z', 0.0))),
                sadam=copy.deepcopy(getattr(self, 'sadam', None)), sadam7=copy.deepcopy(getattr(self, 'sadam7', None)),
                e18=copy.deepcopy(m18.STATE) if m18 is not None and hasattr(m18, 'STATE') else None,
                e19=copy.deepcopy(m19.STATE19) if m19 is not None and hasattr(m19, 'STATE19') else None)


def _restore(self, s):
    AD = sys.modules['anh_driver']
    self.scal.update(s['scal'])                     # in place: the evaluator holds the same dict
    for k in ('sadam', 'sadam7'):
        if s[k] is not None:
            setattr(self, k, copy.deepcopy(s[k]))
    if abs(float(getattr(self, 'z', s['z'])) - s['z']) > 0.0:
        self.z = s['z']
        self.scal['z'] = self.z
        self.ion = AD.set_ion_height(self.z)
        AD.update_capsule(self.z, self.a.capsule_half)
    m18, m19 = sys.modules.get('e2e18_driver'), sys.modules.get('e2e19_driver')
    if s['e18'] is not None:
        m18.STATE.clear(); m18.STATE.update(copy.deepcopy(s['e18']))
    if s['e19'] is not None:
        m19.STATE19.clear(); m19.STATE19.update(copy.deepcopy(s['e19']))


def _keep(self, r):
    v = r['values']
    ST['keep'] = dict(r=r, hm=float(min(v['Hx'], v['Hz'])), c22=float(abs(v['C22'])), snap=_snap(self))


# ------------------------------------------------------------------------------------------------ 1. a2 restore
def restore_a2(self, v, a2_before):
    import e2e_objective2 as O2
    import anh_objective as AO
    from torchphys import objective3 as B3
    a = self.a
    if a.scal_off or a.head_min <= 0:
        return
    st = self.ev.state.get(id(v))
    if st is None or st[0] is not v:
        return
    _, C, Q, spec = st
    dz = float(getattr(self, 'scal_info', {}).get('scal_dz_um', 0.0))
    Cz = AO.translate_C_z(C, dz) if dz != 0.0 else C
    tgt = a.head_min + a.head_margin + float(CFG['head_extra_vm'])

    def test(x):
        hx, hz, ok = O2.heads(Cz, x, spec)
        zz = B3.zz_at(Cz, x, spec)
        return bool(ok) and min(hx, hz) >= tgt and zz['ZZ'] >= a.zz_target, hx, hz, zz['ZZ'], bool(ok)
    a2c = float(self.scal['a2'])
    ok0, hx0, hz0, zz0, _ = test(a2c)
    if ok0:
        return
    t0 = time.time()
    lo = a.a2_min_rel * O2.C2_REF
    hi = min(a.a2_max_rel * O2.C2_REF, float(v.get('C2max_e2e', np.inf)) / ((1.0 + a.c2_margin) * (1.0 + a.a2_reach_buffer)))
    pick, how = None, ''
    if abs(math.log(a2c / a2_before)) > 1e-9 and lo <= a2_before <= hi:
        okb, hxb, hzb, zzb, _ = test(a2_before)
        if okb:
            pick, how, hp = a2_before, 'scalar-block a2 move undone', (hxb, hzb, zzb)
    res, grid = [], None
    if pick is None:
        g_lo, g_hi = max(lo, a2c / A2_SPAN), min(hi, a2c * A2_SPAN)
        if g_hi > g_lo:
            grid = np.geomspace(g_lo, g_hi, N_GRID)
            res = [test(float(x)) for x in grid]
            ok = np.array([q[0] for q in res])
            inner = ok & np.r_[False, ok[:-1]] & np.r_[ok[1:], False]
            for mask, lab in ((inner, 'interior of a feasible run'), (ok, 'isolated feasible point')):
                if mask.any():
                    i = int(np.argmin(np.where(mask, np.abs(np.log(grid / a2c)), np.inf)))
                    pick, how, hp = float(grid[i]), f'nearest grid point, {lab}', res[i][1:]
                    break
    if pick is None and res:                                          # 6.: no a2 meets the target -> the a2 of the largest min head
        cand = [(min(q[1], q[2]), i) for i, q in enumerate(res) if q[4] and q[3] >= a.zz_target]
        if cand and max(cand)[0] > min(hx0, hz0) + 1.0:
            ib = max(cand)[1]
            pick, how, hp = float(grid[ib]), 'no a2 meets the target: a2 of the largest min head', res[ib][1:]
            ST['restore_failed'] = True
    dt = time.time() - t0
    if pick is None:
        self._log(f'    [head guard] a2 restore: heads {hx0:.0f}/{hz0:.0f} V/m (ZZ {zz0:+.2f}) at a2 {a2c / O2.C2_REF:.3f} C2ref below the target '
                  f'{tgt:.0f}; no a2 in [{max(lo, a2c / A2_SPAN) / O2.C2_REF:.3f}, {min(hi, a2c * A2_SPAN) / O2.C2_REF:.3f}] C2ref meets it '
                  f'({dt:.1f}s): a2 kept (the head rows and the step guard act)')
        _record(self, kind='a2_restore', it=_next_it(self), ok=False, a2_rel=a2c / O2.C2_REF, heads=[hx0, hz0])
        ST['restore_failed'] = True
        return
    self.scal['a2'] = pick
    if getattr(self, 'sadam7', None) is not None:
        m, s2 = list(self.sadam7['m']), list(self.sadam7['v'])
        m[0], s2[0] = 0.0, 0.0
        self.sadam7 = dict(self.sadam7, m=m, v=s2)
    v['Hx'], v['Hz'], v['ZZ'], v['a2'] = float(hp[0]), float(hp[1]), float(hp[2]), pick
    si = getattr(self, 'scal_info', None)
    if isinstance(si, dict):
        si.update(scal_acc=True, scal_da2_rel=float(pick / a2_before - 1), head_restore=True)
    self._dyn_floor()
    self._log(f'    [head guard] a2 restore: heads {hx0:.0f}/{hz0:.0f} V/m (ZZ {zz0:+.2f}) at a2 {a2c / O2.C2_REF:.3f} C2ref < target {tgt:.0f} -> '
              f'a2 {pick / O2.C2_REF:.3f} C2ref ({how}): heads {hp[0]:.0f}/{hp[1]:.0f} V/m, ZZ {hp[2]:+.2f} MHz^2; a2 Adam moments reset ({dt:.1f}s)')
    _record(self, kind='a2_restore', it=_next_it(self), ok=True, a2_from_rel=a2c / O2.C2_REF, a2_rel=pick / O2.C2_REF, heads_from=[hx0, hz0],
            heads=[float(hp[0]), float(hp[1])], how=how)


# ------------------------------------------------------------------------------------------------ 2. step guard
def _fit(hm):
    """step-scale model drop = c S^2 from this evaluation (4.): (drop, c) or (drop, None) when the heads did not fall."""
    S, h0 = ST.get('S_used'), ST.get('h_pre')
    if S is None or h0 is None or not np.isfinite(h0):
        return None, ST.get('c')
    if ST.get('mode') == 'restore':                                   # heads-restore candidate: not a sample of the step's head drop
        return float(h0 - hm), ST.get('c')
    drop = float(h0 - hm)
    ST['c'] = drop / S ** 2 if drop > 0 else None
    return drop, ST['c']


def _reject(self, r, why):
    k = ST['keep']
    it = _next_it(self)
    pb = ST['built']
    cand = dict(it=it, why=why, S=ST['S'], values={kk: (float(x) if isinstance(x, (int, float, np.floating)) else x) for kk, x in r['values'].items()
                                                    if isinstance(x, (int, float, np.floating, str, list))},
                C=np.asarray(r.get('C')), Q=np.asarray(r.get('Q')) if r.get('Q') is not None else None, scal=dict(self.scal),
                z=float(getattr(self, 'z', np.nan)), phi=None if pb is None else np.asarray(pb[0]),
                podium_wkt=None if pb is None else getattr(pb[1], 'wkt', None), spec=None if pb is None else pb[2])
    try:
        pickle.dump(cand, open(os.path.join(self.outdir, f'cand_it{it}.pkl'), 'wb'))
    except Exception as ex:                                           # the spec object may not pickle: keep the rest
        cand['spec'] = repr(type(cand['spec']))
        pickle.dump(cand, open(os.path.join(self.outdir, f'cand_it{it}.pkl'), 'wb'))
        self._log(f'    [head guard] candidate spec not picklable ({str(ex)[:80]}): saved without it')
    _restore(self, k['snap'])
    if ST['rf_state'] is not None:
        self.rf.load(copy.deepcopy(ST['rf_state']))
    kr = k['r']
    ev = self.ev
    ev.last_values, ev.last_gphi, ev.last_ga, ev.last_C = dict(kr['values']), dict(kr['g_phi']), dict(kr['g_a']), kr['C']
    S0 = ST['S_used'] if ST.get('S_used') is not None else ST['S']
    drop, c = _fit(float(min(r['values']['Hx'], r['values']['Hz'])))
    if ST.get('mode') == 'restore':
        ST['S_restore'] = max(S_MIN, 0.5 * S0)
    else:
        ST['S'] = max(S_MIN, 0.5 * S0)
    ST['consec'] += 1
    ST['rejected'] += 1
    _save_state(self)
    self._log(f'    [head guard] REJECTED candidate it {it}: {why}; kept iterate heads {k["hm"]:.0f} V/m, C22 {k["c22"]:.5f}; state, scalars and '
              f'RF Adam restored, candidate in cand_it{it}.pkl; {"heads-restore " if ST.get("mode") == "restore" else ""}step scale {S0:.3f} -> '
              f'{ST["S_restore"] if ST.get("mode") == "restore" else ST["S"]:.3f} ({ST["consec"]} consecutive)'
              + (f'; head drop {drop:.0f} V/m -> model c {c:.0f} V/m per S^2' if drop is not None and c is not None else ''))
    _record(self, kind='eval', it=it, accepted=False, why=why, S=S0, S_next=ST['S'], heads=[float(r['values']['Hx']), float(r['values']['Hz'])],
            C22=float(abs(r['values']['C22'])), r=float(r['values']['r']), h_pre=ST.get('h_pre'), drop=drop, c=c)
    if ST['consec'] >= N_STALL:                                       # 7. no stop: the kept iterate stays the state, the step stays small
        self._log(f'    [head guard] {ST["consec"]} consecutive rejections at it {it}: kept iterate stays the state; next step at scale '
                  f'{ST["S"]:.3f} (run continues)')
        _record(self, kind='stall', it=it, consec=ST['consec'], S_next=ST['S'])
    out = dict(r)
    out['failed'] = True
    return out


def guard_eval(self, r):
    a = self.a
    if not ST['ready']:                                               # the initial / resume evaluation: the kept state
        ST['ready'] = True
        if not r.get('failed'):
            _keep(self, r)
            v = r['values']
            self._log(f"    [head guard] kept iterate: heads {v['Hx']:.0f}/{v['Hz']:.0f} V/m, C22 {abs(v['C22']):.5f}; floors heads >= "
                      f"{a.head_min:.0f}, C22 >= {C22_GUARD}; step scale {ST['S']:.3f}")
        return r
    if r.get('failed'):
        if ST['keep'] is not None:
            _restore(self, ST['keep']['snap'])
            if ST['rf_state'] is not None:
                self.rf.load(copy.deepcopy(ST['rf_state']))
        _record(self, kind='eval', it=_next_it(self), accepted=False, why='evaluation failed')
        return r
    v = r['values']
    hm, c22 = float(min(v['Hx'], v['Hz'])), float(abs(v['C22']))
    k = ST['keep']
    why = []
    if hm < a.head_min and not (k['hm'] < a.head_min and hm > k['hm'] + 1.0):
        why.append(f"heads {v['Hx']:.0f}/{v['Hz']:.0f} V/m < {a.head_min:.0f}")
    if c22 < C22_GUARD and not (k['c22'] < C22_GUARD and c22 > k['c22'] + 1e-5):
        why.append(f'C22 {c22:.5f} < {C22_GUARD}')
    h_ref = ST['h_pre'] if ST.get('h_pre') is not None else k['hm']     # min head at this candidate's a2 before the step
    if ST.get('mode') == 'restore' and hm <= h_ref + 1.0:
        why.append(f"heads restore did not raise the min head ({hm:.0f} <= {h_ref:.0f} V/m before the step)")
    if why:
        return _reject(self, r, ', '.join(why))
    S0 = ST['S_used'] if ST.get('S_used') is not None else ST['S']
    drop, c = _fit(hm)
    if ST.get('mode') == 'restore':
        ST['S_restore'] = min(1.0, 2.0 * S0)
        self._log(f"    [head guard] heads restore accepted at scale {S0:.3f}: min head {h_ref:.0f} -> {hm:.0f} V/m; restore scale {ST['S_restore']:.3f}")
    else:
        ST['S'] = min(1.0, 2.0 * S0)
    ST['consec'] = 0
    ST['accepted'] += 1
    _keep(self, r)
    _save_state(self)
    _record(self, kind='eval', it=_next_it(self), accepted=True, S=S0, S_next=ST['S'], heads=[float(v['Hx']), float(v['Hz'])], C22=c22,
            r=float(v['r']), h_pre=ST.get('h_pre'), drop=drop, c=c)
    if ST.get('mode') != 'restore' and (S0 < 1.0 or c is not None):
        self._log(f"    [head guard] accepted at step scale {S0:.3f}: heads {v['Hx']:.0f}/{v['Hz']:.0f} V/m, C22 {c22:.5f}; policy scale {ST['S']:.3f}"
                  + (f'; head drop {drop:.0f} V/m -> model c {c:.0f} V/m per S^2' if c is not None else '; heads did not fall: model cleared'))
    return r


# ------------------------------------------------------------------------------------------------ install
def _wrap_project(W, log):
    cls = type(W)
    if getattr(cls.project, '_head_guard', False):
        return
    prev = cls.project

    def project(self_w, a_):
        if ST['dc_armed'] and np.any(np.asarray(a_) != 0.0):
            ST['dc_armed'] = False
            x = prev(self_w, a_)
            S = ST['S_used'] if ST.get('S_used') is not None else ST['S']
            if S < 1.0:
                x = S * np.asarray(x, float)
                log(f'    [head guard] step scale {S:.3f}: DC knot move x {S:.3f} (|knot move| {np.abs(x).max() * 1e3:.2f} um)')
            return x
        return prev(self_w, a_)
    for att in ('_elastic', '_fastloop'):
        if hasattr(prev, att):
            setattr(project, att, getattr(prev, att))
    project._head_guard = True
    cls.project = project
    log('    [head guard] DC projection wrapped (outermost): the main DC step is scaled by the step scale')


def install(D5, D7, log=print):
    """D5 = e2e5_driver (E2E5Campaign.run), D7 = e2e7_driver (E2E7Campaign._scalar_block, outermost)."""
    if getattr(D7.E2E7Campaign._scalar_block, '_head_guard', False):
        return
    blk0 = D7.E2E7Campaign._scalar_block

    def _scalar_block(self, v):
        a2b = float(self.scal['a2'])
        blk0(self, v)
        restore_a2(self, v, a2b)
    _scalar_block._head_guard = True
    D7.E2E7Campaign._scalar_block = _scalar_block

    run0 = D5.E2E5Campaign.run

    def run(self):
        st = os.path.join(self.outdir, 'head_guard_state.json')
        mk = os.path.join(self.outdir, 'HEAD_GUARD_STALL')
        if os.path.exists(mk):
            raise RuntimeError(f'head_guard: stall marker present ({open(mk).read().strip()}); remove it after fixing the cause')
        if os.path.exists(st):
            ST.update(json.load(open(st)))
        cf = os.path.join(self.outdir, 'head_guard_cfg.json')
        if os.path.exists(cf):
            CFG.update(json.load(open(cf)))
        lg = self._log
        if self.norm:
            c0 = float(self.norm['C22_0'])
            self.norm['C22_0'] = max(c0, C22_LOOP)
            lg(f"[head guard] loop C22 floor {c0:.5f} -> {self.norm['C22_0']:.5f} (RF rows {(1 - 0.5 * self.a.floor_tol) * self.norm['C22_0']:.5f}, "
               f"restore band {(1 - self.a.floor_tol) * self.norm['C22_0']:.5f}; certifier floor {C22_GUARD}); RF caps unchanged "
               f"(cap3 {self.rf.cap3:.4e}, cap4 {self.rf.cap4:.4e})")
        lg(f'[head guard] installed: a2 restore to heads >= head_min + head_margin + head_extra = {self.a.head_min:.0f} + {self.a.head_margin:.0f} + '
           f'{float(CFG["head_extra_vm"]):.0f} V/m (grid x/{A2_SPAN} '
           f'.. x{A2_SPAN}, {N_GRID} points); step guard heads >= {self.a.head_min:.0f} V/m, C22 >= {C22_GUARD} (loop mesh; c22_floor '
           f'{self.a.c22_floor}); rejected step -> state kept, next step x0.5 (>= {S_MIN:.4f}), x2 per accepted; step-scale model drop = c S^2, '
           f'S <= sqrt({SAFETY} x slack / c); no stall stop (logged after {N_STALL} consecutive rejections); heads restore '
           f'{"on" if CFG.get("heads_restore") else "off"}; policy scale now {ST["S"]:.3f}, model c '
           + (f'{ST["c"]:.0f} V/m' if ST.get('c') else 'none'))
        ev0 = self.evaluate

        def evaluate(jm, *a_, **kw):
            return guard_eval(self, ev0(jm, *a_, **kw))
        self.evaluate = evaluate
        st0 = self.rf.step

        def rf_step(phi, r, *a_, **kw):
            ST['dc_armed'] = False                                   # a new iteration: only its own DC proposal is scaled
            ST['rf_state'] = copy.deepcopy(self.rf.state())
            phi = np.asarray(phi, float)
            h0 = ST.get('h_rows')                                     # min head of this iteration's head rows (after the a2 restore)
            if ST.get('hrestore') is not None:                        # 6. heads restore: ascent on the binding head
                k_, g_ = ST['hrestore']
                r = dict(r, g_clean=-np.asarray(g_, float))
                if self.rf.adam_m is not None:
                    self.rf.adam_m[:] = 0.0; self.rf.adam_v[:] = 0.0; self.rf.adam_t = 0
                ST['mode'] = 'restore'
            else:
                ST['mode'] = 'step'
            phi_new, info = st0(phi, r, *a_, **kw)
            S, why = ST['S'], 'policy'
            if ST['mode'] == 'restore':
                S, why = max(S_MIN, float(ST.get('S_restore') or 0.5)), f'heads restore on {ST["hrestore"][0]}: RF descends -d{ST["hrestore"][0]}/dphi'
            elif ST.get('c') and h0 is not None:
                Sm = math.sqrt(max(SAFETY * (h0 - self.a.head_min), 0.0) / ST['c'])
                if Sm < S:
                    S, why = max(S_MIN, Sm), f'model: drop {ST["c"]:.0f} S^2 V/m, slack {h0 - self.a.head_min:.0f} V/m'
            ST['S_used'], ST['h_pre'] = S, h0
            if ST['mode'] == 'restore' and S >= 1.0:
                lg(f'    [head guard] step scale 1.000 ({why})')
            if S < 1.0:
                phi_new = phi + S * (np.asarray(phi_new, float) - phi)
                info = dict(info)
                info['step_max_um'] = float(info.get('step_max_um', 0.0)) * S
                lg(f'    [head guard] step scale {S:.3f} ({why}): RF step x {S:.3f} (max {info["step_max_um"]:.2f} um)')
            ST['phi_new'] = np.array(phi_new, copy=True)
            return phi_new, info
        self.rf.step = rf_step
        fr0 = self.floor_rows_phi

        def floor_rows_phi(v, gphi, *a_, **kw):
            ST['h_rows'], ST['restore_failed'], ST['hrestore'] = None, False, None
            out = fr0(v, gphi, *a_, **kw)                            # scalar block + a2 restore + head rows (heads at the new a2 in v)
            if 'Hx' in v and 'Hz' in v:
                ST['h_rows'] = h = float(min(v['Hx'], v['Hz']))
                k_ = 'Hx' if v['Hx'] <= v['Hz'] else 'Hz'
                c22_restore = abs(v['C22']) < (1 - self.a.floor_tol) * self.norm['C22_0']
                if (CFG.get('heads_restore') and ST['restore_failed'] and h < self.a.head_min + self.a.head_margin and not c22_restore
                        and k_ in gphi):
                    ST['hrestore'] = (k_, np.array(gphi[k_], float))
                    lg(f'    [head guard] heads restore: min head {h:.0f} V/m ({k_}) < {self.a.head_min + self.a.head_margin:.0f} and no a2 restores it: '
                       f'this iteration ascends {k_} (RF and DC)')
            return out
        self.floor_rows_phi = floor_rows_phi
        pr0 = self.dc.propose

        def propose(g):
            _wrap_project(self.W, lg)
            if ST.get('hrestore') is not None and ST['keep'] is not None and ST['hrestore'][0] in ST['keep']['r'].get('g_a', {}):
                k_ = ST['hrestore'][0]
                gh = np.asarray(ST['keep']['r']['g_a'][k_], float)
                out = (gh / (np.abs(gh).max() + 1e-30) * HR_DC_STEP, HR_DC_STEP)
                lg(f'    [head guard] heads restore: DC step = normalised +d{k_}/da ({HR_DC_STEP * 1e3:.1f} um max before projection and scale)')
            else:
                out = pr0(g)
            ST['dc_armed'] = True
            return out
        self.dc.propose = propose
        rb0 = self.rebuild

        def rebuild(*a_, **kw):
            out = rb0(*a_, **kw)
            ST['built'] = (a_[0] if a_ else kw.get('phi_new'), out[0], out[1])
            return out
        self.rebuild = rebuild
        return run0(self)
    run._head_guard = True
    D5.E2E5Campaign.run = run
    log(f'[head guard] armed (a2 restore after the scalar block; step guard heads >= head_min, C22 >= {C22_GUARD}; no stall stop)')
