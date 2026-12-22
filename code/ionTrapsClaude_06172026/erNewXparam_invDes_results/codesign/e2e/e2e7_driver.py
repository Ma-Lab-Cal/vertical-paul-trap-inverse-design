#!/usr/bin/env python3
"""e2e7_driver.py -- E2E7 (2026-10-04): the E2E5/E2E6 loop (ONE forward + ONE backward per physics per iteration, ZERO finite
differences) with the new design variables of E2E7_PLAN.md:
  * ramp duration tau_r          (scalar; exact dJ/dln tau from the torch backward; 0.3 us <= tau_r <= 0.4 T)
  * ion height z                 (scalar; dJ/dz exact: dC/dz = LZ C by the Racah solid-harmonic ladder (r0 = 1 um), dQ/dz from ONE
                                  extra adjoint row (5,0) in the cached BEM factorisation (co_adjoint want_dQdz); 140-240 um; the
                                  standoff capsule follows the ion; feasibility of a proposed height on the exactly translated C)
  * RF amplitude / radial freq.  (feasibility variable: V_rf* = min(160 V, V at q_Ba = 0.4) at 51.6 MHz; the chain must stay linear at
                                  V_rf* / 1.2 -> zigzag row ZZ >= target, MHz^2, in the RF and DC steps and in the a2 / z feasibility)
  * Raman detuning               (fixed laser power, Delta <= 10 Delta0: rho = min(10, cap0 / (1.05 s D)) inside the torch model)
  * trap-frequency fluctuations  (+ correlated position noise: rank-1 shared electrode-voltage source, GGI-certifiable)
Usage: as e2e5_driver.py plus the E2E7 flags (--tau-init, --z-free, --raman, --confinement shared, ...).
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
import textwrap
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2e5_driver as D5                                                      # noqa: E402
from e2e3_driver import AD, O2                                                # noqa: E402
from torchphys import objective3 as B3                                        # noqa: E402
sys.path.insert(0, '/home/openam/Desktop/Nate/ionTrapsDC')
import dc_harmonics as H                                                      # noqa: E402  (read-only: the basis)
import anh_objective as AO                                                    # noqa: E402  (translate_C_z)


def ladder_z(lmax=8):
    """dC/dz0 (per um; r0 = 1 um) = LZ @ C: d B_lm / dz = sqrt((l - |m|)(l + |m|)) B_(l-1)m (verified to 2e-10)."""
    n = H.ncoef(lmax)
    L = np.zeros((n, n))
    for l in range(1, lmax + 1):
        for m in range(-l, l + 1):
            if abs(m) <= l - 1:
                L[H.index_of(l - 1, m), H.index_of(l, m)] = math.sqrt((l - abs(m)) * (l + abs(m)))
    return L


LZ = ladder_z()


# ---------------------------------------------------------------- evaluator: E2E5Evaluator.evaluate + tau_r, dQ/dz, z-derivatives
def _make_evaluate():
    src = textwrap.dedent(inspect.getsource(D5.E2E5Evaluator.evaluate))
    rep = [
        ("spec['e2e'] = dict(self.e2e_cfg, a2=float(self.scal['a2']), T=float(self.scal['T']))",
         "spec['e2e'] = dict(self.e2e_cfg, a2=float(self.scal['a2']), T=float(self.scal['T']), tau_r=float(self.scal['tau']))"),
        ("spec1 = dict(mode='none', want=[], want_grad=False, want_Q=True, cache=bool(want_grad))",
         "spec1 = dict(mode='none', want=[], want_grad=False, want_Q=True, cache=bool(want_grad), want_dQdz=bool(getattr(self, 'z_free', False)))"),
        ("    t2 = time.time() - t0 - t1\n",
         "    t2 = time.time() - t0 - t1\n"
         "    if want_grad and getattr(self, 'z_free', False):\n"
         "        _z_derivatives(vals, objs, dFdQ, C, r1)\n"),
        ("f\"counters bem {c['bem_forward']}/{c['bem_backward']} gate {c['gate_forward']}/{c['gate_backward']}\")",
         "f\"counters bem {c['bem_forward']}/{c['bem_backward']} gate {c['gate_forward']}/{c['gate_backward']} | \" + _e7_info(v))"),
    ]
    for a_, b_ in rep:
        if a_ not in src:
            raise RuntimeError(f'E2E5Evaluator.evaluate changed: cannot patch {a_[:60]!r}')
        src = src.replace(a_, b_)
    ns = dict(D5.__dict__, _z_derivatives=_z_derivatives, _e7_info=_e7_info)
    exec(src, ns)
    return ns['evaluate']


def _z_derivatives(vals, objs, dFdQ, C, r1):
    """exact z-derivatives (per um) of J and of the constraint rows: d/dz = sum (d/dC) (LZ C) + sum (d/dQ) (dQ/dz)."""
    G = dict(objs)
    dCdz = LZ @ np.asarray(C, float)
    dQdz = np.asarray(r1.get('dQ_dz_per_um'), float).reshape(4, 4)
    vals['dJ_dz_um'] = float(-np.sum(np.asarray(G['Fj']) * dCdz) - np.sum(np.asarray(dFdQ, float).reshape(4, 4) * dQdz))
    for k in ('Hx', 'Hz', 'ZZ', 'C22', 'C2max'):
        if k in G:
            vals[f'd{k}_dz_um'] = float(np.sum(np.asarray(G[k]) * dCdz))


def _e7_info(v):
    return (f"tau {v.get('tau_us', float('nan')):.2f}us rho {v.get('rho_raman', 1):.2f} sig_f {v.get('sigma_f_gate_Hz', float('nan')):.0f}Hz "
            f"ZZ {v.get('ZZ', float('nan')):+.2f}MHz2 (V* {v.get('V_rf_star', float('nan')):.0f}V q {v.get('q_Ba_star', float('nan')):.2f}) "
            f"dJ/dz {v.get('dJ_dz_um', float('nan')):+.4f}/um")


class E2E7Evaluator(D5.E2E5Evaluator):
    evaluate = _make_evaluate()


# ---------------------------------------------------------------- campaign
for _k in ('ZZ', 'f_zz_MHz', 'V_rf_star', 'q_Ba_star', 'f_rad_Yb_MHz', 'tau_us', 'rho_raman', 'kappa_eff', 'sigma_f_gate_Hz', 'r_freq',
           'dJ_dlntau', 'dJ_dz_um', 'dZZ_da2'):
    if _k not in AD.KEYS:                                                # metrics.csv header (the init row fixes the columns)
        AD.KEYS.append(_k)


class E2E7Campaign(D5.E2E5Campaign):
    EXTRA_PRED = ('Hx', 'Hz', 'ZZ')

    def __init__(self, a):
        super().__init__(a)
        self.ev.__class__ = E2E7Evaluator
        self.ev.z_free = bool(a.z_free)
        cfg = self.ev.e2e_cfg
        cfg.update(spectator='direct', core_steps='adaptive', tau_r=float(a.tau_init),
                   rf=dict(Omega=2 * math.pi * a.rf_omega_mhz * 1e6, V_max=a.rf_vmax, q_max=a.q_max, zz_margin=a.zz_margin))
        if a.raman:
            cfg['raman'] = dict(rho_max=a.rho_max, rho_min=a.rho_min, margin=1.05)
        if a.confinement == 'shared':
            cfg.update(confinement='shared', conf_rank=1, conf_order=3, conf_exact_nodes=True)
        self.scal.setdefault('tau', float(a.tau_init))
        self.scal['z'] = float(self.z)
        self.sadam7 = dict(m=[0.0] * 4, v=[0.0] * 4, t=0)
        st = os.path.join(self.outdir, 'scalars_state.json')
        if a.resume and os.path.exists(st):
            s = json.load(open(st))
            self.scal.update(tau=float(s.get('tau', a.tau_init)), z=float(s.get('z', self.z)))
            self.sadam7 = s.get('adam7', self.sadam7)
            if abs(self.scal['z'] - self.z) > 1e-12:
                self.z = self.scal['z']
                self.ion = AD.set_ion_height(self.z)
        if a.z_free:
            AD.install_capsule(a.z_min, a.z_max)
            AD.update_capsule(self.z, a.capsule_half)
        self._log(f"[{a.tag}] E2E7 variables: tau_r {self.scal['tau']*1e6:.2f} us [{a.tau_min*1e6:.2f}, {a.tau_max_frac:.2f} T]; ion height "
                  f"{self.z*1e3:.1f} um {'FREE [' + f'{a.z_min*1e3:.0f}, {a.z_max*1e3:.0f}] um, capsule +-{a.capsule_half*1e3:.0f} um' if a.z_free else 'fixed'}; "
                  f"RF {a.rf_omega_mhz:.1f} MHz, |V_rf| <= {a.rf_vmax:.0f} V, q_Ba <= {a.q_max}, chain linear at V*/{a.zz_margin} (ZZ >= {a.zz_target} MHz^2); "
                  f"Raman {'fixed power, Delta <= %g Delta0' % a.rho_max if a.raman else 'fixed detuning'}; confinement noise "
                  f"{a.confinement}; spectator direct, adaptive core steps")

    # ---- mesh rebuild: the isolated mesher child (rich_mesher, RLIMIT_AS = RICH_MESH_MEM_GB) inherits this process's address space,
    #      which the exact-node torch graphs push past the old 24 GB cap (the child then cannot even map triangle's .so): release and
    #      trim the freed torch memory, then cap the child at the CURRENT address space + the original 24 GB runaway headroom
    def rebuild(self, *args, **kw):
        import ctypes, gc
        gc.collect()
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except OSError:
            pass
        vsz_gb = 0.0
        for line in open('/proc/self/status'):
            if line.startswith('VmSize:'):
                vsz_gb = float(line.split()[1]) / 1024 ** 2
        os.environ['RICH_MESH_MEM_GB'] = f'{vsz_gb + float(self.a.mesh_headroom_gb):.1f}'
        return super().rebuild(*args, **kw)

    # ---- persistence: every iteration's scalars (incl. tau, z) in the results tree
    def _save_iter(self, it, row, extra, C=None):
        super()._save_iter(it, row, extra, C=C)
        s = dict(it=it, a2=self.scal['a2'], T=self.scal['T'], tau=self.scal['tau'], z=self.scal['z'], adam=self.sadam, adam7=self.sadam7,
                 info=self.scal_info)
        json.dump(s, open(os.path.join(self.outdir, f'scalars_it{it}.json'), 'w'), indent=1)
        json.dump(s, open(os.path.join(self.outdir, 'scalars_state.json'), 'w'), indent=1)

    # ---- scalar block: (ln a2, ln T, ln tau, z) with Adam on the exact gradient; feasibility on exact LP / translated C
    def _scalar_block(self, v):
        a = self.a
        self.scal_info = dict(scal_acc=False, scal_da2_rel=0.0, scal_dT_rel=0.0, scal_dtau_rel=0.0, scal_dz_um=0.0)
        if a.scal_off or 'dJ_dlna2' not in v:
            return
        st = self.ev.state.get(id(v))
        if st is None or st[0] is not v:
            self._log('    [scalars] state of the current iterate not cached: block skipped')
            return
        _, C, Q, spec = st
        g = np.array([float(v['dJ_dlna2']), float(v['dJ_dlnT']), float(v.get('dJ_dlntau', 0.0)),
                      float(v.get('dJ_dz_um', 0.0)) if a.z_free else 0.0])
        lr = np.array([a.scal_lr, a.scal_lr, a.scal_lr, a.z_lr_um])
        b1, b2, eps = 0.9, 0.999, 1e-12
        m, s2, t = np.array(self.sadam7['m'], float), np.array(self.sadam7['v'], float), int(self.sadam7['t']) + 1
        m = b1 * m + (1 - b1) * g
        s2 = b2 * s2 + (1 - b2) * g * g
        step = np.clip(-lr * (m / (1 - b1 ** t)) / (np.sqrt(s2 / (1 - b2 ** t)) + eps), -lr, lr)
        self.sadam7 = dict(m=m.tolist(), v=s2.tolist(), t=t)
        a2c, Tc, tauc, zc = self.scal['a2'], self.scal['T'], self.scal['tau'], self.scal['z']
        a2_hi = min(a.a2_max_rel * O2.C2_REF, float(v.get('C2max_e2e', np.inf)) / ((1.0 + a.c2_margin) * (1.0 + a.a2_reach_buffer)))
        a2n = float(np.clip(a2c * math.exp(step[0]), a.a2_min_rel * O2.C2_REF, max(a2_hi, a.a2_min_rel * O2.C2_REF)))
        Tn = float(np.clip(Tc * math.exp(step[1]), a.T_cap_margin * float(v['T_cap_us']) * 1e-6, a.T_max))
        taun = float(np.clip(tauc * math.exp(step[2]), a.tau_min, a.tau_max_frac * Tn))
        dz_um = float(np.clip(step[3], (a.z_min - zc) * 1e3, (a.z_max - zc) * 1e3)) if a.z_free else 0.0
        dz_um = float(np.clip(dz_um, -(a.capsule_half * 1e3 - 1.0), a.capsule_half * 1e3 - 1.0))
        # feasibility at the proposed (a2, z): exact LP heads, zigzag, C22 floor on the exactly z-translated coefficients
        tgt_h, tgt_z = a.head_min, a.zz_target
        c22_floor = (1.0 - a.floor_tol) * self.norm['C22_0'] if self.norm else 0.0
        n_half = 0
        while True:
            Cz = AO.translate_C_z(C, dz_um) if dz_um != 0.0 else C
            hx, hz, feas = O2.heads(Cz, a2n, spec)
            zz = B3.zz_at(Cz, a2n, spec)
            ok = feas and min(hx, hz) >= tgt_h and zz['ZZ'] >= tgt_z and abs(zz['C22']) >= c22_floor
            moved = abs(math.log(a2n / a2c)) > 1e-5 or abs(dz_um) > 1e-3
            if ok or not moved or n_half >= 8:
                break
            a2n = float(math.exp(0.5 * (math.log(a2n) + math.log(a2c))))
            dz_um *= 0.5
            n_half += 1
        if not ok and moved:                                                   # no feasible move in a2 / z: keep them (rows restore)
            a2n, dz_um = a2c, 0.0
            Cz = C
            hx, hz, feas = O2.heads(C, a2c, spec)
            zz = B3.zz_at(C, a2c, spec)
        self.scal.update(a2=a2n, T=Tn, tau=taun)
        if dz_um != 0.0:
            self.z = zc + dz_um * 1e-3
            self.scal['z'] = self.z
            self.ion = AD.set_ion_height(self.z)
            AD.update_capsule(self.z, a.capsule_half)
        # slacks of the head / zigzag rows at the new scalars (their gradients are at the old ones)
        v['Hx'], v['Hz'], v['ZZ'], v['a2'] = hx, hz, zz['ZZ'], a2n
        da2, dT, dtau = a2n / a2c - 1, Tn / Tc - 1, taun / tauc - 1
        self.scal_info = dict(scal_acc=bool(abs(da2) > 0 or abs(dT) > 0 or abs(dtau) > 0 or dz_um != 0), scal_da2_rel=float(da2),
                              scal_dT_rel=float(dT), scal_dtau_rel=float(dtau), scal_dz_um=float(dz_um))
        self._dyn_floor()
        self._log(f"    [scalars] exact dJ/d(ln a2, ln T, ln tau, z/um) = ({g[0]:+.4f}, {g[1]:+.4f}, {g[2]:+.4f}, {g[3]:+.5f}) -> a2 {da2*100:+.2f} % "
                  f"({a2n/O2.C2_REF:.3f} C2ref), T {dT*100:+.2f} % ({Tn*1e6:.2f} us), tau {dtau*100:+.2f} % ({taun*1e6:.2f} us), z {dz_um:+.2f} um "
                  f"({self.z*1e3:.1f} um); heads {hx:.0f}/{hz:.0f} V/m, ZZ {zz['ZZ']:+.2f} MHz^2 (V* {zz['V_rf_star']:.0f} V), C22 {abs(zz['C22']):.4f}"
                  f"{f' (a2/z step halved x{n_half})' if n_half else ''}{' [a2/z held: infeasible]' if (not ok and moved) else ''}")

    # ---- zigzag rows (as the e2e head rows): RF step non-forcing, DC step pred + g.a >= target
    def floor_rows_phi(self, v, gphi):
        ge, Je = super().floor_rows_phi(v, gphi)
        if 'ZZ' in v and 'ZZ' in gphi and v['ZZ'] - self.a.zz_target < self.a.zz_band:
            ge = np.concatenate([ge, [max(v['ZZ'] - self.a.zz_target, 0.0)]])
            Je = np.vstack([Je, np.asarray(gphi['ZZ'], float).ravel()])
            self._log(f"    [zigzag row] RF: ZZ {v['ZZ']:+.3f} MHz^2 (target {self.a.zz_target}, band {self.a.zz_band}): 1 row")
        return ge, Je

    def floor_rows_a(self, v, ga, dphi_pred):
        super().floor_rows_a(v, ga, dphi_pred)
        if 'ZZ' in dphi_pred and 'ZZ' in ga and float(dphi_pred['ZZ']) - self.a.zz_target < self.a.zz_band:
            n = self.W.n_par
            G0, h0 = self.W.extra_rows if self.W.extra_rows is not None else (np.zeros((0, n)), np.zeros(0))
            G0, h0 = np.atleast_2d(G0).reshape(-1, n), np.atleast_1d(h0).astype(float)
            self.W.extra_rows = (np.vstack([G0, -np.asarray(ga['ZZ'], float).ravel()[None, :]]),
                                 np.concatenate([h0, [float(dphi_pred['ZZ']) - self.a.zz_target]]))
            self._log(f"    [zigzag row] DC: pred ZZ {float(dphi_pred['ZZ']):+.3f} MHz^2 after the RF step (target {self.a.zz_target}): "
                      f"slack {float(dphi_pred['ZZ']) - self.a.zz_target:+.3f}")

    def fmt(self, v):
        s = super().fmt(v)
        if 'r0' not in v:
            return s
        return s + (f" | tau {v.get('tau_us', np.nan):.2f}us z {self.z*1e3:.1f}um rho {v.get('rho_raman', 1):.2f} kappa {v.get('kappa_eff', np.nan):.3e} "
                    f"sig_f {v.get('sigma_f_gate_Hz', np.nan):.0f}Hz freq {v.get('r_freq', np.nan):.2e} ZZ {v.get('ZZ', np.nan):+.2f} f_zz {v.get('f_zz_MHz', np.nan):.2f}MHz "
                    f"V* {v.get('V_rf_star', np.nan):.0f}V q {v.get('q_Ba_star', np.nan):.2f} f_rad,Yb {v.get('f_rad_Yb_MHz', np.nan):.2f}MHz")

    def row_from(self, it, mode, v, **kw):
        row = super().row_from(it, mode, v, **kw)
        for k in ('tau_us', 'rho_raman', 'kappa_eff', 'sigma_f_gate_Hz', 'r_freq', 'ZZ', 'f_zz_MHz', 'V_rf_star', 'q_Ba_star', 'f_rad_Yb_MHz',
                  'dJ_dlntau', 'dJ_dz_um', 'dZZ_da2', 'core_steps'):
            row[k] = v.get(k, np.nan)
        row['z_ion_um'] = self.z * 1e3
        return row


def main():
    import argparse
    src = open(os.path.join(D5.D3.CO, 'anh_run', 'anh_driver.py')).read()
    body = src[src.index('def main():'):src.index('    a = ap.parse_args()')]
    ap = argparse.ArgumentParser()
    exec(textwrap.dedent(body.split('ap = argparse.ArgumentParser()\n', 1)[1]), dict(argparse=argparse, ap=ap))
    src3 = open(D5.D3.__file__).read()
    i0 = src3.index("    ap.add_argument('--e2e-zeta'")
    body3 = src3[i0:src3.index('\n    a = ap.parse_args()', i0)]
    exec(textwrap.dedent(body3), dict(ap=ap, O2=O2))
    ap.add_argument('--stop-min-its', type=int, default=16, help='E2E5: iterations before the convergence rule may stop the run')
    ap.add_argument('--spectator', default='direct', choices=('direct',), help='E2E7 always uses the direct spectator route')
    ap.add_argument('--geo-batch', action='store_true', help='server: geometry derivative of all objectives in one batched pass')
    # E2E7
    ap.add_argument('--tau-init', type=float, default=1.5e-6, help='initial ramp duration (s)')
    ap.add_argument('--tau-min', type=float, default=0.3e-6)
    ap.add_argument('--tau-max-frac', type=float, default=0.4, help='tau_r <= frac x T')
    ap.add_argument('--z-free', action='store_true', help='ion height as a design variable (analytic dJ/dz, capsule exclusion)')
    ap.add_argument('--z-lr-um', type=float, default=1.0, help='Adam step of the ion height (um / iteration)')
    ap.add_argument('--rf-omega-mhz', type=float, default=51.6)
    ap.add_argument('--rf-vmax', type=float, default=160.0)
    ap.add_argument('--q-max', type=float, default=0.4)
    ap.add_argument('--zz-margin', type=float, default=1.2, help='the chain must be linear at V_rf* / zz_margin')
    ap.add_argument('--zz-target', type=float, default=0.25, help='floor of ZZ (zigzag eigenvalue / (2 pi MHz)^2 at V*/margin)')
    ap.add_argument('--zz-band', type=float, default=4.0, help='zigzag rows enter below target + band (MHz^2)')
    ap.add_argument('--raman', action='store_true', help='Raman detuning at fixed laser power (GGI reference power)')
    ap.add_argument('--rho-max', type=float, default=10.0)
    ap.add_argument('--rho-min', type=float, default=0.5)
    ap.add_argument('--confinement', default='none', choices=('none', 'shared'), help='trap-frequency + correlated position noise')
    ap.add_argument('--mesh-headroom-gb', type=float, default=24.0, help='mesher child address-space cap above the current process size')
    a = ap.parse_args()
    if a.z_opt:
        raise SystemExit('E2E7: use --z-free (analytic dJ/dz), not --z-opt (finite differences)')
    AD.Campaign.FV = 'C2c' if a.floor_on == 'c2c' else 'C2dc_max'
    AD.Campaign.FG = 'C2c' if a.floor_on == 'c2c' else 'C2max'
    AD.Campaign.CURV = not a.no_curv_row
    E2E7Campaign(a).run()


if __name__ == '__main__':
    main()
