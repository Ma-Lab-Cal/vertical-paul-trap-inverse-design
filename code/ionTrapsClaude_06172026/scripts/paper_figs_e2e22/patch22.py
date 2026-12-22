"""patch22.py -- spatial structure and spectrum of the surface noise for the E2E22 designs of record (Supplementary; 2026-11-04, fork B;
the scripts/paper_figs_e2e/patch_corr.py study with the E2E22 objective through si22).

The objective's surface-noise tensor assumes independent patch potentials on every panel, Q = 1/4 sum_j psi_j psi_j^T / A_j (psi_j:
response of a1..a4 to unit potential on the four C4 copies of panel j, A_j: panel area).  Here the patch potentials have a Gaussian
correlation exp(-d^2 / 2 l^2) in the three-dimensional distance d between panel centroids over the whole chip (the four C4 copies),
    Q_l = 1/4 sum_j psi_j [ sum_{j', k} psi_j' g(|r_j - R_k r_j'|) ]^T + 1/4 sum_j psi_j psi_j^T (min(1, 2 pi l^2 / A_j) - 1),
the last term replacing the self term of panels larger than the correlation area.  For each l the amplitude is renormalised so that the
single-ion reference rate of the heating calibration (171Yb+ at 0.97 MHz in the calibration geometry calib/heat_seed_maps.npz) is
unchanged.  Separately, with independent patches: the spectral exponent alpha (S_E ~ f^-alpha; 0 / 2 instead of 1) and the amplitude
(x0.1 / x10), each anchored to the same single-ion rate at 0.97 MHz (si22 overrides 'alpha', 'anchor').
Points (operating parameters fixed, no re-optimisation): the starting design at its conventional operating point (rho = 1, a2 = C2ref,
T = 15.94 us, tau_r = 1.5 us, t_w = 2 us) and at its certified best point in each environment; E2E22 and E2E22R at their certified best
points in each environment.  Gain = r(starting design) / r(design) in the same environment and variant.
Symbols: l = patch correlation length; alpha = surface-noise spectral exponent; r = r_lin of the E2E22 objective; rho = Raman detuning
ratio; a2 = axial curvature; T = MS-pulse duration; tau_r = ramp; t_w = wrapper length; Q = 4 x 4 surface-noise tensor of a1..a4.
Run (cwd ionTrapsSurrogate): python3 patch22.py  -> out/verify_bem/patch_Q22.npz, out/verify_bem/patch_corr.json"""
import math
import os
import sys
import time

import numpy as np

PF22 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PF22)
import si22 as S                                                  # noqa: E402

OUTB = os.environ.get('VPT_PATCH_OUT', PF22 + '/out/verify_bem')   # release: output folder settable for the tests
ELL_UM = (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0)
SEEDB = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/scripts/paper_figs_e2e/out/bem/seed_z180_cert.npz'   # = seed_z180.npz (C 4e-21, Q exact)
# 12/16: designs from env PATCH_DES (default: the printed E2E23B2 / E2E23R, 12 K / RT); results in patch_corr_<tag>.json
DES = tuple(os.environ.get('PATCH_DES', 'E2E23B2,E2E23R').split(','))
TAG = os.environ.get('PATCH_TAG', 'e2e23')
GEOMS = dict(calib=S.E2E + '/calib/heat_seed_maps.npz', seed=SEEDB,
             **{d: S.CO + f'/runs_anh/{d}/closed_it199.npz' for d in DES})


def q_ell(npz, ells_mm, chunk=256):
    z = np.load(npz)
    psi, A = np.asarray(z['psiQ'], float), np.asarray(z['areaQ'], float)
    c = np.asarray(z['cen'], float) if 'cen' in z.files else np.asarray(z['tris'], float).mean(1)
    src = np.concatenate([c @ np.array([[math.cos(q * math.pi / 2), -math.sin(q * math.pi / 2), 0],
                                        [math.sin(q * math.pi / 2), math.cos(q * math.pi / 2), 0], [0, 0, 1]]).T for q in range(4)])
    psrc = np.concatenate([psi] * 4)
    s2 = (src ** 2).sum(1)
    out = {}
    for ell in ells_mm:
        out[ell] = 0.25 * (psi / A[:, None]).T @ psi if ell == 0 else np.zeros((4, 4))
    lpos = [e for e in ells_mm if e > 0]
    for i in range(0, len(c), chunk):
        ct = c[i:i + chunk]
        d2 = (ct ** 2).sum(1)[:, None] + s2[None, :] - 2 * ct @ src.T
        np.maximum(d2, 0.0, out=d2)
        for ell in lpos:
            g = np.exp(-d2 / (2 * ell ** 2))
            out[ell] += 0.25 * psi[i:i + chunk].T @ (g @ psrc)
    for ell in lpos:
        m = np.minimum(1.0, 2 * math.pi * ell ** 2 / A)
        out[ell] += 0.25 * (psi * (m - 1.0)[:, None]).T @ psi
    return out


def main():
    fq = os.path.join(OUTB, 'patch_Q22.npz')                          # Q_l cache, keyed <geometry>_<l>
    QQ = dict(np.load(fq)) if os.path.exists(fq) else {}
    for g, f in GEOMS.items():
        if all(f'{g}_{e:g}' in QQ for e in ELL_UM):
            continue
        t0 = time.time()
        r = q_ell(f, [e * 1e-3 for e in ELL_UM])
        for e in ELL_UM:
            QQ[f'{g}_{e:g}'] = r[e * 1e-3]
        np.savez(fq, **QQ)
        print(f'{g}: Q_l for {len(ELL_UM)} lengths ({time.time() - t0:.0f} s)', flush=True)
    chk = {g: float(np.abs(QQ[f'{g}_0'] / np.load(f)['Q'] - 1).max()) for g, f in GEOMS.items()}
    print('white Q vs stored:', chk, flush=True)
    norm = {e: QQ['calib_0'][0, 0] / QQ[f'calib_{e:g}'][0, 0] for e in ELL_UM}
    DS = {n: S.load(n) for n in ('seed',) + DES}
    pts = []
    for env in ('k12', 'rt'):
        pts.append(('seed', f'conventional@{env}', env, dict(a2=S.C2REF, T=15.94085e-6, tau=1.5e-6, t_w=2e-6, t_gap=0.0, rho=1.0)))
        for n in ('seed',) + DES:
            c = DS[n]['cert']['points'][f'best@{env}']
            pts.append((n, f'best@{env}', env, dict(a2=float(c['a2']), T=float(c['T_us']) * 1e-6, rho='loop')))
    out = dict(note=__doc__, ell_um=ELL_UM, white_check=chk, norm={f'{e:g}': v for e, v in norm.items()},
               Q={k: v.tolist() for k, v in QQ.items()}, rows=[])
    variants = [(f'ell {e:g}', dict(ell=e)) for e in ELL_UM] + [('alpha 0', dict(ov=[('alpha', None, 0.0)])),
                                                                ('alpha 2', dict(ov=[('alpha', None, 2.0)])),
                                                                ('amp x0.1', dict(ov=[('anchor', None, 0.1)])),
                                                                ('amp x10', dict(ov=[('anchor', None, 10.0)]))]
    fo = os.path.join(OUTB, f'patch_corr_{TAG}.json')
    for vn, var in variants:
        e = var.get('ell', 0.0)
        for name, pt, env, op in pts:
            D = DS[name]
            Q = QQ[f'{name}_{e:g}'] * norm[e]
            v = S.evaluate(D, env, op['a2'], op['T'], tau=op.get('tau'), t_w=op.get('t_w'), t_gap=op.get('t_gap'), overrides=var.get('ov'),
                           rho=op['rho'], Q=Q)
            row = dict(variant=vn, design=name, point=pt, env=env, r_lin=v['r_lin'], channels=v['channels'], ok=v['ok'],
                       **{k: v.get(k) for k in ('Gam1', 'Gam2', 'Gam3', 'Gam4', 'nbar4', 'r_heat', 'r_pos', 'r_pos_surf6', 'r_dw', 'rho_raman')})
            out['rows'].append(row)
            print(f"{vn:9s} {name:6s} {pt:16s} r {v['r_lin']:.4e} heat {v['r_heat']:.2e} pos {v['r_pos']:.2e} Gam1 {v['Gam1']:.3g} "
                  f"Gam4 {v['Gam4']:.3g}", flush=True)
        S.jdump(out, fo)
    # summary: gains vs the starting design (conventional and best) per variant / environment
    summ = {}
    for vn, _ in variants:
        for env in ('k12', 'rt'):
            rr = {(r['design'], r['point']): r['r_lin'] for r in out['rows'] if r['variant'] == vn and r['env'] == env}
            sc, sb = rr[('seed', f'conventional@{env}')], rr[('seed', f'best@{env}')]
            summ[f'{vn}|{env}'] = dict(seed_conv=sc, seed_best=sb, **{d: rr[(d, f'best@{env}')] for d in DES},
                                       **{f'gain_conv_{d}': sc / rr[(d, f'best@{env}')] for d in DES},
                                       **{f'gain_best_{d}': sb / rr[(d, f'best@{env}')] for d in DES})
    out['summary'] = summ
    S.jdump(out, fo)
    print('wrote', fo, flush=True)


if __name__ == '__main__':
    main()
