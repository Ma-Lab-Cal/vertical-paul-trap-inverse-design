"""e2e10_driver.py -- E2E10 (2026-10-08, user request): the E2E8 campaign (e2e8_driver -> e2e7_driver -> e2e5_driver; every flag,
floor, rule and stepper unchanged) with the LINEAR ADDITIVE objective of objective_lin.build3L:
  r_lin = r_spec + r_pos + r_laser + r_freq + r_heat + r_dw + r_kerr + r_stray + r_SE + r_RWA
(each noise channel alone on the driven gate; full 3-D anharmonic trap model: Kerr from Coulomb + DC + exact RF pseudopotential,
stray-field frequency noise from the anharmonic well).  The frozen baseline is not edited: torchphys.objective3.build3 is replaced
at runtime.

Usage (cwd /home/openam/Desktop/Nate/ionTrapsSurrogate, /bin/python3): the E2E8 command line (with --anchor A | Ax10 for the heating
level) plus
  --stray <V/m>     quasi-static stray field per Cartesian component                         [0.05]
  --kerr <nbar>     radial occupations (sideband-cooled radial modes, user 10/08)            [0.05]
  --no-pos-stray    objective v2: the stray field's laser-phase effect NOT in r_pos (default since 10/09: v3, in r_pos)
  --objective-version <3|4>  [4] v4 (E2E11, 10/09): voltage + stray noise to a4, stray gradients, electrode heating, two-phonon
                    sidebands in r_spec
  --electrode-noise <V/rtHz> [1e-9] technical electrode noise for the v4 heating term
  --no-a2-hinge     J = ln r_lin without the kappa_c (1 - C2max/a2)^2 penalty (a2 bounded only by the scalar-step clip)
Settings: runs_anh/<tag>/e2e10_settings.json; memory guard (>= 30 GB available, exit code 3 -> supervise.sh resumes)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.dirname(HERE)
CO = os.path.dirname(E2E)
for _p in (HERE, E2E, os.path.join(CO, 'anh_run'), os.path.join(CO, 'pkg')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import objective_lin as OL                                            # noqa: E402
from torchphys import objective3 as B3                                # noqa: E402
import e2e8_driver as D8                                              # noqa: E402
import e2e7_driver as D7                                              # noqa: E402

AD = D7.AD
LIN_KEYS = ('r_lin', 'r_spec', 'r_pos', 'r_laser', 'r_freq', 'r_heat', 'r_dw', 'r_kerr', 'r_stray', 'r_se', 'r_joint', 'r_cross',
            'r_stray_pos_diag', 'r_pos_volt', 'r_pos_stray', 'sigma_f_kerr_gate_Hz', 'sigma_f_stray_gate_Hz', 'dfdEz_gate_Hz_per_Vpm', 'chi_gate_zz_Hz', 'f_zz_op_MHz',
            'zz_gap_MHz', 'stray_sigma_Vpm', 'r_spec_gate', 'r_spec_sb2', 'd4_r_heat_electrode', 'd4_r_stray_gradient',
            'd4_r_stray_uniform', 'a2_over_C2max')
_ROW, _FMT = D7.E2E7Campaign.row_from, D7.E2E7Campaign.fmt


def _row_from(self, it, mode, v, **kw):
    row = _ROW(self, it, mode, v, **kw)
    for k in LIN_KEYS:
        row[k] = v.get(k, float('nan'))
    if 'a2' in v and v.get('C2max_e2e'):
        row['a2_over_C2max'] = float(v['a2']) / float(v['C2max_e2e'])           # > 1: the removed hinge would have acted
    return row


def _fmt(self, v):
    s = _FMT(self, v)
    if 'r_lin' not in v:
        return s
    return s + (f" | LIN spec {v['r_spec']:.1e} (sb2 {v.get('r_spec_sb2', float('nan')):.1e}) a2/C2max {v.get('a2', float('nan')) / v.get('C2max_e2e', float('nan')):.3f} pos {v['r_pos']:.1e} (V {v.get('r_pos_volt', float('nan')):.1e} S {v.get('r_pos_stray', float('nan')):.1e}) las {v['r_laser']:.1e} freq {v['r_freq']:.1e} heat {v['r_heat']:.1e} "
                f"dw {v['r_dw']:.1e} kerr {v['r_kerr']:.1e} stray {v['r_stray']:.1e} SE {v['r_se']:.1e} cross {v['r_cross']:+.1e} "
                f"chi(g,zz) {v['chi_gate_zz_Hz']:+.0f}Hz/q gap {v['zz_gap_MHz']:+.2f}MHz")


D7.E2E7Campaign.row_from = _row_from
D7.E2E7Campaign.fmt = _fmt


def main():
    argv = sys.argv[1:]
    opts = {}
    pos_stray = '--no-pos-stray' not in argv
    no_hinge = '--no-a2-hinge' in argv
    argv = [x for x in argv if x not in ('--no-pos-stray', '--no-a2-hinge')]
    for flag, default in (('--stray', 0.05), ('--kerr', 0.05), ('--objective-version', 4), ('--electrode-noise', 1e-9)):
        if flag in argv:
            i = argv.index(flag)
            opts[flag] = float(argv[i + 1])
            argv = argv[:i] + argv[i + 2:]
        else:
            opts[flag] = default
    OL.set_default(kerr=dict(nbar_radial=opts['--kerr']), stray_sigma=opts['--stray'], pos_stray=pos_stray,
                   version=int(opts['--objective-version']), electrode_noise=opts['--electrode-noise'])
    ver = int(opts['--objective-version'])

    def build3_e2e11(C, Q, spec, *args, **kw):
        sp = dict(spec, e2e=dict(spec['e2e'], objective_version=ver, **({'kappa_c': 0.0} if no_hinge else {})))
        return OL.build3L(C, Q, sp, *args, **kw)
    B3.build3 = build3_e2e11
    for k in LIN_KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E10'
    out = os.path.join(CO, 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.join(CO, 'fem_e2e'))
    import memguard as MG
    MG.start_process_guard(log=lambda m: (print(m, flush=True), open(os.path.join(out, 'log.txt'), 'a').write(m + '\n')))
    fs = os.path.join(out, 'e2e10_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []
    starts.append(dict(objective='objective_lin.build3L (linear additive, full anharmonic trap)',
                       version=OL.VERSIONS[4] if ver >= 4 else OL.VERSIONS[pos_stray], a2_hinge=not no_hinge,
                       electrode_noise_V_rtHz=opts['--electrode-noise'],
                       pos_stray=pos_stray, stray_sigma_Vpm=opts['--stray'],
                       kerr_nbar_radial=opts['--kerr'], started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=argv, pid=os.getpid()))
    json.dump(starts, open(fs, 'w'), indent=1)
    msg = (f"[{tag}] E2E10: linear additive objective (channels alone on the driven gate), full 3-D anharmonic trap (Kerr: Coulomb + "
           f"DC + exact RF pseudopotential, radial nbar {opts['--kerr']}; stray field {opts['--stray']} V/m in the anharmonic well"
           f"{' and in r_pos' if pos_stray else ''}) -- {OL.VERSIONS[4] if ver >= 4 else OL.VERSIONS[pos_stray]}"
           f"{'; a2 hinge OFF' if no_hinge else ''}")
    print(msg, flush=True)
    open(os.path.join(out, 'log.txt'), 'a').write(msg + '\n')
    sys.argv = [D8.__file__] + argv
    D8.main()


if __name__ == '__main__':
    main()
