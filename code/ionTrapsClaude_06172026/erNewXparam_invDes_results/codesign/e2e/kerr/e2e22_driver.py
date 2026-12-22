"""e2e22_driver.py -- E2E22 campaigns (2026-10-29, user: "Word from on high is we need to redo both 12K and RT. Use the same RT model as the
run we just stopped, and the same 12K model as the design of record. However, now, our maximum RF voltage is 150V, and we are making the RF
frequency designable (nominally constrained to the interval [10MHz,1GHz] ...)"): e2e20_driver.py with the E2E22 objective
(objective_e2e22.py: Omega_rf = the corner of q_Ba = 0.4 and V_rf = V_max, evaluated in the graph from C22 at every evaluation) installed in
place of objective_e2e20.  Config: e2e_fidelity/E2E20_2026-10-27/cfg/E2E22_12K.json (= E2E21_12K, the cryogenic design of record's model)
and cfg/E2E22R_RT.json (= E2E21R2_RT, the stopped RT run's model), each + the 'e2e22' block; --rf-vmax 150 from run_e2e22.sh.

Usage: as e2e20_driver.py (--v6-config <json> required).  Settings appended to runs_anh/<tag>/e2e20_settings.json."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import objective_e2e22 as OE22                                           # noqa: E402
import objective_e2e20 as OE                                             # noqa: E402
import objective_v6 as OV                                                # noqa: E402
import e2e18_driver as E18                                               # noqa: E402

E16 = E18.E16


def main():
    argv = sys.argv[1:]
    argv, cfgp = E16._pop(argv, '--v6-config', cast=str, default=None)
    argv, lr_tg = E16._pop(argv, '--tgap-lr-us', cast=float, default=0.1)
    if not cfgp:
        raise SystemExit('e2e22_driver: --v6-config <json> is required')
    OE22.install(cfgp)                                                   # v6 'wrap' + E2E20 + E2E22 patches, before the e2e16 bias wrapper
    E18._install_timing_wrapper()
    E18._patch_campaign(lr_tg)
    tag = argv[argv.index('--tag') + 1] if '--tag' in argv else 'E2E22'
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs_anh', tag)
    os.makedirs(out, exist_ok=True)
    fs = os.path.join(out, 'e2e20_settings.json')
    starts = json.load(open(fs)) if os.path.exists(fs) else []
    starts.append(dict(OE22.settings(), started=time.strftime('%Y-%m-%d %H:%M:%S'), argv=sys.argv[1:]))
    json.dump(starts, open(fs, 'w'), indent=1, default=str)
    D10 = E16.E13.D10
    D10.LIN_KEYS = tuple(D10.LIN_KEYS) + tuple(k for k in tuple(OV.METRIC_KEYS) + E18.EXTRA_KEYS + ('f_rf_MHz', 'dJ_dlnVoOm')
                                               if k not in D10.LIN_KEYS)
    c = OE22.CFG
    msg = (f"[{tag}] objective {OE22.VERSION} on {OE.VERSION} on {OV.VERSION} {OV.CFG['variant']}; config {OV.CFG.get('name', OV.CFG.get('_path'))}; "
           f"s {'fitted' if OE.CFG['rwa_drive_scale'] else '= 1'}, RWA residual {'on' if OE.CFG['rwa_residual'] else 'off'}, "
           f"drops {sorted(OE.DROP) or 'none'}; Omega_rf {c['omega_mode']}"
           + (f" = corner of q_Ba = q_max and V_rf = {c['V_max']} V, in [{c['omega_min_Hz']:.3g}, {c['omega_max_Hz']:.3g}] Hz (the E2E7 line's "
              f"'RF 51.6 MHz' is only the reference drive of the equivalent amplitude); certificate dJ_dlnVoOm < 0"
              if c['omega_mode'] == 'corner' else ''))
    print(msg, flush=True)
    open(os.path.join(out, 'log.txt'), 'a').write(msg + '\n')
    sys.argv = [E16.__file__] + argv
    E16.main()


if __name__ == '__main__':
    main()
