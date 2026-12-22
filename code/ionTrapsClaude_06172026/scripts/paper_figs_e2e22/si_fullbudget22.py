"""si_fullbudget22.py -- Supplementary figure si_fullbudget (2026-11-06, user request): every infidelity channel at the final designs,
including the mechanisms that are not in the objective.  Each design is shown in its own environment (cryogenic design at 12 K,
room-temperature design at RT), at its final operating point on the higher-resolution mesh.

  upper bars  the ten channels r_c of the objective (fork A pruned_at_designs.json 'base' = budgets.json <DES>_cert@k12, <DES>_cert@rt; 12/16: E2E23B2 / E2E23R)
  lower bars  each omitted mechanism restored alone with its value before it was removed from the objective, at the fixed operating
              point: the change of r it causes (pruned_at_designs.json rows <case>|<point>).  Mechanisms whose change is below 1e-12
              are listed in the table only (OMIT_ZERO).
Also used by make_si_tables22.py (FULL, ROWS_OMITTED).  Symbols: r = average gate infidelity (sum of the channels); r_c = channel
infidelity; Delta r = change of r when one omitted mechanism is restored."""
import json
import os

import data22 as D

PTS = ((f"{D.DES['k12']}@k12", 'Cryogenic design, 12 K', 'k12'), (f"{D.DES['rt']}@rt", 'Room-temperature design, RT', 'rt'))
# omitted mechanisms (pruned_at_designs.json case keys) and their labels; vib_all covers vib_A100, vib_Ahf, vib_line and the roll-off
ROWS_OMITTED = [('las_h2', 'slow phase wander of the beam paths'), ('vib_all', 'mechanical vibration'),
                ('las_line', 'acoustic line of the beam path'), ('rwa', 'counter-rotating terms'),
                ('fcal_sigma', 'mode-frequency calibration residual'), ('las_S0', 'GHz-reference pedestal'),
                ('se_geom', 'wrapper scattering $\\times1.5$'), ('fcal_hold', 'recalibration interval'),
                ('dac_flicker', 'DAC $1/f$ noise'), ('las_Snu', 'laser frequency noise, path mismatch'),
                ('dac_line', 'pickup line on the DC lines'), ('gain_h1', 'DAC gain $1/f$ noise'),
                ('rt_extras_all', 'room-temperature values: calibration residual, recalibration interval, stray drift, 31-kHz line')]
OMIT_ZERO = [('dac_drift', 'DAC offset drift'), ('gain_drift', 'DAC gain drift'), ('bias_field', 'cancelled static field'),
             ('ref_h0', 'reference white noise'), ('ref_h1', 'reference $1/f$ noise'), ('ref_drift', 'reference drift'),
             ('axial_field', 'static axial field'), ('stray_drift', 'stray-field drift')]
ALL = dict(k12='all_e2e20', rt='all_plus_rt')                         # every omitted mechanism restored together


def load():
    PR = json.load(open(f'{D.OUT}/verify_eval/pruned_at_designs.json'))
    out = {}
    for pt, _, env in PTS:
        base = PR['base'][pt]
        ch = {k: base['channels'][D.FORKA_CH[k]] for k, _, _ in D.CHANNELS}
        assert abs(sum(ch.values()) / base['r'] - 1) < 1e-9, (pt, sum(ch.values()), base['r'])
        om = {}
        for c, _ in ROWS_OMITTED + OMIT_ZERO:
            row = PR['rows'].get(f'{c}|{pt}')
            om[c] = None if row is None else row['r'] - base['r']
        allr = PR['rows'][f'{ALL[env]}|{pt}']['r']
        seed = f'seed_conventional@{env}'
        out[pt] = dict(r=base['r'], ch=ch, om=om, r_all=allr, r_seed=PR['base'][seed]['r'],
                       r_seed_all=PR['rows'][f'{ALL[env]}|{seed}']['r'])
    return out


FULL = load()

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import numpy as np
    D.style()
    fig, axs = plt.subplots(1, 2, figsize=(164 * D.MM, 120 * D.MM))
    keys = [k for k, _, _ in D.CHANNELS]
    labs = [D.cap(lab) for _, lab, _ in D.CHANNELS]
    om_rows = [(c, lab) for c, lab in ROWS_OMITTED]
    om_labs = [lab.replace('$\\times1.5$', '×1.5').replace('$1/f$', '1/f') for _, lab in om_rows]
    om_labs[-1] = 'room-temperature values (RT only)'
    om_labs = [D.cap(x) for x in om_labs]
    n1, n2 = len(keys), len(om_rows)
    y1 = np.arange(n1)[::-1] + n2 + 1.2
    y2 = np.arange(n2)[::-1]
    for i, (pt, title, env) in enumerate(PTS):
        ax = axs[i]
        F = FULL[pt]
        col = D.COL[env]
        v1 = np.array([max(F['ch'][k], 1e-14) for k in keys])
        ax.barh(y1, v1, height=0.7, left=1e-13, color=col, edgecolor=col, lw=0.5,
                label='Channels of the objective')
        v2 = np.array([F['om'][c] if F['om'][c] is not None and F['om'][c] > 0 else np.nan for c, _ in om_rows])
        ok = np.isfinite(v2)
        ax.barh(y2[ok], v2[ok], height=0.7, left=1e-13, color='white', edgecolor=col, lw=0.6, hatch='//////',
                label='Omitted mechanisms, each alone ($\\Delta r$)')
        ax.text(0.97, 0.985, f'Objective: $r={D.sci_tex(F["r"])}$\nAll mechanisms: $r={D.sci_tex(F["r_all"])}$', transform=ax.transAxes,
                ha='right', va='top', fontsize=8, linespacing=1.3)
        for yy, good in zip(y2, ok):
            if not good:
                ax.text(2e-13, yy, 'not applicable at 12 K', fontsize=5.5, va='center', ha='left', color='#555555')
        ax.axhline(n2 + 0.1, color='#999999', lw=0.4, ls=':')
        ax.set_xscale('log')
        ax.set_xlim(1e-13, 1e-3)
        ax.set_xticks([1e-12, 1e-9, 1e-6, 1e-3])
        ax.set_ylim(-0.7, n1 + n2 + 4.6)
        ax.set_yticks(list(y1) + list(y2))
        ax.set_yticklabels(labs + om_labs if i == 0 else [])
        ax.set_xlabel('infidelity $r_c$ or change $\\Delta r$', labelpad=1)
        ax.set_title(title, fontsize=8.5, pad=3)
        D.panel(ax, 'ab'[i], x=-0.75 if i == 0 else -0.06, y=1.03)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='upper center', ncol=2, frameon=False, fontsize=8, handlelength=1.6)
    fig.subplots_adjust(left=0.36, right=0.985, bottom=0.09, top=0.88, wspace=0.08)
    D.save(fig, 'si_fullbudget', min_pt=D.SI_MIN_PT)
    for pt, F in FULL.items():
        print(pt, f"r {F['r']:.4e}  all {F['r_all']:.4e} (+{100 * (F['r_all'] / F['r'] - 1):.2f} %)  gain {F['r_seed'] / F['r']:.2f} -> "
              f"{F['r_seed_all'] / F['r_all']:.2f}")
