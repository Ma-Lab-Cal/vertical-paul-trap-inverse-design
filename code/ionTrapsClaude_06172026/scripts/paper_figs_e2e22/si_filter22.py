"""si_filter22.py -- Supplementary figure of the NCS manuscript (2026-11-10; moved from Fig. 2b): phase-noise filter function W(f) of
the wrapped gate, from the table the objective uses (node T = 16 us, t_w = 2 us, t_g = 0).
Output: figures/si_filter.pdf / .png"""
import json

import matplotlib.pyplot as plt
import numpy as np

import data22 as D

D.style()
BLUE, GREY = '#2b6cb0', '#6b6b6b'
tb = json.load(open(f'{D.E2E}/E2E19_2026-10-26/out/ff_table_gap_sin2_T100.json'))
x = np.array(tb['x'])
W = np.array(tb['W'])[tb['tw_us'].index(2.0)][tb['tg_us'].index(0.0)][tb['T_us'].index(16.0)]
f_khz = x / 16.0 * 1e3
ok = (f_khz <= 1000) & (W > 0)

fig = plt.figure(figsize=(89 * D.MM, 62 * D.MM))
ax = fig.add_axes([0.15, 0.17, 0.81, 0.79])
ax.loglog(f_khz[ok], W[ok], color=BLUE, lw=1.1)
ax.axvline(1e3 / 16.0, color='#b5b5b5', lw=0.5, ls=':', zorder=0)
ax.text(1e3 / 16.0 * 0.88, 1.5e-2, '$1/T$', fontsize=6.5, color=GREY, ha='right', va='bottom')
ax.set_xlim(0.6, 1000)
ax.set_ylim(1e-3, 12)
ax.set_xlabel('noise frequency $f$ (kHz)', labelpad=1)
ax.set_ylabel('phase filter function $W(f)$', labelpad=1)
D.save(fig, 'si_filter', min_pt=D.SI_MIN_PT)
