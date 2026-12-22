"""si_traces22.py -- Supplementary figure (2026-11-04): every channel of the objective along both campaigns.

Small multiples, one panel per channel (data22.CHANNELS), each campaign in its own environment (12 K campaign blue, room-temperature
campaign red), loop values of runs/<run>/metrics.csv (simulation mesh). Output: figures/si_traces.pdf / .png"""
import csv

import matplotlib.pyplot as plt
import numpy as np

import data22 as D

D.style()
RUNS = [(D.DES['k12'], 'k12', 'cryogenic campaign'), (D.DES['rt'], 'rt', 'room-temperature campaign')]
rows = {run: list(csv.DictReader(open(f'{D.E2E}/runs/{run}/metrics.csv'))) for run, _, _ in RUNS}

fig, axs = plt.subplots(2, 5, figsize=(164 * D.MM, 92 * D.MM), sharex=True)
for k, (key, lab, _) in enumerate(D.CHANNELS):
    ax = axs.flat[k]
    for run, env, rl in RUNS:
        it = np.array([int(r['it']) for r in rows[run]])
        v = np.array([D.group({m: (float(r[m]) if r.get(m) not in (None, '', 'nan') else 0.0) for m in sum((c[2] for c in D.CHANNELS), ())})
                      [key] for r in rows[run]])
        ax.semilogy(it, np.maximum(v, 1e-14), color=D.COL[env], lw=0.9, label=rl)
    ax.set_title(D.cap(lab), fontsize=8.5, pad=2)
    ax.set_xlim(-6, 206)
    ax.set_xticks([0, 100, 200])
    ax.tick_params(labelsize=8)
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    if k >= 5:
        ax.set_xlabel('iteration', labelpad=1)
    if k % 5 == 0:
        ax.set_ylabel('$r_c$', labelpad=1)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=8.5, handlelength=2.0)
from matplotlib import ticker                                           # noqa: E402
for ax in axs.flat:                                                    # panels spanning < ~1 decade: explicit 1-2-5 ticks
    lo, hi = ax.get_ylim()
    if np.log10(hi / lo) < 1.3:
        c = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1) for m in (1, 2, 5)]
        c = [v for v in c if lo <= v <= hi]
        ax.yaxis.set_major_locator(ticker.FixedLocator(c))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: (lambda m, e: f'$10^{{{e}}}$' if m == 1 else f'${m}\\times10^{{{e}}}$')(
            int(round(v / 10.0 ** np.floor(np.log10(v)))), int(np.floor(np.log10(v))))))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
fig.subplots_adjust(left=0.115, right=0.99, bottom=0.1, top=0.86, wspace=0.7, hspace=0.45)
fig.align_ylabels(axs[:, 0])
D.save(fig, 'si_traces', min_pt=D.SI_MIN_PT)
