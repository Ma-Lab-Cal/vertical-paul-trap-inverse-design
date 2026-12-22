"""fig2_results.py -- Fig. 2 of the NCS manuscript (2026-11-13: former Figs. 3 and 5 merged, user request).

Panels:
  a     infidelity r against iteration, each campaign in its own environment (runs/<run>/metrics.csv);
  b     loop geometry of the starting trap and of the final iterates (it 199) of both campaigns: top-down view of the whole 1-mm cell
        (top row) and a 3-D view of the trap region seen from -y with x horizontal (bottom row) (out/snap2, render_cad22.py snaps);
  c, d  channel infidelities r_c of the starting trap with the conventional protocol (desaturated environment colour) and of the
        design for that environment at its final point (budgets.json: seed_conventional@env, <DES>_cert@k12 / @rt; 12/16: E2E23B2, E2E23R).
        The top bar of each panel, above the dashed line, is the total r with the reduction factor relative to the starting trap.
Output: figures/fig2_results.pdf / .png (183 mm wide)."""
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

import data22 as D

D.style()
RUNS = [(D.DES['k12'], 'k12', 'cryogenic campaign'), (D.DES['rt'], 'rt', 'room-temperature campaign')]
WMM, HMM = 183.0, 152.0
fig = plt.figure(figsize=(WMM * D.MM, HMM * D.MM))


def ax_mm(x, y, w, h):
    return fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM])


def bbox_crop(im, pad=6):
    g = im[..., :3].mean(axis=2)
    ys, xs = np.where(g < 0.985)
    return im[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


# a: r against iteration
ax = ax_mm(13, 82, 46, 60)
for run, env, lab in RUNS:
    m = D.metrics(run)
    ax.semilogy(np.array(m('it')), np.array(m('r')), color=D.COL[env], lw=1.0, label=lab)
ax.set_xlabel('iteration')
ax.set_ylabel('gate infidelity $r$')
ax.set_xlim(-6, 206)
ax.legend(frameon=False, loc='upper right', fontsize=7.5)
D.panel(ax, 'a', x=-0.26, y=1.03)

# b: start / cryogenic final / room-temperature final; top-down cell and 3-D zoom
COLS = [('E2E22', -1, 'conventional design', '#333333'), (D.DES['k12'], 199, 'cryogenic design', D.COL['k12']),   # 12/16: E2E23B2 / E2E23R
        (D.DES['rt'], 199, 'room-temperature design', D.COL['rt'])]
cw, x0 = 37.5, 69.0
for j, (run, it, title, c) in enumerate(COLS):
    a = ax_mm(x0 + j * (cw + 1.5), 107, cw, cw)
    im = mpimg.imread(f'{D.OUT}/snap2/{run}_it{it}_top.png')
    a.imshow(im)
    a.set_xticks([])
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color('#999999')
        sp.set_linewidth(0.5)
    a.set_title(title, fontsize=7.6, pad=2, color=c, fontweight='bold')
    if j == 0:
        D.panel(a, 'b', x=-0.14, y=1.06)
        a.plot([0.06 * im.shape[1], 0.06 * im.shape[1] + 0.2 * im.shape[1]], [0.94 * im.shape[0]] * 2, color='k', lw=1.2)
        a.text(0.16 * im.shape[1], 0.91 * im.shape[0], '200 µm', ha='center', va='bottom', fontsize=7.5,
               bbox=dict(fc='white', ec='none', pad=0.4, alpha=0.85))
    a = ax_mm(x0 + j * (cw + 1.5), 78, cw, 28)
    im = bbox_crop(mpimg.imread(f'{D.OUT}/snap2/{run}_it{it}_zoom.png'))
    a.imshow(im, aspect='auto')
    a.axis('off')

# c, d: budgets in each design's own environment
B = D.budgets()
ENVS = [('k12', '12 K environment'), ('rt', 'room-temperature environment')]
OWN = dict(k12=(f"{D.DES['k12']}_cert", 'cryogenic design'), rt=(f"{D.DES['rt']}_cert", 'room-temperature design'))
labels = [D.cap(lab) for _, lab, _ in D.CHANNELS]
keys = [k for k, _, _ in D.CHANNELS]
YT = len(keys) + 0.75
XMIN = 1e-8                                                            # 11/13 (user): both laser-phase bars visible
for i, (env, title) in enumerate(ENVS):
    ax = ax_mm(28 + i * 78, 9, 74, 49)
    y = np.arange(len(keys))[::-1]
    sets = [('seed_conventional', 'conventional design', D.COL[f'seed_{env}'], 'none', 0.0), (OWN[env][0], OWN[env][1], D.COL[env], D.COL[env], 0.6)]
    for j, (pk, lab, fc, ec, lw) in enumerate(sets):
        p = B[f'{pk}@{env}']
        v = np.r_[[max(p['ch'][k], 1e-14) for k in keys], p['r']]
        yb = np.r_[y, YT] + (0.5 - j) * 0.36
        ax.barh(yb, v, height=0.34, left=XMIN / 10, color=fc, edgecolor=ec, lw=lw, label=f'{lab}: $r={D.sci_tex(p["r"])}$')
        for n_, (yy_, vv) in enumerate(zip(yb, v)):                        # bars below the axis minimum: label right of the row's other bar
            if vv < XMIN:                                                  # (11/17: channel order changed, row below is occupied)
                x_ = max(XMIN, v_prev[n_]) * 1.6 if j else XMIN * 1.15
                ax.annotate('$<10^{-8}$', xy=(XMIN, yy_), xytext=(x_, yy_), fontsize=7.2, ha='left', va='center', color='#333333',
                            arrowprops=dict(arrowstyle='-|>', mutation_scale=6, lw=0.6, color='#333333', shrinkA=1.5, shrinkB=0),
                            annotation_clip=False)                 # 11/17 (user): arrow to the axis frame where the bar would start
        v_prev = v
    p0, p1 = B[f'seed_conventional@{env}'], B[f'{OWN[env][0]}@{env}']
    ax.text(p0['r'] * 1.8, YT, f"×{p0['r'] / p1['r']:.1f}", fontsize=8.5, fontweight='bold', ha='left', va='center', color='#333333')
    ax.axhline(len(keys) - 0.125, color='#555555', lw=0.6, ls=(0, (4, 3)))
    ax.set_xscale('log')
    ax.set_xlim(XMIN, 1e-1)
    ax.set_xticks([1e-8, 1e-6, 1e-4, 1e-2])
    ax.set_ylim(-0.6, YT + 0.6)
    ax.set_yticks(np.r_[y, YT])
    ax.set_yticklabels(labels + ['Total infidelity'] if i == 0 else [])
    if i == 0:
        ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_xlabel('infidelity', labelpad=1)
    ax.set_title(title, fontsize=8.5, pad=27, loc='left')
    ax.legend(loc='lower left', frameon=False, fontsize=7.5, handlelength=1.2, borderaxespad=0, bbox_to_anchor=(0.0, 1.01), ncol=1, labelspacing=0.25)
    D.panel(ax, 'cd'[i], x=-0.36 if i == 0 else -0.05, y=1.27)
D.save(fig, 'fig2_results', min_pt=D.MAIN_MIN_PT)
