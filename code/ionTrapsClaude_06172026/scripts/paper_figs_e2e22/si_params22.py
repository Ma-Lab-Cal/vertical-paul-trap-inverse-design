"""si_params22.py -- Supplementary figure of the NCS manuscript (2026-11-13; moved from Fig. 3b, user request): co-designed operating
parameters along both campaigns, a2/C2ref, T, tau_r, t_w, z0 and the Raman wavelength (from rho, data22.raman_lambda_nm)
(runs/<run>/metrics.csv). Output: figures/si_params.pdf / .png"""
import matplotlib.pyplot as plt
import numpy as np

import data22 as D

D.style()
RUNS = [(D.DES['k12'], 'k12', 'cryogenic campaign'), (D.DES['rt'], 'rt', 'room-temperature campaign')]
P = [('a2', lambda v: v / D.C2REF, '$a_2/a_2^{\\mathrm{ref}}$'), ('T_us', None, '$T$ (µs)'), ('tau_us', None, '$\\tau_r$ (µs)'),
     ('t_w_us', None, '$t_w$ (µs)'), ('z_ion_um', None, '$z_0$ (µm)'), ('rho_raman', D.raman_lambda_nm, 'Raman $\\lambda$ (nm)')]
fig, axs = plt.subplots(2, 3, figsize=(164 * D.MM, 88 * D.MM), sharex=True)
for k, (key, f, lab) in enumerate(P):
    a = axs.flat[k]
    for run, env, rl in RUNS:
        m = D.metrics(run)
        v = np.array(m(key))
        a.plot(m('it'), f(v) if f else v, color=D.COL[env], lw=0.9, label=rl)
    a.set_title(lab, fontsize=8.5, pad=2)
    a.set_xlim(-6, 206)
    a.set_xticks([0, 100, 200])
    if k >= 3:
        a.set_xlabel('iteration', labelpad=1)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=8.5, handlelength=2.0)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.11, top=0.86, wspace=0.38, hspace=0.38)
D.save(fig, 'si_params', min_pt=D.SI_MIN_PT)
