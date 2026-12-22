"""fig1_overview.py -- Fig. 1 of the NCS manuscript (2026-11-13: former Figs. 1 and 2 merged, user request).

Panels:
  a  starting trap (tape-out STEP), coloured by electrical net, camera in the y-z plane so that x is horizontal (out/cad/seed_concept.png,
     render_cad22.py concept), with labels at projected anchors;
  b  printed cryogenic design: SEM of the printed chip (12/16: out/sem_real/E2E23B2_hero.png, sem_real22.py: E2E23B2 it 199);
     --cad: the earlier CAD render in SEM style (out/sem/E2E22_hero.png);
  c  Ba-Yb-Yb-Ba crystal with the gate mode, above the wrapped MS sequence drawn to scale at the conventional protocol (runs/E2E22 it -1);
  d  channel infidelities of the starting trap with the conventional protocol, 12 K and room temperature (budgets.json), in the
     desaturated environment colours;
  e  one design iteration, every stage drawn from computed data of the starting trap:
       design variables  blade cross-sections of the cryogenic design at three heights (out/blade_sections.json, E2E22);
       field solver      RF pseudopotential of a 171Yb+ ion in the x-y plane through the ion, from the l <= 8 solid-harmonic RF
                         coefficients of the starting trap (geom_vs_tuning_fab/seed_z180.npz, trap3d basis), at its RF corner
                         (57.36 MHz, 150 V); its curvature gives f_rad(Yb) = 6.55 MHz (6.546 MHz in the objective);
       operating point   axial DC potential energy e a2 z^2 at the conventional curvature C2REF with the equilibrium positions of
                         the four ions (Coulomb, harmonic well);
       ions and noise    axial electric-field noise spectrum at the ion at 12 K: DC voltage noise S_V0 sum_e C1e^2 / (1 + (f/f_LP)^2)
                         (sum_e C1e^2 = 7.68e5 (V/m)^2/V^2, electrode table) plus surface noise S_s (f/0.97 MHz)^-1 with
                         S_s = 4 m_Yb hbar omega Gamma0 / e^2 (single-ion anchor 1e3 quanta/s at 0.97 MHz), in the normalization of the
                         heating formula (Methods); the gate-mode frequency is marked;
       wrapped gate      filter function W(f) (T = 16 us, t_w = 2 us, t_g = 0; the objective's table);
       gate infidelity   the ten channels of the starting trap at 12 K.
Output: figures/fig1_concept.pdf / .png (183 mm wide)."""
import csv
import json
import math
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from shapely import wkt

import data22 as D

sys.path.insert(0, D.CO + '/e2e/kerr')
import trap3d as T3                                                    # noqa: E402

D.style()
BLUE, RED, INK, GREY, DK2, AMBER = '#2b6cb0', '#c0392b', '#1a1a1a', '#6b6b6b', '#0E2841', '#c47a12'
WMM, HMM = 183.0, 172.0
fig = plt.figure(figsize=(WMM * D.MM, HMM * D.MM))


def ax_mm(x, y, w, h, **kw):
    return fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM], **kw)


def arrow(ax, p, q, c, lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=c, lw=lw, shrinkA=0, shrinkB=0))


def crop_white(im, pad=8):
    g = im[..., :3].mean(axis=2)
    ys, xs = np.where(g < 0.985)
    return im[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad], max(ys.min() - pad, 0), max(xs.min() - pad, 0)


# ---------------------------------------------------------------- a: starting trap, x horizontal
axa = ax_mm(0, 114, 92, 56)
im = mpimg.imread(D.OUT + '/cad/seed_concept.png')
im, y0, x0 = crop_white(im)
axa.imshow(im)
axa.axis('off')
anc = json.load(open(D.OUT + '/cad/seed_concept.json'))['anchors']
P = {k: (v['px'][0] - x0, v['px'][1] - y0) for k, v in anc.items()}
Hh, Ww = im.shape[:2]
BASE_XY = (0.335, 0.80)
# labels in the white margins or on grey tiles (fractions of the cropped image), leader lines to the anchors; BASE sits on the grey common electrode
# 11/17 (user): Ions in a white strip above the render, RF +-U on grey tiles
LAB = [('Ions', 'ION', (0.50, -0.055)), ('RF $+U$', 'RFA', (0.225, 0.235)), ('RF $-U$', 'RFB', (0.80, 0.22)),
       ('OUT', 'OUT', (0.13, 0.60)), ('IN', 'IN', (0.83, 0.60))]
for txt, k, (fx, fy) in LAB:
    px, py = P[k]
    axa.annotate(txt, xy=(px, py), xytext=(fx * Ww, fy * Hh), ha='center', va='center', fontsize=8,
                 arrowprops=dict(arrowstyle='-', lw=0.6, color='k', shrinkA=3, shrinkB=0))
    if k != 'ION':
        axa.plot([px], [py], 'o', ms=1.6, color='k')
axa.text(BASE_XY[0] * Ww, BASE_XY[1] * Hh, 'BASE', ha='center', va='center', fontsize=8)
axa.set_xlim(0, Ww)
axa.set_ylim(Hh, -0.11 * Hh)
D.panel(axa, 'a', x=0.0, y=0.95)

# ---------------------------------------------------------------- b: printed cryogenic design (SEM; --cad: CAD render)
# --blank (11/17, user): blank grey placeholder in place of the render -> figures/fig1_concept_blank.pdf
BLANK = '--blank' in sys.argv
CAD = '--cad' in sys.argv                                              # --cad (11/17, user): render without the placeholder tag
axb = ax_mm(97, 115, 84, 55)
axb.axis('off')
if BLANK:
    axb.add_patch(plt.Rectangle((0, 0), 1, 1, transform=axb.transAxes, color=D.SEM_BLANK, lw=0))
elif not CAD:                                                          # 12/15: SEM of the printed chip, already cropped to 84:55
    im = mpimg.imread(D.OUT + f"/sem_real/{D.DES['k12']}_hero.png")
    meta = json.load(open(D.OUT + f"/sem_real/{D.DES['k12']}_hero.json"))
    axb.imshow(im, cmap='gray', vmin=0, vmax=1 if im.max() <= 1 else 255, aspect='auto')
    D.scale_bar(axb, im.shape[1], meta['um_per_px_horizontal'], 200, '200 µm')
else:
    im = mpimg.imread(D.OUT + '/sem/E2E22_hero.png')
    meta = json.load(open(D.OUT + '/sem/E2E22_hero.json'))
    h, w = im.shape[:2]
    # 11/17 (user): crop below the black background band at the top (rows < 101) and to the 84:55 frame, so the render is not stretched
    ya, yb = int(round(h / 2 - 780 * h / 1800)), int(round(h / 2 + 780 * h / 1800))
    wc = (yb - ya) * 84 / 55
    xa, xb = int(round(w / 2 - wc / 2)), int(round(w / 2 + wc / 2))
    axb.imshow(im[ya:yb, xa:xb], cmap='gray', vmin=0, vmax=1 if im.max() <= 1 else 255, aspect='auto')
    D.scale_bar(axb, xb - xa, meta['um_per_px_horizontal'], 200, '200 µm')
D.panel(axb, 'b', x=-0.05, y=0.95)

# ---------------------------------------------------------------- c: crystal and wrapped sequence
row = list(csv.DictReader(open(f'{D.E2E}/runs/E2E22/metrics.csv')))[0]
assert row['it'] == '-1'
T, tau, tw, tg = (float(row[k]) for k in ('T_us', 'tau_us', 't_w_us', 't_gap_us'))
u = np.array([-1.4359, -0.4544, 0.4544, 1.4359])                   # 4-ion equilibrium positions (units of the length scale)
m = np.array([138., 171., 171., 138.])
K = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        if i != j:
            K[i, j] = -2 / abs(u[i] - u[j]) ** 3
    K[i, i] = 1 + sum(2 / abs(u[i] - u[p]) ** 3 for p in range(4) if p != i)
Mi = np.diag(m ** -0.5)
w2, V = np.linalg.eigh(Mi @ K @ Mi)
vg = Mi @ V[:, -1]
vg /= np.abs(vg).max()
axc = ax_mm(4, 96, 74, 16)
axc.set_xlim(-2.4, 2.4)
axc.set_ylim(-0.7, 0.8)
axc.set_aspect('equal', adjustable='datalim')                         # circular ions
axc.axis('off')
axc.plot([-2.2, 2.2], [0, 0], color='#cccccc', lw=0.6, zorder=0)
for ui, mi, vi in zip(u, m, vg):
    axc.add_patch(plt.Circle((ui, 0), 0.16, color='#9a9a9a' if mi < 150 else BLUE, zorder=2))
    axc.annotate('', xy=(ui + 0.30 * vi, 0.42), xytext=(ui, 0.42), arrowprops=dict(arrowstyle='-|>', color=DK2, lw=0.8, mutation_scale=6))
    axc.text(ui, -0.30, '$^{138}$Ba$^+$' if mi < 150 else '$^{171}$Yb$^+$', ha='center', va='top', fontsize=7.5, color=GREY)
D.panel(axc, 'c', x=-0.04, y=0.95)
ax = ax_mm(6, 58, 74, 34)
t_ms, t_end = tw + tg, 2 * tw + 2 * tg + T
t = np.linspace(-0.5, t_end + 0.5, 3000)


def ms_env(t, t0, T=T, tau=tau):
    s = t - t0
    up, dn = np.sin(np.pi * s / (2 * tau)) ** 2, np.sin(np.pi * (T - s) / (2 * tau)) ** 2
    return np.where((s < 0) | (s > T), 0.0, np.where(s < tau, up, np.where(s > T - tau, dn, 1.0)))


def wr_env(t, t0, h=0.78, tw=tw):
    s = t - t0
    return np.where((s < 0) | (s > tw), 0.0, h * np.sin(np.pi * s / tw) ** 2)


on = lambda e: np.where(e > 0, e, np.nan)                          # noqa: E731
e = ms_env(t, t_ms)
ax.fill_between(t, 0, e, color=BLUE, alpha=0.22, lw=0)
ax.plot(t, on(e), color=BLUE, lw=1.0)
for t0, lab in ((0.0, '$R_{\\varphi}$'), (t_ms + T + tg, '$R_{\\varphi}^{\\dagger}$')):
    e = wr_env(t, t0)
    ax.fill_between(t, 0, e, color=AMBER, alpha=0.30, lw=0)
    ax.plot(t, on(e), color=AMBER, lw=1.0)
    ax.text(t0 + tw / 2, 0.92, lab, ha='center', va='bottom', fontsize=8, color=AMBER)
ax.text(t_ms + T / 2, 0.45, 'MS pulse', ha='center', va='center', fontsize=8, color=DK2)
for a_, b_, lab in ((0.0, tw, '$t_w$'), (t_ms, t_ms + tau, '$\\tau_r$'), (t_ms, t_ms + T, '$T$')):
    y = -0.16 if lab != '$\\tau_r$' else 1.12
    ax.annotate('', xy=(a_, y), xytext=(b_, y), arrowprops=dict(arrowstyle='<->', color=DK2, lw=0.5, shrinkA=0, shrinkB=0))
    ax.text((a_ + b_) / 2, y - 0.05 if y < 0 else y + 0.04, lab, ha='center', va='top' if y < 0 else 'bottom', fontsize=7.5, color=DK2)
ax.set_xlim(t[0], t[-1])
ax.set_ylim(-0.42, 1.3)
ax.set_yticks([])
for sp in ('left', 'right', 'top'):                                      # 11/16 (user): no frame in c
    ax.spines[sp].set_visible(False)
ax.set_xlabel('Time (µs)', labelpad=1)

# ---------------------------------------------------------------- d: budget of the starting trap
B = D.budgets()
seed = {e: B[f'seed_conventional@{e}']['ch'] for e in ('k12', 'rt')}
cx = ax_mm(127, 58, 53, 44)
labels = [D.cap(lab) for _, lab, _ in D.CHANNELS]
yy = np.arange(len(labels))[::-1]
for env, off, name in (('k12', 0.19, '12 K'), ('rt', -0.19, 'room temp.')):
    v = np.array([max(seed[env][c], 1e-12) for c, _, _ in D.CHANNELS])
    cx.barh(yy + off, v, height=0.36, color=D.COL[f'seed_{env}'], left=1e-9, label=f'{name}: $r={D.sci_tex(B[f"seed_conventional@{env}"]["r"])}$')
cx.set_xscale('log')
cx.set_xlim(1e-8, 2e-3)
cx.set_ylim(-0.6, len(labels) - 0.4)
cx.set_yticks(yy)
cx.set_yticklabels(labels)
cx.set_xlabel('channel infidelity $r_c$', labelpad=1)
cx.legend(loc='lower left', frameon=False, handlelength=1.0, bbox_to_anchor=(0.0, 1.01), borderaxespad=0, fontsize=7.5, ncol=1, labelspacing=0.2)
D.panel(cx, 'd', x=-0.62, y=1.13)

# ---------------------------------------------------------------- e: one design iteration, computed data
axe = ax_mm(0, 0, WMM, 50)
axe.set_xlim(0, WMM)
axe.set_ylim(0, 50)
axe.axis('off')
D.panel(axe, 'e', x=0.0, y=0.95)
TINT, EDGE = '#eef3fa', '#a9c1e0'


def rbox(x, y, w, h, fc='white', ec=EDGE, lw=0.6, r=1.3):
    axe.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))


MINI = []


def mini(i, square=False):
    """plot axes centred in box i (no tick labels: the axis labels need only a narrow margin, shifted right/up by half of it)"""
    w = h = AX_S if square else None
    w, h = (w or AX_W), (h or AX_H)
    a = ax_mm(xs[i] + (WB - w) / 2 + 1.1, AX_Y + (AX_H - h) / 2, w, h)
    a.xaxis.label.set_size(7.3)
    a.yaxis.label.set_size(7.3)
    MINI.append(a)
    return a


Y0, HB, GAP = 11.0, 32.0, 3.0
WB = (WMM - 6.0 - 5 * GAP) / 6                                       # six equal boxes
xs = [3.0 + i * (WB + GAP) for i in range(6)]
AX_W, AX_H, AX_Y = WB - 6.0, HB - 13.0, Y0 + 5.2                      # plot area per box (below the title)
AX_S = AX_H                                                            # square panels
TITLES = ['Design variables', 'Field solver', 'Operating point', 'Noise', 'Wrapped gate', 'Gate infidelity']
rbox(xs[1] - 1.6, Y0 - 1.6, xs[5] + WB - xs[1] + 3.2, HB + 3.2, fc=TINT, ec='none', r=2.0)
xc = (xs[1] + xs[5] + WB) / 2
axe.text(xc, Y0 + HB + 3.4, 'Forward pass: differentiable model', fontsize=8, color=BLUE, ha='center', va='center')
for i, x in enumerate(xs):
    rbox(x, Y0, WB, HB)
    axe.text(x + WB / 2, Y0 + HB - 3.0, TITLES[i], fontsize=8, color=INK, fontweight='bold', ha='center', va='center')
    if i:
        arrow(axe, (xs[i - 1] + WB, Y0 + HB / 2), (x - 0.2, Y0 + HB / 2), BLUE, lw=1.0)

# design variables: top-down of the whole 1-mm cell of the cryogenic design (it 199) drawn as its control splines: DC cap outlines
# with their B-spline knots and the RF-blade control polygons at the lowest and highest of the 13 heights (extract_controls22.py)
J = json.load(open(D.OUT + f"/controls_{D.DES['k12']}_it{D.IT[D.DES['k12']]}.json"))
NC = dict(OUT='#f39c12', IN='#22b8cf', RFA='#d4a017', RFB='#9b59b6')


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


a = mini(0, square=True)
for k in range(4):                                                     # sector |y| <= x, mirrored and rotated by 90 deg
    M = rot(k * np.pi / 2)
    for sgn in (1, -1):
        for nm in ('OUT', 'IN'):
            Q = np.array(J[nm]['outline']) * 1e3 * [1, sgn] @ M.T
            Kn = np.array(J[nm]['knots'])[~np.array(J[nm]['fixed'])] * 1e3 * [1, sgn] @ M.T
            a.plot(Q[:, 0], Q[:, 1], color=NC[nm], lw=0.35)
            a.plot(Kn[:, 0], Kn[:, 1], 'o', ms=0.7, mew=0, color=NC[nm])
        cb = np.array(J['cb_top']) * 1e3 * [1, sgn] @ M.T
        a.plot(cb[:, 0], cb[:, 1], color='#777777', lw=0.35)
phi = np.array(J['phi']) * 1e3
for k in range(4):
    for h in (0, -1):
        uv = np.r_[phi[h], (phi[h] * [1, -1])[::-1]] @ rot(np.pi / 4 + k * np.pi / 2).T
        c = NC['RFA'] if k % 2 == 0 else NC['RFB']
        a.plot(uv[:, 0], uv[:, 1], '-', color=c, lw=0.4)
        a.plot(uv[:, 0], uv[:, 1], 'o', ms=0.8, mew=0, color=c)
a.set_xlim(-500, 500)
a.set_ylim(-500, 500)
a.set_aspect('equal')
a.set_xlabel('$x$', labelpad=0.5)
a.set_ylabel('$y$', labelpad=0.5)

# field solver: RF pseudopotential of the rational design in the x-y plane through the ion over the whole cell (+-500 um, the scale of the
# design-variable panel), from a local BEM solve of the loop mesh (pseudo_wide22.py), at its RF corner (57.36 MHz, 150 V, 171Yb+);
# RF blades cut by the plane are blank; log colour scale
from matplotlib.colors import LogNorm                                 # noqa: E402
QE, AMU, HB_ = 1.602176634e-19, 1.66053906660e-27, 1.054571817e-34
m_yb, Vrf, Om = 171 * AMU, 150.0, 2 * math.pi * 57.3575e6
PW = np.load(D.OUT + '/pseudo_wide_seed.npz')
U = QE ** 2 * Vrf ** 2 * PW['G2_Vmm2'] * 1e6 / (4 * m_yb * Om ** 2) / QE                    # eV
xg = PW['x_um']
# RF blades cut by the plane: the rational design's blades are prismatic, so its print-file section at 190 um is the section at the ion
# height (blade_sections.json, rotated back from the diagonal frame and copied to the four diagonals)
from shapely import affinity, contains_xy                              # noqa: E402
from shapely.ops import unary_union                                    # noqa: E402
g0 = wkt.loads(json.load(open(D.OUT + '/blade_sections.json'))['seed']['sections']['190'])
blades = unary_union([affinity.rotate(g0, 45 + 90 * k, origin=(0, 0)) for k in range(4)])
GXg, GYg = np.meshgrid(xg, xg, indexing='ij')
U = np.ma.masked_where(PW['mask'] | contains_xy(blades, GXg, GYg), np.maximum(U, 1e-4))
a = mini(1, square=True)
cmap = plt.get_cmap('Blues').copy()
cmap.set_bad('#bdbdbd')
a.pcolormesh(xg, xg, U.T, cmap=cmap, norm=LogNorm(vmin=1e-2, vmax=30), shading='auto', rasterized=True)
a.plot([0], [0], 'o', ms=2.2, color=RED)
a.set_xlim(-500, 500)
a.set_ylim(-500, 500)
a.set_aspect('equal')
a.set_xlabel('$x$', labelpad=0.5)
a.set_ylabel('$y$', labelpad=0.5)

# operating point: axial DC well and the four ions (harmonic, conventional curvature)
a2 = D.C2REF * 1e12                                                    # V/m^2
ell = (QE / (4 * math.pi * 8.8541878128e-12 * 2 * QE * a2 / QE)) ** (1 / 3)   # length scale (m) of phi = a2 z^2
zi = u * ell * 1e6
z = np.linspace(-6, 6, 200)
a = mini(2)
a.plot(z, a2 * (z * 1e-6) ** 2 * 1e3, color=BLUE, lw=1.0)
for zz, mm in zip(zi, m):
    a.plot([zz], [a2 * (zz * 1e-6) ** 2 * 1e3], 'o', ms=3.0, color='#9a9a9a' if mm < 150 else BLUE, mec='none')
a.set_xlabel('axial position $z$', labelpad=0.5)
a.set_ylabel('potential', labelpad=0.5)
a.set_xlim(-6, 6)

# ions and noise: axial field noise at the ion, 12 K, starting trap
f = np.logspace(3, 7, 300)
S_dac = (200e-9) ** 2 * 7.68e5 / (1 + (f / 1e5) ** 2)
w0 = 2 * math.pi * 0.97e6
S_srf = 4 * m_yb * HB_ * w0 * 1e3 / QE ** 2 * (f / 0.97e6) ** -1
a = mini(3)
a.loglog(f, S_dac + S_srf, color=BLUE, lw=1.0)
a.axvline(5.15e6, color=GREY, lw=0.5, ls=':')
a.text(5.15e6 * 0.7, 1.5e-9, 'Gate\nmode', fontsize=7.2, color=GREY, ha='right', va='bottom', linespacing=1.0)
a.set_xlabel('frequency', labelpad=0.5)
a.set_ylabel('noise $S_E$', labelpad=0.5)

# wrapped gate: pulse sequence at the final operating point of the cryogenic design (cert best@k12)
pk = D.cert(D.DES['k12'])['points']['best@k12']
Tc, tauc, twc, tgc = pk['T_us'], pk['tau_us'], pk['t_w_us'], pk['t_gap_us']
tt = np.linspace(-0.5, 2 * twc + 2 * tgc + Tc + 0.5, 2000)
a = mini(4)
ee = ms_env(tt, twc + tgc, T=Tc, tau=tauc)
a.fill_between(tt, 0, ee, color=BLUE, alpha=0.22, lw=0)
a.plot(tt, np.where(ee > 0, ee, np.nan), color=BLUE, lw=0.8)
for t0 in (0.0, twc + 2 * tgc + Tc):
    ee = wr_env(tt, t0, tw=twc)
    a.fill_between(tt, 0, ee, color=AMBER, alpha=0.30, lw=0)
    a.plot(tt, np.where(ee > 0, ee, np.nan), color=AMBER, lw=0.8)
a.set_xlim(tt[0], tt[-1])
a.set_ylim(0, 1.15)
a.set_yticks([])
a.set_xlabel('time', labelpad=0.5)
a.set_ylabel('amplitude', labelpad=0.5)

# gate infidelity: channels of the starting trap at 12 K
a = mini(5)
v = np.array([max(seed['k12'][c], 1e-12) for c, _, _ in D.CHANNELS])
a.barh(yy, v, height=0.7, color=D.COL['seed_k12'], left=1e-9)
a.set_xscale('log')
a.set_xlim(1e-8, 1e-3)
a.set_yticks([])
a.set_ylim(-0.7, len(v) - 0.3)
a.set_xlabel('infidelity $r_c$', labelpad=0.5)
a.set_ylabel('channel', labelpad=0.5)

from matplotlib.ticker import NullLocator                             # noqa: E402
for a in MINI:                                                         # axis labels only, no tick marks or numbers
    for ax_ in (a.xaxis, a.yaxis):
        ax_.set_major_locator(NullLocator())
        ax_.set_minor_locator(NullLocator())
    a.xaxis.labelpad = a.yaxis.labelpad = 1.0

# backward pass and constrained update
yb_ = 4.6
xe = xs[5] + WB / 2
axe.plot([xe, xe, xs[0] + WB + 0.4], [Y0 - 1.6, yb_, yb_], color=RED, lw=1.1, solid_joinstyle='round')
arrow(axe, (xs[0] + WB + 2.0, yb_), (xs[0] + WB + 0.3, yb_), RED, lw=1.1)
rbox(xs[0], 1.2, WB, 6.8, fc='#fbeeee', ec='#e5b5ae')
axe.text(xs[0] + WB / 2, 4.6, 'Constrained update', fontsize=7.6, color=INK, fontweight='bold', ha='center', va='center')
arrow(axe, (xs[0] + WB / 2, 8.1), (xs[0] + WB / 2, Y0 - 0.2), RED, lw=1.1)
axe.text(xc, yb_, 'Backward pass: gradient for every design variable', fontsize=8, color=RED, ha='center', va='center',
         bbox=dict(fc='white', ec='none', pad=2.0))
D.save(fig, 'fig1_concept_blank' if BLANK else 'fig1_concept_cad' if CAD else 'fig1_concept', min_pt=D.MAIN_MIN_PT)
