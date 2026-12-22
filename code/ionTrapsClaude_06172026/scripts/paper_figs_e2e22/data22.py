"""data22.py -- shared data, channel groups and style for the E2E22 NCS manuscript figures (2026-11-04).

Designs of record: E2E22 it 199 (cryogenic, 12 K campaign) and E2E22R it 199 (room temperature, RT campaign). The seed is the
closed CAD starting geometry (geom_vs_tuning_fab/seed_z180.npz). The figures quote certified numbers only: the certificates
are runs/<run>/cert_global/certify10_it199.json and runs/E2E22/cert_seed_global/certify10_it-1.json. The conventional
seed point (rho = 1, reference a2, T and ramps) comes from fork A's out/verify_eval/budgets.json once that file exists.

Symbols:
  r       average gate infidelity of the wrapped Molmer-Sorensen (MS) gate, the sum of the ten channels;
  a2      axial curvature;
  C2ref   the seed's axial curvature, 9.7095e-5 V/um^2;
  T       MS pulse length;
  tau_r   ramp length;
  t_w     wrapper length;
  z       ion height above the floor;
  rho     Raman detuning relative to Delta0 = -15.3 THz;
  f_rf    RF drive frequency."""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402

R = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026'
E2E = R + '/erNewXparam_invDes_results/e2e_fidelity'
CO = R + '/erNewXparam_invDes_results/codesign'
PF22 = os.path.dirname(os.path.abspath(__file__))
OUT = PF22 + '/out'
FIG = os.environ.get('VPT_FIGURES', OUT + '/figures')   # release: the manuscript repository's figures/ folder (R + '/2026-07-Vertical-Paul-Trap-Inverse-Design/figures') on the authors' workstation
PKG = CO + '/tapeout/tapeout_11042026_LLNL_E2E22_rev2'
C2REF = 9.7095e-5
RUNS = dict(cryo='E2E22', rt='E2E22R')
IT = dict(E2E22=199, E2E22R=199, E2E23B2=199, E2E23R=199)
# 12/16 (user): the manuscript reports the printed designs E2E23B2 it 199 (12 K) and E2E23R it 199 (room temperature); the rational
# design (seed, E2E22 it -1 certificate) is unchanged. DES maps each environment to its design; CERT_DIR names certificate folders
# other than cert_global (E2E23R it 199 was evaluated into cert_it199; its cert_global holds it 197).
DES = dict(k12='E2E23B2', rt='E2E23R')
CERT_DIR = dict(E2E23R='cert_it199')
ENV_LABEL = dict(k12='12 K', rt='room temperature')

# the ten channels of the objective (param_ablation_e2e20.CHANNELS minus RWA, as on the E2E22 slides) and their members
# 11/17 (user): channels in descending order of the rational design at 12 K (Fig. 1d), used in every figure and table
CHANNELS = [('pos', 'ion position', ('r_pos',)),
            ('se', 'photon scattering', ('r_se', 'r_wrap_se')),
            ('heat', 'heating', ('r_heat',)),
            ('spec', 'spectator modes', ('r_spec',)),
            ('dw', 'Debye–Waller', ('r_dw', 'r_wrap_dw')),
            ('car', 'carrier excitation', ('r_car',)),
            ('int', 'laser intensity', ('r_int', 'r_wrap_int')),
            ('leak', 'wrapper leakage', ('r_wrap_leak', 'r_wrap_cal')),
            ('freq', 'mode frequency', ('r_freq', 'r_stray', 'r_kerr')),
            ('laser', 'laser phase', ('r_laser',))]

# colours: environments, designs, electrical nets (net colours as in the earlier manuscript figures)
COL = dict(k12='#2b6cb0', rt='#c0392b', seed='#7f7f7f', cryo='#2b6cb0', rtd='#c0392b')
SEM_BLANK = '#bdbdbd'                                                  # 11/17: grey of the blank SEM placeholders
SEED_NAME = 'conventional design'                                   # 12/18 (user): was 'rational design' (11/16); the seed (Xu et al.) trap
SI_MIN_PT = 8.0                                                       # SI: 8 pt (caption 10 pt), figures drawn at the 164-mm SI text width
MAIN_MIN_PT = 7.0 * 183 / 179.9                                      # 7 pt printed when a 183-mm figure fills the 510-pt text width
# 11/13 (user): the starting trap in desaturated environment colours, light bluish purple (12 K) and pink (room temperature)
COL.update(seed_k12='#a7abdf', seed_rt='#efa7b9')
NETCOL = dict(RFA='#d9a521', RFB='#8e6bbf', OUT='#f28e2b', IN='#3fbfcf', GND='#c4c4c4')
MM = 1 / 25.4                                                          # inches per mm (Nature: 89 mm single, 183 mm double column)


def style():
    plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.5,
                         'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
                         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0, 'mathtext.fontset': 'dejavusans',
                         'pdf.fonttype': 42, 'savefig.dpi': 600, 'axes.spines.top': True, 'axes.spines.right': True})   # 11/13: frame on all sides


def panel(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def cert(run):
    """certified points of a design ('E2E22', 'E2E22R', 'E2E23B2', 'E2E23R') or of the seed ('seed')"""
    p = (f'{E2E}/runs/E2E22/cert_seed_global/certify10_it-1.json' if run == 'seed'
         else f'{E2E}/runs/{run}/{CERT_DIR.get(run, "cert_global")}/certify10_it{IT[run]}.json')
    return json.load(open(p))


def group(point):
    """the ten channel values of a certificate point (dict of r_* members)"""
    return {k: sum(float(point.get(m) or 0.0) for m in mem) for k, _, mem in CHANNELS}


# fork A channel keys (param_ablation_e2e20.CHANNELS) -> ours
FORKA_CH = dict(pos='phase_pos', laser='phase_las', se='se', freq='freq', spec='spec', dw='dw', heat='heat', car='car', int='int',
                leak='leak')


def budgets():
    """fork A's budgets.json, normalized: {point key: dict(r, ch={our channel key: value}, op, sub, feasible)}, or None.
    Keys: seed_conventional@<env>, seed_conventional_looprho@<env>, seed_cert@<env>, E2E22_cert@<env>, E2E22R_cert@<env>, ..."""
    p = f'{OUT}/verify_eval/budgets.json'
    if not os.path.exists(p):
        return None
    out = {}
    for k, v in json.load(open(p))['points'].items():
        out[k] = dict(r=v['r'], ch={m: v['channels'][f] for m, f in FORKA_CH.items()}, op=v.get('op'), sub=v.get('sub'),
                      feasible=v.get('feasible'))
    return out


def seed_protocol_best(env):
    """best seed-geometry point with the co-optimized protocol, as dict(r, ch, z, op) or None: fork A gain_decomposition.json
    env[env].refined_best (coarse grid over z0, a2, T, then coordinate search over a2, T, tau_r, t_w, t_g; Raman detuning by the loop
    power rule), else the older gaindec_adam_s*.json runs"""
    import glob
    gd = f'{OUT}/verify_eval/gain_decomposition.json'
    if os.path.exists(gd):
        rb = json.load(open(gd)).get('env', {}).get(env, {}).get('refined_best')
        if rb:
            return dict(r=rb['r'], ch={m: rb['channels'][f_] for m, f_ in FORKA_CH.items()}, z=rb['z'],
                        op={k: rb[k] for k in ('a2_C2ref', 'T_us', 'tau_us', 't_w_us', 't_gap_us', 'rho', 'lambda_nm') if k in rb})
    best = None
    for f in glob.glob(f'{OUT}/verify_eval/gaindec_adam_s*.json'):
        for run in json.load(open(f))['runs'].values():
            b = run.get('best')
            if run.get('env') == env and b and (best is None or b['r'] < best['r']):
                best = dict(r=b['r'], ch={m: b['v']['channels'][f_] for m, f_ in FORKA_CH.items()}, x=b['x'], z=run['z'],
                            op=b['v'].get('op'))
    return best


def metrics(run):
    rows = list(csv.DictReader(open(f'{E2E}/runs/{run}/metrics.csv')))

    def col(k):
        return [float(r[k]) if r.get(k) not in (None, '', 'nan', 'None') else float('nan') for r in rows]
    return col


def cap(x):
    """sentence case: first letter upper case"""
    return x[0].upper() + x[1:] if x and x[0].islower() else x


def finish(fig, min_pt):
    """11/16 (user): sentence case for every text (first letter capitalised unless it is math, a digit or a panel letter) and a
    font-size floor min_pt (points at the drawn size; the caller converts from the printed size). Prints what it changed."""
    import matplotlib.text as mtext
    from matplotlib.ticker import FixedFormatter
    for ax in fig.axes:                                                # fixed tick labels are re-created from the formatter at draw time
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                fmt.seq = [x[0].upper() + x[1:] if x and x[0].islower() else x for x in fmt.seq]
    fig.canvas.draw()
    bumped = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        if s[0].islower() and not (len(s) == 1 and t.get_fontweight() == 'bold'):     # panel letters a, b, ... stay lower case
            t.set_text(s[0].upper() + s[1:])
        if t.get_fontsize() < min_pt - 1e-6:
            bumped.append((round(t.get_fontsize(), 2), s[:24]))
            t.set_fontsize(min_pt)
    if bumped:
        print(f'  font floor {min_pt:.2f} pt applied to {len(bumped)} texts, e.g. {bumped[:4]}')


def save(fig, name, min_pt=None):
    """min_pt: font floor at the drawn size (main figures: 7 pt printed at 510 pt text width; SI: 8 pt printed)"""
    if min_pt:
        finish(fig, min_pt)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f'{FIG}/{name}.pdf')
    os.makedirs(f'{OUT}/fig_png', exist_ok=True)                 # 12/16: PNG previews kept out of the repo (user: figures only)
    fig.savefig(f'{OUT}/fig_png/{name}.png', dpi=300)
    print('wrote', f'{FIG}/{name}.pdf')


def sem_tag(ax):
    """corner tag on a CAD render that stands in for an SEM until the devices are imaged"""
    ax.text(0.985, 0.975, 'CAD render, to be replaced by SEM', transform=ax.transAxes, ha='right', va='top', fontsize=7.5,
            color='white', bbox=dict(boxstyle='square,pad=0.25', fc='#b00020', ec='none', alpha=0.9))


def scale_bar(ax, img_w_px, um_per_px, length_um, label, x0=0.06, y0=0.07, color='white'):
    """horizontal scale bar on an image axis (parallel projection: valid along the image horizontal)"""
    frac = length_um / um_per_px / img_w_px
    ax.plot([x0, x0 + frac], [y0, y0], transform=ax.transAxes, color=color, lw=1.6, solid_capstyle='butt')
    ax.text(x0 + frac / 2, y0 + 0.02, label, transform=ax.transAxes, ha='center', va='bottom', color=color, fontsize=7.5)


def sci_tex(x, d=2):
    """3.96\\times10^{-5} for figure labels (mathtext)"""
    m, e = f'{x:.{d}e}'.split('e')
    return f'{m}\\times10^{{{int(e)}}}'


def raman_lambda_nm(rho):
    """Raman wavelength (nm) for the detuning parameter rho = h(Delta0)/h(Delta), h(Delta) = w_f/(|Delta|(|Delta| + w_f)) of the objective
    (w_f = 99.8 THz fine-structure splitting, Delta0 = -15.3 THz, detuning measured red of the 2S1/2-2P1/2 line, so rho = 1 at 376.63 nm
    and rho = 5.672 at 400 nm; cfg E2E22_12K.json e2e20_laser.rho_to_detuning)."""
    rho = np.asarray(rho, float)
    wf, d0, c = 99.8, 15.3, 299792.458
    d = (-wf + np.sqrt(wf ** 2 + 4 * rho * d0 * (d0 + wf))) / 2              # |Delta| in THz
    return c / (c / 376.6284224676189 + d0 - d)
