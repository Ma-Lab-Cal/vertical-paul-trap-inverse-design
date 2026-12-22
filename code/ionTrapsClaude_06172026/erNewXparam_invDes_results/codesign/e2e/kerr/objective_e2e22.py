"""objective_e2e22.py -- E2E22 objective (2026-10-29, user: "Word from on high is we need to redo both 12K and RT. Use the same RT model as
the run we just stopped, and the same 12K model as the design of record. However, now, our maximum RF voltage is 150V, and we are making
the RF frequency designable (nominally constrained to the interval [10MHz,1GHz] ...). The seed should also opertate the the "optimal" RF
frequency") -- objective_e2e20 (E2E20 v1.1 on objective v6 'wrap') with the RF drive frequency Omega_rf designable.

Symbols: Omega_rf = RF drive angular frequency; V_rf = RF amplitude; V_max = amplitude limit (150 V); q_max = Mathieu q limit of the
lightest ion (Ba, mass m_Ba), 0.4; c22 = C22 / 3963.33, the RF quadrupole per volt (um^-2); V_q(Omega_rf) = q_max m_Ba Omega_rf^2 /
(2 e sqrt3 c22 1e12), the amplitude at q_Ba = q_max; J = ln r + kappa_c hinge^2 (r = r_lin, the total linear gate infidelity).

Physics.  Omega_rf enters the model only through the RF pseudopotential, whose coefficient is e^2 V_rf^2 / (4 m Omega_rf^2)
(trap3d.Model, trap.zigzag_lambda), i.e. only through V_rf / Omega_rf, with V_rf = min(V_max, V_q(Omega_rf)) as in E2E7-E2E21.
V_rf / Omega_rf rises as Omega_rf below the corner (q-limited) and falls as 1 / Omega_rf above it (V-limited); the corner
    Omega_c = sqrt(2 e sqrt3 c22 1e12 V_max / (q_max m_Ba))            (q_Ba = q_max and V_rf = V_max together)
maximises the radial stiffness ~ (V_rf / Omega_rf)^2, and r decreases with that stiffness wherever measured (out/rf_omega screen,
10/29) -- so the optimum of r over Omega_rf in [omega_min, omega_max] is Omega_c clipped to the bounds.  E2E22 evaluates
Omega_rf = Omega_c(c22) in the graph at every evaluation (the seed included), so dJ/dC carries dOmega_c/dc22 (at the corner the radial
stiffness ~ c22, f_rad ~ sqrt(c22)); no extra forward or backward pass.
Certificate (same backward): dJ_dlnVoOm = dJ / d ln(V_rf / Omega_rf), everything else fixed.  The corner is the optimum over Omega_rf
iff dJ_dlnVoOm < 0 (logged every iteration).
Implementation.  trap3d.Model and zigzag_lambda use (V, Omega) only through V / Omega, so the patched code passes the reference drive
Omega_ref = rf['Omega'] (51.6 MHz, a float, as before) with the equivalent amplitude V_eff = V_rf Omega_ref / Omega_rf (identical
pseudopotential), and logs the physical V_rf_star, f_rf_MHz = Omega_rf / 2 pi, q_Ba_star.  Config block 'e2e22' of the v6 config:
omega_mode 'corner' (E2E22) or 'fixed' (= E2E20/E2E21 exactly), V_max (must equal the driver's --rf-vmax), omega_min_Hz, omega_max_Hz.
Runtime source patches (asserted single-occurrence replacements, the codebase's pattern); no existing file is edited.
Install: install(config) in place of objective_e2e20.install (it calls objective_e2e20.install first)."""
from __future__ import annotations

import inspect
import math
import os
import sys
import textwrap

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import objective_lin as OL                                                       # noqa: E402
import objective_v6 as OV                                                        # noqa: E402
import objective_e2e20 as OE                                                     # noqa: E402
from torchphys import objective3 as O3                                           # noqa: E402
from torchphys import trap as TR                                                 # noqa: E402

RT = torch.float64
VERSION = 'E2E22 v1.0'
DEFAULTS22 = dict(omega_mode='fixed', V_max=None, omega_min_Hz=1e7, omega_max_Hz=1e9)
CFG = dict(DEFAULTS22)


def rf_op(c22, rfc):
    """the RF operating point for RF quadrupole c22 (tensor): dict(V_eff, Om_ref, V, Om, q).  V_eff at Om_ref (float) gives the
    pseudopotential of the physical (V, Om); rfc['_g'] (a leaf = 1, optional) scales V_eff for the certificate dJ / d ln(V / Omega)."""
    Om_ref, qm, Vmax = float(rfc['Omega']), float(rfc['q_max']), float(rfc['V_max'])
    m0 = TR.MASS_U[0] * TR.AMU
    kq = 2 * TR.QE * math.sqrt(3) * c22 * 1e12                                   # V_q = qm m0 Om^2 / kq
    if CFG['omega_mode'] == 'fixed':
        Om = torch.as_tensor(Om_ref, dtype=RT)
        V = torch.minimum(torch.as_tensor(Vmax, dtype=RT), qm * m0 * Om ** 2 / kq)
    else:
        if CFG['V_max'] is None or abs(Vmax - float(CFG['V_max'])) > 1e-9:
            raise ValueError(f"E2E22: driver V_max {Vmax} V differs from the config's e2e22.V_max {CFG['V_max']}")
        Om_c = torch.sqrt(kq * Vmax / (qm * m0))
        lo, hi = 2 * math.pi * float(CFG['omega_min_Hz']), 2 * math.pi * float(CFG['omega_max_Hz'])
        if lo <= float(Om_c) <= hi:
            Om, V = Om_c, torch.as_tensor(Vmax, dtype=RT)                         # the corner: q = q_max and V = V_max
        else:
            Om = torch.as_tensor(min(max(float(Om_c), lo), hi), dtype=RT)
            V = torch.minimum(torch.as_tensor(Vmax, dtype=RT), qm * m0 * Om ** 2 / kq)
    g = rfc.get('_g')
    V_eff = V * (Om_ref / Om)
    if g is not None:
        V_eff = V_eff * g
    return dict(V_eff=V_eff, Om_ref=Om_ref, V=V, Om=Om, q=V * kq / (m0 * Om ** 2))


# ------------------------------------------------------------------------------------------------- linear_channels (3-D model)
_LC_REP = [
    ("    Om = float(rfc['Omega'])\n"
     "    Vq = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)\n"
     "    Vs = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), Vq)\n",
     "    _rf = RF_OP(c22, rfc)                                  # E2E22: designable Omega_rf; V_eff at Omega_ref = same pseudopotential\n"
     "    Om, Vs = _rf['Om_ref'], _rf['V_eff']\n"),
]
_lc_src = OL._patch(OE._lc_src, _LC_REP, 'objective_e2e20 linear_channels (E2E22)')
_lc_ns = dict(OE._lc_ns, RF_OP=rf_op)
exec(compile(_lc_src, OL.__file__ + ' [v6 patch, E2E20, E2E22]', 'exec'), _lc_ns)
linear_channels_22 = _lc_ns['linear_channels']

# ------------------------------------------------------------------------------------------------- build3: zigzag row, logs, certificate
_B3_REP = [
    ("    rfc = dict(RF_DEFAULT, **(cfg.get('rf') or {}))\n",
     "    rfc = dict(RF_DEFAULT, **(cfg.get('rf') or {}))\n"
     "    rfc['_g'] = torch.ones((), dtype=RT, requires_grad=want_grad)    # E2E22: certificate leaf (scales V / Omega)\n"),
    ("    Om = float(rfc['Omega'])\n"
     "    V_q = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)\n"
     "    V_star = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), V_q)\n",
     "    _rf = RF_OP(c22, dict(rfc, _g=None))                   # E2E22: the zigzag row at the designable Omega_rf\n"
     "    Om, V_star = _rf['Om_ref'], _rf['V_eff']\n"),
    ("V_rf_star=float(V_star), q_Ba_star=float(TR.mathieu_q(V_star, c22, Om, TR.MASS_U[0])),",
     "V_rf_star=float(_rf['V']), q_Ba_star=float(_rf['q']), f_rf_MHz=float(_rf['Om']) / (2 * math.pi * 1e6),"),
    ("    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')] + [TWt, TGt]\n"
     "    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf, gtw, gtg = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)\n",
     "    ins = [Ct, Qt, a2t, Tt, taut] + [sc[k] for k in ('heat', 'pos', 'laser', 'spec', 'dw', 'freq')] + [TWt, TGt, rfc['_g']]\n"
     "    gC, gQ, ga2, gT, gtau, gh, gp, gl, gs, gd, gf, gtw, gtg, grf = torch.autograd.grad(J, ins, allow_unused=True, retain_graph=True)\n"
     "    vals['dJ_dlnVoOm'] = 0.0 if grf is None else float(grf)        # E2E22: < 0 <=> the corner Omega_rf is optimal\n"),
]
_b3_src = OL._patch(OV._b3_src, _B3_REP, 'objective_v6 build3 (E2E22)')
_b3_ns = dict(OE._b3_ns, linear_channels=linear_channels_22, RF_OP=rf_op)
exec(compile(_b3_src, O3.__file__ + ' [E2E10 patch, v6, E2E20, E2E22]', 'exec'), _b3_ns)
_build3E22 = _b3_ns['build3']

# ------------------------------------------------------------------------------------------------- zz_at (driver scalar-step feasibility)
_ZZ_REP = [
    ("        Om = float(rfc['Omega'])\n"
     "        V_q = float(rfc['q_max']) * TR.MASS_U[0] * TR.AMU * Om ** 2 / (2 * TR.QE * math.sqrt(3) * c22 * 1e12)\n"
     "        V_star = torch.minimum(torch.as_tensor(float(rfc['V_max']), dtype=RT), V_q)\n",
     "        _rf = RF_OP(c22, rfc)                              # E2E22: designable Omega_rf\n"
     "        Om, V_star = _rf['Om_ref'], _rf['V_eff']\n"),
    ("V_rf_star=float(V_star),", "V_rf_star=float(_rf['V']), f_rf_MHz=float(_rf['Om']) / (2 * math.pi * 1e6),"),
]
_zz_src = OL._patch(textwrap.dedent(inspect.getsource(O3.zz_at)), _ZZ_REP, 'torchphys.objective3.zz_at (E2E22)')
_zz_ns = dict(O3.__dict__, RF_OP=rf_op)
exec(compile(_zz_src, O3.__file__ + ' [E2E22]', 'exec'), _zz_ns)
zz_at22 = _zz_ns['zz_at']


def build3E22(C, Q, spec, *a, **k):
    spec = dict(spec, e2e=dict(spec.get('e2e') or {}, **OE.env_overrides()))
    if not OE.CFG['rwa_residual']:
        spec['e2e']['rwa'] = False                                               # E2E20: no RWA residual term
    vals, objs, dFdQ = _build3E22(C, Q, spec, *a, **k)
    vals['objective_version'] = (f"{VERSION} (Omega_rf {CFG['omega_mode']}, V_max {CFG['V_max']} V) on {OE.VERSION} on {OV.VERSION} "
                                 f"{OV.CFG['variant']} ({OV.CFG.get('name', OV.CFG.get('_path', 'dict'))}); drops {sorted(OE.DROP) or 'none'}")
    return vals, objs, dFdQ


build3E22._v6 = True
build3E22._e2e20 = True
build3E22._e2e22 = True


def configure(cfg22):
    CFG.clear()
    CFG.update(DEFAULTS22, **(cfg22 or {}))
    if CFG['omega_mode'] not in ('fixed', 'corner'):
        raise ValueError(f"e2e22.omega_mode {CFG['omega_mode']!r} (known: 'fixed', 'corner')")


def install(config, log=print):
    OE.install(config, log=log)
    configure(OV.CFG.get('e2e22'))
    if not getattr(OL.build3L, '_e2e22', False):
        if OL.build3L is not OE.build3E20:
            raise RuntimeError('objective_e2e22.install must run right after objective_e2e20.install (before the e2e16 / e2e18 wrappers)')
        OL.build3L = build3E22
        OL.VERSIONS[4] = VERSION
    O3.zz_at = zz_at22
    if log:
        log(f"[E2E22] objective installed: Omega_rf {CFG['omega_mode']}"
            + (f" (corner of q_Ba = q_max and V_rf = {CFG['V_max']} V, bounds [{CFG['omega_min_Hz']:.3g}, {CFG['omega_max_Hz']:.3g}] Hz)"
               if CFG['omega_mode'] == 'corner' else ''))


def settings():
    return dict(OE.settings(), e2e22=dict(version=VERSION, cfg=dict(CFG)))
