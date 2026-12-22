"""
objective_tools.py -- Objective expressions, coefficient parsing, and success
criteria for the C22/C32/C42 inverse-design campaign.

The campaign sets the COMSOL sensitivity objective (gobj1's objectiveExpression
on the v5 model) to one of the expression strings built here; the adjoint then
differentiates the composite exactly, so one solve per iteration yields the
full gradient. All expressions are made dimensionless by dividing the C
coefficients (unit V) by 1[V] before entering log()/ratios.

Signed coefficients are read from the gev4 table export (coeffs_DYN.txt),
columns: freq, C22, C32, C42, C52, C62, C66, C1010, C1, C2, C3, C4,
log-a2-form, log-a3-form, -log(C22^2), dvol.

Run inside the comsolEnv conda environment.
"""
from __future__ import annotations

import json
import math
import numpy as np

# Column layout of coeffs_DYN.txt (after the leading freq column), fixed by
# the gev4 evaluation in the v4/v5 model.
GEV4_COLS = ["C22", "C32", "C42", "C52", "C62", "C66", "C1010",
             "C1", "C2", "C3", "C4", "log_a2_form", "log_a3_form",
             "neg_log_C22sq", "dvol"]


def parse_coeffs(path):
    """Read coeffs_DYN.txt -> dict of signed coefficient values."""
    from trap_lib import readInComsolFile
    arr = np.atleast_2d(readInComsolFile(path))
    vals = arr[0, 1:1 + len(GEV4_COLS)]
    return {k: float(v) for k, v in zip(GEV4_COLS, vals)}


# --------------------------------------------------------------------------
# Anharmonicity parameters
# --------------------------------------------------------------------------
def a2a3(C22, C32, C42):
    """a2 = -15/16 (C32/C22)^2 + 3/4 (C42/C22);  a3 = (C32/C22) * a2.

    Works on floats, numpy arrays, or torch tensors.
    """
    r3 = C32 / C22
    r4 = C42 / C22
    a2 = -15.0 / 16.0 * r3 ** 2 + 3.0 / 4.0 * r4
    a3 = r3 * a2
    return a2, a3


# --------------------------------------------------------------------------
# COMSOL objective expression builders (strings for gobj1)
# --------------------------------------------------------------------------
def expr_legacy_c22():
    """The validated reference objective."""
    return "-C22^2"


def expr_log_composite(w3, w4, eps3, eps4, delta=1e-12):
    """O1: scale-invariant log composite (primary campaign objective).

    J = -log((C22/1V)^2 + delta) + w3*log((C32/1V)^2 + eps3)
                                 + w4*log((C42/1V)^2 + eps4)

    eps3/eps4 are *squared-coefficient* floors: once C^2 << eps the term's
    pull vanishes smoothly (no chasing solve noise, no log singularity).
    """
    return (f"-log((C22/1[V])^2+{delta:.6e}) "
            f"+{w3:.6g}*log((C32/1[V])^2+{eps3:.6e}) "
            f"+{w4:.6g}*log((C42/1[V])^2+{eps4:.6e})")


def expr_quadratic_normalized(C22_b, C32_t, C42_t, w3, w4):
    """O2: baseline/target-normalized quadratic (fallback)."""
    return (f"-(C22/{abs(C22_b):.6e}[V])^2 "
            f"+{w3:.6g}*(C32/{abs(C32_t):.6e}[V])^2 "
            f"+{w4:.6g}*(C42/{abs(C42_t):.6e}[V])^2")


# dimensionless ratio strings used by the refinement objective
_R3 = "(C32/C22)"
_R4 = "(C42/C22)"
A2_EXPR = f"(-15/16*{_R3}^2+3/4*{_R4})"
A3_EXPR = f"({_R3}*{A2_EXPR})"


def expr_refinement(eps_a2, eps_a3, wa3=1.0,
                    c22_floor_ratio=None, C22_b=None, lam22=30.0, tau22=0.01,
                    c32_cap=None, c42_cap=None, lam_c=30.0):
    """O3: minimize log(a2^2) + wa3*log(a3^2) subject to hinge penalties that
    keep the already-met criteria met.

    - eps_a2/eps_a3: floors on a2^2 / a3^2 (set ~ (target/3)^2).
    - C22 floor hinge: lam22 * max(0, c22_floor_ratio - |C22|/|C22_b|)^2/tau22^2
      (squared hinge, C^1 smooth; COMSOL max() is supported in expressions).
    - C32/C42 cap hinges: lam_c * max(0, (C/cap)^2 - 1)^2.
    """
    terms = [f"log({A2_EXPR}^2+{eps_a2:.6e})",
             f"+{wa3:.6g}*log({A3_EXPR}^2+{eps_a3:.6e})"]
    if c22_floor_ratio is not None:
        terms.append(
            f"+{lam22:.6g}*(max(0,{c22_floor_ratio:.6g}"
            f"-abs(C22)/{abs(C22_b):.6e}[V])/{tau22:.6g})^2")
    if c32_cap is not None:
        terms.append(f"+{lam_c:.6g}*max(0,(C32/{c32_cap:.6e}[V])^2-1)^2")
    if c42_cap is not None:
        terms.append(f"+{lam_c:.6g}*max(0,(C42/{c42_cap:.6e}[V])^2-1)^2")
    return " ".join(terms)


def expr_combined(g, eps_a2, eps_a3, jzi_cyl_base=None,
                  w2=1.0, w3=1.0, wz=0.0, wc=1.0,
                  cap32=None, cap42=None, lam_cap=30.0, anh_maint=1.0,
                  delta=1e-12):
    """Combined objective for the legacy 'climb-C22-cleanly' run.

    With wz==0 (or jzi_cyl_base None) the z-variance term is OMITTED entirely
    -- no `Jzi_cyl` symbol is emitted, so the expression compiles on the plain
    v7 model (which lacks that variable). Use wz>0 only with the v7z model.

    gobj1(g) = w2*log(a2^2 + eps_a2) + w3*log(a3^2 + eps_a3)   [anharmonicity]
             + lam_cap*[hinge(C32/cap32) + hinge(C42/cap42)]    [keep field bounded]
             + wz*(Jzi_cyl/Jzi_cyl_base)^2                      [z-variance co-penalty]
             - (g*wc)*log((C22/1V)^2 + delta)                   [C22 reward, GATED]

    The anharmonicity log terms dominate (steep gradient) while a2/a3 are above
    their eps floors and flatten at the floor. `g` in [0,1] is a data-triggered
    gate (from the previous solve's a2/a3): g=0 while anharmonicity is above the
    noise floor (C22 not prioritized), g->1 as a2/a3 reach the floor (releasing
    the unbounded C22 climb). The z-variance term (Jzi_cyl over the 5um x 8um
    cylinder) is an always-on co-penalty -- it does NOT gate C22.

    The C32/C42 cap hinges (zero while |C|<=cap, restoring above) are ESSENTIAL:
    without them, minimizing a2/a3 can take the degenerate path of blowing up
    C32 and C42 in a correlated way (a2~0 with a dirty field). Set caps ~baseline
    so they only bind if the field would get worse than PFBase.
    """
    # the gate also FADES the anharmonicity log penalty as it opens: once a2/a3
    # have hit the floor (g->1) the penalty drops to a maintenance level
    # `anh_maint` (so it no longer drowns the C22 reward), while the C32/C42 caps
    # + z-penalty keep the field clean during the climb. anh_maint=1.0 disables
    # the fade (pure suppression).
    aw2 = w2 * (1.0 - g * (1.0 - anh_maint))
    aw3 = w3 * (1.0 - g * (1.0 - anh_maint))
    terms = [f"{aw2:.6g}*log({A2_EXPR}^2+{eps_a2:.6e})",
             f"+{aw3:.6g}*log({A3_EXPR}^2+{eps_a3:.6e})"]
    if cap32 is not None:
        terms.append(f"+{lam_cap:.6g}*max(0,(C32/{cap32:.6e}[V])^2-1)^2")
    if cap42 is not None:
        terms.append(f"+{lam_cap:.6g}*max(0,(C42/{cap42:.6e}[V])^2-1)^2")
    if wz != 0.0 and jzi_cyl_base is not None:
        terms.append(f"+{wz:.6g}*(Jzi_cyl/{jzi_cyl_base:.6e})^2")
    terms.append(f"-{(g * wc):.6g}*log((C22/1[V])^2+{delta:.6e})")
    return " ".join(terms)


def combined_gate(a2, a3, floor_a2, floor_a3, margin=1.0):
    """Data-triggered C22 gate g in [0,1]: 0 while anharmonicity is >> floor,
    ramps to 1 as the worse of |a2|/floor_a2, |a3|/floor_a3 falls to 1 over
    `margin` decades. (r=1 -> g=1; r=10^margin -> g=0.)"""
    r = max(abs(a2) / max(floor_a2, 1e-300), abs(a3) / max(floor_a3, 1e-300))
    g = 1.0 - np.log10(max(r, 1e-300)) / max(margin, 1e-6)
    return float(min(1.0, max(0.0, g)))


def expr_cap_c22(C22_b, cap3, cap4, lam=1.0, squared=False,
                 jzi_base=None, wz=0.0, jzi_name='Jzi_cyl2'):
    """Maximize C22 subject to soft one-sided caps on |C32|, |C42|.

    J = -(C22/C22_b)^2
        + lam * max(0, (C32/cap3)^2 - 1)[^2]
        + lam * max(0, (C42/cap4)^2 - 1)[^2]

    The hinges are exactly zero (no force) while |C_l| <= cap_l, so C22 is
    maximized freely until raising it would push a coefficient past its cap,
    at which point a restoring force binds. The penalty is *linear* in the
    squared-ratio excess (not squared): its gradient wrt C_l is
    2*lam*C_l/cap_l^2 above the cap -- finite, and proportional to C_l so it
    pushes ~10x harder at the PFBase value (10x over cap) than near the cap,
    without the quartic blow-up of a squared hinge. The equilibrium is
    "C22 as large as the caps allow" = the 6-criteria frontier. Set caps below
    target to pursue the stretch.

    squared=True squares the hinges (the `combined`-objective style): the
    gradient is then C1-continuous at the cap and PROPORTIONAL to the
    excursion just above it. Needed for momentum optimizers (Adam): the
    linear hinge's on/off gradient kink at the cap boundary drives a
    sustained bang-bang limit cycle (momentum overshoots the band on every
    crossing; observed at ~15-20x cap amplitude, capadam A1 smoke 07/01),
    while the squared hinge restores near-cap excursions gently.

    jzi_base/wz: optional z-invariance co-term +wz*(<jzi_name>/jzi_base)^2 --
    quadratic ratio so the pull decays linearly as the quantity falls
    (self-saturating at the remesh-chatter floor, no noise-chasing; the form
    proven in the 06/18 combined runs). <jzi_name> must be a variable defined
    in the loaded model (Jzi_cyl2 = v7z2.mph, 2um cylinder at the ion)."""
    p = "^2" if squared else ""
    s = (f"-(C22/{abs(C22_b):.6e}[V])^2 "
         f"+{lam:.6g}*max(0,(C32/{cap3:.6e}[V])^2-1){p} "
         f"+{lam:.6g}*max(0,(C42/{cap4:.6e}[V])^2-1){p}")
    if wz != 0.0 and jzi_base is not None:
        s += f" +{wz:.6g}*({jzi_name}/{jzi_base:.6e})^2"
    return s


def py_cap_c22(C22, C32, C42, C22_b, cap3, cap4, lam=1.0, squared=False,
               jzi=None, jzi_base=None, wz=0.0):
    import torch
    is_t = any(hasattr(x, "requires_grad") for x in (C22, C32, C42))
    relu = (lambda x: torch.clamp(x, min=0.0)) if is_t else (
        lambda x: np.maximum(x, 0.0))
    h3 = relu((C32 / cap3) ** 2 - 1.0)
    h4 = relu((C42 / cap4) ** 2 - 1.0)
    if squared:
        h3, h4 = h3 ** 2, h4 ** 2
    J = -(C22 / abs(C22_b)) ** 2 + lam * h3 + lam * h4
    if wz != 0.0 and jzi_base is not None and jzi is not None:
        J = J + wz * (jzi / jzi_base) ** 2
    return J


def expr_single_term(which, eps):
    """Single-term log objectives for the gradient-balance probe."""
    if which == "C22":
        return f"-log((C22/1[V])^2+{eps:.6e})"
    return f"log(({which}/1[V])^2+{eps:.6e})"


# --------------------------------------------------------------------------
# Python-side mirrors (numerics / unit tests / per-iteration bookkeeping)
# --------------------------------------------------------------------------
def py_log_composite(C22, C32, C42, w3, w4, eps3, eps4, delta=1e-12):
    import torch
    is_t = any(hasattr(x, "requires_grad") for x in (C22, C32, C42))
    lg = torch.log if is_t else np.log
    return (-lg(C22 ** 2 + delta) + w3 * lg(C32 ** 2 + eps3)
            + w4 * lg(C42 ** 2 + eps4))


def py_refinement(C22, C32, C42, eps_a2, eps_a3, wa3=1.0,
                  c22_floor_ratio=None, C22_b=None, lam22=30.0, tau22=0.01,
                  c32_cap=None, c42_cap=None, lam_c=30.0):
    import torch
    is_t = any(hasattr(x, "requires_grad") for x in (C22, C32, C42))
    lg = torch.log if is_t else np.log
    relu = (lambda x: torch.clamp(x, min=0.0)) if is_t else (
        lambda x: np.maximum(x, 0.0))
    absf = torch.abs if is_t else np.abs
    a2, a3 = a2a3(C22, C32, C42)
    J = lg(a2 ** 2 + eps_a2) + wa3 * lg(a3 ** 2 + eps_a3)
    if c22_floor_ratio is not None:
        J = J + lam22 * (relu(c22_floor_ratio - absf(C22) / abs(C22_b))
                         / tau22) ** 2
    if c32_cap is not None:
        J = J + lam_c * relu((C32 / c32_cap) ** 2 - 1.0) ** 2
    if c42_cap is not None:
        J = J + lam_c * relu((C42 / c42_cap) ** 2 - 1.0) ** 2
    return J


# --------------------------------------------------------------------------
# Success criteria
# --------------------------------------------------------------------------
CRITERIA = ["C22_up20", "C32_down10", "C42_down10", "a2_down10", "a3_down10",
            "dist_77um"]


def load_baseline(path):
    with open(path) as f:
        return json.load(f)


def evaluate_criteria(coeffs, min_dist_mm, baseline,
                      c22_factor=1.2, a_down_factor=0.1, c_down_factor=0.1,
                      dist_min=0.077, noise_floor=None):
    """coeffs: dict with signed C22/C32/C42 (V); baseline: baseline_metrics.json
    dict. Targets account for the measured solve-noise floor: a coefficient
    criterion counts as met if |C| <= max(factor*|C_base|, 3*noise_std).

    Parameters (defaults preserve the original +20% / down-10x / 77um behavior):
      c22_factor    -- C22 must reach this multiple of baseline |C22| (1.2=+20%).
      a_down_factor -- a2,a3 down target = a_down_factor*|baseline| (0.1=down-10x;
                       0.01=down-100x).
      c_down_factor -- C32,C42 down target = c_down_factor*|baseline|.
      dist_min      -- min ion-surface clearance (mm).
      noise_floor   -- if given, the down targets are floored at this absolute
                       value (the measured remesh-chatter floor ~3e-5) instead
                       of 3*noise_std (the much smaller fixed-phi solver noise).

    Note: the criterion KEYS keep their historical names (C22_up20, *_down10)
    so ranking_score()/the report keep working regardless of the factors.
    Returns dict {criterion: {met, value, target, ratio}}."""
    b = baseline
    C22, C32, C42 = coeffs["C22"], coeffs["C32"], coeffs["C42"]
    a2, a3 = a2a3(C22, C32, C42)
    noise = b.get("noise_std", {})

    def _down(name, val, base, factor):
        nf = noise_floor if noise_floor is not None else 3.0 * noise.get(name, 0.0)
        tgt = max(factor * abs(base), nf)
        return {"met": bool(abs(val) <= tgt), "value": val,
                "target": tgt, "ratio": abs(val) / max(abs(base), 1e-300)}

    out = {
        "C22_up20": {"met": bool(abs(C22) >= c22_factor * abs(b["C22"])),
                     "value": C22, "target": c22_factor * abs(b["C22"]),
                     "ratio": abs(C22) / abs(b["C22"])},
        "C32_down10": _down("C32", C32, b["C32"], c_down_factor),
        "C42_down10": _down("C42", C42, b["C42"], c_down_factor),
        "a2_down10": _down("a2", a2, b["a2"], a_down_factor),
        "a3_down10": _down("a3", a3, b["a3"], a_down_factor),
        "dist_77um": {"met": bool(min_dist_mm >= dist_min),
                      "value": min_dist_mm, "target": dist_min,
                      "ratio": min_dist_mm / dist_min},
    }
    out["all_met"] = all(out[c]["met"] for c in CRITERIA)
    out["n_met"] = sum(out[c]["met"] for c in CRITERIA)
    out["a2"], out["a3"] = float(a2), float(a3)
    out["max_abs_a"] = float(max(abs(a2), abs(a3)))
    return out


# --------------------------------------------------------------------------
# 2026-06-09 campaign: v2 criteria (Objective.md rewrite)
#   C22 +5% (amended 2026-06-09 from +15% per user instruction); C32, C42
#   down 10x; a2, a3 down 100x; surface >= 76 um; traces settle to a roughly
#   constant order of magnitude.
# --------------------------------------------------------------------------
C22_UP_FACTOR = 1.05
CRITERIA_V2 = ["C22_up5", "C32_down10", "C42_down10", "a2_down100",
               "a3_down100", "dist_76um", "traces_stable"]
R_MIN_SURF = 0.076


def trace_stability(traces, window=100, max_spread_decades=0.7, floors=None):
    """Order-of-magnitude stability of suppression traces.

    traces: dict name -> 1D array-like of signed values (iteration order).
    For each trace, over the trailing `window` entries, the spread is
    log10(max|v| / min|v|) with |v| floored (3x solve noise or 1e-300).
    Stable <=> every spread <= max_spread_decades and at least window/2
    entries are available.
    """
    floors = floors or {}
    out = {'spreads': {}, 'window': window,
           'max_spread_decades': max_spread_decades}
    ok = True
    n_min = None
    for name, v in traces.items():
        v = np.abs(np.asarray(v, dtype=float))[-window:]
        n_min = len(v) if n_min is None else min(n_min, len(v))
        fl = max(float(floors.get(name, 0.0)), 1e-300)
        v = np.maximum(v, fl)
        spread = float(np.log10(v.max() / v.min())) if len(v) else np.inf
        out['spreads'][name] = spread
        if spread > max_spread_decades:
            ok = False
    out['n'] = int(n_min or 0)
    if (n_min or 0) < window // 2:
        ok = False
    out['stable'] = bool(ok)
    return out


def evaluate_criteria_v2(coeffs, min_dist_mm, baseline, stability=None):
    """7-criteria evaluation for the 2026-06-09 objective. `stability` is a
    trace_stability() result (None counts as not-yet-stable)."""
    b = baseline
    C22, C32, C42 = coeffs["C22"], coeffs["C32"], coeffs["C42"]
    a2, a3 = a2a3(C22, C32, C42)
    noise = b.get("noise_std", {})

    def down(name, val, base, factor):
        tgt = max(factor * abs(base), 3.0 * noise.get(name, 0.0))
        return {"met": bool(abs(val) <= tgt), "value": float(val),
                "target": tgt, "ratio": abs(val) / max(abs(base), 1e-300)}

    out = {
        "C22_up5": {"met": bool(abs(C22) >= C22_UP_FACTOR * abs(b["C22"])),
                    "value": float(C22),
                    "target": C22_UP_FACTOR * abs(b["C22"]),
                    "ratio": abs(C22) / abs(b["C22"])},
        "C32_down10": down("C32", C32, b["C32"], 0.1),
        "C42_down10": down("C42", C42, b["C42"], 0.1),
        "a2_down100": down("a2", a2, b["a2"], 0.01),
        "a3_down100": down("a3", a3, b["a3"], 0.01),
        "dist_76um": {"met": bool(min_dist_mm >= R_MIN_SURF),
                      "value": float(min_dist_mm), "target": R_MIN_SURF,
                      "ratio": min_dist_mm / R_MIN_SURF},
        "traces_stable": {
            "met": bool(stability["stable"]) if stability else False,
            "value": (max(stability["spreads"].values())
                      if stability and stability["spreads"] else None),
            "target": (stability or {}).get("max_spread_decades", 0.7)},
    }
    out["all_met"] = all(out[c]["met"] for c in CRITERIA_V2)
    out["n_met"] = sum(out[c]["met"] for c in CRITERIA_V2)
    out["a2"], out["a3"] = float(a2), float(a3)
    out["max_abs_a"] = float(max(abs(a2), abs(a3)))
    return out


def ranking_score_v2(crit):
    """Lower is better. All-met designs rank by -|C22| (maximize the
    quadrupole among qualifying designs); otherwise (criteria missed,
    aggregate shortfall). Distance violations heavily penalized."""
    quant = [c for c in CRITERIA_V2 if c != "traces_stable"]
    missed = len(quant) - sum(crit[c]["met"] for c in quant)
    if missed == 0:
        return (0, -abs(crit["C22_up5"]["value"]))
    shortfall = 0.0
    for c in quant:
        e = crit[c]
        if e["met"]:
            continue
        if c == "C22_up5":
            shortfall += max(0.0, e["target"] - abs(e["value"])) / e["target"]
        elif c == "dist_76um":
            shortfall += 100.0 * max(0.0, R_MIN_SURF - e["value"]) / R_MIN_SURF
        else:
            shortfall += max(0.0, abs(e["value"]) / e["target"] - 1.0)
    return (missed, shortfall)


# --------------------------------------------------------------------------
# 2026-06-11: z-invariance of the field in the trap sphere.
# The multipole basis is a z-dependence decomposition: C22's field is exactly
# z-invariant; the z-VARYING content is the higher m=2 ladder (C32, C42, C52,
# C62) and the axial terms (C2 dominant ~0.565 but structurally pinned by the
# finite blade height; C3, C4 small anharmonics; C1 = uniform Ez whose FIELD
# is z-invariant -> monitored, not driven). The direct physical readout is
# the model's own Jzi = <[d(|E|^2)/dz]^2> over the trap-sphere volume.
# --------------------------------------------------------------------------
Z_LADDER = ["C32", "C42", "C52", "C62"]
Z_DRIVEN = ["C52", "C62", "C3", "C4"]      # full-pull objective terms
Z_GENTLE = ["C2"]                          # gentle-pull (huge, pinned)


def zinv_metrics(coeffs, base_full):
    """Ratios of every z-varying coefficient to baseline + ladder norm."""
    out = {}
    for k in Z_LADDER + ["C2", "C3", "C4", "C1"]:
        if k in coeffs and k in base_full:
            out[f"{k}_ratio"] = abs(coeffs[k]) / max(abs(base_full[k]), 1e-300)
    lad = np.sqrt(sum(coeffs[k] ** 2 for k in Z_LADDER))
    lad0 = np.sqrt(sum(base_full[k] ** 2 for k in Z_LADDER))
    out["Zladder"] = float(lad / abs(coeffs["C22"]))
    out["Zladder_ratio"] = float(lad / lad0)
    return out


def expr_zinv_terms(base_full, pull=1.5, pull_c2=0.7):
    """COMSOL expression fragment for the z-invariance objective terms.

    Per-coefficient quadratics (Ck/s_k)^2 with s_k = |baseline|, weighted so
    each term's pull |dJ/dCk| at the baseline value equals `pull` (gentle
    `pull_c2` for the structurally-pinned C2). Pulls decay linearly as the
    coefficients fall -> natural saturation, no deep-band stall."""
    frags = []
    for k in Z_DRIVEN:
        s = abs(base_full[k])
        w = pull * s / 2.0
        frags.append(f"+{w:.6g}*({k}/{s:.6e}[V])^2")
    for k in Z_GENTLE:
        s = abs(base_full[k])
        w = pull_c2 * s / 2.0
        frags.append(f"+{w:.6g}*({k}/{s:.6e}[V])^2")
    return " ".join(frags)


def py_zinv_value(coeffs, base_full, pull=1.5, pull_c2=0.7):
    """Python mirror of expr_zinv_terms (for logging/stagnation tracking)."""
    J = 0.0
    for k in Z_DRIVEN:
        s = abs(base_full[k])
        J += (pull * s / 2.0) * (coeffs[k] / s) ** 2
    for k in Z_GENTLE:
        s = abs(base_full[k])
        J += (pull_c2 * s / 2.0) * (coeffs[k] / s) ** 2
    return float(J)


def ranking_score(crit):
    """Lower is better. Criteria-satisfying designs rank by max(|a2|,|a3|);
    otherwise by (criteria missed, aggregate shortfall). Distance violations
    are heavily penalized."""
    missed = len(CRITERIA) - crit["n_met"]
    if crit["all_met"]:
        return (0, crit["max_abs_a"])
    shortfall = 0.0
    for c in CRITERIA:
        e = crit[c]
        if e["met"]:
            continue
        if c == "C22_up20":
            shortfall += max(0.0, e["target"] - abs(e["value"])) / e["target"]
        elif c == "dist_77um":
            shortfall += 100.0 * max(0.0, 0.077 - e["value"]) / 0.077
        else:
            shortfall += max(0.0, abs(e["value"]) / e["target"] - 1.0)
    return (missed, shortfall)
