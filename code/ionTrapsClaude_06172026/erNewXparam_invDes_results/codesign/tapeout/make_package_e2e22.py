"""make_package_e2e22.py (2026-10-30) -- package of the E2E22 (12 K) / E2E22R (RT) designs of record (user 10/30: "Please tape out ... These are
our new designs of record. Prepare the tapeout zip as we have previous designs"; runner run_tapeout_e2e22.sh): make_package_e2e16v2.py with
the per-label stages unchanged and it0 / readme for E2E22 (seed md5 check incl. E2E22 / E2E22R; seed certified under the E2E22 objective).
11/04 (user, ~/Downloads/problem: cell-edge seam artifact; it0 chip corners bare): PKG_IT0_REBUILD=1 -- it0 built by build_fov_seed_fill.py
into WORK/it0 and packaged by the per-label stages (PKG_LABELS=it0), its design-rule map taken from the new checks; new stage 'seamcheck'
(seam_check.py on the layout dump and on the printed STL of every state; fails unless all pass); PKG_SEAM=1 -- README text for the
seam-clean cells of build_fov_e2e_seam.py.  All three off = the 10/31 behaviour of the stages (the default stage list now includes
seamcheck before readme).
make_package_e2e16v2.py docstring:
make_package_e2e16v2.py -- copy of make_package_e2e16.py (2026-10-18) for the revised designs of record: the iterates come from the
environment (PKG_RUNS="E2E16:<it>:k12,E2E16R:<it>:rt", PKG_DATE), the README no longer says "to convergence" (audit 10/18 M4), and a new
stage 'stlgaps' measures the gaps on the printed STL top face (stl_gaps/t01_slice_stl.py + t03_gaps.py at z = 29.99 um; audit 10/18 M2:
the polygon maps missed 12.0-12.6 um junctions of the lofted solids); the README reports those numbers (user 10/18: gaps must lie in 5..15 um).
Original docstring:
make_package_e2e16.py -- LLNL hand-off package of the E2E16 (12 K) and E2E16R (room-temperature) designs plus the CAD seed (it0)
(2026-10-17, user: "Let's tapeout E2E16 and E2E16R. Please prepare the handoff packet"; copy of make_package_e2e15.py, whose per-label
stages stl / fix / step / clear are unchanged; it0 / render / drcheck / readme rewritten for E2E16):
  stl / fix / step / clear  for E2E16_it139 and E2E16R_it134 (cells from build_fov_e2e.py on the CERTIFIED closed + junction-narrowed geometry,
                            C4 copies, chip-corner merge, 8.25 um pad trim, centre-box flank trim 8.6 um, RF pedestals patched to exact C4
                            copies by patch_rf_c4.py; work folder work_10172026_E2E16, runner run_tapeout_e2e16.sh)
  it0                       the CAD seed, copied unchanged from tapeout_09302026_LLNL_KR3/it0 (seed files md5-checked against E2E16 / E2E16R)
  render / drcheck / readme / zip
usage: python3 make_package_e2e16.py [stage ...]   (default: all stages in order)"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
import csv
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CO = os.path.dirname(HERE)
E2E = os.path.join(os.path.dirname(CO), 'e2e_fidelity')
sys.path.insert(0, HERE)
DATE = os.environ.get('PKG_DATE', '10302026')      # 10/30: E2E22 / E2E22R designs of record
WORK = os.environ.get('PKG_WORK', os.path.join(HERE, f'work_{DATE}_E2E22'))
PKG = os.environ.get('PKG_DIR', os.path.join(HERE, f'tapeout_{DATE}_LLNL_E2E22'))
DR = os.path.join(WORK, 'checks')
PREV = os.path.join(HERE, 'tapeout_09302026_LLNL_KR3')
FULL_RES = os.environ.get('FULL_RES', '4')
SMOOTH = os.environ.get('PKG_SMOOTH') == '1'        # 10/31: cells built by build_fov_e2e_smooth.py (smooth B-spline side walls)
NO_AP = os.environ.get('PKG_NO_ASPRINTED') == '1'   # 10/31: no "as printed" (cell-STEP BEM) rows / paragraph in the README
IT0_REBUILD = os.environ.get('PKG_IT0_REBUILD') == '1'   # 11/04: it0 rebuilt with the chip corners filled (build_fov_seed_fill.py), not copied
SEAM = os.environ.get('PKG_SEAM') == '1'            # 11/04: cells from build_fov_e2e_seam.py (seam-clean cell edge); README text
REV = os.environ.get('PKG_REV', '')                 # 11/04 rev 2: package revision (title + changes heading; '' = none)
# the certified E2E16 picks (e2e16_pick.py; E2E16_doc/E2E16_SUMMARY.md)
RUNS = {f'{r}_it{it}': (r, int(it), env) for r, it, env in (x.split(':') for x in os.environ['PKG_RUNS'].split(','))}
LABELS = list(RUNS)
if os.environ.get('PKG_LABELS'):                  # 2026-10-12: run the per-label stages (stl/fix/step/clear) on a subset
    LABELS = [l for l in RUNS if l in os.environ['PKG_LABELS'].split(',')]          # 10/13: any label of RUNS
ALL = ['it0'] + LABELS
PER = list(LABELS)                                 # 11/04: labels of the per-label stages stl / fix / step / clear
if IT0_REBUILD and 'it0' in os.environ.get('PKG_LABELS', '').split(','):
    PER.append('it0')
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)


def jpath(label):
    return os.path.join(PKG, label, f'full_{label}_stl.json')


# ----------------------------------------------------------------------------------------------- stl
def stage_stl():
    procs = []
    for label in PER:
        os.makedirs(os.path.join(PKG, label), exist_ok=True)
        lg = open(os.path.join(WORK, label, 'full_stl.log'), 'w')
        env = dict(os.environ, FULL_RES=FULL_RES)
        procs.append((label, subprocess.Popen([sys.executable, os.path.join(HERE, 'build_full_stl.py'), label,
                                               os.path.join(PKG, label), WORK], stdout=lg, stderr=subprocess.STDOUT, env=env)))
    for label, p in procs:
        p.wait()
        log(f'{label}: build_full_stl exit {p.returncode}')
        if p.returncode:
            raise SystemExit(f'{label}: build_full_stl failed, see the work folder full_stl.log')


# ----------------------------------------------------------------------------------------------- fix
def stage_fix():
    from check_boxes import read_stl, stats
    from build_full_stl import write_stl
    from repair_stl import repair
    from orient_stl import orient
    for label in PER:
        rec = json.load(open(jpath(label)))
        stl = os.path.join(PKG, label, f'full_{label}.stl')
        T = read_stl(stl)
        st0 = stats(T, [-9, -9, 9, 9])
        note = dict(before_bad_edges=st0['open_edges'])
        if st0['open_edges'] > 0:
            for weld, tol in ((100, 30), (150, 30)):
                T = repair(T, weld * 1e-6, tol * 1e-6, verbose=False)
                st = stats(T, [-9, -9, 9, 9])
                note[f'after_repair_{weld}nm'] = st['open_edges']
                if st['open_edges'] == 0:
                    break
            note['tool'] = 'repair_stl.py (local welding of bad-edge vertices only, T-junction stitching, degenerate removal)'
        T2, nflip, ncomp = orient(T)
        st = stats(T2, [-9, -9, 9, 9])
        note.update(orientation=f'orient_stl.py: {nflip} triangles re-wound, {ncomp} connected component(s)',
                    volume_change_um3=st['volume_um3'] - st0['volume_um3'])
        write_stl(stl, T2, f'codesign {label} full chip, mm, fused outer skin, outward-oriented')
        rec.update(tris=st['tris'], open_or_nonmanifold_edges=st['open_edges'], volume_um3=st['volume_um3'],
                   bbox_mm=st['bbox_mm'], stl_MB=os.path.getsize(stl) / 1e6, repaired=note)
        json.dump(rec, open(jpath(label), 'w'), indent=1)
        log(f'{label}: bad edges {st0["open_edges"]} -> {st["open_edges"]}, flipped {nflip}, components {ncomp}, volume {st["volume_um3"]:.0f} um3')


# ----------------------------------------------------------------------------------------------- step
def stage_step():
    for label in PER:
        src = os.path.join(WORK, label, f'cell_{label}.step')
        dst = os.path.join(PKG, label, f'full_{label}.step')
        shutil.copyfile(src, dst)
        log(f'{label}: STEP copied ({os.path.getsize(dst)/1e6:.1f} MB)')


# ----------------------------------------------------------------------------------------------- clearance
def _pt_tri_dist(P, A, B, C):
    """distance from points P (n,3) to triangles (A, B, C) (n,3 each, one triangle per point) -- Ericson, vectorised."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ap * ab).sum(1), (ap * ac).sum(1)
    bp = P - B
    d3, d4 = (bp * ab).sum(1), (bp * ac).sum(1)
    cp = P - C
    d5, d6 = (cp * ab).sum(1), (cp * ac).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    v, w = vb / den, vc / den
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)                                  # foot of the normal inside the triangle
    d = np.where(inside, np.linalg.norm(P - (A + v[:, None] * ab + w[:, None] * ac), axis=1), np.inf)
    for X, Y in ((A, B), (B, C), (C, A)):                                        # edge candidates
        e = Y - X
        t = np.clip(((P - X) * e).sum(1) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (X + t[:, None] * e), axis=1))
    return d


def _min_dist(PA, TB, cut):
    """min distance from points PA (n,3) to triangles TB (m,3,3); only (point, triangle) pairs whose centroid distance
    is below cut + circumradius are evaluated (KD-tree), fully vectorised over the candidate pairs."""
    from scipy.spatial import cKDTree
    cb = TB.mean(1)
    rb = float(np.linalg.norm(TB - cb[:, None, :], axis=2).max())
    tree = cKDTree(cb)
    best = np.inf
    for k0 in range(0, len(PA), 20000):
        Pk = PA[k0:k0 + 20000]
        lst = tree.query_ball_point(Pk, cut + rb)
        ip = np.repeat(np.arange(len(Pk)), [len(l) for l in lst])
        it = np.fromiter((j for l in lst for j in l), dtype=np.int64, count=len(ip))
        if len(ip) == 0:
            continue
        for j0 in range(0, len(ip), 2000000):
            sl = slice(j0, j0 + 2000000)
            d = _pt_tri_dist(Pk[ip[sl]], TB[it[sl], 0], TB[it[sl], 1], TB[it[sl], 2])
            best = min(best, float(d.min()))
    return best


def body_of(name):
    """separate metal bodies: RFq + RFq_blade are fused (one body); ledge parts _pN belong to their ledge."""
    n = name.split('_p')[0] if name.startswith('LEDGE') else name
    return n.replace('_blade', '')


def stage_clear(size_um=4.0, cut_um=30.0):
    import gmsh
    for label in PER:
        step = os.path.join(WORK, label, f'cell_{label}.step')
        summ = json.load(open(os.path.join(WORK, label, f'summary_{label}.json')))
        ref = {n: np.array(v['bbox']) for n, v in summ['solids'].items() if 'bbox' in v}
        gmsh.initialize()
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('General.NumThreads', 8)
        imp = gmsh.model.occ.importShapes(step)
        gmsh.model.occ.synchronize()
        names, used = {}, set()
        for d, t in imp:
            if d != 3:
                continue
            bb = np.array(gmsh.model.getBoundingBox(3, t))
            best = min((np.abs(bb - r).max(), n) for n, r in ref.items() if n not in used)
            names[t] = best[1]
            used.add(best[1])
        gmsh.option.setNumber('Mesh.MeshSizeMax', size_um * 1e-3)
        gmsh.option.setNumber('Mesh.MeshSizeMin', 0.5e-3)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 12)
        gmsh.model.mesh.generate(2)
        log(f'{label}: surface mesh done')
        ntag, ncoord, _ = gmsh.model.mesh.getNodes()
        X = ncoord.reshape(-1, 3)
        pos = {int(t): k for k, t in enumerate(ntag)}
        tris = {}
        for t, n in names.items():
            if n == 'SUBSTRATE':
                continue
            b = body_of(n)
            for _, f in gmsh.model.getBoundary([(3, t)], oriented=False, recursive=False):
                et, etag, enod = gmsh.model.mesh.getElements(2, f)
                for ty, nod in zip(et, enod):
                    if ty == 2:
                        F = np.vectorize(pos.get)(nod.reshape(-1, 3))
                        tris.setdefault(b, []).append(X[F])
        gmsh.finalize()
        T = {b: np.concatenate(v) for b, v in tris.items()}
        log(f'{label}: {sum(len(t) for t in T.values())} triangles on {len(T)} bodies')
        P = {}
        for b, t in T.items():
            mids = 0.5 * (t + np.roll(t, -1, axis=1))                 # edge midpoints
            P[b] = np.unique(np.round(np.concatenate([t.reshape(-1, 3), mids.reshape(-1, 3)]), 6), axis=0)
        bb = {b: (t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)) for b, t in T.items()}
        bodies = sorted(T)
        pairs = []
        for i, a in enumerate(bodies):
            for b in bodies[i + 1:]:
                gap = np.maximum(0, np.maximum(bb[a][0] - bb[b][1], bb[b][0] - bb[a][1])).max()
                if gap * 1e3 > cut_um:
                    continue
                d = min(_min_dist(P[a], T[b], cut_um * 1e-3), _min_dist(P[b], T[a], cut_um * 1e-3))
                pairs.append((d * 1e3, a, b))
        pairs.sort()
        touching = [(a, b) for d, a, b in pairs if d < 0.05]
        sep = [(round(d, 2), a, b) for d, a, b in pairs if d >= 0.05]
        rec = dict(label=label, mesh_size_um=size_um, cutoff_um=cut_um, n_bodies=len(bodies),
                   note='minimum 3-D distance between the surface meshes of separate metal bodies (vertices and edge '
                        'midpoints of one body to the triangles of the other, both ways); substrate excluded; RF podium '
                        'and blade counted as one body; ledge parts as one ledge. Accurate to ~0.1 um for planar faces.',
                   touching_pairs=touching, min_clearance_um=sep[0][0] if sep else None, closest_pairs=sep[:15],
                   all_pairs=sep, centre_box_pairs=[q for q in sep if 'CENTER' in q[1:]])
        json.dump(rec, open(os.path.join(PKG, label, f'clearance_{label}.json'), 'w'), indent=1)
        log(f'{label}: {len(bodies)} bodies, {len(pairs)} pairs examined, touching {len(touching)}, '
            f'min clearance {sep[0][0]:.2f} um ({sep[0][1]}-{sep[0][2]}); next ' + ', '.join(f'{a}-{b} {d:.2f}' for d, a, b in sep[1:4]))


# ----------------------------------------------------------------------------------------------- it0
def stage_it0():
    """the CAD seed: copied unchanged from the 09-30 package.  Same seed files in every run: phi / spec_gen md5-identical; podium_it-1.wkt
    geometrically identical (shapely equals_exact, 1e-12 mm) -- the E2E22 runs were written on Lambda, whose shapely prints the last digit
    of some coordinates differently (3 characters of 18.7k)."""
    from shapely import wkt as _wkt
    md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
    runs = ('E2E22', 'E2E22R', 'E2E16', 'KR2', 'E2E8')
    for f in ('phi_it-1.txt', 'spec_gen-1.npz'):
        h = {r: md5(os.path.join(CO, 'runs_anh', r, f)) for r in runs}
        assert len(set(h.values())) == 1, (f, h)
    g = {r: _wkt.loads(open(os.path.join(CO, 'runs_anh', r, 'podium_it-1.wkt')).read()) for r in runs}
    assert all(g[r].equals_exact(g['KR2'], 1e-12) for r in runs), 'seed podium differs between runs'
    if IT0_REBUILD:                                # 11/04: files written by the per-label stages from WORK/it0 (build_fov_seed_fill.py)
        need = [os.path.join(PKG, 'it0', f) for f in ('full_it0.step', 'full_it0.stl', 'full_it0_stl.json', 'clearance_it0.json')]
        need += [os.path.join(DR, f'design_rule_8_12um_it0.{ext}') for ext in ('png', 'json')]
        miss = [p for p in need if not os.path.exists(p)]
        if miss:
            raise SystemExit('it0 rebuild: missing ' + ', '.join(miss))
        d = os.path.join(PKG, 'design_rule'); os.makedirs(d, exist_ok=True)
        for ext in ('png', 'json'):
            shutil.copy2(os.path.join(DR, f'design_rule_8_12um_it0.{ext}'), d)
        log('it0: rebuilt files in place (corner fill); design-rule map from', DR)
        return
    os.makedirs(os.path.join(PKG, 'it0'), exist_ok=True)
    for fn in os.listdir(os.path.join(PREV, 'it0')):
        shutil.copy2(os.path.join(PREV, 'it0', fn), os.path.join(PKG, 'it0', fn))
    d = os.path.join(PKG, 'design_rule'); os.makedirs(d, exist_ok=True)
    for ext in ('png', 'json'):
        shutil.copy2(os.path.join(PREV, 'design_rule', f'design_rule_8_12um_it0.{ext}'), d)
    log('it0 copied from', os.path.basename(PREV))


# ----------------------------------------------------------------------------------------------- render
def stage_render():
    import render_full
    render_full.main(PKG, ALL)


# ----------------------------------------------------------------------------------------------- readme
SEEDC = os.path.join(E2E, 'runs', 'E2E22', 'cert_seed_global', 'certify10_it-1.json')    # the closed CAD seed under the E2E22 objective
CFGD = os.path.join(E2E, 'E2E20_2026-10-27', 'cfg')
SEEDLT = os.path.join(E2E, 'E2E20_2026-10-27', 'out', 'e2e22_cert', 'seed_longT.json')    # seed (a2, T) scan to T 100 us
ATTRIB = os.path.join(E2E, 'E2E20_2026-10-27', 'out', 'e2e22_cert', 'asprinted_attrib_1031', 'attrib_e2e22.json')    # 10/31 as-printed attribution
# channels of the E2E22 objective (wrapper scattering / Debye-Waller / intensity folded into their channels, as on the slides)
CHG = (('position', ('r_pos',)), ('laser', ('r_laser',)), ('mode frequency', ('r_freq', 'r_stray', 'r_kerr')), ('heating', ('r_heat',)),
       ('spectators', ('r_spec',)), ('Debye-Waller', ('r_dw', 'r_wrap_dw')), ('scattering', ('r_se', 'r_wrap_se')), ('carrier flips', ('r_car',)),
       ('intensity', ('r_int', 'r_wrap_int')), ('wrapper leakage', ('r_wrap_leak', 'r_wrap_cal')))


def certs_of(label):
    """(design certification, trimmed print geometry re-certification or None, as-printed cell-STEP certification or None)"""
    run, it, env = RUNS[label]
    rd = os.path.join(E2E, 'runs', run)
    ld = lambda p: json.load(open(p)) if os.path.exists(p) else None
    return (ld(os.path.join(rd, 'cert_global', f'certify10_it{it}.json')), ld(os.path.join(rd, f'certify10_it{it}_tapeout.json')),
            None if NO_AP else ld(os.path.join(rd, 'tapeout_cad_cert', f'certify10_it{it}.json')))


def channels(p):
    ch = [(sum(float(p.get(k) or 0.0) for k in ks), n) for n, ks in CHG]
    tot = sum(v for v, _ in ch)
    assert abs(tot / float(p['r_lin']) - 1) < 1e-6, (tot, p['r_lin'])           # every channel member is in the certificate row
    return sorted(ch, reverse=True)


def stage_readme():
    recs = {l: json.load(open(jpath(l))) for l in ALL}
    cls = {l: json.load(open(os.path.join(PKG, l, f'clearance_{l}.json'))) for l in ALL}
    dr = {l: json.load(open(os.path.join(PKG, 'design_rule', f'design_rule_8_12um_{l}.json'))) for l in ALL}
    wide = {l: json.load(open(os.path.join(PKG, 'design_rule', f'wide_gaps_{l}.json'))) for l in LABELS}
    trim = {l: json.load(open(os.path.join(CO, 'runs_anh', RUNS[l][0], f'closed_it{RUNS[l][1]}_tapeout.wkt.json')))['min_gap_trim'] for l in LABELS}
    jn = {l: json.load(open(os.path.join(CO, 'runs_anh', RUNS[l][0], f'closed_it{RUNS[l][1]}.json')))['closure']['stats'].get('junction_narrow', {}) for l in LABELS}
    cert = {l: certs_of(l) for l in LABELS}
    sc = json.load(open(SEEDC))
    cfg = {e: json.load(open(os.path.join(CFGD, f))) for e, f in (('k12', 'E2E22_12K.json'), ('rt', 'E2E22R_RT.json'))}
    heat = {e: float(c['params']['heating']['rate_per_s']) for e, c in cfg.items()}
    nrad = {e: float(c['params']['kerr']['nbar_radial']) for e, c in cfg.items()}
    vmax = {e: float(c['e2e22']['V_max']) for e, c in cfg.items()}
    assert vmax['k12'] == vmax['rt']
    lines = []
    A = lines.append

    def per2(d, fmt):                              # one value when every design has the same, else per design
        v = {l: fmt(x) for l, x in d.items()}
        return (next(iter(v.values())) + (' (both designs)' if len(v) > 1 else f' ({next(iter(v))})')) if len(set(v.values())) == 1 \
            else ' / '.join(f'{x} ({l})' for l, x in v.items())
    A(f'Nanoscribe tape-out of the E2E22 (12 K) and E2E22R (room-temperature) ion-trap designs of record and the CAD seed  --  hand-off package '
      f'{DATE[:2]}-{DATE[2:4]}-{DATE[4:]}' + (f' rev {REV}' if REV else ''))
    A('=' * 150)
    A('')
    A('One STEP file and one STL file per state for the whole 1350 um x 1350 um chip, same conventions, construction and resolution as the')
    A('10-19 E2E16 package (tapeout_10192026_LLNL_E2E16) and the 09-30 KR3 package.')
    A('')
    A('States')
    A('------')
    if IT0_REBUILD:
        A('  it0            the CAD seed (iteration 0 of every run): original pad layout, straight trapezoid blades; built as in the 09-30 package')
        A('                 with the chip corners now filled by raised ground (below; the seed geometry of E2E22 / E2E22R is that of KR2, E2E8 and')
        A('                 E2E16).  NOT gap-rule compliant (as designed).')
    else:
        A('  it0            the CAD seed (iteration 0 of every run): original pad layout, straight trapezoid blades; copied unchanged from the 09-30')
        A('                 package (the seed geometry of E2E22 / E2E22R is that of KR2, E2E8 and E2E16).  NOT gap-rule compliant (as designed).')
    lk = next(l for l in LABELS if RUNS[l][2] == 'k12'); lr = next(l for l in LABELS if RUNS[l][2] == 'rt')
    A(f'  {lk:<13}  E2E22, iteration {RUNS[lk][1]}: designed for a 12 K trap.  12 K DESIGN OF RECORD (10-30-2026).  Objective: the end-to-end')
    A('                 infidelity of the wrapped Moelmer-Soerensen gate (Ba-Yb-Yb-Ba axial chain, gate on axial mode 4, pi/2 wrapper pulses')
    A('                 before and after the MS pulse; Lee et al. 2005, Pino et al. 2021) as a linear sum of ten error channels; Raman lasers of')
    A(f'                 Moore et al. 2023 (0.67 W, 10 um waist, wavelength <= 400 nm); heating set so a single Yb+ at 0.97 MHz heats at {heat["k12"]:.0f}')
    A(f'                 quanta/s (scaled by the design\'s own surface-noise tensor); radial-mode occupation {nrad["k12"]:g}; RF amplitude <= {vmax["k12"]:.0f} V')
    A(f'                 with the RF frequency at the corner where the Ba+ Mathieu q reaches 0.4 at {vmax["k12"]:.0f} V (set by the design\'s RF quadrupole).')
    A(f'                 {RUNS[lk][1]} optimisation iterations from the seed (electrode geometry, DC voltages, axial curvature, gate time, ramp, ion')
    A('                 height, wrapper length and gap; the Raman detuning follows the available laser drive, the RF frequency the RF quadrupole).')
    A(f'  {lr:<13}  E2E22R, iteration {RUNS[lr][1]}: designed for a room-temperature trap.  ROOM-TEMPERATURE DESIGN OF RECORD (10-30-2026).  Same')
    A(f'                 objective with heating {heat["rt"]:.0e} quanta/s for a single Yb+ at 0.97 MHz and radial-mode occupation {nrad["rt"]:g}.  '
      f'{RUNS[lr][1]} optimisation iterations')
    A('                 from the seed.')
    if SEAM:
        srec = {l: json.load(open(os.path.join(WORK, l, f'seam_layout_{l}.json'))) for l in ALL if os.path.exists(os.path.join(WORK, l, f'seam_layout_{l}.json'))}
        A('')
        hd = 'Changes from the 10-31 package (11-04' + (f' rev {REV}' if REV else '') + '): the electrode designs, their certificates and every figure of merit below are unchanged'
        A(hd)
        A('-' * (len(hd) + 1))
        A('  u = distance along an RF trace (the diagonal) from the trap centre; the 1000 um simulation cell ends at its corner, u = 707.1 um; the chip')
        A('  edge is at 675 um from the centre.')
        es = [srec[l] for l in LABELS if l in srec]
        if es:
            A('  - Cell-edge seam (' + ', '.join(l for l in LABELS if l in srec) + '): where each RF trace leaves the simulation cell, the 10-31 cells had a crack')
            A('    0-0.125 um wide across the trace top along the cell edge (the closed trace ended just inside the cell edge; the 10 um neck erosion')
            A('    opened it into a ~20 um slot under the lip), a 2.3-4.6 um step in the trace wall (the closure flares the trace within ~9 um of the')
            A('    cell edge) and a 10.24 um arc cut out of the chip-corner ground beside it.  Now each RF pedestal is cut across its trace at u = '
              f'{es[0]["u_cut_um"]:.1f} um,')
            def per(fmt):                          # one value when every design has the same, else per design
                v = {l: fmt(r) for l, r in srec.items() if l in LABELS}
                return (next(iter(v.values())) + ' (both designs)') if len(set(v.values())) == 1 else '; '.join(f'{l} {s}' for l, s in v.items())
            A('    before the flare, and continued to the chip corner by a straight strip with the certified trace\'s own edges (half-widths')
            A('    ' + per(lambda r: f'{abs(r["trace_w_um"][0]):.3f} / {abs(r["trace_w_um"][1]):.3f} um') + '); the chip-corner ground keeps the '
              'certified trench to the trace')
            A('    (' + per(lambda r: ' / '.join(f'{t:.2f}' for t in r['trench_to_ground_um'] if t is not None) + ' um')
              + '), so both walls run straight across the cell edge.')
            A('    Metal changed inside the simulation cell (removed flare, filled crack, per RF pedestal): '
              + per(lambda r: f'-{r["pedestal_inside_cell_removed_um2_per_quadrant"]:.1f} / +{r["pedestal_inside_cell_added_um2_per_quadrant"]:.1f} um2') + ',')
            A(f'    all at u = {min(r["changed_u_range_um"][0] for r in es):.0f}-{max(r["changed_u_range_um"][1] for r in es):.0f} um, within '
              f'{max(r["changed_within_um_of_cell_corner"] for r in es):.0f} um of the cell corner (the trap centre is at u = 0).')
            A('    Pinholes < 1 um2 in the closed polygons (never printed: the solids loft outer outlines only) are filled.')
        if 'it0' in srec:
            r = srec['it0']
            A(f'  - it0: the chip corners outside the simulation cell (both sides of each RF trace, {r["added_parts_gt_100um2"]} regions, '
              f'{r["added_um2"]/1e3:.0f}e3 um2) were bare substrate; they are now')
            A(f'    raised ground merged with the ground plates they touch (one body each, names kept), {r["fill_trench_rf_um"]:.2f} um from the RF trace '
              f'(the seed\'s own trench) and {r["fill_trench_other_um"]:.2f} um')
            A('    from every other electrode.  Nothing inside the simulation cell changes.')
        sw = {l: json.load(open(os.path.join(WORK, l, f'smooth_walls_{l}.json'))) for l in LABELS
              if os.path.exists(os.path.join(WORK, l, f'smooth_walls_{l}.json'))}
        st = {l: d.get('stair_runs', []) for l, d in sw.items() if d['settings'].get('stair_um')}
        if st:                                     # rev 2 (user 11/04, ~/Downloads/image (5).png: ripple near the centre of E2E22)
            s0 = next(iter(sw.values()))['settings']
            A('  - Side-wall ripple near the trap centre (in the 10-31 and 11-04 rev 1 E2E22 cells): where blades meet pads at the narrowed')
            A('    junctions (r = 55-70 um from the trap centre, 3 sites per quadrant) the closed outlines carry 0.5-1 um raster stairs.  The wall')
            A(f'    builder kept each stair step as a sharp corner (it treats any bend > {s0["corner_deg"]:g} deg left after a {s0["dp_um"]:g} um simplification as a corner),')
            A('    so the printed walls had vertical creases about 1 um apart over 2-4 um.  Now a run of corners that alternate in turn direction and')
            A(f'    lie less than {s0["stair_um"]:g} um apart along the outline is a stair, not a corner: the outline is averaged over {s0["stair_um"]:g} um there before the')
            A('    spline fit.  At those runs the smooth wall stays within ' + per2(st, lambda v: f'{max(r["max_dev_um"] for r in v):.2f} um' if v else 'n/a'))
            A(f'    of the outline ({s0["max_dev_um"]:g} um elsewhere; accepted <= {s0["max_dev_stair_um"]:g} um).  Stair runs smoothed per quadrant: '
              + per2(st, lambda v: str(len(v))) + ',')
            A('    incl. 1-2 um ground steps at the cell edge.  The 2-D layout and its rule maps are unchanged; E2E22R had no ripple on its visible walls.')
            prev = PKG[:-len(f'_rev{REV}')] if REV and PKG.endswith(f'_rev{REV}') else None
            wg = {}
            for l in st:
                a, b = (os.path.join(q, 'design_rule', f'stl_gaps_{l}.json') for q in (prev or '', PKG))
                if prev and os.path.exists(a) and os.path.exists(b):
                    wg[l] = [json.load(open(f))['max_disk_exact_um']['cell'] for f in (a, b)]
            ch = {l: w for l, w in wg.items() if abs(w[1] - w[0]) >= 0.005}
            if ch:
                A('    The smoothed stair at each RF-pedestal tip lies up to 0.6 um inside the tip, which widens the CB / IN / RF junction it bounds on the')
                A('    printed top face: widest printed gap ' + ', '.join(f'{w[0]:.2f} -> {w[1]:.2f} um ({l})' for l, w in ch.items())
                  + (', unchanged for ' + ', '.join(l for l in wg if l not in ch) if any(l not in ch for l in wg) else '')
                  + '; within the 5-15 um print limit.')
        A('  - New check (tapeout/seam_check.py, design_rule/seam_check_<s>.png / .json): on the layout and on the printed STL, no crack or pinhole')
        A('    in a body, no step or bend of a trench wall where it crosses the cell edge, no trench that starts or ends there, no slot under a lip'
          + (';' if st else '.'))
        if st:
            A('    rev 2 adds: no ripple on the printed lip wall (section z = 28 um; 3 or more creases > 12 deg, each < 5 um from the next, turning both')
            A('    ways); the 11-04 rev 1 E2E22 STL fails it at all 12 sites, E2E22R and it0 pass.')
    A('')
    A('What is new in E2E22 (relative to the E2E16 designs of the 10-19 package)')
    A('--------------------------------------------------------------------------')
    A('  - Objective: the wrapped MS gate (slow laser-phase offsets cancel, so no phase-reference age has to be assumed), with the wrapper length')
    A('    and gap designed; the Raman detuning follows the available drive; the surface-noise level follows each design\'s BEM noise tensor at')
    A('    both temperatures.')
    frf = {l: cert[l][0]['points'][f'best@{RUNS[l][2]}'] for l in LABELS}
    A(f'  - RF drive: amplitude <= {vmax["k12"]:.0f} V (was 160 V) and the RF frequency designed (was fixed at 51.6 MHz): the q = 0.4 / '
      f'{vmax["k12"]:.0f} V corner, ' + ', '.join(f'{l} {p["f_rf_MHz"]:.2f} MHz at {p["V_rf_star"]:.0f} V' for l, p in frf.items()) + '.')
    fo = {}
    for l in LABELS:
        run, it, _ = RUNS[l]
        for r in csv.DictReader(open(os.path.join(CO, 'runs_anh', run, 'metrics.csv'))):
            if r['it'] == str(it) and r.get('fab_open_um2') not in (None, '', 'nan'):
                fo[l] = float(r['fab_open_um2'])
    A('  - Fabricable at every iteration (as E2E16): the optimiser is pushed toward the closed (gap-free) layout, so closing the final iterate')
    A('    adds little metal to what the optimiser solved: ' + ', '.join(f'{l} {v:.0f} um2' for l, v in fo.items()) + '.')
    A('  - Trench centrelines (as E2E16): every trench between two optimised outlines (DC pad / DC pad, pad / C4 copy, inner pad / centre box) is')
    A('    held at 10.24 +- 0.1 um during the optimisation; the trenches to the RF pedestals and to the ground are derived at exactly 10.24 um.')
    A('  - Narrowed junctions (as E2E16): where three trenches meet, the walls are grown so that the largest inscribed disk is <= 11.8 um.  '
      + '; '.join(f'{l}: largest junction disk {j.get("max_disk_um", float("nan")):.2f} um' for l, j in jn.items()) + '.')
    A('')
    A('Both designs are the CERTIFIED closed geometries: every gap between metal bodies at the top surface (DC pads, RF pedestals, ground,')
    mw = {}
    for l in LABELS:
        _p = os.path.join(E2E, 'runs', RUNS[l][0], f'closed_it{RUNS[l][1]}_tapeout.json')
        if os.path.exists(_p):
            mw[l] = json.load(open(_p))['drc']['mesh_max_width_um']
    A('centre box) closed to the 10.24 um trench of the simulation model, junctions narrowed, solved on the fine BEM mesh (widest trench on the')
    A('mesh: ' + ', '.join(f'{l} {v:.1f} um' for l, v in mw.items()) + ').')
    A('Print clean-ups (all far below the model resolution; the trimmed geometry is re-certified below):')
    A('  - 8 um minimum separation: gaps trimmed to 8.25 um; centre-box flank: the RF pedestal lip keeps 8.6 um from the centre-box frustum at')
    A('    its lip height (z = 25 um), so the 3-D clearance to the inclined flank stays >= 8 um.  ' + '; '.join(
        f'{l}: pedestal {t["pedestal_um2_per_quadrant"]:.2f} um2 per quadrant, ground {t["ground_um2"]:.2f} um2' for l, t in trim.items()) + '.')
    A('  - Pads are trimmed to 8.25 um (not 10 um) from the extended RF pedestal so the narrowed junctions stay narrowed; the 1350 um chip')
    A('    corners are filled with ground merged with the cell ground (no ground/ground trench meeting the RF trace).')
    A('  - RF pedestals RF1..RF3 are exact rotated copies of RF0 (patch_rf_c4.py), like the pads and blades.')
    A('')
    A('Files (per state <s>)')
    A('---------------------')
    A('  <s>/full_<s>.step      the whole chip as a STEP assembly of named solids (AP214, millimetres): OUT0..3 / IN0..3 = DC pads, GROUND_* = raised')
    A('                         ground planes, RF0..3 = RF pedestals, RF<q>_blade = RF blades (RF1..3 = exact rotated copies of RF0), CENTER = centre')
    A('                         box, SUBSTRATE = the 20 um slab.')
    A('  <s>/full_<s>.stl       the whole chip as ONE fused outer skin, binary STL, millimetres, same frame; 4x resolution (element size 0.125 .. 5 um,')
    A('                         96 elements per curvature radius), welded, outward-oriented, watertight (table below).')
    A('  <s>/full_<s>.png       renders of the unified STL (top view by height, oblique views, diagonal elevation); full_all.png = all states.')
    A('  <s>/full_<s>_stl.json  validation record of the STL;  <s>/clearance_<s>.json  3-D clearance between separate metal bodies.')
    A('  design_rule/           design_rule_8_12um_<s>.png / .json: 8-12 um separation-rule raster check of each layout (trench width at the top')
    A('                         surface, green = 8..12 um, red < 8 um, orange > 12 um); wide_gaps_<s>.png / .json: exact 12 um maximum-gap map (every')
    A('                         spot where a disk wider than 12 um fits between metal, measured on the exact polygons); stl_gaps_<s>.png / .json:')
    A('                         gaps measured on the printed STL itself (top-face slice).')
    if SEAM:
        A('                         seam_check_<s>.png / .json: cell-edge seam / crack / pinhole / under-lip' + (' / wall-ripple' if REV else '')
          + ' check of the layout and of the printed')
        A('                         STL (circled findings; none in this package).')
    A('')
    A('Units and coordinates: STEP AP214 mm, STL binary mm, x, y = chip plane, z = up, trap centre at x = y = 0; substrate z = -0.020..0; pads /')
    A('pedestals / ground / centre box z = 0..0.030; blades z = 0.030..0.300.  ION HEIGHT (above the substrate top): it0 180 um; ' +
      '; '.join(f'{l} {cert[l][0]["z_ion_um"]:.1f} um' for l in LABELS) + ' (the ion height is a design variable of the E2E runs).')
    A('Electrode profile (pads, pedestals AND ground): 20 um vertical neck (top outline eroded 10 um), 10 um sloped underside (5 um rise), 5 um lip,')
    A('top at 30 um; centre box = truncated pyramid (base outset 8 um).')
    if SMOOTH:
        sw = [json.load(open(os.path.join(WORK, l, f'smooth_walls_{l}.json'))) for l in LABELS]
        dmax = max(b.get('max_dev_um', 0.0) for w in sw for b in w['bodies'])
        A('Side walls: smooth cubic B-spline faces, one per corner-to-corner piece of each outline (corners kept sharp).  The walls follow the trimmed')
        A(f'print polygons within {dmax:.2f} um (the 0.25 um raster steps of the gap closure and the polygon facets are smoothed out); the sloped underside')
        A('is two ruled bands through the 5 um erosion of the top outline, its rulings normal to the wall, and stays inside the top outline.  Centre box:')
        A('smoothed base and top outlines, one B-spline ruled frustum.  ' + ('it0 (seed): planar-strip walls, as in the 09-30 package.' if IT0_REBUILD
          else 'it0 (seed) files are those of the 09-30 package (planar-strip walls).'))
    A('')
    A('Validation of the unified STL')
    A('-----------------------------')
    A('  state          STEP MB  STL MB  triangles  open/non-manifold edges  STL volume (um^3)  repair                          3-D clearance (um)')
    for l in ALL:
        r = recs[l]; rep = r.get('repaired', {}); nb = rep.get('before_bad_edges', 0)
        howfix = 'none needed' if nb == 0 else f'{nb} bad edges -> {r["open_or_nonmanifold_edges"]} (repair_stl.py)'
        c = cls[l]; cp = c['closest_pairs']
        A(f'  {l:<13}  {os.path.getsize(os.path.join(PKG, l, f"full_{l}.step"))/1e6:7.1f}  {r["stl_MB"]:6.1f}  {r["tris"]:>9,}  {r["open_or_nonmanifold_edges"]:>23}  '
          f'{r["volume_um3"]:17.0f}  {howfix:<30}  {c["min_clearance_um"]:.2f} ({cp[0][1]}-{cp[0][2]}); touching {len(c["touching_pairs"])}')
    _mn = min((cls[l]['min_clearance_um'], l) for l in LABELS)
    A(f'  The fabrication limit is a 5 um gap; the designs keep at least {_mn[0]:.2f} um everywhere ({_mn[1]}; 8 um target margin).')
    A('')
    A('Separation rule (design_rule/)')
    A('------------------------------')
    for l in ALL:
        d = dr[l]; t = d['total']; pg = [p for p in d.get('pair_gaps_um', []) if p[2] < 8.0]
        s = (f'  {l:<13}  raster: trench {t["trench_um2"]/1e3:.0f}e3 um2; < 8 um: {t["narrow_um2"]:.0f} um2; > 12 um: {t["wide_um2"]/1e3:.1f}e3 um2 '
             f'({100*t["wide_um2"]/t["trench_um2"]:.1f} %)')
        if 'pair_gaps_um' in d:
            s += f'; body pairs closer than 8 um: {len(pg)}'
            if d['pair_gaps_um']:
                s += f'; closest pair {d["pair_gaps_um"][0][0]}-{d["pair_gaps_um"][0][1]} {d["pair_gaps_um"][0][2]:.2f} um'
        A(s)
        if l in wide:
            wd = wide[l]
            A(f'  {"":<13}  exact 12 um map: {wd["violating_spots"]} spots wider than 12 um ({wd["violating_um2"]:.0f} um2); the raster flags '
              f'{wd["raster_spots"]} candidate spots, all measured below 12 um except as counted')
    for l in LABELS:
        g = json.load(open(os.path.join(PKG, 'design_rule', f'stl_gaps_{l}.json')))
        mins = [v[0] for v in g['min_gap_by_kind_z29'].values()]
        top = g['spots_gt11um'][0] if g['spots_gt11um'] else None
        A(f'  {l:<13}  printed STL, top-face slice z = 29.99 um (stl_gaps_{l}.png / .json): widest gap {max(v for v in g["max_disk_exact_um"].values() if v is not None):.2f} um'
          + (f' (largest inscribed disk, at the {" / ".join(sorted(set(w.rstrip("0123456789") for w in top["walls"])))} junctions)' if top else '')
          + f', {g["n_spots_gt12_exact"]["cell"] + g["n_spots_gt12_exact"]["ext"]} spots wider than 12 um; narrowest gap between distinct conductors {min(mins):.2f} um')
    _in = all(5 <= min(v[0] for v in json.load(open(os.path.join(PKG, 'design_rule', f'stl_gaps_{l}.json')))['min_gap_by_kind_z29'].values())
              and min(cls[l]['min_clearance_um'], 99) >= 5
              and max(v for v in json.load(open(os.path.join(PKG, 'design_rule', f'stl_gaps_{l}.json')))['max_disk_exact_um'].values() if v is not None) <= 15
              for l in LABELS)
    A('  ' + ('All printed gaps lie between 5 um (fabrication limit) and 15 um.' if _in else 'WARNING: some printed gaps lie outside 5..15 um (see above).')
      + '  The lofted solids round the narrowed junctions slightly, so the')
    A('  printed junctions can be slightly wider than in the polygon maps above.')
    A('  The raster < 8 um area is pixel-level (0.25 um pixels at three-body junctions and curved walls); the exact pair distances above are the')
    A('  binding numbers.  it0 (the seed) is not gap-rule compliant by design.')
    if SEAM:
        for l in ALL:
            s = json.load(open(os.path.join(PKG, 'design_rule', f'seam_check_{l}.json')))
            A(f'  {l:<13}  seam check (seam_check_{l}.png / .json): {s["verdict"]}; layout {len(s["findings"].get("layout", []))} findings, '
              f'{s["layout"]["trenches_tracked"]} trenches tracked across the cell edge; printed STL {len(s["findings"].get("stl", []))} findings, '
              f'{s["stl"]["trenches_tracked"]} trenches' + ('' if not REV else '; ripple check on' if s.get('ripple_checked') else '; ripple NOT checked'))
    A('')
    A('Certified figures of merit (E2E22 objective; fine BEM; (a2, T) re-optimised in each environment; ramp, ion height, wrapper length and gap')
    A('as designed)')
    A('-' * 140)
    A(f'  12 K = single Yb+ {heat["k12"]:.0f} quanta/s at 0.97 MHz (scaled by each geometry\'s surface-noise tensor), radial occupation {nrad["k12"]:g};  '
      f'RT = {heat["rt"]:.0e} quanta/s, radial occupation {nrad["rt"]:g}.')
    A('  r_lin = summed gate infidelity (ten channels).  "design" = certified closed geometry; "print" = the trimmed polygons of these files, re-meshed')
    A('  and re-certified.' if NO_AP else
      '  and re-certified; "as printed" = BEM meshed directly from the cell STEP (20/5/5 print profile, 1350 um chip, every exposed surface metal).')
    A(f'  a2 = axial curvature in units of C2,ref = 9.7095e-5 V/um^2; gate mode = axial mode 4; RF = drive frequency at {vmax["k12"]:.0f} V (Ba+ q = 0.4).')
    A('  state          geometry      r_lin 12 K   r_lin RT    ion height  a2 / C2ref  gate time  gate mode   RF (MHz)  main channels in the design environment')
    rows = [('it0 (seed)', 'design', sc['points']['best@k12'], sc['points']['best@rt'], sc['z_ion_um'], sc['points']['best@k12'], 'k12')]
    for l in LABELS:
        env = RUNS[l][2]
        for nm, cj in zip(('design', 'print') if NO_AP else ('design', 'print', 'as printed'), cert[l]):
            if cj is not None:
                rows.append((l, nm, cj['points']['best@k12'], cj['points']['best@rt'], cj['z_ion_um'], cj['points'][f'best@{env}'], env))
            else:
                rows.append((l, nm, None, None, None, None, env))
    for st, nm, pk, pr, z, pe, env in rows:
        if pk is None:
            A(f'  {st:<13}  {nm:<12}  (not available)')
            continue
        tot = float(pe['r_lin'])
        top = channels(pe)[:3]
        A(f'  {st:<13}  {nm:<12}  {pk["r_lin"]:10.3e}  {pr["r_lin"]:10.3e}  {z:8.1f} um  {pe["a2"]/9.7095e-05:10.2f}  {pe["T_us"]:6.1f} us  {pe["f_gate_MHz"]:5.2f} MHz  '
          f'{pe["f_rf_MHz"]:8.2f}  ' + ', '.join(f'{n} {100*v/tot:.0f} %' for v, n in top) + f' ({env})')
    A('  Seed: the closed CAD seed at 180 um (fine BEM; the E2E12 reference geometry) certified under the E2E22 objective with the seed\'s ramp')
    A('  (1.5 us) and wrapper (2 us, gap 0).')
    lt = json.load(open(SEEDLT))
    A(f'  The certifier\'s gate-time scan reaches T = 41.8 us for the seed; an extended scan to the campaign bound (T <= 100 us, same fine BEM) gives')
    A(f'  at 12 K at most {lt["best_longT_k12"]["r"]:.3e} (a2 {lt["best_longT_k12"]["a2"]:.2f} C2ref, T {lt["best_longT_k12"]["T_us"]:.0f} us; '
      f'{100 * (lt["best_longT_k12"]["r"] / lt["cert_best"]["k12"]["r"] - 1):+.1f} % vs the table) and')
    A(f'  no gain at RT (r_lin rises with T above 40 us: {lt["best_longT_rt"]["r"]:.3e} at {lt["best_longT_rt"]["T_us"]:.0f} us); '
      f'scan in e2e_fidelity/E2E20_2026-10-27/out/e2e22_cert/seed_longT.json.')
    ap = {l: (cert[l][0]['points'][f'best@{RUNS[l][2]}'], cert[l][2]['points'][f'best@{RUNS[l][2]}']) for l in LABELS if cert[l][2] is not None}
    if ap:
        at = json.load(open(ATTRIB))
        res = {l: at[RUNS[l][0]]['results'] for l in ap}
        A('  As printed: the as-printed BEM is a larger electrostatic model than the design model, not a different electrode layout.  Besides the')
        A('  printed solids it contains the chip between the 1-mm simulation cell and the 1350 um chip edge, the bottom and sides of the 20 um')
        A('  substrate slab, and metallised pad necks and undersides.  Restricted to the 1-mm cell with the design model\'s metallisation, the printed')
        A('  solids reproduce the certified result at the design point: '
          + '; '.join(f'{l} r_lin {100 * (r["AP3"]["design_best"]["r_lin"] / r["design"]["design_best"]["r_lin"] - 1):+.2f} %, '
                      f'shim headroom {r["AP3"]["design_best"]["Hx"]:.0f} / {r["AP3"]["design_best"]["Hz"]:.0f} V/m' for l, r in res.items()) + '.')
        g = at['E2E22']['m0_quad_convention'].get('grounded AP0_Z/AP3_Z')
        A('  The BEM treats the chip as electrically floating (zero net charge), so the added outer conductor shifts the floating potential and')
        A('  with it every electrode\'s curvature per volt: outer pads\' m = 0 quadrupole x'
          + ' / x'.join(f'{r["asprinted_stored"]["m0_quad_ratio_vs_design"][0]:.2f}' for r in res.values()) + ' (' + ' / '.join(ap) + ')'
          + (f'; with a grounded far boundary the same additions change it by {100 * (g["OUT"] - 1):+.1f} % (E2E22_it199).' if g else '.'))
        A('  The designs use most of the +-12 V DC range at their design curvature (bias policy: E2E22 free voltage groups 6.9 / 4.4 V, E2E22R three')
        A('  of four groups at 10.5-12 V; E2E16 1.6 / 2.0 V), so in the larger model 600 V/m of shim headroom is reached only at a lower a2 and the')
        A('  certified point moves: '
          + '; '.join(f'{l} a2 {d["a2"]/9.7095e-05:.2f} -> {p["a2"]/9.7095e-05:.2f} C2ref, r_lin {d["r_lin"]:.3e} -> {p["r_lin"]:.3e} ({RUNS[l][2]})'
                      for l, (d, p) in ap.items()) + '.')
        A('  The print-polygon re-certification reproduces the design (the print trims are electrostatically inert).  Attribution (BEM solves of')
        A('  subsets of the as-printed mesh, same test as the 10-18 E2E16 audit): e2e_fidelity/E2E20_2026-10-27/out/e2e22_cert/asprinted_attrib_1031/.')
    A('')
    A('Geometry sources: runs_anh/<run> (phi_it<N>.txt, spec_gen<N>.npz, podium_it<N>.wkt) + the certified closed, junction-narrowed polygons')
    A('closed_it<N>.wkt.json; the trimmed print polygons are saved as closed_it<N>_tapeout.wkt.json.  Builder '
      + ('tapeout/build_fov_e2e_seam.py (build_fov_e2e.py with the side walls of tapeout/smooth_walls.py and the cell-edge seam of '
         'tapeout/seam_layout.py; seed tapeout/build_fov_seed_fill.py)' if SEAM else
         'tapeout/build_fov_e2e_smooth.py (build_fov_e2e.py with the side walls of tapeout/smooth_walls.py)' if SMOOTH else 'tapeout/build_fov_e2e.py'))
    A('(build_fov.py --ground-fill --ground-profile --podium-fallback on the closed geometry; TAPEOUT_C4_COPIES=1 TAPEOUT_CORNER_MERGE=1')
    A('TAPEOUT_PAD_TRIM_UM=8.25 TAPEOUT_CB_LIP_TRIM_UM=8.6), RF C4 patch tapeout/patch_rf_c4.py; STL tapeout/build_full_stl.py (FULL_RES=4); repair /')
    A('orientation tapeout/repair_stl.py + orient_stl.py; renders tapeout/render_full.py; rule checks tapeout/dr_check_e2e.py, tapeout/dr_wide_map.py;')
    A('certification codesign/e2e/kerr/e2e22_certify.py (inputs e2e22_cert_spec.py), e2e_fidelity/E2E16_doc/recert_tapeout16v2.py'
      + (';' if NO_AP else ', tapeout/bem_from_cell.py;'))
    A(f'package tapeout/make_package_e2e22.py (runner tapeout/'
      f'{"run_tapeout_e2e22_seam.sh" if SEAM else "run_tapeout_e2e22_smooth.sh" if SMOOTH else "run_tapeout_e2e22.sh"}); '
      'STL gap check tapeout/stl_gaps/t01_slice_stl.py + t03_gaps.py' + ('; seam check tapeout/seam_check.py.' if SEAM else '.'))
    open(os.path.join(PKG, 'README.txt'), 'w').write('\n'.join(lines) + '\n')
    log('README.txt written')


# ----------------------------------------------------------------------------------------------- zip
def stage_zip():
    out = PKG + '.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(PKG):
            for fn in sorted(files):
                p = os.path.join(root, fn)
                z.write(p, os.path.relpath(p, HERE))
    log(f'zip written: {out} ({os.path.getsize(out)/1e6:.1f} MB)')


def stage_drcheck():
    d = os.path.join(PKG, 'design_rule'); os.makedirs(d, exist_ok=True)
    for l in LABELS:
        for stem in ('design_rule_8_12um', 'wide_gaps'):
            for ext in ('png', 'json'):
                shutil.copy(os.path.join(DR, f'{stem}_{l}.{ext}'), d)
    log('design-rule images copied')


def stage_stlgaps():
    """10/18: gaps on the printed STL top face (z = 29.99 um) for every design label -> design_rule/stl_gaps_<l>.json / .png."""
    out = os.path.join(DR, 'stl'); os.makedirs(out, exist_ok=True)
    d = os.path.join(PKG, 'design_rule'); os.makedirs(d, exist_ok=True)
    env = dict(os.environ, STL_PKG=PKG, STL_OUT=out, ZTOP='29.99')
    for l in LABELS:
        run, it, _ = RUNS[l]
        for scr, args in (('t01_slice_stl.py', [l]), ('t03_gaps.py', [run, str(it)])):
            with open(os.path.join(out, f'{scr[:3]}_{l}.log'), 'w') as fh:
                subprocess.run([sys.executable, os.path.join(HERE, 'stl_gaps', scr)] + args, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
        for ext in ('json', 'png'):
            shutil.copy(os.path.join(out, f'gaps_{l}_z29.99.{ext}'), os.path.join(d, f'stl_gaps_{l}.{ext}'))
        g = json.load(open(os.path.join(d, f'stl_gaps_{l}.json')))
        mins = [v[0] for v in g['min_gap_by_kind_z29'].values()]
        wid = max(v for v in g['max_disk_exact_um'].values() if v is not None)
        log(f'{l}: STL top face widest gap {wid:.2f} um, narrowest {min(mins):.2f} um -> {"OK (5..15 um)" if 5 <= min(mins) and wid <= 15 else "OUTSIDE 5..15 um"}')


def stage_seamcheck():
    """11/04: seam_check.py on every state -- the build's layout dump (WORK/<l>/layout_<l>.wkt.json, TAPEOUT_LAYOUT_OUT) and the printed
    STL (sections z = 29.99 / 10 um of stl_sections.py, remade when older than the STL; not t01_slice_stl.py, whose loop assembly drops
    neck area on the it0 STL) -> design_rule/seam_check_<l>.json / .png.  Fails unless every state passes (no crack, pinhole, wall jump or
    bend across the cell edge, slot under the lip)."""
    import seam_check as SC
    out = os.path.join(DR, 'seam'); os.makedirs(out, exist_ok=True)
    d = os.path.join(PKG, 'design_rule'); os.makedirs(d, exist_ok=True)
    bad = []
    for l in ALL:
        sl, stl = os.path.join(out, f'sections_{l}.json'), os.path.join(PKG, l, f'full_{l}.stl')
        if not os.path.exists(sl) or os.path.getmtime(sl) < os.path.getmtime(stl) or SC.RIPPLE_Z not in json.load(open(sl))['slices']:
            with open(os.path.join(out, f'sections_{l}.log'), 'w') as fh:
                subprocess.run([sys.executable, os.path.join(HERE, 'stl_sections.py'), stl, sl], stdout=fh, stderr=subprocess.STDOUT, check=True)
        lay = os.path.join(WORK, l, f'layout_{l}.wkt.json')
        r = SC.run(l, os.path.join(DR, 'seam'), layout=lay if os.path.exists(lay) else None, slices=sl)
        if 'layout' not in r['findings']:
            r['verdict'] = 'FAIL (no layout dump)'
        if not r.get('ripple_checked'):
            r['verdict'] = 'FAIL (no lip-wall section)'
        for ext in ('json', 'png'):
            shutil.copy(os.path.join(DR, 'seam', f'seam_check_{l}.{ext}'), d)
        log(f'{l}: seam check {r["verdict"]}')
        if r['verdict'] != 'PASS':
            bad.append(l)
    if bad:
        raise SystemExit('seam check failed: ' + ', '.join(bad))


STAGES = dict(stl=stage_stl, fix=stage_fix, step=stage_step, clear=stage_clear, it0=stage_it0, render=stage_render, drcheck=stage_drcheck,
              stlgaps=stage_stlgaps, seamcheck=stage_seamcheck, readme=stage_readme, zip=stage_zip)

if __name__ == '__main__':
    for s in (sys.argv[1:] or list(STAGES)):
        log(f'--- stage {s}')
        STAGES[s]()
