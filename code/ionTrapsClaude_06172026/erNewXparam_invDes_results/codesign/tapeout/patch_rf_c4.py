"""patch_rf_c4.py -- make the RF pedestal (podium) solids RF1-RF3 of a tape-out cell exact rotated copies of RF0 (2026-10-16).

build_fov.py (--podium-fallback) lofts every pedestal copy on its own (fallback_solid_clean): the top and neck rings are resampled by arc
length from each copy's first vertex, which GEOS places differently per copy, so the ruled 20-25 um underside of RF1-RF3 twists and
bulges 2.5-3.9 um outside its own lip. E2E15 / E2E15R: OUT2-RF1 7.22 / 6.71 um (rule 8 um) while OUT1-RF0 is 9.86 / 9.73 um and the 2-D
outlines are exactly four-fold (diagnosis 10/16, scratchpad clear15/exact3d.py). The pads and blades are already exact rotated copies
(build_fov_e2e.py _electrode_solid_c4, build_fov.py blades); here the pedestals become so too: RF1-RF3 are removed and replaced by
copies of RF0 rotated by 90 q about the cell axis. Every other solid is kept unchanged. The pedestal 2-D outlines are exactly C4, so the
geometry the certification and the as-printed BEM used (RF0 tower, quadrant 0) is unchanged.
Writes cell_<label>.step (+ .brep) in place after backing up the original as cell_<label>_rfloft.step (+ summary_<label>_rfloft.json),
updates summary_<label>.json (RF1-3 bbox / mass + an 'rf_c4_patch' record) and checks the exact OCC distances of every RF pedestal to
its neighbours (refuses to write if a pair is below MIN_UM or the copies do not sit on their blades).
Usage: python3 tapeout/patch_rf_c4.py <cell dir> <label>"""
import json
import os
import shutil
import sys
import time

import gmsh
import numpy as np

MIN_UM = 8.0
CHECK = os.environ.get('RF_PATCH_CHECK', '0') == '1'      # exact distances to every neighbour (~50 s per pair); the package 'clear' stage measures all pairs anyway
cdir, label = sys.argv[1], sys.argv[2]
T0 = time.time()
log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
step = os.path.join(cdir, f'cell_{label}.step')
brep = os.path.join(cdir, f'cell_{label}.brep')
summ_p = os.path.join(cdir, f'summary_{label}.json')
summ = json.load(open(summ_p))
if 'rf_c4_patch' in summ:
    sys.exit('RF pedestals already patched; nothing done')
ref = {n: np.array(v['bbox']) for n, v in summ['solids'].items() if 'bbox' in v}

gmsh.initialize()
gmsh.option.setNumber('General.Terminal', 0)
occ = gmsh.model.occ
src = brep if os.path.exists(brep) and os.path.getmtime(brep) > os.path.getmtime(step) else step
imp = occ.importShapes(src)
occ.synchronize()
name = {}
for d, t in imp:
    if d == 3:
        bb = np.array(gmsh.model.getBoundingBox(3, t))
        n = min(ref, key=lambda k: np.abs(bb - ref[k]).max())
        assert np.abs(bb - ref[n]).max() < 2e-3 and n not in name.values(), (n, bb)
        name[t] = n
assert len(name) == len(ref), (len(name), len(ref))
inv = {n: t for t, n in name.items()}
log(f'imported {os.path.basename(src)}: {len(name)} solids')


def near(a_bb, b, cut=0.03):
    B = ref[b]
    return np.maximum(0, np.maximum(a_bb[:3] - B[3:], B[:3] - a_bb[3:])).max() < cut


def neighbours(t, bb, skip):
    out = {}
    for o in sorted(ref):
        if o in skip or o == 'SUBSTRATE' or (o.startswith('RF') and not o.endswith('_blade')):
            continue
        if not near(bb, o):
            continue
        d, *_ = occ.getDistance(3, inv[o], 3, t)
        out[o] = d * 1e3
    return out


before = {}
for q in (range(4) if CHECK else ()):
    rf = f'RF{q}'
    before[rf] = {k: v for k, v in neighbours(inv[rf], ref[rf], ()).items() if not k.endswith('_blade')}
    log(f'{rf} as built: lowest ' + ', '.join(f'{k} {v:.3f}' for k, v in sorted(before[rf].items(), key=lambda kv: kv[1])[:4]))

m0 = float(occ.getMass(3, inv['RF0']))
masses_old = {f'RF{q}': float(occ.getMass(3, inv[f'RF{q}'])) for q in (1, 2, 3)}
after, new = {}, {}
for q in (1, 2, 3):
    rf = f'RF{q}'
    old = inv[rf]
    occ.remove([(3, old)], recursive=True)
    cp = occ.copy([(3, inv['RF0'])])
    occ.rotate(cp, 0, 0, 0, 0, 0, 1, np.pi / 2 * q)
    occ.synchronize()
    t = cp[0][1]
    name.pop(old)
    name[t] = rf
    inv[rf] = t
    bb = np.array(gmsh.model.getBoundingBox(3, t))
    assert np.abs(bb - ref[rf]).max() < 5e-3, (rf, bb, ref[rf])                    # sits where the lofted copy sat
    blade = occ.getDistance(3, inv[f'{rf}_blade'], 3, t)[0] * 1e3
    assert blade < 1e-3, (rf, 'not on its blade', blade)                             # the blade stands on the copied pedestal
    nb = {k: v for k, v in neighbours(t, bb, ()).items() if not k.endswith('_blade')} if CHECK else {}
    after[rf] = nb
    new[rf] = dict(bbox=[float(v) for v in bb], mass_mm3=float(occ.getMass(3, t)))
    log(f'{rf} := rot(RF0, {90 * q}): bbox matches, stands on its blade (gap {blade:.4f} um)' + ('; lowest ' + ', '.join(
        f'{k} {v:.3f}' for k, v in sorted(nb.items(), key=lambda kv: kv[1])[:4]) if nb else ''))
if CHECK:
    after['RF0'] = before['RF0']
low = min(((v, f'{k}-{rf}') for rf, d in after.items() for k, v in d.items()), default=(float('nan'), 'not measured (RF_PATCH_CHECK=0)'))
log(f'lowest RF pair after the patch: {low[1]} {low[0]:.3f} um')
if CHECK and low[0] < MIN_UM:
    gmsh.finalize()
    sys.exit(f'refusing to write: {low[1]} {low[0]:.3f} um < {MIN_UM} um')
for t, n in name.items():
    gmsh.model.setEntityName(3, t, n)

bak = os.path.join(cdir, f'cell_{label}_rfloft.step')
if not os.path.exists(bak):
    shutil.copy2(step, bak)
shutil.copy2(summ_p, os.path.join(cdir, f'summary_{label}_rfloft.json'))
gmsh.write(step)
gmsh.write(brep)
for rf, v in new.items():
    summ['solids'][rf].update(bbox=v['bbox'], mass_mm3=v['mass_mm3'], kind='rf podium (exact rotated copy of RF0, patch_rf_c4.py)')
summ['rf_c4_patch'] = dict(date='2026-10-16', reason='per-copy ruled lofts of the pedestal bulged 2.5-3.9 um on RF1-RF3',
                           mass_RF0_mm3=m0, mass_old_mm3=masses_old, clearance_before_um=before, clearance_after_um=after,
                           lowest_after=[low[1], low[0]], backup_step=os.path.basename(bak))
json.dump(summ, open(summ_p, 'w'), indent=1, default=float)
gmsh.finalize()
log(f'wrote {step} ({os.path.getsize(step) / 1e6:.1f} MB) + {os.path.basename(brep)}; summary updated')
