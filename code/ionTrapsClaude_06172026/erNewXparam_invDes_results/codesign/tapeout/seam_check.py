"""seam_check.py (2026-11-04) -- artifact check of a tape-out layout and of its printed STL (user 11/04, ~/Downloads/problem: "a problematic
artifact in both final invDes tapeouts. Get rid of it, and make sure it does not happen again").
The 10/31 package had, where each RF trace leaves the simulated 1000 um cell, a 0-0.125 um crack in the trace top (opened to a 20 um slot
under the lip by the 10 um neck erosion), a 4.6 um step in the trace wall and a 10.24 um arc bitten out of the chip-corner ground; none of
the gap / clearance checks saw them (they measure gaps BETWEEN conductors, and the STL gap scan had no spot > 11 um outside the cell).
Checks (lengths in um; every check returns a list of findings, an empty list = pass):
  crack     every metal polygon P: no piece that the closing C = P.buffer(R_C).buffer(-R_C) adds reaches deeper than D_CRACK inside C
            (a slit narrower than 2 R_C or a sharp V-notch inside one body; the 0.25 um raster steps and the smoothing ripple of
            straight walls add pieces within ~0.1 um of the outline);
  hole      no hole smaller than A_HOLE in a metal polygon (a pinhole; an enclosed electrode's trench ring is far larger);
  seam      walls across the cell edge: on lines parallel to each cell edge at offsets o (o > 0 outside the cell), every trench (gap between
            metal) is tracked; in the extension band o in [0.3, 40] its two walls must be straight lines (residual <= TOL_STRAIGHT: the
            extension is built from straight continuations), and just inside the edge (o = -0.3) they must continue those lines
            (jump <= TOL_JUMP); a trench that starts or ends at the cell edge is a finding too.  Inside the cell the walls are the design's
            and are not judged;
  underlip  (STL only) the neck section (z = 10 um) contains the top section (z = 29.99 um), closed by R_C and eroded by D_NECK + 0.6 um:
            no slot under the lip;
  ripple    (STL only, 11/04) no ripple on the lip wall (section z = 28 um): see ripple_check.
usage:  python3 seam_check.py <label> <outdir> [--layout <layout.wkt.json>] [--slices <slices_<label>.json>]
        layout json: {pads: [[name, wkt], ...], ledges: [...], pods: [...], cb_top: wkt} (mm); slices json: stl_sections.py output (use it,
        not stl_gaps/t01_slice_stl.py: t01's loop assembly drops neck area on the it0 STL and fakes under-lip slots; same json format).
        Writes <outdir>/seam_check_<label>.json / .png; exit status 1 if any finding."""
import json
import os
import sys

import numpy as np
import shapely
from shapely import wkt
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

HALF0, HALF1 = 500.0, 675.0                  # cell / chip half-size (um)
R_C, D_CRACK = 1.0, 1.0
A_HOLE = 500.0
OFF = np.array([-0.3, 0.3, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0])
T_LIM = 640.0                                # lines run over |t| < T_LIM (clear of the chip edge)
TOL_STRAIGHT, TOL_JUMP = 0.3, 1.0           # (0.25 um closure raster steps at the cell edge leave jumps up to ~0.6 um)
D_NECK = 10.0


def parts(g):
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def um(g):
    from shapely.affinity import scale
    return scale(g, 1e3, 1e3, origin=(0, 0))


def crack_check(named):
    out = []
    for n, P in named:
        for p in parts(P):
            C = p.buffer(R_C, quad_segs=16).buffer(-R_C, quad_segs=16)
            bC = C.boundary
            for g in parts(C.difference(p)):
                if g.area < 1e-6:
                    continue
                q = np.array(g.exterior.coords)
                depth = float(shapely.distance(bC, shapely.points(q)).max())        # how far the filled piece reaches inside the closed outline
                if depth > D_CRACK:
                    c = g.centroid
                    out.append(dict(check='crack', body=n, x_um=round(c.x, 2), y_um=round(c.y, 2), depth_um=round(depth, 2),
                                    area_um2=round(g.area, 3)))
    return out


def hole_check(named):
    out = []
    for n, P in named:
        for p in parts(P):
            for h in p.interiors:
                H = Polygon(h)
                if H.area < A_HOLE:
                    c = H.centroid
                    out.append(dict(check='hole', body=n, x_um=round(c.x, 2), y_um=round(c.y, 2), area_um2=round(H.area, 4)))
    return out


def _line(side, o):
    c = HALF0 + o                             # side 0: x = +c, 1: y = +c, 2: x = -c, 3: y = -c; t = the coordinate along the line
    if side == 0:
        return LineString([(c, -T_LIM), (c, T_LIM)]), 1
    if side == 1:
        return LineString([(-T_LIM, c), (T_LIM, c)]), 0
    if side == 2:
        return LineString([(-c, -T_LIM), (-c, T_LIM)]), 1
    return LineString([(-T_LIM, -c), (T_LIM, -c)]), 0


def _void_intervals(metal, side, o):
    L, ax = _line(side, o)
    I = L.difference(metal)
    iv = []
    for g in getattr(I, 'geoms', [I]):
        if g.is_empty or g.length < 1e-3:
            continue
        t = sorted(q[ax] for q in g.coords)
        if t[0] > -T_LIM + 1e-6 and t[-1] < T_LIM - 1e-6:
            iv.append((t[0], t[-1]))
    return sorted(iv)


def _xy(side, o, t):
    c = HALF0 + o
    return [(c, t), (t, c), (-c, t), (t, -c)][side]


def seam_check(metal):
    """metal: union of all metal tops (um).  Returns findings + the tracked trenches (for the figure)."""
    out, tracks = [], []
    iv = {(s, o): _void_intervals(metal, s, o) for s in range(4) for o in OFF}
    for s in range(4):
        used = {o: set() for o in OFF}
        seeds = [(o0, k) for o0 in (0.3, -0.3) for k in range(len(iv[(s, o0)]))]
        for o0, k0 in seeds:
            if k0 in used[o0]:
                continue
            tr = {o0: iv[(s, o0)][k0]}
            used[o0].add(k0)
            order = [o for o in OFF if o > o0] if o0 > 0 else [o for o in OFF if o > o0]
            prev_o, prev = o0, iv[(s, o0)][k0]
            for o in order:                                            # walk outward (and, from -0.3, across the edge)
                cand = [(abs(0.5 * (a + b) - 0.5 * (prev[0] + prev[1])), j) for j, (a, b) in enumerate(iv[(s, o)]) if j not in used[o]]
                cand = [c for c in cand if c[0] <= 1.5 * abs(o - prev_o) + 2.0]
                if not cand:
                    break
                j = min(cand)[1]
                used[o].add(j)
                tr[o] = iv[(s, o)][j]
                prev_o, prev = o, iv[(s, o)][j]
            if o0 > 0:                                                 # and one step inward to o = -0.3
                cand = [(abs(0.5 * (a + b) - 0.5 * (tr[0.3][0] + tr[0.3][1])), j) for j, (a, b) in enumerate(iv[(s, -0.3)]) if j not in used[-0.3]]
                cand = [c for c in cand if c[0] <= 1.5 * 0.6 + 2.0]
                if cand:
                    j = min(cand)[1]
                    used[-0.3].add(j)
                    tr[-0.3] = iv[(s, -0.3)][j]
            tracks.append((s, tr))
            mid = 0.5 * (tr[o0][0] + tr[o0][1])
            x, y = _xy(s, 0.0, mid)
            if -0.3 not in tr or 0.3 not in tr:
                out.append(dict(check='seam', kind='trench starts or ends at the cell edge', side=s, x_um=round(x, 2), y_um=round(y, 2),
                                width_um=round(tr[o0][1] - tr[o0][0], 3)))
                continue
            oo = np.array([o for o in OFF if o > 0 and o in tr])
            if len(oo) < 4:
                out.append(dict(check='seam', kind='trench lost in the extension band', side=s, x_um=round(x, 2), y_um=round(y, 2),
                                tracked_to_um=float(oo.max())))
                continue
            for w, nm in ((0, 'lower'), (1, 'upper')):
                v = np.array([tr[o][w] for o in oo])
                A = np.c_[oo, np.ones_like(oo)]
                coef = np.linalg.lstsq(A, v, rcond=None)[0]
                res = v - A @ coef
                jump = tr[-0.3][w] - (coef[0] * -0.3 + coef[1])
                if np.abs(res).max() > TOL_STRAIGHT:
                    k = int(np.argmax(np.abs(res)))
                    xb, yb = _xy(s, float(oo[k]), float(v[k]))
                    out.append(dict(check='seam', kind='wall not straight in the extension band', side=s, wall=nm, x_um=round(xb, 2),
                                    y_um=round(yb, 2), max_dev_um=round(float(np.abs(res).max()), 3)))
                if abs(jump) > TOL_JUMP:
                    xb, yb = _xy(s, 0.0, float(tr[-0.3][w]))
                    out.append(dict(check='seam', kind='wall jumps at the cell edge', side=s, wall=nm, x_um=round(xb, 2), y_um=round(yb, 2),
                                    jump_um=round(float(jump), 3)))
    return out, tracks


def underlip_check(top, neck):
    E = top.buffer(R_C, quad_segs=16).buffer(-R_C, quad_segs=16).buffer(-(D_NECK + 0.6), quad_segs=16)
    out = []
    for g in parts(E.difference(neck)):
        if g.area > 1.0:
            c = g.centroid
            out.append(dict(check='underlip', x_um=round(c.x, 2), y_um=round(c.y, 2), area_um2=round(g.area, 2),
                            extent_um=[round(b, 1) for b in g.bounds]))
    return out


RIPPLE_Z, RIPPLE_DEG, RIPPLE_GAP, RIPPLE_N = '28.0', 12.0, 5.0, 3


def ripple_check(sec):
    """11/04 (user: "ripple near the center" of E2E22): the lip wall (section z = 28 um of the printed STL, um) must have no ripple:
    RIPPLE_N or more creases (heading jump > RIPPLE_DEG at a section vertex) each within RIPPLE_GAP of the next with the turn sign
    alternating at least twice (a genuine corner meshed as several facets turns one way)."""
    out = []
    for p in parts(sec):
        for ring in [p.exterior] + list(p.interiors):
            X = np.array(ring.coords)[:-1]
            k = [0]
            for i in range(1, len(X)):                               # merge section vertices < 0.05 um apart (mesh slivers)
                if np.linalg.norm(X[i] - X[k[-1]]) > 0.05:
                    k.append(i)
            X = X[k]
            if len(X) < 4:
                continue
            a, b = X - np.roll(X, 1, 0), np.roll(X, -1, 0) - X
            t = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            cr = np.where(np.abs(t) > RIPPLE_DEG)[0]
            i = 0
            while i < len(cr):
                j = i
                while j + 1 < len(cr) and s[cr[j + 1]] - s[cr[j]] < RIPPLE_GAP:
                    j += 1
                sg = np.sign(t[cr[i:j + 1]])
                if j - i + 1 >= RIPPLE_N and int((sg[1:] != sg[:-1]).sum()) >= 2:
                    m = X[cr[i:j + 1]].mean(0)
                    out.append(dict(check='ripple', x_um=round(float(m[0]), 2), y_um=round(float(m[1]), 2), creases=j - i + 1,
                                    over_um=round(float(s[cr[j]] - s[cr[i]]), 2), turns_deg=[int(round(v)) for v in t[cr[i:j + 1]]]))
                i = j + 1
    return out


def load_layout(path):
    d = json.load(open(path))
    named = [(n, um(wkt.loads(w))) for k in ('pads', 'ledges', 'pods') for n, w in d[k]]
    if d.get('cb_top'):
        named.append(('CENTER', um(wkt.loads(d['cb_top']))))
    return named


def run(label, outdir, layout=None, slices=None):
    res = dict(label=label, rules=dict(R_C_um=R_C, D_CRACK_um=D_CRACK, A_HOLE_um2=A_HOLE, offsets_um=OFF.tolist(), TOL_STRAIGHT_um=TOL_STRAIGHT,
                                       TOL_JUMP_um=TOL_JUMP, D_NECK_um=D_NECK), findings={})
    figs = []
    if layout:
        named = load_layout(layout)
        metal = unary_union([p for _, p in named])
        f = crack_check(named) + hole_check(named)
        s, tr = seam_check(metal)
        res['findings']['layout'] = f + s
        res['layout'] = dict(file=layout, bodies=len(named), trenches_tracked=len(tr))
        figs.append(('layout', metal, f + s))
    if slices:
        sl = json.load(open(slices))['slices']
        top, neck = um(wkt.loads(sl['29.99'])), um(wkt.loads(sl['10.0']))
        named = [(f'top{j}', p) for j, p in enumerate(parts(top))]
        f = crack_check(named) + hole_check(named)
        s, tr = seam_check(top)
        u = underlip_check(top, neck)
        if RIPPLE_Z in sl:
            u += ripple_check(um(wkt.loads(sl[RIPPLE_Z])))
        res['ripple_checked'] = RIPPLE_Z in sl
        res['findings']['stl'] = f + s + u
        res['stl'] = dict(file=slices, top_polygons=len(named), trenches_tracked=len(tr))
        figs.append(('STL top z = 29.99 um', top, f + s + u))
    n = sum(len(v) for v in res['findings'].values())
    res['verdict'] = 'PASS' if n == 0 else f'FAIL ({n} findings)'
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f'seam_check_{label}.json'), 'w'), indent=1)
    _figure(label, figs, os.path.join(outdir, f'seam_check_{label}.png'))
    print(f'{label}: seam check {res["verdict"]}' + ''.join(f'; {k}: {len(v)} findings' for k, v in res['findings'].items()), flush=True)
    for k, v in res['findings'].items():
        for x in v[:40]:
            print(f'   {k}: {x}', flush=True)
    return res


def _figure(label, figs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(figs), figsize=(9 * len(figs), 9), squeeze=False)
    col = dict(crack='#d62728', hole='#ff7f0e', seam='#9467bd', underlip='#e377c2', ripple='#17becf')
    for ax, (ttl, metal, f) in zip(axs[0], figs):
        for p in parts(metal):
            ax.fill(*p.exterior.xy, color='#9db4c8', lw=0)
            for h in p.interiors:
                ax.fill(*h.xy, color='white', lw=0)
        ax.plot([-HALF0, HALF0, HALF0, -HALF0, -HALF0], [-HALF0, -HALF0, HALF0, HALF0, -HALF0], 'k:', lw=0.6)
        for c in sorted(set(x['check'] for x in f)):
            xs = [(x['x_um'], x['y_um']) for x in f if x['check'] == c]
            ax.scatter(*np.array(xs).T, s=90, facecolors='none', edgecolors=col[c], lw=1.6, label=f'{c} ({len(xs)})')
        ax.set_xlim(-HALF1, HALF1)
        ax.set_ylim(-HALF1, HALF1)
        ax.set_aspect('equal')
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        ax.set_title(f'{label} -- {ttl}: ' + ('no findings' if not f else f'{len(f)} findings (circled)') + '; dotted = 1000 um cell edge', fontsize=9)
        if f:
            ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == '__main__':
    a = sys.argv[1:]
    label, outdir = a[0], a[1]
    kw = {}
    for flag in ('--layout', '--slices'):
        if flag in a:
            kw[flag[2:]] = a[a.index(flag) + 1]
    r = run(label, outdir, **kw)
    sys.exit(0 if r['verdict'] == 'PASS' else 1)
