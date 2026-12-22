"""stl_support40.py (2026-11-05) -- the LLNL 40-um support rule checked on the PRINTED STL (E2E23 tape-out).
LLNL 11/05: >= 20-um wide support reaching the substrate under every 10-um overhang.  From the STL sections of stl_sections.py (top face
z = 29.99 um, neck z = 10 um, the 20/5/5 profile's vertical support): the GOOD neck is the neck section minus its pieces narrower than
W_NECK - W_TOL (19.5 um; the part removed by an opening of radius 9.75 um); the top is supported within R_NECK + TOL (10.2 um) of the good
neck.  Findings (pieces > CORNER_UM2 = 30 um2, the 90-deg corner of an exact 10-um lip is ~21 um2), over the whole chip (the chip edge is a
real edge): 'unsupported' = top outside that band, 'thin_neck' = neck narrower than 19.5 um under the top.  The centre box is a frustum (its
neck section is wider than its top) and carries no overhang, so it is not subject to the rule (drc40 checks the pads, the RF pedestal and
the ground only).  11/06: that was assumed "by construction", but the E2E23R it 197 centre box has arms 5 um wide at the top, which the
generic test flags as thin neck / unsupported; the centre box (the body over the origin) is now checked on its own: 'cb_overhang' = its
top outside its z = 10 um section by more than 0.1 um (pieces > 1 um2), and its parts narrower than 19.5 um are recorded (stats.cb).
usage: python3 stl_support40.py <sections.json from stl_sections.py> <label> <outdir>  -> <outdir>/support40_<label>.json (+ .png)"""
import json
import os
import sys

from shapely import wkt
from shapely.affinity import scale
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e2e', 'kerr', 'drc40'))
import drc40 as D4                                          # noqa: E402

Z_TOP, Z_NECK = '29.99', '10.0'


def check(top, neck):
    """top, neck: shapely (mm). -> (findings, stats)"""
    thin = [p for p in D4.pieces(neck.difference(D4._open(neck, (D4.W_NECK - D4.W_TOL) / 2).buffer(1e-4))) if p.area * 1e6 > D4.CORNER_UM2]
    good = neck.difference(unary_union(thin).buffer(1e-5)) if thin else neck
    sup = good.buffer(D4.R_NECK + D4.TOL, quad_segs=D4.QS)
    uns = [p for p in D4.pieces(top.difference(sup)) if p.area * 1e6 > D4.CORNER_UM2]
    rec = lambda kind, p: dict(check=kind, x_um=round(p.centroid.x * 1e3, 1), y_um=round(p.centroid.y * 1e3, 1), area_um2=round(p.area * 1e6, 1),
                               extent_um=round(max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) * 1e3, 1))
    f = [rec('unsupported', p) for p in uns] + [rec('thin_neck', p) for p in thin]
    st = dict(top_um2=top.area * 1e6, neck_um2=neck.area * 1e6, top_parts=len(D4.pieces(top)), neck_parts=len(D4.pieces(neck)),
              unsupported_um2=sum(p.area for p in uns) * 1e6, thin_neck_um2=sum(p.area for p in thin) * 1e6)
    return f, st


def split_cb(top, neck):
    """-> (top without the centre box, neck without it, cb record + findings).  Centre box = the top / neck piece over the origin."""
    from shapely.geometry import Point
    o = Point(0.0, 0.0)
    ct = [p for p in D4.pieces(top) if p.contains(o)]
    cn = [p for p in D4.pieces(neck) if p.contains(o)]
    if not ct or not cn:
        return top, neck, dict(found=False), []
    ct, cn = ct[0], cn[0]
    over = [p for p in D4.pieces(ct.difference(cn.buffer(1e-4))) if p.area * 1e6 > 1.0]
    thin_top = ct.difference(D4._open(ct, (D4.W_NECK - D4.W_TOL) / 2).buffer(1e-4))
    thin_neck = cn.difference(D4._open(cn, (D4.W_NECK - D4.W_TOL) / 2).buffer(1e-4))
    rec = dict(found=True, top_um2=ct.area * 1e6, neck_um2=cn.area * 1e6, top_outside_neck_um2=ct.difference(cn).area * 1e6,
               frustum=not over, narrower_than_19p5_top_um2=thin_top.area * 1e6, narrower_than_19p5_neck_um2=thin_neck.area * 1e6,
               max_radius_top_um=max(o.distance(Point(c)) for c in ct.exterior.coords) * 1e3)
    if rec['narrower_than_19p5_top_um2'] > D4.CORNER_UM2:      # arm width: chords across the farthest-reaching arm, tip end (last 5 um) excluded
        import numpy as np
        from shapely.geometry import LineString
        q = np.array(ct.exterior.coords)
        u = q[np.argmax(np.hypot(q[:, 0], q[:, 1]))]
        R = float(np.hypot(*u))
        u, n = u / R, np.array([-u[1], u[0]]) / R
        def chords(P):
            out = []
            for r in np.arange(0.2 * R, R - 0.005, 0.0005):
                seg = LineString([r * u - 0.1 * n, r * u + 0.1 * n]).intersection(P)
                g = [x for x in getattr(seg, 'geoms', [seg]) if not x.is_empty and x.distance(Point(r * u)) < 1e-6]
                if g:
                    out.append(g[0].length * 1e3)
            return out
        wt, wn = chords(ct), chords(cn)
        rec.update(arm_min_width_top_um=round(min(wt), 1) if wt else None, arm_min_width_neck_um=round(min(wn), 1) if wn else None)
    f = [dict(check='cb_overhang', x_um=round(p.centroid.x * 1e3, 1), y_um=round(p.centroid.y * 1e3, 1), area_um2=round(p.area * 1e6, 1),
              extent_um=round(max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) * 1e3, 1)) for p in over]
    return top.difference(ct.buffer(1e-5)), neck.difference(cn.buffer(1e-5)), rec, f


def main(sections, label, outdir):
    sl = json.load(open(sections))['slices']
    top, neck = wkt.loads(sl[Z_TOP]).buffer(0), wkt.loads(sl[Z_NECK]).buffer(0)
    top_g, neck_g, cbrec, fcb = split_cb(top, neck)
    f, st = check(top_g, neck_g)
    f += fcb
    st['cb'] = cbrec
    res = dict(label=label, sections=sections, rule=dict(w_neck_um=D4.W_NECK * 1e3, w_tol_um=D4.W_TOL * 1e3, reach_um=(D4.R_NECK + D4.TOL) * 1e3,
                                                          piece_um2=D4.CORNER_UM2, z_top_um=float(Z_TOP), z_neck_um=float(Z_NECK)),
               stats=st, findings=f, verdict='PASS' if not f else f'FAIL ({len(f)} findings)')
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f'support40_{label}.json'), 'w'), indent=1)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        for g, c in ((scale(top, 1e3, 1e3, origin=(0, 0)), '0.75'), (scale(neck, 1e3, 1e3, origin=(0, 0)), '0.45')):
            for p in D4.pieces(g):
                ax.fill(*p.exterior.xy, color=c, lw=0)
                for h in p.interiors:
                    ax.fill(*h.xy, color='w', lw=0)
        for x in f:
            ax.plot(x['x_um'], x['y_um'], 'o', mfc='none', mec='r' if x['check'] == 'unsupported' else 'm', ms=12, mew=1.5)
        ax.set_aspect('equal')
        ax.set_title(f'{label}: 40-um support rule on the STL, {res["verdict"]}\nlight = top z 29.99 um, dark = neck z 10 um; '
                     f'red = top > 10.2 um from a >= 19.5-um neck, magenta = neck < 19.5 um', fontsize=9)
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f'support40_{label}.png'), dpi=110)
    except Exception as ex:
        print('figure not written:', ex)
    print(f"{label}: STL support check (40-um rule) {res['verdict']}: unsupported {st['unsupported_um2']:.1f} um2, thin neck "
          f"{st['thin_neck_um2']:.1f} um2" + ''.join(f'\n   {x}' for x in f[:30]), flush=True)
    if cbrec.get('found'):
        print(f"{label}: centre box {'frustum (top inside the z = 10 um section)' if cbrec['frustum'] else 'OVERHANGS its z = 10 um section'}; "
              f"parts narrower than 19.5 um: {cbrec['narrower_than_19p5_top_um2']:.0f} um2 of {cbrec['top_um2']:.0f} um2 at the top, "
              f"{cbrec['narrower_than_19p5_neck_um2']:.0f} um2 at z = 10 um; reach {cbrec['max_radius_top_um']:.1f} um"
              + (f"; arms down to {cbrec['arm_min_width_top_um']} um wide at the top, {cbrec['arm_min_width_neck_um']} um at z = 10 um"
                 if cbrec.get('arm_min_width_top_um') else ''), flush=True)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
