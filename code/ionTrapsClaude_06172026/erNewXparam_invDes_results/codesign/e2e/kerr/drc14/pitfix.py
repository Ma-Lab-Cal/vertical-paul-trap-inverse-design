"""pitfix.py -- runtime fix of the RF-pedestal pit in surrogate3d.mesh_v2.JointMeshV2 (2026-10-13; ionTrapsSurrogate is not edited).

The pedestal top is meshed as podium - (blade foot + POD_R); the blade tower's foot-ring STRIP panels are supposed to cover the POD_R band
around the foot. At a SHARP foot apex (E2E14 from it ~30: the tilted blade's foot comes to a point next to the centre box) the band built by
offsetting along the outline normals leaves a wedge at the apex uncovered, so the BEM sees the grounded floor through a ~60 um2 pit in the
RF pedestal (mesh_drc 'exported metal missing from the mesh' at (+-40, +-40) um). The printed part has metal there.
install() adds to the pedestal top every part of (foot + POD_R) inside the podium that neither the foot nor any STRIP panel covers.
10/15 mesh repair (also installed by install(); MESH_REPAIR=0 disables it, e.g. to rebuild an E2E14-era certificate mesh exactly):
rich_mesher._clean_poly drops interior rings thinner than 20 nm before Shewchuk's triangle sees a piece. The E2E15 pedestal top carries
dozens of such zero-area rings (leftovers of the flush-pedestal / closure union); triangle then returns no triangles and rich_mesher's
retry meshes a copy opened and simplified at 1 um, so the pedestal's r = 300 um zone boundary becomes a 40-um chord (a 0.7-um crack to
the floor) and its trench edge moves in by 0.7 um (E2E15 it 139: mesh DRC 12 um2 patches; E2E14 it 139 had the same retry at 8 um2).

CLI (cwd ionTrapsSurrogate): python3 pitfix.py <run> <it>   -> mesh_drc before/after, fine BEM of the filled mesh
    (runs_anh/<run>/closed_it<it>_pitfix.npz) and r_lin at the iterate scalars, pitted vs filled (run gate config, k12)."""
import inspect
import json
import os
import sys
import textwrap

import numpy as np

R = '/home/openam/Desktop/Nate/ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign'
for p in (os.path.dirname(os.path.abspath(__file__)), R + '/e2e/kerr', R + '/e2e', R + '/anh_run', R + '/pkg'):
    sys.path.insert(0, p)
FILLED = dict(um2=0.0)
REPAIRED = dict(holes=0)
HOLE_W = 1e-5                                         # mm: interior rings thinner than 2 HOLE_W (20 nm) are boolean leftovers


def _install_mesh_repair(MV):
    if os.environ.get('MESH_REPAIR', '1') == '0':
        return
    RM = sys.modules[MV.graded_mesh.__module__]
    if getattr(RM._clean_poly, '_repair', False):
        return
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    orig = RM._clean_poly

    def _clean_poly(poly, tol=1e-4):
        p = orig(poly, tol)
        if p.geom_type not in ('Polygon', 'MultiPolygon'):
            return p
        out, n = [], 0
        for g in getattr(p, 'geoms', [p]):
            keep = [r for r in g.interiors if not Polygon(r).buffer(-HOLE_W).is_empty]
            n += len(g.interiors) - len(keep)
            out.append(Polygon(g.exterior, keep))
        if not n:
            return p
        REPAIRED['holes'] += n
        return unary_union(out).buffer(0)
    _clean_poly._repair = True
    RM._clean_poly = _clean_poly


def _pitfill(pod_top, podium, foot_poly, builder, phi, POD_R):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    T = np.asarray(builder.tris_np(phi), float)
    strip = T[len(T) - builder.n_pad:] if builder.n_pad else T[:0]
    cov = unary_union([Polygon(t[:, :2]).buffer(2e-5) for t in strip if Polygon(t[:, :2]).area > 1e-14] + [foot_poly.buffer(2e-5)])
    band = podium.intersection(foot_poly.buffer(POD_R, join_style=1, resolution=32))
    gap = band.difference(cov).buffer(-2e-5).buffer(2e-5)
    pieces = [g for g in getattr(gap, 'geoms', [gap]) if not g.is_empty and g.area > 1e-12]
    if not pieces:
        return pod_top
    FILLED['um2'] += sum(g.area for g in pieces) * 1e6
    return unary_union([pod_top] + pieces).buffer(0)


def install():
    if os.getcwd() not in sys.path:                   # surrogate3d lives in the cwd (ionTrapsSurrogate); a script's own dir is on the path, not the cwd
        sys.path.append(os.getcwd())
    from surrogate3d import mesh_v2 as MV
    _install_mesh_repair(MV)
    if getattr(MV.JointMeshV2.__init__, '_pitfix', False):
        return MV
    src = textwrap.dedent(inspect.getsource(MV.JointMeshV2.__init__))
    a = "pod_top = pod_top.buffer(-1e-4).buffer(1e-4).buffer(0)"
    if src.count(a) != 1:
        raise RuntimeError('mesh_v2.JointMeshV2.__init__ changed: cannot install the pit fix')
    line = next(l for l in src.splitlines() if a in l)
    ind = line[:len(line) - len(line.lstrip())]
    src = src.replace(line, line + '\n' + ind + 'pod_top = _pitfill(pod_top, podium, foot_poly, builder, phi, POD_R)')
    ns = dict(MV.__dict__, _pitfill=_pitfill)
    exec(compile(src, MV.__file__ + ' [pitfix]', 'exec'), ns)
    fn = ns['__init__']
    fn._pitfix = True
    MV.JointMeshV2.__init__ = fn
    return MV


def main():
    run, it = sys.argv[1], int(sys.argv[2])
    sys.argv = [sys.argv[0], '--objective-version', '4', '--no-a2-hinge']
    import e2e10_certify as CE
    import objective_lin as OL
    import e2e_objective2 as O2
    import mesh_drc as MD
    C7 = CE.C7
    d = os.path.join(R, 'runs_anh', run)
    sc = json.load(open(os.path.join(d, f'scalars_it{it}.json')))
    a2, T, tau, z = float(sc['a2']), float(sc['T']), float(sc.get('tau', 1.5e-6)), float(sc.get('z', 0.18))
    C7.AD.set_ion_height(z)
    phi, spec, pod = C7.EB.load_state(d, it)
    W = C7.G.CoPadWedge(pod, spec, h_pad=C7.GV.H)
    cl = C7.GC.close_gaps(W, pod)
    W.cap['OUT'], W.cap['IN'] = cl['cap_OUT'], cl['cap_IN']
    install()
    jm, info = C7.GV.build_variant(W, C7.SD.builder_res(104, 60), phi, cl['pod'], 'overhang')
    md = MD.mesh_drc(jm, cl, W)
    print(f"{run} it {it}: pit fill added {FILLED['um2']:.1f} um2 (4 quadrants); mesh DRC {md['verdict']}, missing {md['missing_metal_um2']:.0f} um2, "
          f"largest {[round(p[0]) for p in md['missing_largest'][:4]]}, N {jm.N}", flush=True)
    r = C7.EB.solve(jm, os.environ.get('E2E3_CERT_URL', C7.EB.URL_CPU), maps=True)
    npz = os.path.join(d, f'closed_it{it}_pitfix.npz')
    np.savez(npz, C=np.asarray(r['C'], float), Q=np.asarray(r['Q'], float), psiQ=r['psiQ'], areaQ=r['areaQ'], tris=r['tris'], N=jm.N, z_ion=z)
    g = O2.run_gate_config(d)
    for lab, f in (('pitted (certification mesh)', os.path.join(d, f'closed_it{it}.npz')), ('pit filled', npz)):
        zf = np.load(f)
        v, _, _ = OL.build3L(zf['C'], zf['Q'], CE.spec_env(g, a2, T, tau, 'k12', workers=1), want_grad=False)
        print(f"{run} it {it} {lab:28s}: r_lin {v['r_lin']:.4e} (pos {v['r_pos']:.2e} freq {v['r_freq']:.2e} SE {v['r_se']:.2e}) C22 {v.get('C22', float('nan')):.4f}",
              flush=True)


if __name__ == '__main__':
    main()
