"""e2e23s_certify.py (2026-11-06) -- e2e23_certify.py (E2E22 certification under the E2E23 closure convention, drc40/cert40.py) with
drc40/ring_clean.py in the certification path, as in the loop (e2e23s / e2e23g drivers): degenerate interior rings (area < 1 um2 or mean
width < 0.1 um) and parts < 0.01 um2 dropped from the flush pedestal / fill / ground, the junction-narrowed tops and the printable closure
handed to the fine mesher (ground_variants.build_variant: W.cap, the pedestal and junction16.LAST cleaned consistently, one cleaned object
per input so build_variant's own identity test still finds the narrowed ground), and the fine mesh checked for coincident opposite panels
before the BEM solve (RuntimeError instead of a near-singular solve; E2E22S it 210 on the loop mesh: Q11 x6 from one such pair).
Usage (cwd ionTrapsSurrogate): as e2e23_certify.py, e.g.  python3 e2e23s_certify.py E2E22S3 259 --env k12 --others rt --a2T-global --out <dir>"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'drc40'))
import cert40                                                             # noqa: E402

LG = lambda m: print(m, flush=True)


def install():
    """cert40 + ring_clean in this process (idempotent)."""
    if getattr(install, 'done', False):
        return
    install.done = True
    cert40.install()
    import ring_clean as RC                                                   # noqa: E402
    import ground_variants as GV                                              # noqa: E402
    import junction16 as JN                                                   # noqa: E402
    import e2e3_bem as EB                                                     # noqa: E402

    lg = LG
    RC.install(GV, JN, log=lg)
    _bv0 = GV.build_variant

    def build_variant(W, res, phi, pod, *a, **kw):
        memo = {}

        def cl(g):
            if id(g) not in memo:
                memo[id(g)] = RC.clean(g)
            return memo[id(g)]
        s0 = dict(RC.STATS)
        for k in ('OUT', 'IN'):
            if k in W.cap:
                W.cap[k] = cl(W.cap[k])
        pod = cl(pod)
        for k in list(JN.LAST):
            JN.LAST[k] = cl(JN.LAST[k])
        jm, info = _bv0(W, res, phi, pod, *a, **kw)
        lg(f"[ring_clean] fine mesh: {RC.STATS['rings'] - s0['rings']} degenerate ring(s), {RC.STATS['parts'] - s0['parts']} zero-area part(s) "
           f"dropped before build_variant (longest so far {RC.STATS['longest_um']:.3f} um)")
        return jm, info

    GV.build_variant = build_variant
    _solve0 = EB.solve

    def solve(jm, *a, **kw):
        RC.guard(jm)
        lg(f'[ring_clean] fine mesh N {jm.N}: no coincident opposite panels')
        return _solve0(jm, *a, **kw)

    EB.solve = solve


if __name__ == '__main__':
    install()
    runpy.run_path(os.path.join(HERE, 'e2e22_certify.py'), run_name='__main__')
