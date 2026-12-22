"""strip_rows.py (2026-11-06) -- keep the RF pad strip of the BEM tower from folding, and never let a loop freeze its geometry silently.
E2E23B (12K rerun, 11/06): the blade builder's pad strip (co_geom.BladeBuilder.tris: foot -> foot + POD_R = 10 um at z = Z_PAD, offset
along the discrete foot normals) folds where the foot outline turns concave faster than the 10-um offset allows.  The drc40 foot rows
grow the front-foot ball (3.5 -> 8.8 um) and sharpen the neck behind it (concave radius 9.4 -> 2.7 um, it 1-17): pad triangles invert
from it 14 (certification builder, 104 x 60) / it 15 (loop builder, 80 x 40).  At it 18 an inverted triangle came within 50 nm of its
neighbour, ring_clean.guard raised on every candidate (RF step x1 with DC x1 / x0.5 / x0), and the e2e5 ladder fell back to (0, 0):
the geometry stayed at it 17 while the scalars kept moving (it 18-41).  The designs of record are clean (E2E22S3 / E2E22SR2 it 259,
E2E23 it 140, E2E23R it 197: no inverted pad triangle on either builder; smallest 0.25 um2).
  rows (RF step, g + J . dphi >= 0): signed area A_k of every pad triangle with A_k < A_BAND on the loop builder AND the certification
     builder, g_k = max(A_k - A_MIN, -STEP_RF |J_k|), J_k = dA_k/dphi (autograd through the builder).  The rows40 step wrapper scales
     the extra rows to unit |J| (g / |J| is then a knot distance, forcing <= STEP_RF per iteration).
  post-step check (RFStepper.step, outermost): smallest pad-triangle area after the step on both builders; below A_SAFE the step is
     halved (<= N_HALF times), else the RF step is zero (logged; the DC step goes on).
  mesh check (AD.build_jm, outermost): an inverted STRIP panel in the loop mesh raises (as ring_clean.guard).
  rebuild ladder (AD.Campaign.rebuild): when the candidate with the full RF step and NO DC step fails, the RF step is retried at
     x0.5 and x0.25 (phi_new is updated in place, so the driver keeps the geometry it meshed); a request to rebuild the unchanged
     state after a failure (the e2e5 (0, 0) fallback) stops the run (SystemExit 5) instead of freezing the geometry.
Metrics: strip_rows, strip_forcing, strip_amin_loop_um2, strip_amin_cert_um2, strip_halvings."""
import numpy as np

A_MIN = 0.3e-6           # mm2 (0.3 um2): rows keep every pad triangle at least this large
A_BAND = 2.5e-6          # mm2: rows on the triangles below this (median 7-10 um2; one RF step moves an area by <= ~2 um2)
A_SAFE = 0.1e-6          # mm2: post-step check threshold
STEP_RF = 0.3e-3         # mm: forcing cap (as rows40.STEP_RF)
N_HALF = 5
RF_RETRY = (0.5, 0.25)
KEYS = ('strip_rows', 'strip_forcing', 'strip_amin_loop_um2', 'strip_amin_cert_um2', 'strip_halvings')
INFO = {}


def _builders(bld):
    from surrogate3d import seed as SD
    fine = SD.builder_fine()
    return [('loop', bld), ('cert', fine)] if fine is not bld else [('loop', bld)]


def pad_areas_t(bld, phi_t):
    """signed layout-plane areas (torch, mm2) of the builder's pad-strip triangles; positive = the orientation of the majority."""
    T = bld.tris(phi_t)[bld.n_blade + bld.n_cap:]
    e1, e2 = T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2]
    a = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    s = 1.0 if float(a.detach().median()) >= 0 else -1.0
    return a * s


def amin(bld, phi):
    import torch
    with torch.no_grad():
        return float(pad_areas_t(bld, torch.as_tensor(np.asarray(phi, float), dtype=torch.float64)).min())


def strip_rows(bld, phi):
    """(g, J, info) of the pad-strip rows on the loop and certification builders."""
    import torch
    phi = np.asarray(phi, float)
    gs, Js, info = [], [], dict(strip_rows=0, strip_forcing=0)
    for nm, b in _builders(bld):
        t = torch.as_tensor(phi, dtype=torch.float64).clone().requires_grad_(True)
        a = pad_areas_t(b, t)
        an = a.detach().numpy()
        info[f'strip_amin_{nm}_um2'] = float(an.min() * 1e6)
        for k in np.nonzero(an < A_BAND)[0]:
            g, = torch.autograd.grad(a[int(k)], t, retain_graph=True)
            g = g.numpy().ravel()
            nj = float(np.linalg.norm(g))
            if not np.all(np.isfinite(g)) or nj < 1e-14:
                continue
            gs.append(max(float(an[k]) - A_MIN, -STEP_RF * nj))
            Js.append(g)
    info['strip_rows'] = len(gs)
    info['strip_forcing'] = int(sum(x < 0 for x in gs))
    if not gs:
        return np.zeros(0), np.zeros((0, phi.size)), info
    return np.array(gs), np.vstack(Js), info


def check_jm(jm):
    """RuntimeError if the loop mesh has an inverted STRIP panel (normal z against the majority of the strip)."""
    tag = getattr(jm, 'tag', None)
    if tag is None:
        return 0
    T = np.asarray(jm.tris, float).reshape(-1, 3, 3)
    idx = np.nonzero(np.asarray(tag).astype(str) == 'STRIP')[0]
    idx = idx[idx < len(T)]
    if not len(idx):
        return 0
    P = T[idx]
    nz = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0])
    s = np.sign(np.median(nz))
    bad = np.nonzero(nz * s <= 0)[0]
    if len(bad):
        at = [tuple(np.round(P[i].mean(0) * 1e3, 2)) for i in bad[:4]]
        raise RuntimeError(f'strip_rows.check_jm: {len(bad)} inverted pad-strip panel(s) in the loop mesh, at um {at}')
    return 0


def install(D7, AD, log=print):
    """call innermost (after rows40.install and ring_clean.install_guard): rows, post-step check, mesh check, rebuild ladder."""
    C = D7.E2E7Campaign
    if getattr(C.floor_rows_phi, '_strip', False):
        return
    frp0, row0 = C.floor_rows_phi, C.row_from

    def floor_rows_phi(self, v, gphi):
        BLD['bld'] = self.bld
        ge, Je = frp0(self, v, gphi)
        try:
            gr, Jr, info = strip_rows(self.bld, self.phi)
        except Exception as ex:
            self._log(f'    [strip] rows failed: {str(ex)[:150]}')
            return ge, Je
        INFO.update(info)
        if len(gr):
            ge = np.asarray(ge, float)
            Je = np.asarray(Je, float).reshape(len(ge), -1)
            ge, Je = np.concatenate([ge, gr]), np.vstack([Je, Jr])
        self._log(f"    [strip] pad-strip area min {info.get('strip_amin_loop_um2', float('nan')):.2f} um2 (loop) / "
                  f"{info.get('strip_amin_cert_um2', float('nan')):.2f} um2 (cert); {info['strip_rows']} rows ({info['strip_forcing']} forcing; "
                  f"floor {A_MIN * 1e6:.1f} um2)")
        return ge, Je

    def row_from(self, it, mode, v, **kw):
        row = row0(self, it, mode, v, **kw)
        row.update({k: INFO.get(k, float('nan')) for k in KEYS})
        INFO['strip_halvings'] = 0
        return row

    import co_driver as CD
    st0 = CD.RFStepper.step
    BLD = {}

    def step(self_, phi, r, lr_scale=1.0, extra_rows=None):
        phi_new, rinfo = st0(self_, phi, r, lr_scale=lr_scale, extra_rows=extra_rows)
        if 'bld' not in BLD:
            return phi_new, rinfo
        phi = np.asarray(phi, float)
        d = np.asarray(phi_new, float) - phi
        blds = _builders(BLD['bld'])
        a = min(amin(b, phi + d) for _, b in blds)
        n = 0
        while a < A_SAFE and n < N_HALF and np.abs(d).max() > 0:
            d = 0.5 * d
            n += 1
            a = min(amin(b, phi + d) for _, b in blds)
        INFO['strip_halvings'] = n
        if a < A_SAFE:
            log(f'    [strip] RF step zeroed: pad-strip area {a * 1e6:.3f} um2 < {A_SAFE * 1e6:.2f} um2 after {n} halvings')
            rinfo = dict(rinfo, accepted=False, why=f'strip fold after {n} halvings')
            return phi.copy(), rinfo
        if n:
            log(f'    [strip] RF step halved x{n} (|dphi| {np.abs(d).max() * 1e3:.2f} um): pad-strip area min {a * 1e6:.2f} um2')
        return phi + d, rinfo
    CD.RFStepper.step = step

    bj0 = AD.build_jm

    def build_jm(*a, **kw):
        jm = bj0(*a, **kw)
        check_jm(jm)
        return jm
    AD.build_jm = build_jm

    rb0 = AD.Campaign.rebuild

    def rebuild(self, phi_new, spec_new, podium_prev):
        BLD['bld'] = self.bld
        same_phi = np.array_equal(np.asarray(phi_new, float), np.asarray(self.phi, float))
        if same_phi and spec_new is self.spec and getattr(self, '_strip_nfail', 0) > 0:
            self._log(f'    [strip] FREEZE: every candidate of this iteration failed to mesh and the driver asked for the unchanged geometry; '
                      f'stopping the run (fix and rerun; no silent freeze)')
            raise SystemExit(5)
        try:
            out = rb0(self, phi_new, spec_new, podium_prev)
            self._strip_nfail = 0
            return out
        except Exception as ex0:
            self._strip_nfail = getattr(self, '_strip_nfail', 0) + 1
            if same_phi or spec_new is not self.spec:
                raise
            d = np.asarray(phi_new, float) - np.asarray(self.phi, float)
            for s in RF_RETRY:
                ph = np.asarray(self.phi, float) + s * d
                try:
                    out = rb0(self, ph, spec_new, podium_prev)
                except Exception as ex:
                    self._log(f'    [strip] rebuild failed rf x{s} dc x0.0: {str(ex)[:140]}')
                    continue
                phi_new[...] = ph
                self._strip_nfail = 0
                self._log(f'    [strip] rebuild OK with the RF step x{s} (dc x0.0); phi updated in place')
                return out
            raise ex0
    AD.Campaign.rebuild = rebuild
    floor_rows_phi._strip = True
    C.floor_rows_phi, C.row_from = floor_rows_phi, row_from
    for k in KEYS:
        if k not in AD.KEYS:
            AD.KEYS.append(k)
    log(f'[strip] pad-strip rows ON (loop + certification builders: area >= {A_MIN * 1e6:.1f} um2 on triangles below {A_BAND * 1e6:.1f} um2, '
        f'forcing <= {STEP_RF * 1e3:.1f} um/it); post-step check {A_SAFE * 1e6:.2f} um2 (<= {N_HALF} halvings); inverted STRIP panels '
        f'rejected in the loop mesh; RF retries x{RF_RETRY}; FREEZE stops the run')
