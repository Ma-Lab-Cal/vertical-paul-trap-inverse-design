"""basis.py -- the reduced parameterisation: an orthonormal basis of displacement modes of the
seed for each block, made of (i) archive PCA modes (vector fields, from data3d/archive) and
(ii) engineered smooth normal-displacement modes, Gram-Schmidt'ed against (i).

Ambient spaces (flattened, mm):
  RF : v (780,)  = (phi - phi0).ravel()                       [13 x 30 x 2]
  DC : x (1041,) = [sd_out (544), sd_in (490), CB_W * a_cb (7)]  -- the signed-distance shape
       descriptor of geometry.DCFrame (a_cb scaled by CB_W so that one unit of a_cb counts like
       one mm of outline displacement over ~CB_W samples).  Smooth modes are scalar normal
       offset fields (to first order sd == offset).
Reduced coordinates z = M^T (x - x0) in an unweighted Euclidean metric; reconstruction x0 + M z.

Every mode carries a `scale` = z-units per mm of physical per-sample amplitude (PCA modes: the
archive rms of z itself, so amp x scale spans the archive; smooth modes: norm / per-sample rms of
the raw mode; CB modes: CB_W).  The sampler's boxes are amp[mm] x scale; the models standardise
z with the dataset statistics.
"""
from __future__ import annotations

import json
import os

import numpy as np
from numpy.polynomial import legendre

from surrogate3d import paths as P

CB_W = 6.0          # weight of the 7 CB parameters inside the DC ambient vector
ARCHIVE = os.path.join(P.DATA, 'archive', 'archive_geoms.npz')
BASIS_FILE = os.path.join(P.DATA, 'basis.npz')


# ------------------------------------------------------------------ smooth modes
def rf_smooth_modes(rf, Q=4, Pz=3, y_ref=0.010, n_tip=6, Pz_tip=2):
    """Smooth RF modes as vector fields (n_modes, 780):
    (a) normal modes cos(pi q j/(Nc-1)) x Legendre_p(z~), q = 0..Q, p = 0..Pz, TAPERED by the local
        half-width min(1, y0(j)/y_ref) so the slender tip flanks (half-width < 1 um at j = 1) are
        never thickened into self-intersection (the seed section is a 200-um teardrop, half-width
        0.8 um at j = 1 rising to 25 um at the back);
    (b) tip modes: x-translation of the first n_tip control points with a Gaussian envelope
        exp(-(j/2.5)^2) x Legendre_p(z~), p = 0..Pz_tip -- the standoff / wall direction."""
    Nz, Nc, _ = rf.shape
    j = np.arange(Nc)
    zt = 2 * (rf.zs - rf.zs[0]) / (rf.zs[-1] - rf.zs[0]) - 1
    y0 = np.abs(rf.phi0[:, :, 1])                                  # (Nz, Nc) half-widths (mm)
    taper = np.minimum(1.0, y0 / y_ref)
    taper[:, 0] = np.minimum(1.0, y0[:, 1] / y_ref)                # tip point: like its neighbour
    taper[:, -1] = np.minimum(1.0, y0[:, -2] / y_ref)
    # the foot (z = 0.030) carries the podium, whose 10-um trench eats the neighbouring IN pad:
    # damp the normal modes over the lowest ~60 um (0.3 at the foot -> 1 from z = 0.09)
    fz = 0.3 + 0.7 * np.clip((rf.zs - rf.zs[0]) / 0.06, 0.0, 1.0)
    taper = taper * fz[:, None]
    modes, names = [], []
    for p in range(Pz + 1):
        Lp = legendre.Legendre.basis(p)(zt)
        for q in range(Q + 1):
            f = np.outer(Lp, np.cos(np.pi * q * j / (Nc - 1))) * taper
            modes.append(rf.normal_mode(f).ravel())
            names.append(f'rf_L{p}_c{q}')
    env = np.exp(-(j / 2.5) ** 2) * (j < n_tip)
    for p in range(Pz_tip + 1):
        Lp = legendre.Legendre.basis(p)(zt)
        v = np.zeros((Nz, Nc, 2))
        v[:, :, 0] = -np.outer(Lp, env)                            # -x = toward the ion
        modes.append(v.ravel())
        names.append(f'rf_tip_L{p}')
    return np.array(modes), names


def dc_smooth_modes(dc, K=4, K_in=None):
    """Fourier normal-offset modes along each outline chart (tapered to zero at the pinned lead
    ends), + 3 centerbox modes (half-size, symmetric bulge, antisymmetric tilt) -> (n_modes, 1041)."""
    K_in = K if K_in is None else K_in
    modes, names = [], []
    nO, nI, ncb = dc.n['OUT'], dc.n['IN'], dc.n_cb
    ntot = nO + nI + ncb
    off = {'OUT': 0, 'IN': nO}
    for nm, KK in (('OUT', K), ('IN', K_in)):
        s = dc.samples[nm]['s'] / dc.o0[nm].L
        fs = [np.ones_like(s)]
        fn = ['c0']
        for k in range(1, KK + 1):
            fs += [np.cos(2 * np.pi * k * s), np.sin(2 * np.pi * k * s)]
            fn += [f'c{k}', f's{k}']
        for f, n_ in zip(fs, fn):
            m = np.zeros(ntot)
            m[off[nm]:off[nm] + len(s)] = f * dc.taper[nm]
            modes.append(m)
            names.append(f'dc_{nm}_{n_}')
    t = np.linspace(0, 1, ncb + 1)[:-1]              # 7 params: [corner, 6 interior knots]
    cb_shapes = {'size': np.r_[1.0, np.zeros(ncb - 1)],
                 'bulge': np.r_[0.0, np.sin(np.pi * t[1:])],
                 'tilt': np.r_[0.0, np.sin(2 * np.pi * t[1:])]}
    for n_, a in cb_shapes.items():
        m = np.zeros(ntot)
        m[-ncb:] = CB_W * a / (np.linalg.norm(a) + 1e-30)
        modes.append(m)
        names.append(f'dc_CB_{n_}')
    return np.array(modes), names


# ------------------------------------------------------------------ assembly
def _orthonormalize(base, extra, tol=1e-6):
    """Rows of `extra` Gram-Schmidt'ed against rows of `base` and each other; returns (Q, keep)."""
    Qs = [b / np.linalg.norm(b) for b in base]
    keep = []
    for i, e in enumerate(extra):
        v = e.copy()
        for q in Qs:
            v -= (v @ q) * q
        for q in Qs:                      # second pass for numerical safety
            v -= (v @ q) * q
        nv = np.linalg.norm(v)
        if nv > tol * (np.linalg.norm(e) + 1e-30):
            Qs.append(v / nv)
            keep.append(i)
    return np.array(Qs), keep


def dc_ambient(sd_out, sd_in, a_cb):
    return np.concatenate([np.asarray(sd_out).ravel(), np.asarray(sd_in).ravel(), CB_W * np.asarray(a_cb).ravel()])


def dc_split(x, dc):
    nO, nI = dc.n['OUT'], dc.n['IN']
    return x[:nO], x[nO:nO + nI], x[nO + nI:] / CB_W


ARCHIVE_SD = os.path.join(P.DATA, 'archive', 'archive_sd.npz')


def archive_dc_descriptors(dc, archive=ARCHIVE, cache=ARCHIVE_SD):
    """(n, 1041) descriptor of every archive iterate (cached)."""
    if os.path.exists(cache):
        return np.load(cache)['X']
    from shapely.geometry import Polygon
    from surrogate3d.geometry import sd_field
    A = np.load(archive, allow_pickle=True)
    X = []
    for qo, qi, cb in zip(A['Q_OUT'], A['Q_IN'], A['cb_top']):
        X.append(dc_ambient(sd_field(dc.samples['OUT']['xy'], Polygon(qo).buffer(0)),
                            sd_field(dc.samples['IN']['xy'], Polygon(qi).buffer(0)), dc.a_cb_of(np.asarray(cb, float))))
    X = np.array(X)
    np.savez(cache, X=X, run=A['run'], it=A['it'])
    return X


class Basis:
    """M_rf (780, d_rf), M_dc (2075, d_dc), orthonormal columns; names; scales (mm rms per unit z)."""

    def __init__(self, M_rf, M_dc, names_rf, names_dc, scale_rf, scale_dc, meta=None):
        self.M_rf, self.M_dc = np.asarray(M_rf), np.asarray(M_dc)
        self.names_rf, self.names_dc = list(names_rf), list(names_dc)
        self.scale_rf, self.scale_dc = np.asarray(scale_rf, float), np.asarray(scale_dc, float)
        self.meta = meta or {}
        self.d_rf, self.d_dc = self.M_rf.shape[1], self.M_dc.shape[1]

    # -- projections (reduced coords z in mm-rms units of each mode)
    def z_rf(self, v):
        return self.M_rf.T @ np.asarray(v, float).ravel()

    def z_dc(self, x):
        return self.M_dc.T @ np.asarray(x, float).ravel()

    def v_rf(self, z):
        return self.M_rf @ np.asarray(z, float)

    def x_dc(self, z):
        return self.M_dc @ np.asarray(z, float)

    def residual_rf(self, v):
        v = np.asarray(v, float).ravel()
        return v - self.v_rf(self.z_rf(v))

    def residual_dc(self, x):
        x = np.asarray(x, float).ravel()
        return x - self.x_dc(self.z_dc(x))

    def save(self, path=BASIS_FILE):
        np.savez(path, M_rf=self.M_rf, M_dc=self.M_dc, names_rf=np.array(self.names_rf), names_dc=np.array(self.names_dc),
                 scale_rf=self.scale_rf, scale_dc=self.scale_dc, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path=BASIS_FILE):
        z = np.load(path, allow_pickle=False)
        return cls(z['M_rf'], z['M_dc'], [str(s) for s in z['names_rf']], [str(s) for s in z['names_dc']],
                   z['scale_rf'], z['scale_dc'], json.loads(str(z['meta'])))


def build_basis(builder, n_pca_rf=8, n_pca_dc=8, Q=4, Pz=3, K=4, K_in=4, archive=ARCHIVE):
    """Archive PCA (vector modes, no mean removal) + smooth modes, orthonormalised.  Scales: PCA
    modes get the rms archive amplitude; smooth modes get the mm-rms of a unit coefficient (1)."""
    rf, dc = builder.rf, builder.dc
    if archive is not None and os.path.exists(archive):
        A = np.load(archive, allow_pickle=True)
        V = (A['phi'] - A['phi0'][None]).reshape(len(A['phi']), -1)                     # (n, 780)
        X = archive_dc_descriptors(dc, archive)                                          # (n, 1041)
    else:
        V, X, n_pca_rf, n_pca_dc = np.zeros((1, 780)), np.zeros((1, dc.n['OUT'] + dc.n['IN'] + dc.n_cb)), 0, 0
    out = {}
    for tag, D, n_pca, smooth in (('rf', V, n_pca_rf, rf_smooth_modes(rf, Q, Pz)),
                                  ('dc', X, n_pca_dc, dc_smooth_modes(dc, K, K_in))):
        n_pts = D.shape[1] / 2 if tag == 'rf' else D.shape[1]
        sm, sm_names = smooth
        if n_pca > 0:
            U, sv, Vt = np.linalg.svd(D, full_matrices=False)
            pca = Vt[:n_pca]                                                         # (n_pca, dim), unit rows
            amp = D @ pca.T                                                          # (n, n_pca) archive coords
            energy = (np.cumsum(sv ** 2) / np.sum(sv ** 2))[:n_pca]
            scale = list(np.sqrt((amp ** 2).mean(0)))                                # archive rms of z (z-units)
            sign = np.sign(amp.mean(0)).tolist()                                     # side of the seed the archive is on
        else:
            pca, sv, energy, scale = np.zeros((0, D.shape[1])), np.zeros(0), np.zeros(0), []
        M, keep = _orthonormalize(pca, sm)
        names = [f'{tag}_pca{i}' for i in range(n_pca)] + [sm_names[i] for i in keep]
        for i in keep:                                                       # z-units per mm of per-sample rms
            raw = sm[i]
            if sm_names[i].startswith('dc_CB'):
                scale.append(CB_W)
            else:
                nz = raw[np.abs(raw) > 1e-12]
                scale.append(np.linalg.norm(raw) / np.sqrt((nz ** 2).mean()))
        resid = np.linalg.norm(D - (D @ M.T) @ M, axis=1) / np.sqrt(n_pts)
        out[tag] = dict(M=M.T, names=names, scale=np.array(scale), svals=sv, energy=energy,
                        archive_resid_rms_um=resid * 1e3, sign=(sign if n_pca > 0 else []))
    meta = dict(n_pca_rf=n_pca_rf, n_pca_dc=n_pca_dc, Q=Q, Pz=Pz, K=K, K_in=K_in,
                rf_pca_sign=out['rf']['sign'] + [0] * (len(out['rf']['names']) - n_pca_rf),
                dc_pca_sign=out['dc']['sign'] + [0] * (len(out['dc']['names']) - n_pca_dc),
                rf_energy=out['rf']['energy'].tolist(), dc_energy=out['dc']['energy'].tolist(),
                rf_archive_resid_um_max=float(out['rf']['archive_resid_rms_um'].max()),
                dc_archive_resid_um_max=float(out['dc']['archive_resid_rms_um'].max()))
    return Basis(out['rf']['M'], out['dc']['M'], out['rf']['names'], out['dc']['names'],
                 out['rf']['scale'], out['dc']['scale'], meta), out
