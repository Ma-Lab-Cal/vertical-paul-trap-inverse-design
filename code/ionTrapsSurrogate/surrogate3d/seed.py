"""seed.py -- the seed geometry (CAD blade + CAD pads) and its derived objects, cached."""
from __future__ import annotations

import os
import pickle

import numpy as np

from surrogate3d import paths as P
from surrogate3d.paths import G

_CACHE = os.path.join(P.DATA, 'seed_cache.pkl')
_state = {}


def builder():
    if 'bld' not in _state:
        zs, phi0 = G.load_rf_init()
        _state['zs'], _state['phi0'] = zs, phi0
        _state['bld'] = G.BladeBuilder(zs, phi0, n_u=P.N_U, n_v=P.N_V)
    return _state['bld']


def builder_fine():
    """certification-resolution blade builder (104 x 60)."""
    if 'bld_fine' not in _state:
        builder()
        _state['bld_fine'] = G.BladeBuilder(_state['zs'], _state['phi0'], n_u=104, n_v=60)
    return _state['bld_fine']


def builder_res(n_u, n_v):
    """blade builder at an arbitrary panel resolution (cached per (n_u, n_v))."""
    key = ('bld', int(n_u), int(n_v))
    if key not in _state:
        builder()
        _state[key] = G.BladeBuilder(_state['zs'], _state['phi0'], n_u=int(n_u), n_v=int(n_v))
    return _state[key]


def seed():
    """dict(zs, phi0, spec0, podium0) -- spec0 from co_geom.initial_spec (cached on disk)."""
    if 'spec0' in _state:
        return {k: _state[k] for k in ('zs', 'phi0', 'spec0', 'podium0')}
    builder()
    if os.path.exists(_CACHE):
        with open(_CACHE, 'rb') as f:
            d = pickle.load(f)
        _state['spec0'], _state['podium0'] = d['spec0'], d['podium0']
    else:
        _state['spec0'] = G.initial_spec()
        _state['podium0'] = G.podium_polygon(_state['bld'], _state['phi0'])
        os.makedirs(P.DATA, exist_ok=True)
        with open(_CACHE, 'wb') as f:
            pickle.dump(dict(spec0=_state['spec0'], podium0=_state['podium0']), f)
    return {k: _state[k] for k in ('zs', 'phi0', 'spec0', 'podium0')}


def wedge0():
    """CoPadWedge of the seed (podium0 as obstacle); ~seconds, cached in memory."""
    if 'W0' not in _state:
        s = seed()
        _state['W0'] = G.CoPadWedge(s['podium0'], s['spec0'], h_pad=P.H_PAD)
    return _state['W0']


def joint_mesh0():
    if 'jm0' not in _state:
        s = seed()
        _state['jm0'] = G.JointMesh(wedge0(), builder(), s['phi0'])
    return _state['jm0']
