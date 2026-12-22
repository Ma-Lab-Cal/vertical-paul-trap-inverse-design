"""setup_paths.py -- point the code at this checkout.

The files under code/ are the files that produced the published designs, copied with their folder layout from the authors'
workstation, where code/ was /home/openam/Desktop/Nate.  The code and its configuration files name some locations by that
absolute path.  This script replaces the prefix /home/openam/Desktop/Nate with the absolute path of code/ in this checkout,
in every .py, .sh and .json file under code/ and in the 'spec_path' entry of the campaign checkpoints (checkpoint.pkl).

    python3 setup_paths.py            relocate (run once after cloning, and again after moving the checkout)
    python3 setup_paths.py --check    list the files that still name another location; exit code 1 if any
    python3 setup_paths.py --restore  put the original prefix back (or use: git checkout -- code)

The current state is kept in code/.paths_state.json (not tracked)."""
import json
import os
import pickle
import sys

ORIG = '/home/openam/Desktop/Nate'
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, 'code')
STATE = os.path.join(CODE, '.paths_state.json')
TEXT = ('.py', '.sh', '.json')


def files():
    for d, ds, fs in os.walk(CODE):
        ds[:] = [x for x in ds if x not in ('__pycache__', '.git')]
        for f in fs:
            p = os.path.join(d, f)
            if os.path.islink(p) or f in ('MANIFEST_sources.json', '.paths_state.json'):   # the manifest keeps the workstation paths
                continue
            if f.endswith(TEXT) or f == 'checkpoint.pkl':
                yield p


def replace(old, new):
    """old -> new in every file; a file may also still hold the original prefix (normalised to ORIG first)."""
    n = 0
    for p in files():
        if p.endswith('.pkl'):
            with open(p, 'rb') as fh:
                c = pickle.load(fh)
            sp = c.get('spec_path') if isinstance(c, dict) else None
            sp2 = sp.replace(old, ORIG).replace(ORIG, new) if isinstance(sp, str) else sp
            if sp2 != sp:
                c['spec_path'] = sp2
                with open(p, 'wb') as fh:
                    pickle.dump(c, fh)
                n += 1
            continue
        with open(p, encoding='utf-8', errors='surrogateescape') as fh:
            s = fh.read()
        t = s.replace(old, ORIG).replace(ORIG, new)
        if t != s:
            with open(p, 'w', encoding='utf-8', errors='surrogateescape') as fh:
                fh.write(t)
            n += 1
    return n


def current():
    if os.path.exists(STATE):
        with open(STATE) as fh:
            return json.load(fh)['prefix']
    return ORIG


def main():
    cur = current()
    if '--check' in sys.argv:
        bad = []
        for p in files():
            if p.endswith('.pkl'):
                continue
            with open(p, encoding='utf-8', errors='surrogateescape') as fh:
                s = fh.read()
            if ORIG + '/' in s.replace(CODE, ''):
                bad.append(os.path.relpath(p, HERE))
        print(f'prefix {cur}; {len(bad)} file(s) still name {ORIG}' + (':' if bad else ''))
        for b in bad:
            print('  ', b)
        sys.exit(1 if bad else 0)
    target = ORIG if '--restore' in sys.argv else CODE
    n = replace(cur, target)                              # also normalises files that still hold the original prefix
    if target == ORIG:
        if os.path.exists(STATE):
            os.remove(STATE)
    else:
        with open(STATE, 'w') as fh:
            json.dump(dict(prefix=target), fh)
    print(f'{n} file(s): {cur} -> {target}')


if __name__ == '__main__':
    main()
