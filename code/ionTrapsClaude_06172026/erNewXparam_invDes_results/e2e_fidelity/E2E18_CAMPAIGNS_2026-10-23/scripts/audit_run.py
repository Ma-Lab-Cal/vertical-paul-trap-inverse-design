"""audit_run.py -- run a driver under an audit hook that records every local file it opens and every local module it imports
(the code / data bundle for the Modal image).  Usage: AUDIT_OUT=<json> python3 audit_run.py <driver.py> [args...]"""
import atexit, json, os, runpy, sys
ROOT = '/home/openam/Desktop/Nate/'
OUT = os.environ.get('AUDIT_OUT')
OPENED = set()


def hook(event, args):
    if event == 'open' and args and isinstance(args[0], str) and args[0].startswith(ROOT):
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else 'r'
        if 'r' in mode and '+' not in mode:
            OPENED.add(args[0])


def dump():
    if not OUT:
        return
    mods = sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None) and str(m.__file__).startswith(ROOT)})
    prev = json.load(open(OUT)) if os.path.exists(OUT) else dict(modules=[], opened=[])
    json.dump(dict(modules=sorted(set(prev['modules']) | set(mods)), opened=sorted(set(prev['opened']) | OPENED)), open(OUT, 'w'), indent=0)


if OUT:
    sys.addaudithook(hook)
    atexit.register(dump)
drv = sys.argv[1]
sys.argv = [drv] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(drv))
runpy.run_path(drv, run_name='__main__')
