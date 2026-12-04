"""One private copy of the dashboard's Python side per visitor.
It runs the very same code as the Colab notebook (dashboard_cell.py), with small stand-ins for the Colab-only parts."""
import json, shutil, sys, tempfile, threading, time, types, uuid
from pathlib import Path

HERE = Path(__file__).parent
_LOCK = threading.Lock()


def _num(o):
    return o.item() if hasattr(o, 'item') else str(o)


def _shims(reg, key):
    class HTML:
        def __init__(self, data): self.data = data
    ipy, ipd = types.ModuleType('IPython'), types.ModuleType('IPython.display')
    ipd.HTML = HTML; ipd.display = lambda o: None; ipd.JSON = lambda o: o; ipy.display = ipd
    gc, go, gu = types.ModuleType('google.colab'), types.ModuleType('google.colab.output'), types.ModuleType('google.colab.userdata')
    go.register_callback = lambda name, fn: reg.__setitem__(name, fn)
    def get(k):
        if k == 'GEMINI_API_KEY' and key: return key
        raise KeyError(k)
    gu.get = get; gc.output = go; gc.userdata = gu
    mods = {'IPython': ipy, 'IPython.display': ipd, 'google.colab': gc, 'google.colab.output': go, 'google.colab.userdata': gu}
    try:
        import google                                  # noqa: F401  (real package, if installed)
    except ImportError:
        g = types.ModuleType('google'); g.__path__ = []; mods['google'] = g
    return mods


class Session:
    def __init__(self, role, ns, reg):
        self.role, self.ns, self.reg = role, ns, reg
        self.page = ns['page']; self.page_id = uuid.uuid4().hex[:10]

    def call(self, name, payload):
        out = self.reg[name](payload)
        return json.loads(json.dumps(out, default=_num))


def build(role, sdir: Path, gemini_key=None, extra=None):
    reg = {}
    ns = {'__name__': 'inventory_cell', 'APP': str(sdir / 'forecast_v1'), 'ROLE_OVERRIDE': role, 'USER_NAME_OVERRIDE': 'Guest',
          'DB_PATH_OVERRIDE': str(sdir / 'dashboard.db'), 'PREVIEW_PATH': str(sdir / 'preview.html')}
    ns.update(extra or {})
    with _LOCK:                                         # the stand-in modules are swapped in only while the cell starts up
        shims = _shims(reg, gemini_key); saved = {k: sys.modules.get(k) for k in shims}; sys.modules.update(shims)
        try:
            for fname in ('engine_prelude.py', 'dashboard_cell.py'):
                exec(compile((HERE / fname).read_text(encoding='utf-8'), fname, 'exec'), ns)
        finally:
            for k, v in saved.items():
                if v is None: sys.modules.pop(k, None)
                else: sys.modules[k] = v
    return Session(role, ns, reg)


def session_dir(sid):
    return Path(tempfile.gettempdir()) / f'inv_{sid}'


def cleanup_old(hours=6):
    cut = time.time() - hours * 3600
    for d in Path(tempfile.gettempdir()).glob('inv_*'):
        try:
            if d.stat().st_mtime < cut: shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
