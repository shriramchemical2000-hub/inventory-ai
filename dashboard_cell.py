# ===== Step 3a (v2): glass dashboard + Overview + Forecast Explorer (your real data) =====
# Needs the variables from steps 1 and 2 (cat, F, H120, cov, bt, dbt, cal_days, manifest and the engine functions).
import json
from IPython.display import display, HTML

ROLE = 'Admin'        # Viewer, Planner, Approver or Admin. Set here: the browser cannot change it.
USER_NAME = 'Ram'     # shown in the greeting
ROLE = globals().get('ROLE_OVERRIDE', ROLE); USER_NAME = globals().get('USER_NAME_OVERRIDE', USER_NAME)    # lets the Streamlit app set these
LEAD, RHO = 7, 0.10   # lead time in days, and the accepted chance of running out
HEIGHT = 950          # height of the dashboard window in pixels

def _num(o):
    return o.item() if hasattr(o, 'item') else str(o)

def _f(x, nd=2):
    x = float(x)
    return 0.0 if x != x else round(x, nd)      # NaN becomes 0

RHOS = [0.20, 0.10, 0.05, 0.02]     # accepted chances of running out

def precompute_risk():
    # For every item: chance of running out, order-up-to level and reorder quantity,
    # for lead times 1 to 14 days and each accepted chance. Same method as the engine in step 2, done in bulk.
    n = len(cat); pos = ONH + ONO; cum = np.cumsum(F, axis=1)
    ch = np.zeros((n, 14)); lv = np.zeros((n, 14, 4)); rq = np.zeros((n, 14, 4), dtype=int)
    for L in range(1, 15):
        P = cum[:, L - 1]; edges, arrs = ERR[L]; b = np.digitize(P, edges)
        for k in range(len(arrs)):
            m = b == k
            if not m.any(): continue
            e = arrs[k]
            ch[m, L - 1] = 1 - np.searchsorted(e, pos[m] - P[m], side='right') / len(e)
            for j, r in enumerate(RHOS):
                lv[m, L - 1, j] = np.ceil(P[m] + max(np.quantile(e, 1 - r), 0))
        for j in range(4):
            gap = np.maximum(lv[:, L - 1, j] - pos, 0)
            rq[:, L - 1, j] = np.where(gap == 0, 0, np.ceil(np.maximum(gap, MOQ) / PACK) * PACK)
    return ch, lv, rq

# ---------- The back office: roles, saved changes, audit log ----------
import sqlite3, uuid, datetime, os, hashlib
from google.colab import output
from IPython.display import JSON

ROLES = {'Viewer': [], 'Planner': ['propose'], 'Approver': ['propose', 'confirm', 'job', 'audit'],
         'Admin': ['propose', 'confirm', 'job', 'audit', 'dataset', 'roles', 'stock']}
PN = {'propose': 'Propose changes', 'confirm': 'Confirm planned levels', 'job': 'Confirm heavy jobs', 'audit': 'See audit records',
      'dataset': 'Confirm dataset activation', 'roles': 'Confirm role changes', 'stock': 'Update stock numbers'}
assert ROLE in ROLES, 'ROLE must be Viewer, Planner, Approver or Admin'
PERMS = ROLES[ROLE]
DB_PATH = '/content/drive/MyDrive/demand_forecasting_capstone/app_data/dashboard.db'   # if Drive gives errors, use '/content/dashboard.db'
DB_PATH = globals().get('DB_PATH_OVERRIDE', DB_PATH)
NOTIF_DAYS, TASK_DAYS = 7, 90
STOCK_STALE_DAYS, DATASET_STALE_DAYS, PROPOSAL_STALE_DAYS = 7, 30, 7     # how old things may get before they are flagged as out of date
DATASET_STALE_DAYS = globals().get('DATASET_STALE_DAYS_OVERRIDE', DATASET_STALE_DAYS)
try:
    from google.colab import userdata
    GEMINI_OK = bool(userdata.get('GEMINI_API_KEY'))      # only checks that it exists; the key is never sent to the page
except Exception:
    GEMINI_OK = False

# ---------- Which dataset is active? (one pointer, changed only by a confirmed activation) ----------
def load_dataset(folder):
    # Reads one forecast folder, the same way steps 1 and 2 do.
    m = json.load(open(f'{folder}/manifest.json')); c = pd.read_csv(f'{folder}/catalog.csv')
    z = dict(np.load(f'{folder}/calibration.npz'))
    try: d = pd.read_csv(f'{folder}/daily_range_backtest.csv')
    except FileNotFoundError: d = None
    return dict(manifest=m, cat=c, cov=pd.read_csv(f'{folder}/coverage.csv', index_col=0), bt=pd.read_csv(f'{folder}/probability_backtest.csv'),
                cal_days=pd.read_csv(f'{folder}/forecast_calendar.csv'), F=np.load(f'{folder}/forecast_28d.npy'), H120=np.load(f'{folder}/history_120d.npy'), CAL=z, dbt=d,
                ERR={L: (z[f'L{L}_edges'], [z[f'L{L}_bin{i}'] for i in range(5)]) for L in range(1, 15)}, D_EDGES=z['daily_edges'], D_ERR=[z[f'daily_bin{i}'] for i in range(5)],
                ONH=c.on_hand.to_numpy(), ONO=c.on_order_qty.to_numpy(), MOQ=c.min_order_qty.to_numpy(), PACK=c.pack_size.to_numpy())

APP_ACTIVE = APP                      # the folder steps 1 and 2 loaded
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
with sqlite3.connect(DB_PATH) as _c0:
    _c0.execute('CREATE TABLE IF NOT EXISTS active_dataset(id INTEGER PRIMARY KEY CHECK(id=1), folder TEXT, version TEXT, ts TEXT, by_role TEXT)')
    _row = _c0.execute('SELECT folder, version FROM active_dataset WHERE id=1').fetchone()
    if _row is None:
        _c0.execute('INSERT INTO active_dataset VALUES(1,?,?,?,?)', (APP, manifest['version'], datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'setup'))
    elif os.path.normpath(_row[0]) != os.path.normpath(APP):
        if os.path.isfile(os.path.join(_row[0], 'manifest.json')):
            globals().update(load_dataset(_row[0])); APP_ACTIVE = _row[0]
            print(f"Loaded the active dataset {manifest['version']} from {_row[0]}")
        else:
            print('Warning: the active dataset folder was not found, so the one loaded by steps 1 and 2 is used.')

ONH = np.array(ONH, dtype=float); ONO = np.array(ONO, dtype=float)     # writable copies of the stock numbers
IDX = {str(s_).replace('_evaluation', ''): i for i, s_ in enumerate(cat.series_id)}
IDS = list(IDX)
REAL = set()                                                           # items whose stock an Admin has entered
_now = lambda: datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def _db():
    c = sqlite3.connect(DB_PATH); c.row_factory = sqlite3.Row; return c

with _db() as _c:
    _c.executescript("""
    CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, who_role TEXT, started_by TEXT, kind TEXT, item TEXT, what TEXT, before TEXT, after TEXT, dataset TEXT, request_id TEXT);
    CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit records cannot be changed'); END;
    CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit records cannot be deleted'); END;
    CREATE TABLE IF NOT EXISTS proposals(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, label TEXT, data TEXT, started_by TEXT, proposer_role TEXT, state TEXT, decided_ts TEXT, decided_role TEXT);
    CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, label TEXT, state TEXT, finished TEXT, result TEXT, started_by TEXT, request_id TEXT);
    CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, text TEXT, roles TEXT, dismissed INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS stock(item TEXT PRIMARY KEY, on_hand REAL, on_order REAL, ts TEXT, entered_by TEXT);
    CREATE TABLE IF NOT EXISTS planned(item TEXT PRIMARY KEY, level REAL, lead INTEGER, rho REAL, ts TEXT);
    CREATE TABLE IF NOT EXISTS exports(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, path TEXT, calc_rev INTEGER, dataset TEXT);""")
    for _r in _c.execute('SELECT item, on_hand, on_order FROM stock'):        # bring back stock entered in earlier sessions
        if _r['item'] in IDX:
            ONH[IDX[_r['item']]] = _r['on_hand']; ONO[IDX[_r['item']]] = _r['on_order']; REAL.add(IDX[_r['item']])

def _need(p):
    if p not in PERMS: raise PermissionError(f'Your role ({ROLE}) cannot do this.')

def _audit(c, kind, item, what, before, after, by, req):
    c.execute('INSERT INTO audit(ts,who_role,started_by,kind,item,what,before,after,dataset,request_id) VALUES(?,?,?,?,?,?,?,?,?,?)',
              (_now(), ROLE, by, kind, item, what, str(before), str(after), manifest['version'], req))

def _note(c, text, roles):
    c.execute('INSERT INTO notifications(ts,text,roles) VALUES(?,?,?)', (_now(), text, ','.join(roles)))

_MG = {}
def _marg(L, k, j):
    if (L, k, j) not in _MG: _MG[(L, k, j)] = max(float(np.quantile(ERR[L][1][k], 1 - RHOS[j])), 0.0)
    return _MG[(L, k, j)]

def risk_row(i):
    # Recomputes one item's chances, levels and reorder quantities (same method as the engine).
    pos = ONH[i] + ONO[i]; ch, lv, q = [], [], []
    for L in range(1, 15):
        P = float(F[i, :L].sum()); edges, arrs = ERR[L]; k = int(np.digitize(P, edges)); e = arrs[k]
        ch.append(round(float(1 - np.searchsorted(e, pos - P, side='right') / len(e)), 4))
        for j in range(4):
            level = float(np.ceil(P + _marg(L, k, j))); gap = max(level - pos, 0)
            lv.append(int(level)); q.append(0 if gap == 0 else int(np.ceil(max(gap, MOQ[i]) / PACK[i]) * PACK[i]))
    return dict(c=ch, lv=lv, q=q)

def get_state():
    with _db() as c:
        rows = lambda sql, a=(): [dict(r) for r in c.execute(sql, a)]
        notes = [n for n in rows("SELECT * FROM notifications WHERE dismissed=0 AND ts > datetime('now','localtime',?) ORDER BY id DESC LIMIT 60", (f'-{NOTIF_DAYS} days',)) if ROLE in n['roles'].split(',')]
        return dict(props=[_with_status(r) for r in rows('SELECT * FROM proposals ORDER BY id DESC LIMIT 60')],
                    tasks=rows("SELECT * FROM tasks WHERE ts > datetime('now','localtime',?) ORDER BY id DESC LIMIT 50", (f'-{TASK_DAYS} days',)),
                    notes=notes, audit=rows('SELECT * FROM audit ORDER BY id DESC LIMIT 300') if 'audit' in PERMS else None,
                    planned={r['item']: dict(level=r['level'], lead=r['lead'], rho=r['rho']) for r in c.execute('SELECT * FROM planned')},
                    real=[IDS[i] for i in sorted(REAL)],
                    active=_active_info(c), candidates=scan_candidates(), calc_rev=_calc_rev(c), fresh=_freshness(c),
                    stock_age={r['item']: _days_since(r['ts']) for r in c.execute('SELECT item, ts FROM stock')}, thresholds=dict(stock=STOCK_STALE_DAYS, dataset=DATASET_STALE_DAYS, proposal=PROPOSAL_STALE_DAYS))

JOBS = {'recalc': 'Recalculate risk numbers for all items', 'export': 'Export the dashboard page to Drive'}

def _h_state(q): return {}

def _h_propose_level(q):
    _need('propose'); _loaded_ok(); by = 'assistant' if q.get('by') == 'assistant' else 'person'; k, L, j = int(q['k']), int(q['L']), int(q['j'])
    if not (0 <= k < len(cat) and 1 <= L <= 14 and 0 <= j < 4): raise ValueError('Invalid request.')
    level = risk_row(k)['lv'][(L - 1) * 4 + j]
    label = f'Set planned level {level} for {IDS[k]} (lead time {L} days, {round(RHOS[j] * 100)}% target)'
    with _db() as c:
        c.execute('INSERT INTO proposals(ts,kind,label,data,started_by,proposer_role,state) VALUES(?,?,?,?,?,?,?)',
                  (_now(), 'level', label, json.dumps(dict(item=IDS[k], level=level, lead=L, rho=RHOS[j])), by, ROLE, 'waiting'))
        _note(c, 'Proposal waiting for confirmation: ' + label, [r for r, p in ROLES.items() if 'confirm' in p])
    return {'ok': 'Proposal created. Confirm it on Tasks & Notifications.'}

def _h_propose_job(q):
    _need('propose'); _loaded_ok(); by = 'assistant' if q.get('by') == 'assistant' else 'person'; key = q['job']
    if key not in JOBS: raise ValueError('Unknown job.')
    with _db() as c:
        c.execute('INSERT INTO proposals(ts,kind,label,data,started_by,proposer_role,state) VALUES(?,?,?,?,?,?,?)',
                  (_now(), 'job', JOBS[key], json.dumps(dict(job=key)), by, ROLE, 'waiting'))
        _note(c, 'Job waiting for confirmation: ' + JOBS[key], [r for r, p in ROLES.items() if 'job' in p])
    return {'ok': 'Job proposed. Confirm it on Tasks & Notifications.'}

def _h_decide(q):
    pid, ok = int(q['id']), bool(q['ok']); out = {}
    if not {'confirm', 'job', 'dataset'} & set(PERMS): raise PermissionError(f'Your role ({ROLE}) cannot do this.')
    with _db() as c:
        p = c.execute('SELECT * FROM proposals WHERE id=?', (pid,)).fetchone()
        if not p or p['state'] != 'waiting': raise ValueError('That proposal is no longer waiting.')
        _need({'level': 'confirm', 'job': 'job', 'dataset': 'dataset'}[p['kind']] if ok else 'confirm')
        if ok: _loaded_ok()
        if ok and p['kind'] == 'dataset':
            res = run_checks(json.loads(p['data'])['name'])
            if not all(r['ok'] for r in res):
                c.execute("UPDATE proposals SET state='rejected', decided_ts=?, decided_role=? WHERE id=?", (_now(), ROLE, pid))
                _note(c, 'Dataset not activated, it failed its checks at confirmation: ' + '; '.join(r['name'] for r in res if not r['ok']), list(ROLES))
                return {'error': 'The dataset failed its checks when you confirmed, so it was rejected. The current dataset stays active.'}
        c.execute('UPDATE proposals SET state=?, decided_ts=?, decided_role=? WHERE id=?', ('confirmed' if ok else 'rejected', _now(), ROLE, pid))
        if not ok:
            _note(c, 'Proposal rejected: ' + p['label'], list(ROLES)); return {'ok': 'Proposal rejected.'}
        d = json.loads(p['data']); req = uuid.uuid4().hex[:8]
        if p['kind'] == 'dataset':
            _activate(c, d, req, p); return {'ok': f"Dataset {d['version']} is now active. Run the dashboard cell again to load it."}
        if p['kind'] == 'level':
            old = c.execute('SELECT level FROM planned WHERE item=?', (d['item'],)).fetchone()
            c.execute('INSERT OR REPLACE INTO planned VALUES(?,?,?,?,?)', (d['item'], d['level'], d['lead'], d['rho'], _now()))
            _audit(c, 'Planned level', d['item'], p['label'], old['level'] if old else 'none', d['level'], p['started_by'], req)
            _note(c, 'Planned level recorded: ' + p['label'], list(ROLES))
            return {'ok': 'Planned level recorded. No order was placed.'}
        try:
            if d['job'] == 'recalc':
                RISKA[:] = list(precompute_risk()); out['items'] = {k: risk_row(k) for k in range(len(cat))}; res = f'{len(cat)} items recalculated'
            else:
                path = export_page(); c.execute('INSERT INTO exports(ts,path,calc_rev,dataset) VALUES(?,?,?,?)', (_now(), path, _calc_rev(c), manifest['version'])); res = 'saved to ' + path
            state = 'done'
        except Exception as e:
            res, state = f'{type(e).__name__}: {e}', 'failed'
        c.execute('INSERT INTO tasks(ts,label,state,finished,result,started_by,request_id) VALUES(?,?,?,?,?,?,?)', (_now(), p['label'], state, _now(), res, p['started_by'], req))
        _audit(c, 'Job', '', p['label'], 'confirmed', f'{state}: {res}', p['started_by'], req)
        _note(c, f"Job {state}: {p['label']}", list(ROLES))
        out['ok'] = f'Job {state}: {res}'
    return out

def _h_stock_update(q):
    _need('stock'); _loaded_ok(); by = 'assistant' if q.get('by') == 'assistant' else 'person'; changes = []; req = uuid.uuid4().hex[:8]
    if not q.get('rows'): raise ValueError('Nothing to update.')
    with _db() as c:
        for r in q['rows']:
            i = IDX.get(str(r['id']))
            if i is None: raise ValueError(f"Unknown item: {r['id']}")
            oh, oo = r['oh'], r['oo']
            if not all(isinstance(v, (int, float)) and float(v).is_integer() and v >= 0 for v in (oh, oo)):
                raise ValueError(f"{r['id']}: stock numbers must be whole numbers, zero or more.")
            oh, oo = int(oh), int(oo); bo, bn = int(ONH[i]), int(ONO[i])
            if (bo, bn) == (oh, oo): continue
            c.execute('INSERT OR REPLACE INTO stock VALUES(?,?,?,?,?)', (IDS[i], oh, oo, _now(), ROLE))
            _audit(c, 'Stock update', IDS[i], 'Stock entered after a delivery', f'on hand {bo}, on order {bn}', f'on hand {oh}, on order {oo}', by, req)
            changes.append((i, oh, oo))
        if changes: _note(c, f'Stock updated for {len(changes)} item(s)', list(ROLES))
    items = {}
    for i, oh, oo in changes:                       # saved first, then the numbers and risk figures are refreshed
        ONH[i], ONO[i] = oh, oo; REAL.add(i); rw = risk_row(i); items[i] = dict(oh=oh, oo=oo, **rw)
        RISKA[0][i] = rw['c']; RISKA[1][i] = np.array(rw['lv']).reshape(14, 4); RISKA[2][i] = np.array(rw['q']).reshape(14, 4)
    return {'ok': f'Stock updated for {len(changes)} item(s).' if changes else 'No changes to save.', 'items': items, 'stock_changed': len(changes)}

def _h_dismiss(q):
    with _db() as c: c.execute('UPDATE notifications SET dismissed=1 WHERE id=?', (int(q['id']),))
    return {}

# ---------- The waiting area: checks a new dataset before it can ever become active ----------
NEEDED_FILES = ['manifest.json', 'catalog.csv', 'coverage.csv', 'forecast_28d.npy', 'history_120d.npy', 'calibration.npz', 'probability_backtest.csv', 'forecast_calendar.csv']
NEEDED_COLS = ['series_id', 'store_id', 'state_id', 'cat_id', 'dept_id', 'demand_type', 'history_days', 'zero_share_28d', 'mean_sales_28d', 'forecast_bias_last_window',
               'drifting', 'no_sales_28d', 'on_hand', 'on_order_qty', 'on_order_arrives_in_days', 'min_order_qty', 'pack_size']
MIN_SUPPORTED = 0.75       # a candidate needs at least this share of well-supported risk targets
_parent = lambda: os.path.dirname(os.path.normpath(APP_ACTIVE))

def scan_candidates():
    out = []
    for name in (sorted(os.listdir(_parent())) if os.path.isdir(_parent()) else []):
        f = os.path.join(_parent(), name)
        if os.path.normpath(f) != os.path.normpath(APP_ACTIVE) and os.path.isfile(os.path.join(f, 'manifest.json')):
            try: m = json.load(open(os.path.join(f, 'manifest.json'))); out.append(dict(name=name, version=m.get('version'), created=m.get('created'), items=m.get('items')))
            except Exception: out.append(dict(name=name, version='unreadable', created=None, items=None))
    return out

def run_checks(name):
    f = os.path.join(_parent(), name); res = []; X = {}
    def chk(title, fn):
        try: ok, detail = fn()
        except Exception as e: ok, detail = False, f'{type(e).__name__}: {str(e)[:120]}'
        res.append(dict(name=title, ok=bool(ok), detail=str(detail))); return bool(ok)
    def files():
        miss = [x for x in NEEDED_FILES if not os.path.isfile(os.path.join(f, x))]
        return (not miss), (f'all {len(NEEDED_FILES)} required files found' if not miss else 'missing: ' + ', '.join(miss))
    if not chk('Required files are present', files): return res
    def man():
        X['m'] = json.load(open(f + '/manifest.json')); lack = [k for k in ('version', 'history_ends', 'forecast_start', 'forecast_end', 'items') if k not in X['m']]
        return (not lack), (f"version {X['m'].get('version')}" if not lack else 'missing fields: ' + ', '.join(lack))
    if not chk('The manifest can be read and has the expected fields', man): return res
    def sizes():
        n = int(X['m']['items']); X['F'] = np.load(f + '/forecast_28d.npy'); X['H'] = np.load(f + '/history_120d.npy')
        X['cat'] = pd.read_csv(f + '/catalog.csv'); X['cal'] = pd.read_csv(f + '/forecast_calendar.csv')
        ok = X['F'].shape == (n, 28) and X['H'].shape == (n, 120) and len(X['cat']) == n and len(X['cal']) == 28
        return ok, (f'{n} items, 28 forecast days, 120 history days' if ok else f"expected {n} items, but found forecast {X['F'].shape}, history {X['H'].shape}, catalog {len(X['cat'])} rows, calendar {len(X['cal'])} rows")
    chk('Sizes match the manifest', sizes)
    def numbers():
        if 'F' not in X or 'cat' not in X: return False, 'skipped: the files could not be read'
        F2 = X['F'].astype(float); bad = int((~np.isfinite(F2)).sum()); neg = int((F2 < 0).sum()); lack = [c for c in NEEDED_COLS if c not in X['cat'].columns]
        miss = 0 if lack else int(X['cat'][['on_hand', 'on_order_qty', 'min_order_qty', 'pack_size']].isna().sum().sum())
        ok = bad == 0 and neg == 0 and not lack and miss == 0
        return ok, ('every forecast is a valid number and the catalog has every column' if ok else f"{bad} invalid and {neg} negative forecast values, missing columns: {', '.join(lack) or 'none'}, {miss} missing stock or order values")
    chk('The numbers are valid', numbers)
    def dates():
        m = X['m']; h = pd.Timestamp(m['history_ends']); s0 = pd.Timestamp(m['forecast_start']); e0 = pd.Timestamp(m['forecast_end'])
        cal = [str(x) for x in X['cal']['date']] if 'cal' in X else []
        ok = s0 == h + pd.Timedelta(days=1) and e0 == s0 + pd.Timedelta(days=27) and cal == list(pd.date_range(s0, periods=28).strftime('%Y-%m-%d'))
        return ok, (f'history ends {h.date()}, forecast {s0.date()} to {e0.date()}, and the calendar matches' if ok else 'the forecast must start the day after history ends, run 28 days, and match the calendar file')
    chk('The dates are consistent', dates)
    def newer():
        h = pd.Timestamp(X['m']['history_ends']); cur = pd.Timestamp(manifest['history_ends'])
        return h >= cur, (f'history ends {h.date()}, the active dataset ends {cur.date()}' if h >= cur else f'it is older than the active dataset (ends {h.date()}, active ends {cur.date()})')
    chk('It is not older than the active dataset', newer)
    def calib():
        z = np.load(f + '/calibration.npz'); need = [f'L{L}_edges' for L in range(1, 15)] + [f'L{L}_bin{i}' for L in range(1, 15) for i in range(5)] + ['daily_edges'] + [f'daily_bin{i}' for i in range(5)]
        miss = [k for k in need if k not in z.files]
        if miss: return False, f'{len(miss)} entries missing, for example {miss[0]}'
        bad = [k for k in need if z[k].size == 0 or not np.isfinite(z[k]).all() or ('bin' in k and np.any(np.diff(z[k]) < 0))]
        return (not bad), (f'all {len(need)} error distributions are present, valid and sorted' if not bad else f'invalid entries, for example {bad[0]}')
    chk('The error distributions are complete', calib)
    def fp():
        want = X['m'].get('forecast_sha256')
        if not want: return False, 'the manifest has no fingerprint'
        got = hashlib.sha256(open(f + '/forecast_28d.npy', 'rb').read()).hexdigest()
        return got == want, ('the forecast file matches its fingerprint' if got == want else 'the forecast file was changed after its manifest was written')
    chk('The fingerprint matches', fp)
    def quality():
        rep = X['m'].get('replication_check_mean_abs_diff'); b = pd.read_csv(f + '/probability_backtest.csv'); share = X['m'].get('backtest_supported_share')
        share = float(b.supported.mean()) if share is None else float(share)
        ok = rep is not None and float(rep) <= 1e-3 and share >= MIN_SUPPORTED
        return ok, f'replication difference {rep}, {share:.0%} of risk targets well supported (needs a difference of at most 0.001 and at least {MIN_SUPPORTED:.0%})'
    chk('The quality checks passed', quality)
    return res

def _days_since(ts):
    try: return max(0, (datetime.datetime.now() - datetime.datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')).days)
    except Exception: return None

def _dataset_age_days():
    try:
        t = pd.Timestamp(manifest.get('created')); t = t.tz_convert(None) if t.tzinfo else t
        return max(0, (pd.Timestamp.now() - t).days)
    except Exception: return None

def _calc_rev(c):
    # Counts the saved changes that alter the numbers. A page built before the latest count is out of date.
    return c.execute("SELECT COUNT(*) FROM audit WHERE kind IN ('Stock update','Dataset activated')").fetchone()[0]

def _with_status(p):
    age = _days_since(p['ts']); old = p['state'] == 'waiting' and age is not None and age > PROPOSAL_STALE_DAYS
    return dict(p, stale=bool(old), stale_why=(f'waiting for {age} days, check it is still wanted' if old else ''))

def _freshness(c):
    out = []
    def add(name, ok, detail, action=''): out.append(dict(name=name, ok=bool(ok), detail=str(detail), action=action))
    a = _active_info(c)
    add('The loaded dataset is the active dataset', a['version'] == a['loaded'], f"active {a['version']}, loaded {a['loaded']}", 'Run the dashboard cell again to load the active dataset.')
    age = _dataset_age_days()
    if age is None: add('The dataset is recent', True, 'its build date is not recorded')
    else: add('The dataset is recent', age <= DATASET_STALE_DAYS, f"built {age} days ago ({str(manifest.get('created'))[:10]}); the limit is {DATASET_STALE_DAYS} days", 'Run notebook 09 again, then check the new dataset in the waiting area.')
    ages = {r['item']: _days_since(r['ts']) for r in c.execute('SELECT item, ts FROM stock')}
    old = sorted(k for k, v in ages.items() if v is not None and v > STOCK_STALE_DAYS)
    add('Entered stock numbers are recent', not old, ('no stock has been entered, so all stock is simulated' if not ages else (f"{len(old)} of {len(ages)} entered items are older than {STOCK_STALE_DAYS} days: " + ', '.join(old[:3]) + ('…' if len(old) > 3 else '') if old else f'all {len(ages)} entered items are within {STOCK_STALE_DAYS} days')), 'Enter the current stock after the next delivery.')
    ex = c.execute('SELECT * FROM exports ORDER BY id DESC LIMIT 1').fetchone()
    if ex is None: add('The exported page is up to date', True, 'no page has been exported yet')
    else:
        behind = _calc_rev(c) - ex['calc_rev']; same = ex['dataset'] == manifest['version']
        add('The exported page is up to date', behind == 0 and same, f"exported {ex['ts']}" + ('' if behind == 0 and same else (f', before {behind} later stock or dataset change(s)' if same else ', from an earlier dataset')), 'Propose the export job again on Tasks & Notifications.')
    waiting = [_with_status(dict(r)) for r in c.execute("SELECT * FROM proposals WHERE state='waiting'")]; bad = [w for w in waiting if w['stale']]
    add('Waiting proposals are recent', not bad, ('nothing is waiting' if not waiting else (f'{len(bad)} proposal(s) have waited more than {PROPOSAL_STALE_DAYS} days' if bad else f'{len(waiting)} waiting, none older than {PROPOSAL_STALE_DAYS} days')), 'Confirm or reject them.')
    return out

def _active_info(c):
    r = c.execute('SELECT folder, version, ts FROM active_dataset WHERE id=1').fetchone()
    return dict(folder=os.path.basename(os.path.normpath(r['folder'])), version=r['version'], ts=r['ts'], loaded=manifest['version'])

def _loaded_ok():
    with _db() as c: v = c.execute('SELECT version FROM active_dataset WHERE id=1').fetchone()['version']
    if v != manifest['version']: raise ValueError('A new dataset was activated. Run the dashboard cell again to load it before making changes.')

def _h_check_candidate(q):
    name = str(q.get('name', ''))
    if name not in [c['name'] for c in scan_candidates()]: raise ValueError('That folder is not in the waiting area.')
    res = run_checks(name); return {'checks': dict(name=name, results=res, ok=all(r['ok'] for r in res))}

def _h_propose_dataset(q):
    _need('propose'); _loaded_ok(); by = 'assistant' if q.get('by') == 'assistant' else 'person'; name = str(q.get('name', ''))
    cand = [c for c in scan_candidates() if c['name'] == name]
    if not cand: raise ValueError('That folder is not in the waiting area.')
    res = run_checks(name)
    if not all(r['ok'] for r in res): raise ValueError('This dataset failed its checks, so it cannot be proposed: ' + '; '.join(r['name'] for r in res if not r['ok']))
    label = f"Activate dataset {cand[0]['version']} (folder {name})"
    with _db() as c:
        c.execute('INSERT INTO proposals(ts,kind,label,data,started_by,proposer_role,state) VALUES(?,?,?,?,?,?,?)',
                  (_now(), 'dataset', label, json.dumps(dict(name=name, version=cand[0]['version'])), by, ROLE, 'waiting'))
        _note(c, 'Dataset waiting for confirmation: ' + label, [r for r, p in ROLES.items() if 'dataset' in p])
    return {'ok': 'Proposal created. An Admin confirms it on Tasks & Notifications.'}

def _activate(c, d, req, p):
    # One step: archive the old stock and planned levels, move the pointer, write the audit record. Either all of it happens or none of it.
    old_ver, ts = manifest['version'], _now()
    c.execute('CREATE TABLE IF NOT EXISTS stock_archive(item TEXT, on_hand REAL, on_order REAL, ts TEXT, entered_by TEXT, dataset TEXT, archived_ts TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS planned_archive(item TEXT, level REAL, lead INTEGER, rho REAL, ts TEXT, dataset TEXT, archived_ts TEXT)')
    c.execute('INSERT INTO stock_archive SELECT item,on_hand,on_order,ts,entered_by,?,? FROM stock', (old_ver, ts)); c.execute('DELETE FROM stock')
    c.execute('INSERT INTO planned_archive SELECT item,level,lead,rho,ts,?,? FROM planned', (old_ver, ts)); c.execute('DELETE FROM planned')
    c.execute("UPDATE proposals SET state='expired', decided_ts=?, decided_role=? WHERE state='waiting' AND kind IN ('level','job')", (ts, ROLE))
    c.execute('UPDATE active_dataset SET folder=?, version=?, ts=?, by_role=? WHERE id=1', (os.path.join(_parent(), d['name']), d['version'], ts, ROLE))
    _audit(c, 'Dataset activated', '', f"Active dataset switched to {d['version']}", old_ver, d['version'], p['started_by'], req)
    _note(c, f"Dataset {d['version']} is now the active dataset. Run the dashboard cell again to load it.", list(ROLES))

HANDLERS = dict(check_candidate=_h_check_candidate, propose_dataset=_h_propose_dataset, state=_h_state, propose_level=_h_propose_level, propose_job=_h_propose_job, decide=_h_decide, stock_update=_h_stock_update, dismiss=_h_dismiss)

def dash_api(req_json):
    # The page calls this. The role is read here in Python, so the browser cannot change it.
    try:
        q = json.loads(req_json); out = HANDLERS[q['op']](q) or {}
    except (PermissionError, ValueError, KeyError) as e:
        out = {'error': str(e)}
    except Exception as e:
        out = {'error': f'{type(e).__name__}: {e}'}
    out['state'] = get_state()
    return JSON(json.loads(json.dumps(out, default=_num)))

output.register_callback('dash_api', dash_api)

RISKA = list(precompute_risk())      # live risk numbers: chances, levels and quantities for every item (kept up to date)

# ---------- The assistant: Python builds the facts, Gemini only puts them into words ----------
import re, time
MASCOT = 'data:image/png;base64,' + 'iVBORw0KGgoAAAANSUhEUgAAAK4AAAC+CAYAAACs2jR1AAB4tElEQVR42u2dd5hcxZX2f1X3dp6clHNCQkgiI4ESSWSMYQQG44xtvA7rb9e79jpIs85e7F2vs80aYzAYjQ02wSBASEJCSCCBAspplCbn6dz31vn+uN0zoxwQyZ56ntZoerpvqPvWqXPekxR949SGiEIpASj7t2VXO4n4DVHHGuy4piMQ9i2ZMaj44ee+NCXGPNFUKdM3Yad3qL4pOCXUKlAy7L93F3Xs2/MbO+C/OdK/nzqrn58yZVizo5XdTdE1xWHn0/u+M3t1b5D3jT7gvnOgnTdfjS65w9dSU/tU4ZAhlw0Y2898bGJEruyPMkBb1JF/fbLeemXtztZ+hf4Ld1ZN29EH3tM7dN8UnOSorNZUVZmWmrqPRMrKLxs6cUh6bEVEX1woVmtcdHNUdEHQtj59xeBM8fBhJe2dye8CML9PSPQB950cCypN5QKxDOaOimHlxg76LO0KWisMCqUUjiPYgt1vaJkoW19d/P9eGUKVMoj0gbcPuO+QmqCUrFmzJs+2rGHBSEj7BL0vDts6ocQP+T6wtOLFBlQg7CcQyYsYKzm2T+qe3mH3TcGpjDZEBQQEBbgC9+6EWRVQHIDXW2F9B4QtMCKA9liFTdV9wO2TuO+ILSuIqF3By7ucjLsr3plE2RgLIebCowfgt7vg9TYh5Efi0RSpaLTL8iW35dSMvjnsA+47M6rRVCljW/r+ht37SXYlsQNaNELYEkJaiAQUAk793mYlov7S+p3LD1C5wOpjFfqA+86Nucpl3jzd+sMZv4+3tazbsWarFWtpR/uUa/mVowPKSaeS7u439vpa9+3fE84P/geIYsLGPtCezr2vbwpOclQusKie6+Z//tlrhpx9VnXz1p0B4xq3aMgQfzAcIJ3K0NXUQjKefMHSzt3N35uxrY/D7TPO3mFSQRTz5wvTvp9fMWLID7GC4VQi+YA/P++HjTv3XKfErQA3psN5L7Z9f9pCFMK8eRrV5/LtG++0tAVKv7Ts36c80iUVX3mpM/9Li8Yd9fPz5vWpYn3jHRe3ClBc9pPSMf+7de+4e+tNweeevQ+AT/7KxwKxWCAW8xbbWYD3qWF9qsK7QdpWa6pxiyZPvD1S3m9I3cYtrrb0bwFFW7FhrnL7JqmPVXj3jQWVhnM/6SvqX3qna0RSXbF1A6f1XwUC1XP7dNg+4L4LxzzRKCX2hKvOCxcVnhNtblUisnDT3IlpFqCBPsagD7jvwnGmp68W9iu/LlBYZMUbm4xWeikA1dV989MH3HfpmKsMoMLFeZcaY0jFoi12UWSdB9w+N24fcN+VZIIoQLjx4WGBSGh8Jh5HUDuaqy6s9z7QRx70AffdOKqrNUCoNDQpkJ9fkIwmwLBLIMfr9um3fcB9NwLX++ErKJ7gj4RUOp5E4+4GYEJ5n7jtA+67e/h81lhtadxMGmX5WvpmpA+47+6RjeqybEagFG4qg+X3tQOwqalPTXiHRp/n7Jhjnmb+fKFuoM/yBwoxBmMMaJX0Am6WqFyqet9c9Uncdxaq80RXLhDL+63KoJSwNxzCsvLFuBgjuK7y3q+a7eayIipFrL5kyD7gvv1DRM0T0VVVyvxprnJt4L7dErxvtwQvmDS4wGfpkK0Mltbkh3VARKyP/aUpT0RsWympVspFKekBfd94K0efhMiCNhfoPXOxTNwvzPUZpvs1FUahRIwlycwIy7J9biaDCli1yu9rFYPPMqQSwm5LePZsmwUPz1bNiPTF4PYB963GrCillHxxhYReyzBf+/jM1P7kTSuEoT5Q2RkSB0S835WV3asE0gJbk7C8BdY1URPRfO3ZS9Qf+mqG9Y23VtLOE33HSimY+ZI8ddsGkb/uE0mlxRER9+CXkV7DHPJ3pyUuzv/sEJmzSuTSF2QeQJ/a0CdxTz9g56NmzkIvmYU7Yym/H1nOB+cWkvHb2CmDilgQtHqMAM/ve/hwBaIupFwosDHbo8ifWrGScT6yZKa6/5MivgHgMh+q5mcP0Zd/1gfc46kB2XtU1dUwF2Aupjd9dfVL8r6CMI99vAKnJIidMmBlAWlOcAKV8r7jiAfe1R3wx/20Tgwx/kfnqebDqQvRlWeiKiuhMnupgKg+QP/jAldENKDmg1QdYiApIKKgy0jkUy9S8JqhVCnuHZ/PBaP8mPo0VtqAOQX45L6iFNiC2ZpGd8apjmse99s0FGn2TIe270ynM6xUKnGMawdMH4j/AYCblaxagem9DYtIBBgLjHqllYnPNTByWxf9dzqUxtL0H+CjNGgTiGgosqDQBr8FAfXmImeSBnwGafOjmlzojEE0RbxZaCzz0zjCR/PkImqv7M/2MRE2AjuBnUqpTB+I/wGAm324qF6SVUTGALOMYebSZs5Z2crwLWlCKfHqeo0OwYQwDA1BfxsKLMTne8vmwWAg5aDbDNSlYXcCNsdhZxzSDoQUnBWm/ZISdp1TwkrgRWCZUqq21z1ZWVWij6V4LwM3C9hunVBEhgDXAzdubOei5zooeKkdMmk4KwgXlWDOK0L6RQ5WTXP/l9xWL6cvRlFl/+l1IumlVQgu7I7Bqlb08nbU3jSUhmFGIVxeQsOQCEuAR/d28NywItXWB+D3MHAPlbAiciHwUQw3Luuk/+/3w/ZWOCsf95YBMLUU5ff1YEfw9FfVSx99OyahG7G9FoZ18EmlLYksaUQerUftS6Mv7ge394cz89kG/LERHuin1I5eAP6HViHUewSwng6rvBTwuMjUEHwRww3PdRD4yVboSmJuGYzcOghdFuq5L1d6LH/1rrsvj7nIKei5sasD+f0+zMJG1Phi9P87AyaGaAX+0AE/LlJqZw7AuTnpG+9SKQvQmJQxInKfiGTWREWuXS4ya4k4D+8W4zo93gHHiLjmEJfBu3wY8a7Z7fVea0Lkh5vFPX+ROJ9YI1Lr3WOziMx/o11KcvMjfcE97zrQWgC/Wi2+tMj/E5GmDhH5xKsiZy8S594dhwP27QKrMeYtPLZ3L7nRlhT5+gYxZz0rzrc2d7+9JZaRmw+dq77xDqsGOUnbkpKJIvKCiMgDe0QmPifOv64V0544PYA1xnS/ThegT9fxjBwM4G3tIreuEHPhC+KsbO1++7d1XVKRnbe++Op3WJ8FICHykeyOKXesEufiF8SsaHhnJGzv0dHRIR0dHeK67imB+s0C+KEakYnPivvVDd2axZbOtMzISd5/BNVBvctAq5VS5g0R/zj4gQ1feLUZ7lqHO7sU6wdngs/nGVz6JI0tEUGpg7/hui6tra10dXVhWRbDhg07oWNt27aNVatW4boud955J5ZldR9/x44dNDQ0UFFRwYgRI7Dtw4WgMQatTz4U2oj3xDRwIAqfWw8xwfnDBdhlPlJJ+GJIqV/kgPv3zDrodxFoLaWUEZGiM6Dahi/cuwv3zteQ/xiN9d9TPNAa8agkdQJAFel5bkqp7t9zPxOJBK+//jrPP/88tm0f9p2jHXfs2LH069ePoqIiampquo+/adMmtm3bxpAhQ9i6dSu/+c1vur+XTCbZuHEjBw4cOAy0J3JessyDzjIlg/Lg0akwvQj7siWY5c0EgvDzlCv/pZQSpZT0GW1vkxEWjcoAV2SFiMg3NkjmnOdF1racnFpwpK04Ho/LsmXL5Be/+IWsXLlSROSgbf655547KYOspqZGVqxYIbFYTBYtWtT995deekleeOGF7t/Xr1/fff4nnnhCVq1aJc8995w88MADEo/H35SR15s1eXSvyLiFYh6qEUdEJC3yWxGxs7aC6pO4b5164IrIoEiEpzRM/fxrOCtasJ+eCpNLPAlzolI2pw5s376dNWvWdP9twIABjBo1ivr6erZt24bWGmNMt6RrbW0FIJVKkclkjnp8gBUrVtDU1MSuXbvYuXMnrutRqdOmTSMQCPDUU0+xfv16zjrrLACamppIpVJccMEFXH755aRSKdLpNAAtLS0sX76cpqamk3twqoenvmkI/OFs1Pe3Yv1iO44PPpoyPLBkCdahdkMfcE+jTisiZS78BTj7E6tx9sax/zIVKsI9oD0eYHPbdXNzM7FYjE2bNrFr1y4AQqEQQ4YMIRwOc+ONN7Ju3TpaW1u7Qe7z+YjH4wAcOHCAdevWdeuiB02W1nR1dZGXl8e5555LQUEBw4cPp7GxEWMMjY2NTJs2jdmzZ9PU1MSrr74KwNChQ6moqODJJ5+kvr6ej3/84xQWFgJQXFxMWVkZDz/8MIsWLaKlpaX7nnovrKMZKJby5ujccqi+AO7fg/3jrTgBzW0Xz+D/5mf9L39v4NXvIGgVIHUiERf+aMF5n16D05TC/uOFEPH36LMnAljHcXjwwQfZsGEDoVCIG2+8keLiYg4cONCtz+7du5fVq1eTTqdZtGgRSnktTAsKCmhqaiIWi9HY2EhjY+NRz7Vo0SKSySQDBgxg6NChaK1ZuXIlLS0t/OY3v6G1tZVwOExRURGZTAbHcdi7dy/Tp09n0qRJLFmyhL1793Ybh5ZlYYxhxowZnH/++fh8vu570lofpJsfbeTAO6YIHrkAHtqP/fMdZHyaD/2H4UdZF7nuA+5pOrdSSkoNv7Dgsi+vx9kXx37kfAhmjTB9DNAaY1BKkUql6OjowLZtJk+ejG3baK0REc444ww2bNjQDTytNWVlZXzgAx+gX79+PPjggzQ0NLBr1y62bdvGunXrSKfTTJ48uRs8hxp3M2fOZPr06TiOg+u6jB49milTppCXl8f73/9+XnvtNRYuXEh7ezsXXnghO3bs4L777iOVSjF06FBGjBjRDdzcdW3fvp3Ro0dTUFBAQUEBALFYjFWrVrFjx47D2JBjgXdYAfzhPLh3N74/1OD4NV9Ii3whq471OSlOhzGWdOTfRET+e6tkpr4g0pLoMTxOZDQ2Nspf//pXeeCBB6SlxbPinnjiCWlpaenmTJ9++mnp6OiQuro6eeSRRySR8E7y6quvyvLlyyUWi0lHR4c4jnPaeN7cOXL/X7t2rTz11FPy7LPPymOPPSadnZ3df6+rq5Nnnnmm22B0XVcSiYQ8/vjjsmHDBnn++eflxRdflEwmI8aY43LHOb53bbPImc+IWdQgjoikEhm5PKee9SHwFMaCbAJhQmSWiKSeOSDuuIVidnacHGjfeOMN+d73vif79u2Turo6eeONN0REZMeOHfLss892f+6pp56S+vp62bZtmzz66KPS2tp67AfvuJLJOOI4rjiOEcc95OW4knHc7t8zjiuZjHvQ9440YrG47N+/v3uBNDQ0yNq1a6W6ulpqa2sPYjqi0ahUV1d3f/fHP/6x7Ny584RdzjnwPrNfZMKz4tZERURkT1NMBvb2SvaNk9BrRUTtbZcSEdmyLyEyYaG4i2oPnvCjg8oRY4ysXLlSHn/8cWloaJC//OUvPRSR64oxRp577jlZtmyZrFixQp555pnjSqlUKiOxREqSqcxpk7rxZFriibSk087hcQiOK8lkUjZv3iwPPfSQPP/889LR4a3c5uZmSSaTsmXLFnnqqacknU5LTU1NN+A3bNjQ/f8TAe+PN4vMXiK55fRnvGfwnlcZ1NutImR1rZ8Dd1+5DPeKcqwvnXFi7EFu5Cz2a665htdee43Ozk5mzZp10Ge2bt0KwLhx47zwQWOwLE/QiBHqGtpo7YiiLUU4ZOPTNum0y4GGKI21HTQ2tlHbGGVXexInkS2qcBReKhLxM6okRL+KfMrLixkwpJD+pSGwNZmMQyKRARQVpYWUlxUcdogDBw6Qn59PMBTih/fcw913301RURHr16+nvb2dGTNmAPDSSy9RV1dHXl4eM2bMIBwOH9EjCD2xxxbw4VVQHsK9ZzKWCx+xlbo/x+j0AfcEqa+ujMzOs3n2W5vRr7ai/joN5XJ0F27vB7Nnzx7KysqIRCK0tbURCoUIBoP87W9/48wzzyQUClFYWEggEOhlxAk6a+UdqG3l9TdqiCcTlBZFCPh81NbG2LKljhdX76e2tpEd9VGPx1UaLBtCNljW0WdKBDIuJB0wDhihMBxg2IACRo4YwEWTBzFhQj9KSoNEownaupKUlhRyweQRFBZGDjqU67qsWLECx3G4+OKLaW5uZs2aNVx33XW4rsuuXbsYO3Ys1dXVNDc3c8cdd3Qbc0e8tOzPtgRc/hLmO2ehrupHXVOM88oj1GeNTukD7rGpL7UR7DNh6cYoF819GfdvF2ENyz8+g5BOp/nb3/5GKBQimUwya9YsCgsLu5mFjo4OfvaznzF16lRmzJiB1h7FZNvejrh2Qw3Pv/AGtk8zflx/ElHD8lV7eHb5NnbsbiKhBFVeROHA/hQO7k+kvJxgYQm+SBjb78eyraNa9iKCk3HIpFJkolGSHa1E6xppq60jtr8B2rooCvmZNGogV8way5TzBuI4abZtracwL8w1V5/NkEFlWeB6u8K6detobm4mnU5zwQUXUFpa2k2drVy5EqUUY8eO5dFHH+WOO+7oXqhHusbcTvZsLXx5M+5Ll2GF4OdKqX96L0vdtwu4ORXhI8B9VyzDnTsQ665Rx1YRRIR4PM6TTz7JRRddxLBhw1i1ahWFhYWcccYZ3Z9bvXo1Pp+PyZMnHyRhN287wG9+/yLhoMXsi8fR2JjgoUfXsvDl7WRwCY4cRP8zz6B09GjyKgbhyytA+3rElZijawgHTWI2OSj3EwGTcUl2tBOt3Uvjtu00btqGs6+R/PwIN186kVuum4CoDC+u2EppSSEf+/AsyksLuq//SIE4GzZsYPv27dx0001s2LCB1tZWpk+fjmUdW2XNzfFnViPhAHLPWaTb00wr8rPWw/t7D7zqbZK2bITImfDK7/dzxkO7kb9djM49bHUUnlZrzYYNG3j55Ze56qqrGDRoED//+c8ZNWoUeXl5xONxJkyYwJAhQ7JOCINta5KpDN/9ryfZtaeBD9x8Aam08JP7VrB41XYojjDgvLMYMOlsCoeOxBcOeNmLDhgXpLe3LCvBjutq7q02ZL+nlELboC3v76mOTtp3befAmtdoWb8FKyPceuUkPnrb+TS0tvDYX9Zx1RWT+MRHZ3arODkB+tprr5FKpWhra+PKK6/Etm2am5spLS1FKcX+/fspLi4mLy/viDqvydY8a47DnJdwH5iOdWaQPyqlPvBelbrqbZS2H0/BvRc/j/nZZPSF5cdXEXq7Pp977jm2bt3K+973PoYOHUoikaClpYWKigoCgQCO42LbFkuXb+Vb33+SOZePZ/q00fzoZy+xYOFaKIswdOq5DDrvIvIGDAINJg3GlV5SU53um/e8XkqhLYXlB5M2tO/Zzt6VL9P4ygZsV/G5D1/CB284iwceWcn+/R38zz23MmhgKY7jYlmazs5OFixYwJQpUzj//PO71Ybc2L59O8uWLeP2228nEAgcU2X45Tbk2RZ4dCop4GKl1GvvRfCqt0PaPg3+q2HFPbs4e2Mzct8F6KOBNicxurq6AMjPz++WwE888QSjR49m4MCBBAIBwuHwQd+953+f5i9PbOC7869n27Ym/uX7T9ORTtJv6tmMuGQWBUOGIgJOWkAEpdXbZ59mQay0xgqAuNCybSO7lrxAx+vbGD2wPz/+1nV0xeJ8/wcvUPWNa7j+mrO79V6A9evXM2HCBGzbJh6PU1dXx/79+7Ftmw0bNnDllVcycuTII0rdXAp+xoErl+F+81ysGQX8n1LqE33APbq0vbYtwxNXvoj87hz0hGJvVz0acMGLCTjvvPO6g1Fyxsdvf/tbOjo6ueuuTxAMBrFtG2MMd37ifjLG4ZtfvYpv/eB5HvzLawTGD2DM5VfQf8p5niqRkqwu+s7Gm0h27/YFIRNPsG/lMnYsXgoNcb7+T5fyvuvG84V/+zOXz5rEvC9fjesalFZopairq2PZsmX069ePlStXcuutt1JUVMSrr77KpZde2q0XH+kec8Li4d3IHxvgrxfQmtCcG1Zqz3sNvG91jlJO/fvgg/WoyQWYM4u9lOxjSdt169axc+dOpkyZ0v0ActvjjBkzKCsrIy8vD4BEIsUHPvwrRo3px4cqL+R9H/wDWxrq6HfZ2Yyecx15/StIx71LUfrdESCVu45MwqDsEKMuu5KioSPZ+vQTfPPnz7J+Qx2/+tEdfPHLj/KFL3Xy4/+6Fdc1uBjKy8sJBAJMmTKFcePGsWHDBlKpFGeffXZ3wM7RsitUtrTUzUNQ99ZglkcpvaSAm4Ef8R6rsaHeQmmbC1kc2p7ktfevpvQH45Bzy1FHkrY5SRuNRlm5ciUTJkxg7dq1FBQUcMEFFxAIBNi3bx9DhgzptoPS6RTv/8DPuOii0Vw2fQw33fUgjW6a4ZfNYNRlV6FsH27SoKx3sYczq0L4QppkewdbnvoLjcteZ8rIQTzym9v46nefYkBpPv97zx0HqQ2pVIpAIMCzzz5LIpHgxhtv7F7cW7duZdiwYQSDwaPquv+3A7MsjvrdJF4GZgHOe4nT1W/Dorji+Q5KizTmvDLvvSMJvlyIYSgUYsaMGQwaNIhrr72WvLw8nn/+eVasWMHWrVtxXRfXNQiGD3z4N1xw4UhmXjSSaz56P422MP591zH26usRfLgpeXeDNsdAaE0mYfDnFXJW5R0MvWY6a+vreN9Hf883//0aDjR28K9f+TOWpXEdL0bXtm1WrFhBKpVizpw5AFiWRU1NDffddx979+49YkpQbu5vGYyqaUOtbeU8YFI21Uf3AbdHTbjqyUakchCCOjYvGovFcF2XQCDQHUR99tlnM23aNF555RWmTZuG1haWpfnEJ//A4MGlXDVrPDd88kE6QhZn3nA9Q2bMJJMQMKemGsghW6vWJ/BSvUruc2r1x5TWuI4g2Iy77v2MuGwWm1taueWuB/nu125g9Zq9/OLepVi2zkpei0gk0u093LVrF0888QSbN29m8uTJjBgxolsYHCpNjEBhEHVRIe4znfiBy99OXv9dC9xsXwUjIuWvtTK1tgt1bT80R2GcclJh4cKFPP30090SOCcxmpubufrqqwmHwygFP//1IrqSUT5+51Ru/sSDdARhwnXXMnjqVDIxz5A5FWpLKbB1Tip5HrFkIkUsliAWTx7+iiWJxRIkU2kcx0UhWBos3aNPntz5FRjBzcDoa65n6MxL2FjfzJ2f/hM//8kt3P/Qcpav2I5tW7iuYfLkyQwaNIgHH3yQ7du3M23aNPLz85k+fToiwp49ew6a30MXaOVgWNEC8QyXZmfrH94404ALTHmhhQETQkhBkKOG4SulSKfTjBs3jtbWVhYtWsRll13WDd7hw4ejddZ9u76GPzy8mnt/eRu3f3oBB1JxRl9/NYOnTiMdM6hTSPvWuUYkGYd4IkU8mSGVyeA4BleOUsJR9SBAKYWlFT5bE/D7iAT9hEJ+7GyMgzEnuXrEA++Ya64nnYjzypJXuOcni/l+1U3829ce5enHPkdeXggjQr9+/bBtmzlz5nDgwAHS6TSDBw9m69atPPLII3zxi18kPz//IIpMZxfVlBKUfycsaWaSERmolKrNNXP5hzTOFi8We/Zs5YjIlz+0ke/eXoQ7ZxCWOcEIsFdffZWmpibmzJnTTbQbI7jG5f1zf8oXvnAZf/jTOn73xGoGXjqVM2+ai5vOFh04CUmrtUdNRWNJOqIJ4qkMrulJBzoZTUPonWbugTgS9FGYFyYcCiBZAKsT37XQtsJNxlj3h/toe2Ur//uN9yNWho1bGvnVf3+w21hLpVL4fD5eeOEFRowY0Z0MOnz4cAYNGtTNwBzJSPveRqTLgm+fwRyl1HPvlUJ6b4mqsGQJRgNr2jgnnoYLSw+vSHjoeOONN3AcB4Dzzz+fUaNGsXDhQqLRaJbiUfzvL57nwguGU1vbxe8eW0NkzBDGXHEdxiivqeMJgFZyuquCzmiCPbUt7G/qoCvhZd3alsLWJwfanATQSmFbGlsrXCO0R1Psq29jf30ryUQKW5+4qFBKYTKCLxxh3DU3ETpjIF/94dOcd9YwYh0xXli6CcvSOI5nE6xZs4a1a9eyc+dOxo8fz5w5cxg3btwRmYXeEmtWOaYmgwImv5fosNOuKvTSb30/2s64AX4oPoqakNu+6uvrWbx4MfX19biui4iQn5/PgQMH2LlzJ5MnT2bP3iZWv7Kbf/nny7n+ow9iDSokXlTC7u3bGTdpCmIpxMhxnQuWhnQ6Q2NLF12JNFp5YM0VdRZ5s/ffAww7i/5oMk2sLk1RfoiyknwsS5+Y+qC8GIpwvwEEBw+lrbGdr35vIf/5b5fz8/teZPrF47C0p05VVFRwww03MHbs2INoxX379nHddddRXl5+kLqQm6bJhaAb4G/1TAKYW93ngBi4LU7FeZ7jS2V30MONESASiXD77bcTDAa7QxWNMdmsVz8Av39oOTffNIVfP/gq9Yk4ethwpLiEvVs3Y9Ipxp17Hsq2MJmjswmWho7OOA2tXThGsC2d3d7fWlrFUgpR0NoZJ55MM6C8kGDQf0zwigi2X5GKJlj/8nLatR97SD+WvF7Dho0NTJo4kAV/Xc0dN1+Ia6S7fFTOEAuFQlxyySXs2bOHnTt3Ul5efji7AIQCMMgPr3UyNFfj4h+SVaiu9o65v5MB9QlKJ+UdX5nOz8+ntLSUSCRCfn4+eXl5FBQU4Pd7oK2paSSVShIOhbjvz2uxBxVjiivANahgkP17drN22VJSsSi+gOoJbjmEv2xu7eJAUwcmqxKIvD02SO4stm2Rcgx76lrpiiaw9OF2X+6a/AFFW30jq5cuor2tFRX045SUowcW8IN7l3HxeaN4edVWUumMZ2xls4WTyWR3fYktW7awdu1atm3bdkR2IfurHh+G7TEGAcW5XfMfT8fNNu56YCcl2sY3Os8ruq1OsKjHQQaEa1AK/rZoHdMuGsNvHlyNE1GYknII+CHL9apAkJbmZl59YRG1O3ehLYXtU17pehG0EhpbOmhoi2Lblhcy+w7YzSLiVeRRigONHbR3xrH1wbXDbL+nH+xYt4HXlr9IPJlE+f1IxoFIAZSVsqe5g2eW7WLKhAEsWba5m6+NxWI88sgjPPPMM91VfG688UYGDRpEQ0NDd9r+oXrumXmwP0r5pjryAObPR/0jSlwAno5T0S8MJf6sQXQiHOZBUkqwLE17R4x4Jk0iJjy9Yjt6QDGmoBhct1tRE2NQPh8p1+GN1a+ydtlS2hsasGxPcjW1xWhuj+GzlBdvK+8c25Mtu4dWUNvUQUdXAtun8PkVSgwNNXtY/cLz7Ny8EWNbqGwlSO9eBVNYiq4o4IHHXmfY4Ao2bt7X3Zdt+PARiAjTp0/nmmuuYcqUKWzfvp3a2trDqvL01nOHBSHfIvztfZ7EZf4/oI7buBElInrEC4yZGQY0YvCS9k7qARsv7Wvdxr2cMaKchx/bTMpn0EWlXtlGxzmIRcg9XBXw09zUQEtTA2X9+1NUUkFMhfBF8r3FIV4HPhHT02rnbWQfvbhfC5WtUlPfGoVMkmhbM/trdtHZ1ga2hQoGEWMOvjrXhXAEVVbM/o01vL6ujn4DI+zZ18iIoRUUFORzxRVXdCdRuq5Lfn4+N998c3cI6EFFTrI/im2kPIxvZRfD54ms31T97pe4pw+4IqqyGl29EaOUMuMXyuCRod4c1Ml7sUSgtb2ToPbx3PIdqPICTF5hlhA9eg6Y8vkQpWjav4+mda9jhcMEi8oIFJXhLyhCByNonx9tWac/ePw4q9F1HEw6hROPku5sJdnSyIFoJ25+Plg2Kps/Jkez3JRg8opQRWEeeXYz3/nSLHburGfE0ApAMXjw4J6Ha9sMHz78mJdkANuHqcjHcpoZWKWUmblY7MoFYlUf0j727w6480R0lVKmGtzPbZPA/svl7C0pJvdX3bTpSVNKSina22Pk5wVYtfIATdE41vBhuP4AuM4xj+rpcYJKJsDvx81kiNXvI1a7B7RG+XxYtg9t2ajToi2dyMqUrBR0MJk04mS872kLlEY5DoTCiGt6yUM5fDW7BgnnocsK2Liznoa6GOWDwt25aocGkR8tff3QS+9vgU+49MqX5IWFF7NV5QA7TzRV77443TcN3MoFYlUp5X7ub1KwvpBPrmvgzjIfZ4YcrHw5LqFwzNlsau0kHPTzwsu7Id+P5BUe9Wgqm7zm0W4aYl1IOo2yrGwcpd+L8skCyEmnQFJvu6rgJdkpCAS9WzEuGBfpaPX4ukDAy85QCkEfDmARsG3ILyRFEy+v2c8d4ybR1h6ltCT/sAV9gkHzVigDZSFu7ufnqqnLefViLb95eZp6yFQpkxNMfzfAzd6Qe81SmbFe88uh+Yy/IA9G2PCjXUjY/+Z0JYOhsz3Fum31UBrBBMKHqwnZFo7iuJ7eq7VHD3V1IRkHSaW9ugh+H4peNJnS8HYHlncbWaCcjAdHfwTCxahQHgSDKNuHSaeQdBzcOAoXUfowHUpCeVAQZMX6fXzo9ilEE0lKyT/oHCdF1VlwZgjzrYlElnQw6y8NzDLL5c6hFndXKVXzbgOv/SZBa+YskRuSNo/MKiM4uxAn7EN3ptEuqPApFvpRSuG4hnDQx8bNTbTFkljDynF99kERK0opb2t1MhSWFFI2dABF5SX4gwGUcckk4nQ2tNC8cw8tB+qz1FmgR39829mF7JZgHCRcij1wFGXDBlHar5C8vACWpRHXJZFwaGuN01TXQry5HlItvUggL19OAkF0YYTd+9uoq4sybFj5m7qyfB/EXXRhALmxArmiCPOreq56dD/Pv/8lua5KqS3vJrXBfjOgvXGJnNWuePDqUoKXluLGDXZXBuKu11w5pI/vfDjacF2D32+zeVs9xqfQ4UiPxZbdbiXjEAoFGTNtMv1GD8cftHHFw7Zkn3Pp+FGMuPh82vbsY/vSVbTuOQCh4DsD2lwfyUETGTTpTEaMKiUv4q1uV7JmkLIpKgkwcHCE5JgS9u3rz67Ne3Bba7xKOSobrWPZEInQlWli754WZs0a120bnMrwWxD35k25ggr70V8cihNUjLp/Nw9/4XWZ/eO/0ImI4l0QPXZKlknVfK/qYqPhB+f0I//SUpyoi5VyvQ7lZ+YfHFx9ShemFeLC6q1NEAkg/izYcsmOGYfi0kIuvGEmQ84ajWATiwuSFsIiFCIUuIKdNDiOomDEUM7/0M2MmX4+JFNvb8i08jhalIU95kKmXDGVSZMrCAYtjAO2QMSCiA0BBU4GEkmwfBZjxxVx3sXjCA04A69aSU8whAoEUT6L5RvqCQZ8uMac0nIC8Ome9rG2FxaMAfvuIWTOH8CU5e18kSplKqvfHQWiT1rizpsnuqpKmV8tkakRmytmRjApsBwDFUGYXASdKQ9j8VP0env2h0U8liLa2gUhP+LzZ40WjTguBUV5nHPVdPyRELGoIc+vGZyvKA9Cqd8r+WUMdGQUTSmoiwuNjmb0lRfjD4fZ+MxSVDj49rh9RRClsEefx7mzJlJU5MdkoH/E65heGoB82wNNlwMtKWhJQGMM4gkoLQsy5YLhrFmRId24racduy+IhHy01rWihO4KPqcy0i74e31dZwtFo7A+Uo6sOsBHP7lYfvLr2ar53SB1Txq4S2ahqcJ0OVxxTgVWRRA35qLzfTAxa/SnjSfKoxlOSVcwIlhKsae2k73tSaxhxbiWRS6Ey1KKM6efTyAvRDwhDIhoziiACQXeNfQPQdDypEZnBnZFYX2HYnsnbOkQBl9yNqnOGDtWvIqKhI/OmZ4uaetmYNBEzpo2kcIiP2EFw8thbAGcUwDDw5CXtQdiLtQkYE0HbOuEXe3QmRRKSgOMmTiMjSvbUbE6RDTGZ6MCPvY3ROmIJukfCh6f/joCXw6QcA4Hg1ZgQJ+bjzmjiMEr6rkQeKqyGl3tJQq8d4A7axZmKWAsRvX39yrhHva2mBxOtYK4A470vH9SIhdFc20nGdfBCvg8rhOQVJqhE0dTMqiMWFwYGFZMKYGZ5XBeyeFEQdj2gDyhEJY0QthWrG0Xhl86lZaafbQ1NqP8vrdG8iqFMg4SKmPo2WdRUREgT8P4MphRCjNKIGAdfr3lAZiYD883ebrn5mZFNAWDh+RTv38wLdtaUOIglo0K+tldF6OxPkb/8qKTIhVy7HPKhdQRfDq5cikpQcqDaCuA582ofOdVhZPWV6rmZ5lFTdDORjf5NRT6Dl/JjkBH5mDa5WRGR1fMM8Qt21MRxGAHbAadMYq0422vZxTArHK4oDRrt/Q6Vy5x0QgU+eH6QXBRKUzIF3x+i5Ezp6Icl7cyFkoEAsPHMnxkKUEFY0pgTgVcUe6B1nBwgmXuekMWXN8fLiqB4UWey1xrGDKsDIJFWRe3hdgWFg6xztgp6bcCtGeO7FGLObAjCmvbwQGCGi8qvfo9CNzK+VnjN0NDl9PTGcfWhy9nraA9nS26dgoXF4slcpaad4CMS3FZMXmlhTgZGBxRTCz0JK30uiF1iMTI5VhZCi7vD+OLNAMtoXDUMEoGD4BU+i2obuNJW4KF9B89lHBI0T8C5xXDJSXenEiv6+19zbpXouUVZTAqH8pCkHaguDRMsKC4O9cNrVEYYvEkpyIikq6nTgW0t0OuaYXVrfBKC7zSCrujkDKoeAZcl8b3rMRtXOLNsaXYsD8OaRdlBDLmkJWcBWvcPRWp6z3GdNrJPl3VTQMVlJeApQhpYUAIphT1bHHqBMiogAVTS2FQEPJCivJxozxEnG5nhMrGGxT1o6x/Efk+GJwHs0t7dqQTud6I7enBJWHQAv6AJr8oH8Qia5GBgWTKOSlqOvex1rS3M4rHItDleM8r7h2OoIVEXXR9lKQ/wGaACW+vu/H0AHfWLC+FuUDzalMHmU4XLSBR52A1IZsNgwKaUydno3UbDClzmHUXKYhgxHugA0MwMHxyNyvAqDwYlgcFGiJDBqF9Pq+e11swveGycvLyfOT5YUL+iYd59t7KR0agLAA+L6yBYF4QtH3QzIiYk11XZAy0pjwbJCXe/Piyz05nT24rpNmBrhT7BmXYAlD1XgRu7qJHOOzuMuxucryb6+ilJ/mz+1/C9fjBroy3HZ3sRtZ795bsGz6fjWR1wBJ/j3FzwtmzeGrNsIgiT0O4qIBQMOiFDJ5OgSsGtE24sICQD/JsGBXmpKRi7r6KfZ6O7tfed4M+qzs+95T07uzPlpRnlNnZZyW6R+DkPmcppN6FpGbtn2ar6HvXAaGUzJsn+tdXqA7HsH5/xru5TqfnhkNZ4Ha52RMoqE++uWWqcnxoVmG2tWdxn6rhV+KHoAZfwI/l95+0j//EZtdCBfzYFoRtocR/+II8ocMoTwDktBlj5E1NZo6ybE73lAvo8sI8DkonygajsT8JJs1rAsxcwruiY88peUE2nZkNbVG8eiCZdTY4Xg8P8GJa8m1P0ub6zcayxPqpy4msMZFMofAoOMc9eZo491m/RXcazYlWHj+l6dW6u0KO7xR9TiLgmB72IZHKeAV2OfUSU/VJT1XIHaEz4z0zTTddjvaem65tR+wwr/RWFU/xTlSliFUpYs1cLPa8N1Gr7E1Fh/kd1tR2YbqK0QHbW7WlljefJX5oSmW3nizDUJ+AAl9WlTjFEWvrAvGs4faMt1h81sk9OIXXJMcRcJ2Ml8+l1OkPXxAX0hnEQMYoUqeojXRmPIMpYzyNJtkZ9/LWT1Lu5O69K+MZZVaPa5fONPTz96rB5LFF0mBQ7RnqC8QzzE5Zv82qGNWqx3GxtNf7b4vEra707q88wKbOJA2tXk6jdPXSc4eHYF+ip4aWBjICB+Invr3Lob9YFu1Nrbgph7hR1CWhMXVy6kJOwjSnhaRAMhonmU701GE6nbSCcUjF4qQcb8dpTp/cteYW0p6kt1s5QCqeobO9nVMp85XbqfYnevIalPJ2rv0pKM82/s5do09jGlxIGDZ+vIHGUwXZvHmiUUoWLBDrmpfkA9OXyo+mL5bvv2+ZXIJXJVK9LcDNXfxfZ6q6pGFrbQb8GtPei1kYlQeNSU8i5nhJW3lSsil5HJUh+wc7VwdMBEHAtuhq66KrsZGU9uIPNnee/EJIOh4/GRXoqm0kk0yf9nKkorxs3WhLK10xl1gGtsZOdpq9XWFDpxe7YIDmxihOVxtKZ7OYu9kQdUL3vj/u7Va9ue2OjOfyrQh65+vdPehACjKG1+fOVe6pBNjMEy+25aMvSvlvhrAwGeChcWV8cWgZ/9akWXbNMvlXlbWb3nrg4mU+GMBoVtWmEQ3SnvGsU4Dx+Z7q0JrpMQByE1WbhKhzdPDm3ouEspEnrttNuBuEfZt2IQIHErCuHfbFvBs5HqOV2yo3dMCeKLSloGXrjmwRsdNvQCilMK31tDTH6MrApk7YEz+xa81psGvaYEund61ORthf0wCZmPfoxIAYjyIL+I6K3960ZE5FyOWJ+nVWAisYGPR2xRwwEg66NgZKsepU7j8X/vrJ1VJYY/HnSIDLfjgM5zcTcO4fT+bmCmjI8J0PLZMzq6qUORnwnrqYyXpPgoY1e7tQCQftGNgZ9d4fludRVTUxzytj5OB5rYll/ePHkA95eaEscB0Qr4YCfh/1e2tpr9lPl1Jsbxeea/D4SK16PFJHcvtqoC4BK5qEWlfRtKeRpp17vOiz0x1oI4JoC6LN1O06QEtMqIvB002e2pCLvjqSuzeXFb09CotaYG+n4CjYX9NOtG4/ShlPohsDjoODJi8vmJ1fdUTQdmY8aWsdQjHaCrZ2ZR0yvp44fUsh7S6qIUZnvsV6gOqNJ7G853mgrVwhod0Z/hjyM71qCM6UMmxXsC0L311DcYsj2LXCOb2N/rcUuNVZJWtwmBfru6jblkAV2JjahCchfJYXKLK23QuX6/1wNJ6VvDvq/TzaVl9SVgiiUZmMx8tkPylas2nFWjLRGDUZxbpW4S8HPCmaa616JLdvTRT+egC2dAl1Cdi7+CVc46LUWxRiqjTKpInu2srevZ00JuGNNnikztNZLXVkd68GXu+AP9fD1lZocxQdLSl2btoFmXYvlUcpcB1UOoPfDlB8hB7BOdDGHU9QHLE2sYE3uuCswp5nYAQCGrMlBVGH1XPD7J65WGzmnyBwRdQ8T+LaKZv7Xc1V/zYQZ5IH2u77rUugYg4qomk5EvDniWiOov/qN7EPSuUCsf44VTVYml8tiaKiGUzIht0x2NwJ5xbB5q4enYqDiW0SrhdymLsZ6bXFAowcWUJZ2I9JpMBJ92zplkUsFmf9cyvIJJNsSyheaTJU74Nnaj2Axhwv6inmeKrEc3VQvVd4vVWoMZpdL7xMw84aVCj41oU1iiCWH9W+n5rXNrO/PsXeKLzSJNy3H5a0QF3Sm4eUC50ObOyChw5A9QHY0AQNaYh1Zlj/6i7ctr2e6yxXQyKVxKQyTOgfZtDA/IPmLrcQEg7sivXsOL2Hz4L6FLSlYVKh554X8dy89QnUijbwa77zqfNUZuls5aCUcDxDSkQxH/WfVcqsfIl7mw2VI1ycS/pj51zLWkHCwf3OPrSk2DLUZjkiqroSU7lALEQUVcpUKWVyODutdFh1JYZ5os8v4p6VLVz9Z5sLbyslU+TDtzcOwyMehbMj6gWK9FYNcttUzIWdXTAyz+M6BS8g2gCDBxZRUZxPc7wLlUwioXC3qa38Ploa23j9qRc5c9b51JQX09oGe2LCKy09XrW06z2YxhQ0uoqWDNQsXsnO5a+gIqG3NhY3B16lkb3r2PhyALloPE6/IJ1p2N3luXILs+GhcQda0tCShLYkJA20NCV447XdJOt30J36kwNmKgHxDAPGl5KXF8I14lVvzH4q5nhCxDUHe8RyUjVPwwtt0C/gGWZ7E1BgI9EM7qPt2B1R7hlVQF1gkXwgEqH+tr28OFcp91jsQmU1urpKubOWyE/CYT58oYWzrA07kYa8oHdhjov5981YG9voOCPCx35yoeqcuVjsWbMwVXOVq4CPr5WxLUlKRiTY8aMjBK+/ufR0j8pAKRW7dYNUbmjhr0nh7GvyMP1CXgznWfmo5c1wZqEnedURdKy4C9u7YESeFwAO4DqGYNjPeRP6s2lpCyoRRYqKe21xgvL7aGvtYNUTSxg1eSz9xo2iIxJkrwOBhKcnGjw/fDwNnbX11CxdRcP23RAKvm1F77w2lg6ZHa+wLpmgfdIZDBlWSHvYotbqiawzAmnxFls85rCvpo0922qg44CX7ZuLtsipCYkYJmWYfu4QHGOwsLpB25GBvbGe1lxyFLrtpRa4sh9iayTPwuyKYT/Zjt0YY0HQR/HGKK/nFeBvzMDP+/PiTYvljsfgwGGVy0XUuWuwq89TmSuXyHfSIT77uf440/thX74M7n4dPjYCEMyj9ejX48RGWsx94EL1cuUb4q+eqNJLgVuXyax9wpfXt3OxQKhW0XjVMvnRM0rd0zvTWJ0eoeLdxMdXSMl2l3uCio+cVY66IA9KgO/tgB+d1bPLHY1ftBUMiXixva4RumIxHlmwmn/69tMwtAh32GivpkDvwm1KeQEmaYdQXpiKIf0pLCnEDoXQPh9OKkmqtZXW3ftortmP6zjd5Y3e3pGN9xID+QMJDB1F2ZABFJdG8Af9WJbCdQ2pWJK25iiNtU04bfXgdPXip7LLXVsQ60Lv2UVBW4bqn97G+ReNpDDiBUM0JT3mJqcLyhF0X7+GvVH4r+3If09CvRqFjQnY0EpHOs23lMWESCEf/VwpnFeCsz8GP2zE3tvMI7Oe5/YqwMv4FVUp6OpsedKrV8o/xRQ//ZcBODcMwRJQ+7rgPzZDTRRxBEJ+MoWKW/46XT2Rk6R3vizj9zn8R1eGD06qgFtLYHAAnmuFx9shkOTjz0xXv/Uq7HhS+fSMXqnLly6X6cblrvo0s793JoMeP4CaVADXD/Ss2yO2i8pKRxGoCHiZDU0tHdTsbmDuZxZQY1KoocOQ0vLD6oZ5dpBCHOOx6ZkMdLX2Sl83nhPe7/M+dxQu6nS2SO2pTXb4nSqTQZQFwUIIF0IonA2Uz6b6ZmJgPNe2KIsjFQRRB/Yi+2qZPXIQv/zh+xjQr4RwXph9cU81OlbLAlc8VeoHW2BQBEoCZH66m539gjwdMvy01CZvW4Z1/zUWc0k/VFbGy1N1yJc30fwBPxO/OkM1VYpYOcA+vlrC9wtX1Hbxu48Oo/CukeAKSvfEZsi3NqEWtmH6GT745xnqYYDKF6U8rvmXNofPDSwifGcpcsNADLo7VNn52nb0wv0sf7WZS1UlBqXk9NUOq1Ima02qKqWWKVhWcq/knzWdOQgP/GoXgTn9vOTUY3GsSkF9UpEEIpaPgqIAcy4cya+eWYfubMMtKjmieSzZfp8q4INQwKtQ3tGG8vu91NlsKc8jgjZXZCPhVbY5lY45vWDpVfnz+7IRK4fLO7F8XuJnog0SLXT3RykpQ/mztcOU7q68c7DWYUEiiYp1QtTl+svHIkrI+AJsyxrC9jGuX7JxGvtjmK1J1GdGs+f5TuaW7WXDCx9VSYDzF8nnBpXAhcWIEXRO3fDZaBeMvwBVucAD7WoR31de4rNVXdyd72NMkYYb+nmODASM8lS2X+1EHmshPVD47J9nqod/uljy/mrz4Rb4krIZdmMxfG4MbsiHBVhuNsY7aKEHByAjhBiJRikXRJ3eao1KSRXIPBG9qRr1p7mqa9Qn+JPryMf+2MTVixtx5wzAOprU7bZ2NbQnhYQvTF2nw/uuGc/DizYTjUahvQ1Ky70c7iMBWMRzWIRC4GSQWJf3sI/pmjX4jKKk/xDa8cp6nqrcFaDIVkSbGok7qcNUm96+XLHsnvr9RUUQzCVuCkckCcULIFCtTUhXgrFDyjjv3MHsiyuMsUg6gp01zo42jHiJmb/Zj1wyEH1mIfdPLFKvioiae774q6txRFFREACfTXcNEw0SzaBsIeY6pKrnKvdjL8nEz73Iz8MRpt89FMbamC+8gWrPoPr12rzu3437owNYY+D+p2aqe298WW79XYIvl4WYUiYQj+N+7hx0yIeVybIflvKCtepiOE+34y/SvKrOU5mcqvCWlNLPKdCLRezZ4Gr42UcGcPV3NqFmlPcYC+oYD9/ONsdLBfLJL0lx26Xj+fXCtVihJtyCQu+ujmVciUB+ltuMRbOxCEdRPRMZJlVeR/9zRjG1GEZEsrSxOoSmO45r2cLzFC5ugsY9bay89xEcY7I03hG+mdOzCwohEPTqiB3rfiwLolGsaBtOW4q7PjyFtrRDcUkprkM3o3CsQwQt2NmJrO5C3z+WVuB380R0NajqahxVpYwslWHDfVmbstf34wKWj6avn686rlshn1iX4b8mlVD0jWE4w/PRgD57H3x+LfzbOC+g6uk6eLQOPacCtke5btpiWVrnMGNmf/j8ENxVrehf78YKZR1/viwoUg7uo/vQf+7C39HOtgE+vo2Iqs5yyW9pE+pZ2dR8YOGcCpY+0sDMh/di7hqJ7u0KPpqjPpOG4cPKeWXJPm6/eSJPvrSd+mgcGmph8LAj6rpHBK+2INqZtcj1wYZdJsPokQOJjB7OrIjwr6Pf/H1XGOGHyWLOmTCKNes24UYChyM+V42moBCCweM3Q8vW9lWNtThtCS6ZMITzzx7A7qTFGWUh4jE5bl0Fgxcr/evdmMrRWKPyuE8pVSMiXiZ6lac7JtMMK/MdJvRVZwYCgkx/Qe5v1Xzoo4Pg7hG4WmNnssb1jybDf2yCb2z0fg/74Z5JqKnFcPVKBg4rZOBnB2OmehWjrLRA02b4+Ra4c6S3/61ogoeasba140YC/K7C8LU/zlT1OX73LQdutj+spZRyRORb/zGS6bethNnlyMAIKuUeW2UQPF6y38ihNOzcwdc+fQmf+e4z2IF2nJYIlJV7htjxwBvJA78fujohnQ0ny/UyzRimjS7BKbY4EBMEhWNOLQXNyfr+61JCgSVMOrsfr72+MVt5UXoAqxSEwpCX70nR44FWxCtmvX8vOh4jnBa+/OmLWbevlQsvv4hU8gRAKx5b81w9pk3Qn+5HA/A/h0Zm7dwroTnbKS/xgKtMzl2uUK0xiKaYOrCcqd8bijm/DCV4/etykrIwAD87G9qz2RX9stztT7aDZZBfT0AiAbSbdUaMzodvnwXf34pZ1IiEwlj7UqCEvw3x850FU9VLubiHTdWoahGDUm9902GllJvt5vL86AiP3D0B/f3tGB/HzwRQSpFMCmPHlFOb9jF2XCkfvHwiTmMUq6kOOjuOrEMeya/p80FJKRQVd5fyxHHB0ry2YQ/DJclL7YoNLZ6OnfPunehL4cVktCbhzwcUZ4YV61bvwNHZICGT1T1CISgugcIibyc47rVnQdvYgK+rFXd/lC/dNZPOVILSYYMpKgocN+vIiOcla0nCL3cj3zwbFbD5rlJqP6BVryqMXz9AvwKb4sFebK6ylbcYFVCTgskFcP9EzPllaNezYw/zihqgKAD9Qp5xZgReb4eZZahIAJ1LJczy1zK9BHdmBbo5gNWY4vVCPzcvna6uXTDNA60GvqWUqZ6r3Jz37m2rA5Vd2V/5+AAay8LoX+3CFPl6dImjUvdaEY8Jl15+Nqu2NPD5T13A9DH9cVtjWLV7IRo9QfBml3gwDMWlUFKG5BdAYT5bmhNktu+gXxF85w3pTiB0TiBDRrL0klZeCOc33xDEpyhubmD1jkYoyEeCYQ+opWVQWAz+7MLhBEHb3ITVXE+mvou73j+FGedXsKfTcN4Fo05IRVDKK0L47S24t43BuiDM8u3wy2y3dJPzeAG0JehnGUpLtQeYZAb+uBs+9DK83gzX9Id8PzpjjqzqqV7ccc7u1MorM7UtG4AVyOa2xdK49+9GfXgr1rI29hTDp5+7RJ3zxAXqURGx73xJzr50ifzLpEXyxIRF8sLly+U7t70s/d4WiZuVnCa7svcA//KLc1GLW5FFdXAi4BVR+G2LqXMu5JGntvO9r17DqIJ83JYY1oEaT/L6fCcIBtMDiHAeqqAIp6I/z66s4SJ/kq1pxZfWCNs6PPCqXuA0vV6u9DhgLeVJs6+t8wyzGaWw9KVNdBSWoEpKoaDIUw1yEvZEFhmA7Ulaq7EWt6GTW6eP4SOV5/D4qjquv3UaqfjxQeuKN8e/2uGFTXxpOJ3AP41VKpVT53p/vkNRbofwDQ1jltajblgO/7MLxhZBQcCLpxCOr0qpXiAG+Mgw2NQF/7waFh7wFsNnt2P9ai+tXXH+bYnD6L9epH519Qo566oX5avnvcDyNxKsDORzz5whXDd3GLNDBXylPs0zlStk0Nta2TjXJ1ZEfrk5xaduWYLzX2dijyny6owdy1gzRsjLU2zaWMfKJ15hzqXj+OI3Huf1ulbssjyc0goo7+dtycfoEXE0x4PEM8w9fwjDrprKwj3C0ADcOFhx9UCPpD/aaE3Conr4037Y0mm4ZKhGrd3EL5/agIn4Tz7tXcQz2owLdQfwdbWRqe/ijtnj+OzHLubBJzZzx2evojA/TOY4tqkrUOyHJ/chv6vFffFS7DDcpZS699CevTma6ZLlcveQPH5+FpgH6tGVg+Hzo6A0CN94wwu1fPiik2vrkfvs663w3e1IfRTSilQwwM/ODXJvYxf2TnifrbkhJEyJhfBNL4bLC+C8QtzCbMTm3i7cz+zAl+jkv2ze3mFERK2p5f+dO5Bx3z+fWV9ejfOTSdgDIl5QyNHAq7Wiq0s486wBCOfy5GOr+fm3b+C7P13C4yt2oF0H4nFMvwE9Vnp31+fjBDQZgbCPR1fv5a6CIFdOPZsX6+A3O4UnaxXjC7xST+UBjwNNGC8ge2unFxy+Ly44SjF9qCa4fQc/X7gREz6JWg05Cat1lvLqQjfWIdEuMnVx/vn2C7npujN44Mkt3PHZKygpDpNIHFva5iTtsgb41V7cx6/ADsNPjgTaXheiCjUjm1PweCfyq7NhekXP8S4phaeaIJaCHFFyMvUhzi6BBReiVrbA59bhlArtL3Rwr7a4eEwpBDOwuw3+azju1IpuoW0Z8QLch+bDmRHcRW1MeluBm2UZ1HmDVLwmKrdfV8Ki9rMY/8X1uP8zGWtA2MuMOBp4LUvR2SFMnDiYQCDAE8+s5F8/dTGTzhjIPX94mWRXA1YqjiksQYpLPSZBcpWeeyVZHcWCcYI+fvPCNm6Jprhm1hTWpoLUd0Jtg7C4Mes9yuq+OdVBW4qyAsXkfEPHmo385PktpH3WcXrVyME54FY20yOeQLc3ozpacZui9A+F+c95N9C/IsgL6/fz4X++hoJI4IRAW+yHlxrgv7aTeWgWvhGKR1U1X+yt1x7hCYnjyICkhl+cDVNKs6k8WXVoXB7gelkcEwKclNjNxaMo5dVDGxYirw6+edNwuLIALirG/dIGVHkxamoFVsb0VPvRynN+ZhzMrjh2ULH3HelnlVvxDQkZXRFk4e9rGfmjN3C+dyb22EIvsumYaoMrhMKKWCLF039+mbH9gviMxU9/t4pF6/dCnoUuzofCYiS/AAmEPEnW20hDjtDURnmZBfE05w7M54qZ41FDBlEnPprT4Ga8lW9nsVbsh4GWwd9Yx/JlW1myowlC/mwJqqO4lnM/c35l10El4uiudqSjHdMSxcpoKi87g4/fMoU9TW10Eubq91+Am4aMc3TQ5jT8Yh88Wws/24Vz3yzsswMsfKKW918/kMSR9NpcoMvdr8iQl7tY9ekRDPjUCMQRj1Xozg5OwZwV8J3xMKt/N012UlqQUrAvDje/DP8+EnPziO5YIO5e4xmRPzrnkNsymD1d8H/1WIsb6BjsZ8Y71ogtS5GZjqSMLQjw2BMtTPjKapx/H4M9o58XKMIxjABjBMtShCKw8uWdRA/UM2FQIZs3NfHQXzfwys5akmKgIIhVmI/k5XlUlC/guVq1Pqq4UFph0i5+4zJlYAFnju5HRf9SVH4Y26dxHcHEErQ3trJ5ZyOv7W0jahQqmGU35BhPzrho10HSKUjEvCYrHTHoTFIQCDJz8jDuuOEsivuH2HwgysgpYzhzfAVdncfdMLA05Fvw+93Iow2Yh2ZgTfDzxBO13HbDIBXPzfmh383pt9OXyj+F8/jpH8fjFoa8wh+ql2BNZ+CyFfDVMXDVwJMHbu7zj+2D/9kBS2Z4blUnywM/3wBfWQ/zxmEuLkfa06g1neg1cdjSBZ0OO/OFTz15sVr0jnYQzEnerTEZNDbMw68lmX7XctxrytEfGYlKiZcZcDyjLRJRdMUctm3eQ8ikKAvY7K9p4cUVu1i6ei/bGzpIuxlQFoR94Le9NjMco0lFTjfOuN7LgqBPU6g1USPEHNfLF7eyJXUO9Qcfto1mVRbH9TimlAPGUBIIMGpwCZdeMIIZl4yguH8+B7rSWJECxo4f4mWKJLxFejQpa8Qr8ZR04IdbMPUO6ncXo/pr7v3UGj7z6/NU5migzT4IrZQyZy+VB2YP4I57xnQX4TzoVjpTcPUK+PYpStzc55+vh69shEXToCDUa7MwmK+vx3qmHTWyCKJpaE+wH80LeT7+NiDJwvtnq3bmiX7HW1/mJvTxAxK+fiA/bjV84uOvgMngfmks1qA8LxRS5DjSVyv8QeiKurS1thPSLiVhG51IsWN3Kwd21rNhWxPba9ohEyeVdk6oAEiuf5rJMmm5cG6tFFoduVP7UTlpC/w+Pyoc4ezRxYwdWcGIcQMYMLAQx2fRFHNxtZ+y8iKCfkgmpecajqLL2hoKbHitBblnO+4FA7G/O5Z00OKrSql7vJzKQ4K+DzHIwPNwTlnMkk+N5JK7h3X3+zsIcLs64f2vwB/PhTOKT0FVyP6MZeCWlVBuwRfHeK0t1sXg1Sjsb4OUYkPGsFAJz48P8dpPzlFNuWPkgsnfFT1be0sDEfk48N0f76P8ga2YygFw02C00l6aD8eYLMnOtmVnBVvaQSuhKOIjPwQBQLvgZBwyjntKsYtvpoSUUgqfz8LyW7jZColtUehKZlBoQkELnW1eIsgxAauVVzKpIwX31eC+0oH19XPh2kI2Ap9VSi3JGmKijlnEQ1TlAvSjc5V75gvy3N2juPzTQw8Gbu58C/bC/+yEpdO9TesUOt1267k1UfjqG1DThYTDNHQatvgUSyssVg6HHTGDTI3Q8tGzVTtApYhVjReLC7x7mg1nPWtKKWVEZBTw/Y1Rbv7uDqjvwHxoMFxcgZZsHbLcaldHPlY3hQbguIIxXhyC0sqrE604tZl/U/eY0xgkWz9YsC3dXUTHyNElbE4lsLXXoSeZQZ6pxzxehz5nCOqLg0gOCfOzmna+NaJYtR+d8jpcTUAp8y8rZcTiBNWXV3DO9ycgplc8nZvVGypfhjMi8M1JJy9tD114loKaLpi7mtTgfL4nGVIdaQY1OpylhDOCNkUZIVlq85f+in9+6BLas5Pz7gLuoXpv9v/XAV/9YwMX/WE/6ATc1B/3wjJU0EYnjFd1EOkJQj+etIR3vrjriVyHcDCDF7AgqKAthVnciPytCatfMXyiP8wu51Hgu0qp1YfO4bFGroPS1Uvl5nbNLwsUZW4Gqb4IVRj0LsLFY1EWHoB/fQP+chGMKjw14HYzgAJ/3gv/VwP70jAoiKR9qMIwzCqCEX4YGPCSbP/QAbE2frdkhvroN053ztlboTrktrjFIvYseL+BTz64n1l/a8dKx+HsMHJJGe6QsCdE017EfBbxhzNQ7+pxCBGRK4zt14hPISkH2dEFL7ZgbUlD/3y4vpiu6/vzN+AXSqmlOcACRp1Afa+crnjbizJpu+Hl24YQ/nh/3BtWYt06GD471kvc9CvY1QE3rYKPDYcvjD050B5pU/vRFrivBj44HK7tD/fXwMYOzAPnI6Xhg0pNyCO1yPe20Hj1ECZ/d6xqylF39rvxOfbSdy2llAMsABaIyMUfGszcp1q48tk6zvhpE3aJgjOCMC4MgwKYiI1Y2jM5XPG6JB4UwSC9TJIjiT1FTwyiOsmFLYccLXcsdchDzP4nd3DtAVV09syuQEcavSWF2hJH7UxBXMGIAO6Xh/L6tBIeB/6slNp0iJp1wvUgN1V7p99p+OjkcsL/OhwHjf3/RsO8zXB1fxhVAK82wRfXwZXl8LnR2X4e6gSk6iE/k65He61rhQf3esmzVwzy/rYhCrcPQpeGvVBIn+6OdTBNKZSGRJFLsvd57HezIMrGNXjOE6VcpdRLwEsiUnBtKeduijNrcTPnr2pi4ittlIZ9hPtFYEAQyn1QqCGc9brk0kEO5SYPm+XeHd9PIGbnMKAeRHdk35XDpU8uztUFkgIxQbW70JiB2gQ0RyFu6Cz20XhZf16/rJRXBvhYCqxVSmVyO1N1D2BPSgOqrsRIZaU1LuWOPytiCRrlCNw0BJ6sh29tgguL4We7YXYFfOusg5NI5Cjqj+pFfSVczxPala1WGbLglTYY6IcrBiG5iJIRYVjajLx/COQFEONiOtKo5xuwHu+Ecj/3/vt41ZXLc3vXqgrHUSEOkixhBTEjRWvbGf79jQzdLYxQhkmWw6hQiNKgosiCfG0IWqAPuWOFYKFwFaRVzj7q3qiMNul0+ESlrQr441pp6cVbKqXRAr4si+b2NtRccESRTCs60w5tiTRNrp8tyrDx3Ag1P5zInkCAfX6lYplD7ICsKnVKOfbz5s3TS2bN0ktnz3YmvyI/vrSIz/9oDK4jWLaCfVGPrirQcPtwmFbqUdb9gl528NHUhIzxABrNvlKmp5Yb4tUm2xNFqt6AL41FXTsIB+DFRvS/bkJPKvTiEVqNV2GnOUHcL/ykqJavTtiIVFWR63j83gLuoQxENai5CsNRIgM+uFYiu6IUmgxh4+J3JesNshEnhSWCk8nQVRaiMKMpdxX52qBFUtrKCyQSb6wdl1r17D2IOVb4pyilFJbVmnfjXf9kRQoTRrKeDQfHNnRahob2BEk7j3yjUJaFEQdl+3Bci1SBTWxIko77Z6vkURRSLfO79wNRp9iDYd68eXrTpk2qurraBcXll8y5zJ4y/fvNt3zl3B+METN7oNaZ7Fa9oAZ+tgt+MsXjn3NdlUKWl0sWypbdN+IZyDHHK+ySNge37rI0+BRiKySZQZa3Yf2pAYyDO6bUex4tcUhmiMUcmh2b7aTZ5Q+wuVjxwp+nqvXHMnDf00NE1HxQOb1tQiVS5eWZy/G+d+lSPhqDypAwIWAT6tZIFYLr2m4yUXyijiErHG7zmjp1S1VJGjpTitUFNr9//hL1t+PciOpdg3ZCJTL/TQA194wrKyt1dfUEgSoDMGfO3HNcI//m8/tvHVJaSPTyu2gYPYX7zzIMytNeN1Dgw694AJl/JrQ7B6sBHKL25H7XymMhfBqxwMTScCCJtTMNa+Ows4PmoOYbGl5rzzDTdXD8FjsjAbbnd3Hgz1eqjt5Bdb2r1/zdAfdYQJi5BGvpbOUc+qebX5ZJDQ7/1z+f884tgKF+r5aWOhL3eiT+Sh1ulRxqtBigw4UdKa/ObVeSv5yZz6d+OUU1HtHKP4HFdmrS1RtXXTX3/Izr3u3z+T5QUdEvWNGvQkKhoLQ1NOrXZt7NxDOG8bMzveIpGq9Y4PtfhpsHwAeGY+Kul/lw6HRkGzSKz6u/Iq0p1N4UekcadsShtoNkTLFOKxb2d/hd9Uy1+1jXXrlALCq9fmpVR1GH/r6Bm62uM+8xKfprAdPiigHGsHd8ADpc7r9wAAOuLsDJ86HTgjqy5/bw6oRyqKOg26g7HHSWJ4FMYxL+3Im1vZEVA/x8eG0XpdiMtAy+gQHWLp6h1kt2sZ00eLOFWDZVVyuqq6muru4uzjBz5oeDPl/XpSLqE/5g4Jry8vJAeXk5kUjY7ejotA7UNlC7YwPp/HLcr/xR7hrpN3ePNt09ftY0I59/HS4biLq2AlMa8K6QHnVAEg7UJbB2p2FbynMstCSpSwmvWrAoz8eSm9az+VOf8ozKygViTahENuXwVw0TNiJV83P73fHv/+8RuGrevHnqybqB1ppffypz+VK5tlXxwxFhxpWHoSsBezvh/GK4ZSAmbtC5mFPU0clHMV44pNIa2/b0vnRSugtmqN6tIuUghgLBy7NyDea+fejaOK2FAQqLIli2hu0dpGIZ/nhtkM9XXUjXvPnzVVVVlTn2c5unKis3KYDeUjU3Lr20coLW5nq0rgyHwueWl5dTUlpMMBhyo11RXVtbq+pq99LStJ9kMobT1uSWXP9Zq/AL3+bjpTCnHKMU8lI71r17oDXN7gF5jJhY6O1OYe3xvHUZ2JGAfW2YuOINx2GFz+K5gYqVf7xE1R4qSas3IrkU89PhxHnPAzW7LfYuA8OcVTLVGF749AiC15dgfD5YeAD17W2oeWcgRUFUReAYvGQvAPv8nnjJxA0dbS0kY130HzbSK6xle0XTj+VCdozXhWh3F+Z/dqPvnQwTijEY2BNH3dOEen0vf1o+k1vnzweY7/GtmzapCRMmCEBVVdURCbor18i5xuEr7qtLF6g/fLtc5Rfd5Ld9FxYXF+cVl5RQUJAvlmWZzo5OXVdXpxrq9tHSXEsi1o4Y42rL0pZtK7ejo33A1/74F3XRpbMrNMMA6lM0BuA7ky0eWCtcm1Zco1KcpSHfCCnxsV1cVoSDLJrcwYYfzlGxg3R20BPmH8wInE7v43tPCziCDgcw88Ybi6xkYGTAuP3avvDb//z02QXnfXigcVy0rfCClQs03DIUhoZhQOjEztdQsxuno4NBk6fwo49/DP9LL/HZlStJFRWRaGykqKLiuNO5vcvrw/DDrci0CvjiGFTG805JZxL3rk3YdUkuW3axeuFYx7nuuk+Gk8nmQW6oYIjeteYM9+M/+Vy/W2aekV6yluATP6O4X3/y8iIEggE3ncqo1tZW3VBfR1PDfjraGkgmot2A1drrgiJKPeL67O/s3rZt/cfWyMCtXZwrBj3E4rVHZqp9B839YgnWOQQGFJP5z/NUXA7VT7M88VvZgdJ+T6C018rdtGmuqq6udnNb6RVXfDAC8SmOw3TLUpdYaf84v83gQNnQoPh8TM9DjBfIj5NNO7lloIexAt/xWXvjumjLYuNrr/PYhz7Ep/75i7SueJlz29tZ9fWvsX7HDiaMH8+0e/4bwaCOUOopJ4gLfF6u2th81I5O7z0bcARVEHStC4ot+dNji387Z9qV601RWbOk03GDcRXa0koFRKQMJWWpTHuZPxCs8PmskrwzpqBj+yhP48qYoTo8cZKRVIL2rqiuqamxmhrraG9pINbVSiaTFMBobWnL57OykTvPKlE/2L5316Ic8H57rqoFag/a4isxldXo6o1IlUfbJQ96NnhMTvVJeO/+/oGrlFT3Iu8Brryy8gLHlUpU+upgMO+MoqJiq6Agn1AkTFBDtHCgqQkEVKEflfM6tKe9mPAif3cswHG3HK0U4rpMu/xynho9mg0//V/mVJRDaTGxJ//CyIzhrPlVXolSxzmoU+WhW1vY8ky9gUGvxkDO5+8lTShVbEGkoHjY8DFjhiWsABjjuT61xrIsr+OHz4fP78Pv92PZtvgwJqrSSpLGClYUs72x1Wpa/zIdsSixrhYyqThijFFai2XZllLaEmMMIs8g6qfb9+z+Wy/aleq5XsXxHC1XXYnJgbH7GfSufnOEZ/MPD1wRUXPnztXxT/5mmFNQ+Fmzfeuf+dHHKygb8nmf376kf2mpXVxSTCQSRmvtplIpYomEam1rVs3psC4KafJ69fvdl6X3C2wvVSRXseZo4DXGoLUH+0BBAcNnzKC2dh+jQ36ijoPtsymYeiG+MWPJpDP4/L7cFw/yj+aOH7S8wnjFfmh0oCvt1SqQrLe42AZfYbEZOHSoZLSf3iXsjAhiDI7jks5kVGdHp4rGYyrW2W61tbcTKJ2Gb9Aotu7OkNn6mhAMixIRpbVl+WytUBjjdhhxn9Ba/Xr77t3LetOvvb16xwXju6AJ9bsZuOpTv15jV1dXZ6766oL3Bwv5YnyH9anIwKHhfkNHUFxUgG3bbiwaV/V1Daqzq9OKx+Ok0mnSbQ1kCsdQ5oOYY/D7PPDVx71SRCGrp+v6URdNFrRJx2HNU0/SsnAhw1a8hL8on4TJELBB2z6SOzfw6g2X4SsuZ+DMWZTP/SDhoUMPAy/09PPN94FPvKTQwkBPa1JREBWll696FYXBsmxEBNe4uI6Dk0mTTqdIp5NkUkky6QQZ4yKdrSKD1wtnDNF26WjRliht+5USgzHGiDGvidJ/Etv6886dO3ccAbAu77HxrgRuZWWlVV1d7f76U+dlrr74iqsz995zp3vrFx0ZNCo8ZMZ1Uti62zS2deq2lharq6uTeKyTeLyDZLxTMpmMybTsJ3jRLbogiKpPCk0Z6B/y4jtLfT3B2McCrdKaLevW8vRX/4N+r62mn60J5oWxI37A4Goho0BJkkA6jt3YTMMDa2hZ+AgjvnYPxTOvOKgje06yBzVEbAjhdYwsCng92lwBS8AOF7LrwG5xWw+I8gVUT0Zyd4KQ5DhkhQLbpzSOtts3KvFdbaRsrCY4MC1u+1os+wVt1FPb9u1eBWR6qQTqvQrYdytws+7JanfOnDsGgPNtbOujw2P7aa/bR33ZcNkUH6QKNz5utSdcoh2NRLtaJJWIGeM6CqW05QtYth3ELh5AgS9bJNrxgtA3R2FAwNMrw9axQbv5lVe499a5zJIUA/qX4igBcXGUi1FeNErQAsuywLJRNthlYUi3sq/qswR/8yShkaMPk7xBy+N0wz7Y2AFj8z3JG7Kg0IJAJB9/8UCVaa/3cpCk26Ha4+/oVTJdlEZ8/nanfkujz/KNdYuHdVnDZlydv+Snr6zpASt4WooAhr+D8S4CrmTJdOVee+1tNziO899FJcUjBw4eLIV+LV0vP6vrym5QlhlOWztE964yaaNEKyzLsi1LBxAxTYhswB95MTB56tXFPi5UShlbeW6gxjQMLPB86TlVQR3q31WKeGcnv/v8Z7mAFMMqiolm0hglGEvwWYqArdCW8sIStKBtQVugcdEFYaSzlZYFv2LwV+7pBTxvRGxP4pf6vI7lWc8agiKkhXBIowaO3Sk7VjsaCRuUrcQ4KFIiKg4SNca0aqX3irBdlNnt+MPb0u7OPUVu8gM6FK7fsuSnL3l3dosF1Tnu1+XvaLwrgDtv3jxdVaWMiKirrrntW0b0VwcNGcCgIYOcWGfU3rhjr2pvex3/xIm4/SfR0W8abHpaB4r74zpOm4gsRHg8o2RFze6dewCmDxp0YaENBo3K9lMTx+sQbmtPwh3RGLMsVj75FGbrRkaPG0p7JomyFT4bfJZGWYAWlCUoy6szorQHXGWDth2kKEDqwAokk0L5vMqMOXEZsryIqbKA1xknV/DPCAQsZQqCogs+8c3/aFzww4Vy1gX5qvUAactyM+lMptgpTm5q2hQ7khOCPXuoW1P8f9kZ1VAlUP13BdZ3FXA90FaZa6+9vfiqq277v2A4fNOQwYOlpKxEavcfsOvq6uns6qB59xpJ6+Fi9ZuAdcaVYjYs2OvE995rhYof3rZt/e5eUlNXqrnqQMqkulxtbOWJ8g4HugyU+rszDo7uKFiymEF5fsQy+JQnYbEkC1jP3as1KCsraS2vZAO2B2it/RCrI9Nci3/AiIOO7cuW2Cz2w/ouz6MmeKpw2kV1pRShwlD9LujgjdUdvSV2HXW9iYpDekghLBDNaXKpvtuHfidPXllZaVVVVZn3X3P7sIzjLszLL7hpzJgxTkFhPtu2bNN79+6jqb6GAzXrTcpF6R1Pa9VRq+3SUZY194G7d+7b951t29/Ynb0PC9Az5y/R1VS7tugnVnaiGxOYUj+mIw2prBPgaGJIZSOkE4kEJUMGELJd/AEFfkH5wfKDzy/YfsEKCHYArICgAoIKCpZfYfs0dsBC2zYYpxeueoZroCTguYnjrteCtMgiszKKak6xbXyc12Ce5htf14eANPfK6ao5A8tzdc9V7j8CaN8ZiZtt7V55ZrWqnjvXvfp9t45NpOSxwsLCCaNHj3Yc17E3b95CZ0cHTXU76WxvdG1fwCIQdky09oe6q+klN1wxyG3fsgSwsiURux/W0qrZBhE1eyMPLm3j+l/5eN8tLuyPQZmGkO31t3XlCFI3a/q7qRgSbUH1L0ThYveWsLYnXZUlkJW0Wns6r7IUyrYQcbAKy7CKB3QLyByrkDFe/lWp38vBqo1DUQD1RBe+5xtJB4N84ecXqujR4lD7xtsN3Gxz4pxEqAauvf2fRzqtDU8UFOSPHTN2tJtMpuzt23cQ7eqgbt9mScajxh8IW8aYDeJmvrCzvnUxP5l1QqermqjSX1wht69p4+s/bOY2k2LwxHx8Pu31zI06Xk+Eg8Jts22iSgcPJLY2ji9UhOMIdjdYewHW9rrcKEuhtEZZ2pP5tg2pOP7B47HCeZ5x1qvwe3vaS2mJ2B4l94tduA7E4javh1y++dwMtagPtO8WVSEXY1qlzPULEyPOXiPjb//ab8/iwObHCvLDY8eMG+cmE0lr29ZtdHW2caDmDUkl4wQCQcu47v1p48zcuWfPYsCicoF1pG7ah3l2RNR/T1OJF6eq/yiLcl4mwEPFxWCD6wrsjx/966MvuZQmF5Rf8AXACoIOCDoo6ADYAYXts9B+Cx2wUQHLy+P2KVTABg35M+7sYSroMcAOJLyF4lOYokJoc/kmMOVDb3DF8zPUIvpA++6QuLk+v3eslgF7ktzT7pprBybxb5021+TllUUmdmw2mfZGa9ueemKJKAdq3jCu42jb9uMa99937Kn5QS8e0qV6LtXVJ8IIe+D95BrsX5+nWi9ZIVGfle2hpqE+6XUML+9VoDgXIHP2ZZfyXL+R1MebGFwWIelksH2eZNWWAkujLJW18rzlryyN8gVwOw6QN+0jRCZd5klb3dMYenfMy3i1vaxjCXge4v3PzVS704vF7pO077DEnSeiK0WsmYvFnrUE63MrpWBvjEcnVXD7TyfpwgfPJfTf50ciQ6663rx4yd36jfwxpNoa2L9plbhitGVZKXHNB3fU1PzgEE/PSbozlLTtwiCiMGQyhyTybe70yP/udHWlMMYQKSzi2q9+h6W7k2TcOHn5QXQggA76UUG/13Y1YKMCNirgR/s9r4YbayA8ZQ6lt3wDxPRKX/NSznfHPNCSVcpTDlgamZfV+/tA+w5J3FzeVO8yOQLIi/LBEWVc9MkSMiU+7KIATA/AxUVGVxfn87uyj1M/8nyxH/wmZtOyFpNf8omdNZv/kr0+581RFx6A00vlQEfGc57mkvocA2vbvUrb/bNxuVprjDFccO21GPM7lv7qa0xJ1lFSoAC/V/gZLyjGuAJpByw/Vn4xhTO/RNFV/5ytWSZePRCBmrgH2t51HRIuujMB2mZ/VZUylWeK6oPjOwDcygViVSnlauCml+Ts/WkucjXDLY3TnuR9oxVSEsDqcFBdnbkcfc2tQ4Ury4TfVUwyT0yothKLH/v5yq++/y/nfvJXvjW//lTmTV9YVq0IwObGKEQL0X6rp4+ZEXij08tOGBrxDDatNYjhoutv4IzpM9j14tOk6l4jEG3Eb6LYloAVwMovwtd/BHbZOMJjLkQX9++mJ4woWtJe/G9buqeBnQjYFtKRRnUkiBZabIFs4HXfOPHN9LRJWqVM5Qq5YI/LV23h8kGFhIcHPb/8znao6YCKANw22GtiIXjxsBUBr1AEuObROkt/r4bNE9vrZt53zYDm7P795kLosoZh5WtS3trFhg8Pp9/IMJJ2D851zGRjY4t8Xin6PB8EMAQCGgsvatp1vDKlOqtrKLunOIYA6bQhaRSdGUVr2mMu4OBu5tkizO7SDvTj+1j2+UYunVuJOdEkwb5xmiTuzHliVynlXPui3L3X5Z6LywnfXgqTCnG7w1Md9I4Y6uG98MPtMDwMtw2BiUWe2zOUgdKApa8uRR4+wPj1kQFng3q2slqsNx2krJRkF1bTxUvk2Y1J7hwbxqQOqbjty4KrLQ0tKQ+QWmkv9VdMtm2D7lYVugs65/LXlUKUxs1WbrHo0Wd7o1Frr3L4G3GU1vx57lzlerVfldsHx7cJuNneAc7VS+QL7Rb/85kB8KFhuHhp+Va3IWTD2EKYdxZ8aBj8ehd8d6unW946xIuQ6nQ8bTboNRqPvBU3G7L4+fpWPnBeAD0g4pXp14eAy+7lSM2WjQFldZcR6kGh6mkL02v78h3SHrT3cAUiGlkdRe9poa5fAQ+DqGr61IS3jVWYuVjs6rnKvX6ZfLLN4n8+PxDzoRGI0VgmWyGxtzM9141xRAF8dwo8dL6n587fBP+7HYyD7Eqh9kaJDRI2gJdrfzpuskopM09EPz9drezK8OCiOBqDc6QaWHIIPg/ytapDXhwtaOAIzdLFaxXRnsZdGkVpm+9Wn6OaKheg3w0ZBf8QOu7MxWIvna2cG1bIh2od7vv8ELhzuFfS01LHUzk9sz63Yta3eOAVwZQUoDd38F8rZ6l/+0a26PBppDw085Gb1tC/Jc6K2RUMv6YUN2Z6usu8VSPXEccWnAebsd9oYeE3p3PdbK80fJ+0fTskbg60latk7h6H//vYQNSdw71atNYJPH2VBW2uxOakUvjDRZjiMHp9Mw0zQ3xfRFTV6b7TKmXmgXrsPFVX5OO2pc10LGzBimic7tSZ03zKXA/ggAXa4FQ3Y29sZfOwMB+drZSTLZ3QN95q4OZAe9sKuWlbit9/eADW3aOy/qGTFFk5p5MrEPKhvzsBt7SQ8pUp7kApqTzz9AvBKqVM5QKxHp+qVoUdbnq+mYY/NmMnM7gRG6NVT93anN0lnMQr+x2TbVBtew1G3IY45rfN2K+1sHYIXPeH81TdPPHKQ/VB8C1WFXKgvf1luXpDmj/dPoDwl8dg3GO2ujuxkY3UMr/ci/71LtZ9ZRRT5w5ViVwro9N905XiFQi+4UWZ0Kr5WXmYWZcUwIQgUhTAKFCOiM6VVzpxAiPbPhRljCBNKazXE/ByC8Rc7h8X5f/931Wqdd7pVoP6gHtM9sC9Y5VctiHBY7f0J//r47xsKnUa9MNsfQHZ1I768DrSw+CiP89Sr7+VvvsceH/1K/E9NJ5PZITPlAWZOLYYBvmgSHn1sY7ZQ+KQ3HYjEDPQYmBPCna0YDoNL0Y0/73oEvW4cPSymX3jNNNh2Yl2P7Bcpm5J8qcbK8j/+pjTB9qcpALUwADSP4y/Ockw4PVcvds3p2jmKhmiqMSrDOjVzzWVC8T61FyVAX7xLwvl96/ArBfruJRY1xX+dOYsKxAUpU+8/YkYQzoWw8nPW44//ELE4tkV01mhlJKscUjVfG9Oj1ypsI9dOC0Sd+ZisStmIUO2Ury8jlWz+zHye+NwRZ9eSzwnuGJJ5K6NsDvBB1dOVw/lJP3JEwiiN1WjjvXd3j0LXlktvnN3Yazs5yeeOeXj6Vj0Xje/wlXaso574ZL9zU0ruppMQUW/6a+tfnmFAC8s9hrEXDZbOcdtKZGtIOOVje+TyicP3Gyp+hxVM3Ox/LCohP/3hzNwIn7sN9Oc7VjPvz6G3LEehcuVL0xXz50scA8tjiyImruYfq0RhiQSjHTSDFQByrVFmTgUIxQolwgQUgq/Mo7fLrbpfOyhgvaf/VN/HckTcd0Tv1OtUOKj7Nt/3Rs4Y3LSjbtGlJU2Qkpp4qKJKYt2A63i0KwyNFk+9kd87CpS1P5pmmqVo9xL3zieqjDP6zQIyLUr5AJtMXtfJx/9XAkS8WMdMeXlTe/mnsd0exzVmqD9PJsdL3CSDohePV6veEmmdWW47mKLC/0uZ0YyFPfPx58f8NqI5tnZbjzae9l492SJTUERrBhZyH0GikNh5WROPDhNaYXrCHeOKx7afwwkEhYOHu2XzjbUToqXZxZ1oSsDnUnoTBFvdGm4cJms08KyIsPTVUpt7n4efdL32BI3J+HmLRb7ZZsfZBSfLQria4/C/efC4LyTpCJOTuK6X92J9fRe/vbabK5TvdJ8TkSPRSm5bomc3+GnKiRceUYJ1piQZ2iVWpBvYQI2Ymfjv3uFHHitxxQY4xIMWWzdtE197JrZKhwMem14ToBa0FqTTqcoHTyU+596zgQDoWw/JJ0rsy+5RZqrTZN2UXEH3eWimh3Yk4HtMdjZQaexqK4Q5lVPUwdOqUr5P4rEnblY7OrZyrn+eem3ws9vjZ9rPlECdUncZUm0rT1e6nRHnucYhZ2dqKUNZPr5+KVSSioXiD6RRId58zxJe91KuTIBf5pWRP5VBUj/EK5tgSPorLNDZ8STfEeLDFBYxLsMwyeM5erbPsRjv/kpZRUVKG0fs0O6UgonkyGRSHLbXZ8lWBjRnR0Gy9JHxXzObRz2Q55CBgPngkkXwa5iCh7v5OO7Orjkfavl2r8otbOPQjsCcLPUkHPdUjkn7eMPWJzx6XKcqwdh/WgrVtD2MlJbU14hi7dgyIIGdDzO3i/YLH6GE4xP9TxsctXVUpBw+d/REfIn+slg4UsJlmM8jjhXwiu36KRXmGFvYBm8oJpEXPj0V+eRSMRZ+OifcJNeDY4jgTAXVh4pKeNjX57PNbfdTmenV8bJyMG7U++YnJxN5wo4xguxtBRWGvBbyLkWmUQ+4+o7+L6IVKr5fWA9CLg5uuvKpXJzyubXXQ4ll0VwL67Abk17OqDjepPcnPJqX+WdpvBz8ewZ6mPop/bjluUx5PcZbgIeqKxGHy+kcR6oKqWMeUUmBhzGjvIhLRnsulav4MbgkJdXFrI8gOR6deUKguTUhlzXSQ/cXtaCHQzyo5/9mNfuuIMd61cjrjmijBYMvkCQSVNncMZZ44jFhbyA7l4U3R0kD3nlDFJfliuOOVCX9JIpuxxUxMI3UmHqhGk3LKKCKtXQpzL0Am6VUubqpfLphI9fTArC+lbc8QWeEaYUTMpHnqhH2tLoiA8OxL3y8wW+06MmWAru2wsD/KgpZeg/7+MuEXlInUSon2OwfBoDWJZCgtozfDamoSbmdUMcHIZBIW/RBS0PMDngHn1ZwVWXXACXXHCiRC6lYX3Uo5ns4smYnnahe2IeYFvTkDTeNQWzh8i1vnGtrKCe37slyj/20Ncvk4tiwv9elAd3DsWUB7EWNUEsAy0JzOudqKiFfr3Nq3BogLqEpzacDmnblYY/1cJdI1A3lSKimXr7K1yQCwA/1jGqsg/Rn2ZLwqGhVTC2QnKt6v3as+Bb0zAiAsMiUBrwahr49fEoPYWgcI3Bdd3jvowxiNLHtIIt5S2afJ+3E4zMg/5BaMjWEAtm4zeyC9o0uoiBzZEmvK7hfTpuD3A7XD5ZkYdvTgVuGvS1A7xerv+6FvdrO9BPNNJSZHjxsSboSCGBbL5WYwoak29O2irgkX2eFJzdDzWhEDO5DHt3ko+cGCeipHKBWM/MUE1a8/sdLjrh4NpZca28Duqcke/tEif71BVgZcvYH++Vq1x+oos29xpf6DXNdk1PSUW/BS1JpCaFsuHX1XOV27vjZN8A7cCoAX5MxIeKO3BWCXxwKE46iJV0qOmn+ZdQCLM/jnxnKyjjSSuAlrSnkxk5NWmbduC+ffDhIV6lcDR6TgFEXd73pTUysEopc1C/gSOM6kov/bxC+EFLBxteS+IT44UquuJJ3t0xr+yS5t2TaiDZhVuXgKa0V+vB4M1tLE3mdRc7leThqc9RPU9En4oH8e8auAHYvN9F74/iBhXOykbMX6PYyuWVfoYPNMGnyiLM+s4o6EijvrAeEtlCxApPl9wX91K9T1baPl7rfe/WwT1Cbk4Z7uBCKtbEqQQ4rqRRXkPIh6artrCPm2tj7F4Zx047OP5sZcSWNPz1AHSke5iFtyL+9kQWrKGn5+3+ODxR22M0BjTSlsR5OY2vrYOl/X18ump+ti9x3zj4sV+1XEZlDH8J5DExALQlQLn8YWCMLx3I48HiPC7994E4wwqxm+PwrU3Q5sL8M5AheahcJqtfw6Cwx0Ic7+HluKdrXkIuLUV9aYInHbMP1Hx7J/qRvax+uIKLJ05U6RMJb+yVaTy62fBIYZhzJlqYQSEwCh1zvFpdF5TAWUUH94AwHExTnU6gcoTjdmVgdRu83ub9HrLAGNxdMawtBlJJHi1J8LHqK1RHrhJQH1SPQENWviblLTHmptKUFAV55cMHeP43g/lrIMi1/zoAZ2QBdmfGe9h+4Bvrke0u6j9GwzmFXu1ZsgZR/9CJ0WVL65DPbETNKYV7Jnt14SQbA7G+BfnkJuhvcfVfL1YLTzRmIfe5Dy+Wolo//2XgE8NDMDaAW+hHpQ065nosw4R8GFcA5cGj66BHaix9vO0fdXAOWm644lWz2dwJ27o8RiHfBkvhNiVQWx10bZSErfju89PVN73A9D7QHsN0PpwbvH6Z/KnFx80fLyNzzSB8rdl07aAFTXHMj3aja2NsiwvDPz8K/xUV0J7peVgFPq+XWNA6+AFmjJfNm8rAN7fCxnZ2OIqBvz2H8BmFWRVCgTK4d2/DerWOB1+7VN35jZOIYe0d7zpnudyYdKmKhJg8zA/DbUxhAEkbdMJF+bRXO2xY2KPLyvyQ7z89E2uyXXUak54qtS/hpb0LELYQC0xjEl3jovYnwHFZmK/42uOXqNW5/Lg+zvY4Epd5oisrsSdU47x8Gb+ygnyisRPnvydhDwx59VzDNsRSuN/fh7W7jVcqgjwaN3yrsQvrzmGo24ZCl9tjqCmVLWCoeyRO3IF8H7K0EfnFHpzxQWa+kuCeDw5j2pdGIEbQ2Qoz5uFa9A+2s/GzNlM/cYnqOinyPRuDW6WU+eRqCe+K8aG04XOREBMGBGGQhnI/rs+ClItOiSdYg1a2IIjfk8oFdrZDjuWpQnZWZ86RqY7n9SLlerxszPXKiLamoS0DnRnvb8rjZsWnMUkXGtJY+w3Ud0HG5cWIxY+fnq4elV67Rh80j+OAAKg8E1U9UaWvWCbfkiCfuDSI80QX9q4onFkACQuiKcyP92Lt7qJmZJhvbE5w762DsccPxnx9M2p/Gv55lFfoK+V622ZSIGGyZYe0B4jXW3H/0IYdtPjevReplTNelMdfbOPiTw3A5AU8MGSTF40ITkUw6z07GeVTKakCqVwg1q/PU3Hgl19cIfe/4XLjzg4+tFuYVZxPqMIPFQqKLUzA8gz9tjQ0pryM5VxsRs7TZvV2G9PLI5b9f06ptTXiU4hfgc9C4g66zkE1GqzGFHTGaEXxdJ7F7xbNUs/LwYutD7QnJHEXiMVc5V67Qj4b1/zkynycqwZi/34nrGiHDwyBAhvzXDO61qFjCFxSk+afB5Tw8flDcItDWJta4eubvcIenx6BGRz2ym/l8JZjH56px/y1DW2S/PLuRj47dyPyycsZvCbD2v83ksLbh3lMWTRF5qM78Nc184sVs9RnbnkzUijba7Z3j9kbXpQJnYbrBa5Uwrl5YQqLg1CooVBBxJOQxudVFJUjGVuHriXB62Ca9harjgp0CLQ50BGHRIZ6I6yyhaeLAjzz6MVqz6G6eR8cT9Y4Wyoj6oT100uI3DgA4oISA8/VwWutSLsg4TBOkctlAnaTxeLPD8S9uBzdkUHl+6ApDv+xAeIBOC8MoyNeL6+0C7uisKYdE7fQ+fCD56arf5d5oivP9LIUrlwu/0k+X78hH/r7obod9jSzd1yAmfdPZc+8eag3HRmVzS6o7tXcQwE3vCzDo2kudOAC43CuZTPchgEhP/6g3zNIA1lVQUu2HK7qSa93gLTxXikX4klIucRchzpXsV1rXrEVqwdYvPLgxaqxN1gh2zu3b5wacC99UT7oC/LA5wbiFvixMsbTy4p8yKP7Ma9EscIut/51ulowbbFsO6uEMV8ZiUkYTycNWbCxHfnxDgyaBzsz3JJnE0EQpVAjQjA8iKyIozIWsxeez9JKQVcrDPNQnxyItXsC/96U5sNpIVAa5KXhhnkPzFDb3orAknnzRG+ajzpSp+/rVktZIsoQ1zCQAMNNhkHiUCZQqDQhpfEhaBRGDGnjEsOi3bZowmKfnaEmbFNXrtj720tU1yGWo7dYKzF9htdpGJe/KHdd96qY52rFWdoo8kKDyMpmMf+5QZxZK0TmLJHPA9y0XL55zssiP98mzv6YyBvtIls7Rba1ifvh9SLTlsjvr1kmc69dLe7aJnF3d4ps6xBpSYqp3icydbE03v6SDMuB59DrWLBY8n6ySkp7A+wtv/l5XhHqygViHc9Ld0pS/q06dp9xBvnCmpYEsrIVdXk/HEfghXr00gRWEOY9M0v971Uvy6SU4Z99MUxtBB3S4NgQ0siDtbCjg+gFYeYvj/L9i8vRJSHcuPFcB10ZzIouLKNZ/vDFas/hQdGiKheg585WUcDrODMf3pbA6SplqqsOZyQOyjDOZQfnsnEB5qPmzYfe2cO5kc0iluN2Ie8bpw7cefNEV81Ur815Sb67OMZXtx1AOwJ1MQhovv3MNPWfn1wtvo1dfGdCGXmXF+E+eABd4PMCRFY3YVaksfLh2xKj1RIun+CFPGrHeAEjrUnUrjhE4G8CbDqsSo2S6rm4Oan0jtYdyDISRwd6D8SrqvoA9I4Bt6rKC2RZqNTXrlomq2rSXKUNmTzNX56appYA7Ilziz/AtdMjuOMKseIGnqqFBQcwQT9WnmZzfjE/qunkFksoSqUxYQudNFBsI8+3o5titA+JsBig+mhJkH16X984KQdEdos8FDjzRPSuVyjeEeOV6RWMeH9/JOagA5bHza5rxX2iDaUNNz59sXry6uWywNjckophPjMaa0Q+vNqM+9dWLOPyzHMXq6u983hStm/6+8ab0nFz0u6g/mETsKqUSs9+UW4vL2TkrCLctMFSyqN+LMFdncZKpPnjizPVk59ZJf1fiXLJnf1QLQH097aAbYEPKCwEZfhbVl3UfdW3+8bpA+4hnGLlAk8gRtOcfUYZpjjguTQBIjbyQgN6RxstA3x8HRG140VmRkIMOL8AM3QgemZ/cAxSm8D63QFihYpFABPm94Xo9Y03P45LN/lsOqIZLwbbr71Yg8Y4mZUpVEDxneppagdKSSdMG10AFUGky4WheXBuKWafQRLCq1902YaI6kux7htvKXAnVHqSsdTikb0dmCea8LWmMOvbUAu68EdjLJ0Q5Wczs7WxRIiENSZkdddKoD6GrI+hQhbPzp6tnL70k77xlgO3SinDPNFPTFcrw4qPvtTKvh/vhgf2k6hrpTrkcNtPrlGpaL5nahXZLN+cRK9qhiILN5XBebABu7GTtgoffwRRp6unQ9/oG8f35mTZhjufk9KmIOP9iqbHL1FbD2IiRNSHlxDYb3G/DjK3xO+FMHYmaCz08bHHL1JP9QVF9423fRyWJj5P9EEuzOz/P7lafFctk49d8Jz8etZy+cati2RU9+f7Rt84jeP/Aw/NeEWf1XkHAAAAAElFTkSuQmCC'     # the assistant's robot image
GEMINI_MODEL = 'auto'    # 'auto' picks the newest Gemini Flash model your key can use. Or type a model name, e.g. 'gemini-3.8-flash'
GEMINI_TIMEOUT = globals().get('GEMINI_TIMEOUT_OVERRIDE', 20)     # seconds to wait for Gemini before giving up; the assistant then answers in basic mode
_FALLBACK_MODELS = ['gemini-3.8-flash', 'gemini-3.7-flash', 'gemini-3.6-flash', 'gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-flash-latest']   # tried if Google's model list cannot be read
_MODEL = None

POINTS = {
 'ov-chart': ('ov', 'the total demand chart for all items'), 'ov-gauge': ('ov', 'the gauge showing the share of items within the risk target'),
 'ov-risk': ('ov', 'the list of items most at risk of running out'), 'ov-review': ('ov', 'the forecasts to review'),
 'fx-chart': ('fx', 'the sales history and 28-day forecast chart for one item'), 'fx-weekday': ('fx', 'the chart of which weekdays sell most'),
 'fx-reliability': ('fx', 'the reliability flags for the item'), 'fx-calendar': ('fx', 'the forecast calendar with SNAP days and events'),
 'sr-controls': ('sr', 'the lead time and accepted chance controls'), 'sr-enough': ('sr', 'the do-we-have-enough-stock chart'),
 'sr-curve': ('sr', 'the chart of how risk grows with lead time'), 'sr-hist': ('sr', 'the chart of how many items sit at each risk level'),
 'sr-scatter': ('sr', 'the chart of stock held against stock needed'), 'sr-stock': ('sr', 'the card where an Admin updates stock after a delivery'),
 'sr-table': ('sr', 'the table of all items, with the propose buttons'),
 'dc-active': ('dc', 'the facts about the active dataset'), 'dc-coverage': ('dc', 'how much of the data is loaded'), 'dc-stores': ('dc', 'the coverage by store'),
 'dc-backtest': ('dc', 'whether the risk numbers held up in the backtest'), 'dc-daily': ('dc', 'whether the daily ranges held up'), 'dc-flow': ('dc', 'the waiting area where a new dataset is checked before it can become active'), 'dc-fresh': ('dc', 'the data freshness checks'), 'ov-fresh': ('ov', 'the data freshness summary'),
 'tn-waiting': ('tn', 'the proposals waiting for confirmation'), 'tn-jobs': ('tn', 'the heavy jobs'), 'tn-notes': ('tn', 'the notifications'), 'tn-history': ('tn', 'the task history'),
 'au-chart': ('au', 'the changes per day chart'), 'au-table': ('au', 'the audit records'),
 'st-roles': ('st', 'the roles and permissions'), 'st-connections': ('st', 'the Python and Gemini status'), 'st-display': ('st', 'the display settings'), 'st-retention': ('st', 'how long things are kept'), 'st-keys': ('st', 'the keyboard shortcuts and accessibility notes')}
SCREEN_DESC = {'ov': 'Overview: how healthy the plan is, what may run out, what needs a decision', 'fx': 'Forecast Explorer: sales history and 28-day forecast for one item with its likely range',
 'sr': 'Stock Risk & Reorders: chance each item runs out within the lead time, and the stock level needed; proposals and Admin stock updates', 'dc': 'Data & Coverage: active dataset, how much is loaded, quality checks',
 'tn': 'Tasks & Notifications: proposals waiting for confirmation, jobs, alerts', 'au': 'Audit & History: record of confirmed changes', 'st': 'Settings & Access: roles, connections, display, retention'}

SYSTEM = """You are the assistant inside a professional inventory-planning dashboard, talking to a planner.
Rules:
1. For anything about the user's own data, use ONLY the numbers in CONTEXT. Never calculate, estimate or invent numbers. If CONTEXT does not have it, say so and point to the screen where it can be found.
2. General questions (for example what safety stock means) may be answered from general knowledge. Then set "general" to true.
3. Use plain everyday words, 1 to 4 short sentences, no markdown. When you use a technical term, explain it with a simple example.
4. Never say that a change was made. Changes only happen after a person confirms. You may only propose.
5. Stock levels are simulated unless "stock_entered_by_admin" is true for that item. Say so when it matters.
6. Reply with JSON only, in exactly this shape: {"answer": string, "general": boolean, "point": string or null, "screen": string or null, "lead": integer 1-14 or null, "open": item id or null, "propose": item id or null, "job": "recalc" or "export" or null, "stock_draft": [{"id": item id, "oh": whole number, "oo": whole number}] or []}
   - "point": one label from LABELS when the user asks where something is or to be shown something.
   - "screen": a screen id from SCREENS when the user asks to go somewhere.
   - "lead": a lead time in days when the user asks a what-if about lead time.
   - "open": an item id when the user asks to open or look at one item.
   - "propose": an item id when the user asks to propose a planned level for it.
   - "job": when the user asks to recalculate the risk numbers ("recalc") or export the page ("export").
   - "stock_draft": only when the user states new on-hand and on-order stock numbers for items after a delivery.
Meaning of terms: chance of running out = how often, in past forecasts of this size, demand over the lead time was more than the stock held (on hand plus on order). Stock level needed = the stock that keeps that chance at the accepted level. Stale means out of date; data_freshness in CONTEXT lists each check, and ok=false means that thing is stale."""

def _support(L, rho):
    r = bt[(bt.lead_days == L) & np.isclose(bt.target_stockout_chance, rho) & (bt.calibrated_on == 'first 7 start days')]
    return 'not checked at this lead time' if r.empty else ('well supported' if bool(r.supported.iloc[0]) else 'not well supported')

def _item_facts(i, L, j):
    ch, lv, q = RISKA
    return dict(id=IDS[i], store=str(cat.store_id.iloc[i]), category=str(cat.cat_id.iloc[i]), on_hand=int(ONH[i]), on_order=int(ONO[i]),
                forecast_units_next_28_days=round(float(F[i].sum()), 1), sales_per_day_last_28_days=round(float(cat.mean_sales_28d.iloc[i]), 2),
                chance_of_running_out_at_lead_time=round(float(ch[i][L - 1]), 3), chance_by_lead_time={str(l): round(float(ch[i][l - 1]), 3) for l in (1, 3, 7, 10, 14)},
                stock_level_needed=int(lv[i][L - 1][j]), units_to_order=int(q[i][L - 1][j]), forecast_drifting=bool(cat.drifting.iloc[i]),
                no_sales_in_28_days=bool(cat.no_sales_28d.iloc[i]), sparse_seller=bool(cat.zero_share_28d.iloc[i] > 0.8), stock_entered_by_admin=i in REAL)

def _facts(text, ui):
    L = min(14, max(1, int(ui.get('L') or LEAD))); j = min(3, max(0, int(ui.get('ri', RHOS.index(RHO))))); rho = RHOS[j]
    ch, lv, q = RISKA; c = ch[:, L - 1]; top = np.argsort(-c)[:10]
    ment = []
    for t in re.findall(r'[A-Za-z]+_\d+_[A-Za-z0-9_]+', text):
        if t.upper() in IDX and IDX[t.upper()] not in ment: ment.append(IDX[t.upper()])
    sel = IDX.get(str(ui.get('item', '')).upper())
    with _db() as con:
        waiting = [r['label'] for r in con.execute("SELECT label FROM proposals WHERE state='waiting' ORDER BY id DESC LIMIT 10")]; fresh = [{k: v for k, v in f.items() if k != 'action'} for f in _freshness(con)]
    return dict(role=ROLE, permissions=PERMS, screen=ui.get('screen'), lead_time_days=L, accepted_chance_of_running_out=rho,
                dataset=dict(version=manifest['version'], history_ends=manifest['history_ends'], forecast=f"{manifest['forecast_start']} to {manifest['forecast_end']}", items_loaded=len(cat), series_in_dataset=int(cov.series_in_dataset.sum()), excluded=int(cov.excluded_ineligible.sum())),
                backtest_for_this_choice=_support(L, rho),
                totals=dict(items_over_accepted_chance=int((c > rho).sum()), average_chance=round(float(c.mean()), 3), units_to_order=int(q[:, L - 1, j].sum()), items_to_reorder=int((q[:, L - 1, j] > 0).sum()),
                            drifting_forecasts=int(cat.drifting.sum()), sparse_sellers=int((cat.zero_share_28d > 0.8).sum()), no_sales_28_days=int(cat.no_sales_28d.sum()), items_with_stock_entered=len(REAL)),
                most_at_risk=[_item_facts(int(i), L, j) for i in top], selected_item=_item_facts(sel, L, j) if sel is not None else None,
                items_mentioned=[_item_facts(i, L, j) for i in ment[:3]], waiting_proposals=waiting, data_freshness=fresh, SCREENS=SCREEN_DESC, LABELS={k: v[1] for k, v in POINTS.items()})

def _clean(j):
    # Gemini only suggests; everything is checked here before the page sees it.
    ok_int = lambda v, lo, hi: int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v).is_integer() and lo <= v <= hi else None
    out = dict(answer=str(j.get('answer', ''))[:900], general=bool(j.get('general')))
    out['point'] = j.get('point') if j.get('point') in POINTS else None
    out['screen'] = j.get('screen') if j.get('screen') in SCREEN_DESC else None
    out['lead'] = ok_int(j.get('lead'), 1, 14)
    out['open'] = j.get('open') if j.get('open') in IDX else None
    out['propose'] = j.get('propose') if j.get('propose') in IDX else None
    out['job'] = j.get('job') if j.get('job') in JOBS else None
    out['stock_draft'] = [dict(id=r['id'], oh=ok_int(r.get('oh'), 0, 10**6), oo=ok_int(r.get('oo'), 0, 10**6)) for r in (j.get('stock_draft') or [])[:10]
                          if isinstance(r, dict) and r.get('id') in IDX and ok_int(r.get('oh'), 0, 10**6) is not None and ok_int(r.get('oo'), 0, 10**6) is not None]
    return out

def _with_timeout(fn, seconds):
    # Runs fn, but stops waiting after `seconds`, so a slow or stuck Gemini call can never freeze the dashboard.
    import concurrent.futures as cf
    ex = cf.ThreadPoolExecutor(max_workers=1); fut = ex.submit(fn)
    try:
        return fut.result(timeout=seconds)
    except cf.TimeoutError:
        raise TimeoutError(f'Gemini did not answer within {seconds:g} seconds, so basic mode is used')
    finally:
        ex.shutdown(wait=False)

_GC = None
def _model_candidates():
    # Newest plain "Flash" models first (not lite, live, image, audio or special editions), then the fallback names.
    flash, lite = [], []
    try:
        for m in _with_timeout(lambda: list(_GC.models.list()), min(8, GEMINI_TIMEOUT)):
            n = str(m.name).replace('models/', ''); acts = getattr(m, 'supported_actions', None)
            mt = re.fullmatch(r'gemini-(\d+(?:\.\d+)*)-flash(-lite)?', n)
            if mt and (acts is None or 'generateContent' in acts): (lite if mt.group(2) else flash).append((tuple(int(x) for x in mt.group(1).split('.')), n))
    except Exception:
        pass
    out = [n for _, n in sorted(flash, reverse=True)] + [n for _, n in sorted(lite, reverse=True)]
    return (out + [f for f in _FALLBACK_MODELS if f not in out])[:8]

def _gem_text(prompt):
    global _GC, _MODEL
    from google import genai
    if _GC is None: _GC = genai.Client(api_key=userdata.get('GEMINI_API_KEY'))
    cands = [GEMINI_MODEL] if GEMINI_MODEL != 'auto' else ([_MODEL] if _MODEL else _model_candidates())
    last, tried = None, []
    for rnd in range(2):
        busy = False
        for name in (cands if rnd == 0 else cands[:3]):
            try:
                r = _with_timeout(lambda: _GC.models.generate_content(model=name, contents=prompt, config={'response_mime_type': 'application/json'}), GEMINI_TIMEOUT)
                _MODEL = name; return r.text
            except Exception as e:
                if isinstance(e, TimeoutError): raise                          # a stuck call: stop at once instead of trying more models
                last = e; _MODEL = None; tried.append(name); msg = str(e)
                if any(k in msg for k in ('503', 'UNAVAILABLE', 'high demand', 'overloaded')): busy = True        # Google is busy: usually temporary
                elif not any(k in msg for k in ('404', 'NOT_FOUND', 'no longer available', '429', 'RESOURCE_EXHAUSTED', 'quota')): raise   # missing model or no quota: try the next one; anything else is reported as it is
        if not busy or rnd == 1: break
        time.sleep(3)                                                                                               # wait a moment, then give the best models one more go
    raise RuntimeError(f"No Gemini model could answer (tried {', '.join(dict.fromkeys(tried))}). Last error: {str(last)[:150]}")

def dash_ask(req_json):
    try:
        q = json.loads(req_json); text = str(q.get('q', ''))[:600]; ui = q.get('ui') or {}
        if not GEMINI_OK: return JSON({'mode': 'basic', 'reason': 'No GEMINI_API_KEY in Colab Secrets'})
        hist = [h for h in (q.get('hist') or []) if isinstance(h, dict)][-6:]
        prompt = SYSTEM + '\nCONTEXT (JSON):\n' + json.dumps(_facts(text, ui), default=_num) + '\nRECENT CONVERSATION:\n' + '\n'.join(f"{str(h.get('r'))}: {str(h.get('t'))[:300]}" for h in hist) + '\nUSER QUESTION: ' + text
        raw = _gem_text(prompt)
        try: j = json.loads(raw[raw.index('{'): raw.rindex('}') + 1])
        except Exception: j = {'answer': raw}
        return JSON(json.loads(json.dumps(dict(mode='gemini', model=_MODEL or GEMINI_MODEL, **_clean(j)), default=_num)))
    except Exception as e:
        return JSON({'mode': 'basic', 'reason': f'{type(e).__name__}: {str(e)[:320]}'})

output.register_callback('dash_ask', dash_ask)

def build_payload():
    n = len(cat)
    CH_, LV_, RQ_ = RISKA
    j0 = RHOS.index(RHO)
    for i in range(0, n, 25):      # safety check against the step 2 engine
        assert abs(CH_[i, LEAD - 1] - stockout_chance(i, LEAD)) < 1e-9, 'chance does not match the engine'
        assert LV_[i, LEAD - 1, j0] == order_up_to(i, LEAD, RHO) and RQ_[i, LEAD - 1, j0] == reorder_qty(i, LEAD, RHO), 'level does not match the engine'
    hist_end = pd.Timestamp(manifest['history_ends'])
    dh = [(hist_end - pd.Timedelta(days=119 - k)).strftime('%Y-%m-%d') for k in range(120)]
    items = []
    for i in range(n):
        r = cat.iloc[i]
        lo, f, hi = daily_range(i)
        items.append(dict(
            id=str(r.series_id).replace('_evaluation', ''), store=r.store_id, state=r.state_id, cat=r.cat_id, dept=r.dept_id,
            dtype=str(r.demand_type), hd=int(r.history_days), z28=_f(r.zero_share_28d, 3), m28=_f(r.mean_sales_28d), bias=_f(r.forecast_bias_last_window, 3),
            drift=bool(r.drifting), nosales=bool(r.no_sales_28d), oh=_f(ONH[i], 0), oo=_f(ONO[i], 0), eta=int(r.on_order_arrives_in_days),
            h=[int(_f(x, 0)) for x in H120[i]], f=[_f(x) for x in f], lo=[_f(x) for x in lo], hi=[_f(x) for x in hi],
            ch=_f(CH_[i, LEAD - 1], 4), c=[_f(x, 4) for x in CH_[i]], lv=[int(x) for x in LV_[i].ravel()], q=[int(x) for x in RQ_[i].ravel()]))
    cal = [dict(d=str(c.date), ev=('' if pd.isna(c.event) else str(c.event)), CA=int(c.snap_CA), TX=int(c.snap_TX), WI=int(c.snap_WI)) for c in cal_days.itertuples()]
    man = {k: manifest.get(k) for k in ('version', 'history_ends', 'forecast_start', 'forecast_end', 'items', 'model', 'replication_check_mean_abs_diff', 'inventory', 'weather', 'created', 'forecast_sha256', 'backtest_supported_share')}
    return dict(role=ROLE, user=USER_NAME, lead=LEAD, rho=RHO, items=items, dh=dh, df=[c['d'] for c in cal], cal=cal, man=man,
                cov=cov.reset_index().to_dict('records'), bt_share=float(bt.supported.mean()), bt_rows=len(bt),
                dbt=(dbt.to_dict('records') if dbt is not None else []), rhos=RHOS,
                sup={f"{int(r.lead_days)}|{float(r.target_stockout_chance):g}": bool(r.supported) for r in bt[bt.calibrated_on == 'first 7 start days'].itertuples()},
                btab=[dict(L=int(r.lead_days), t=float(r.target_stockout_chance), r=float(r.realized_when_ordering_today), s=bool(r.supported)) for r in bt[bt.calibrated_on == 'first 7 start days'].itertuples()],
                perms=PERMS, built=_now(), mascot=MASCOT, pts={k: dict(screen=v[0], tip='Here it is: ' + v[1] + '.') for k, v in POINTS.items()}, model=GEMINI_MODEL, roles=ROLES, pn=PN, state=get_state(), gemini=GEMINI_OK, ret=dict(notif=NOTIF_DAYS, task=TASK_DAYS), db=DB_PATH)

TEMPLATE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Inventory AI dashboard</title>
<style>
:root{--tx:#e9f5ee;--mu:rgba(233,245,238,.62);--ac:#3ddc97;--ok:#3ddc97;--wn:#f2b84b;--bad:#ff7a6b;--gl:rgba(255,255,255,.075);--gb:rgba(255,255,255,.14);color-scheme:dark}
*{box-sizing:border-box}html{background:#07241d}
body{margin:0;color:var(--tx);font:14.5px/1.5 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;min-height:100vh;background:radial-gradient(900px 600px at 8% 0%,rgba(40,150,105,.42),transparent 60%),radial-gradient(1000px 700px at 100% 100%,rgba(190,140,60,.38),transparent 60%),linear-gradient(160deg,#07241d,#0b3a2d 55%,#123a2c)}
#app{display:grid;grid-template-columns:240px minmax(0,1fr);gap:18px;padding:16px;min-height:100vh}
.glass,.card{background:linear-gradient(180deg,rgba(255,255,255,.11),rgba(255,255,255,.05));border:1px solid var(--gb);border-radius:22px;backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);box-shadow:0 10px 30px rgba(0,0,0,.28)}
#sb{position:sticky;top:16px;height:calc(100vh - 32px);display:flex;flex-direction:column;padding:16px 12px;overflow-y:auto}
.brand{display:flex;gap:10px;align-items:center;padding:4px 8px 14px}.logo{width:36px;height:36px;border-radius:11px;background:linear-gradient(135deg,#3ddc97,#1b8f68);display:grid;place-items:center;color:#06261c;font-weight:800}.brand b{display:block;font-size:15px}.brand small{color:var(--mu);font-size:11px}
.sec{font-size:10.5px;letter-spacing:.12em;color:var(--mu);padding:12px 12px 4px}
#nv button{display:flex;gap:11px;align-items:center;width:100%;background:none;border:0;color:var(--tx);text-align:left;padding:9px 12px;border-radius:12px;font:inherit;cursor:pointer;margin:2px 0;opacity:.85}
#nv button:hover{background:rgba(255,255,255,.08);opacity:1}#nv button[aria-current=page]{background:linear-gradient(180deg,#2fbf84,#20a06b);color:#fff;opacity:1;box-shadow:0 6px 16px rgba(32,160,107,.4)}
.sbf{margin-top:auto;padding:12px;border-radius:14px;background:rgba(0,0,0,.2);font-size:12px;color:var(--mu)}.bar2{height:6px;border-radius:9px;background:rgba(255,255,255,.12);margin-top:6px;overflow:hidden}.bar2 i{display:block;height:100%;background:var(--ac)}
.top{display:flex;gap:12px;align-items:center;padding:10px 12px;margin-bottom:16px}.srch{flex:1;display:flex;gap:8px;align-items:center;padding:8px 14px;border-radius:14px;background:rgba(0,0,0,.22);border:1px solid var(--gb)}.srch input{flex:1;background:none;border:0;color:var(--tx);font:inherit;outline:0;min-width:0}.srch kbd{font-size:11px;color:var(--mu);border:1px solid var(--gb);border-radius:6px;padding:0 6px}
.chip{display:inline-flex;gap:6px;align-items:center;padding:4px 12px;border-radius:99px;background:rgba(0,0,0,.22);border:1px solid var(--gb);font-size:12px;margin-right:6px}.chip.w{color:var(--wn);border-color:rgba(242,184,75,.5)}.chip.g{color:var(--ok);border-color:rgba(61,220,151,.5)}.chip.x{color:var(--bad);border-color:rgba(255,122,107,.5)}
.av{width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,#2fbf84,#1b8f68);display:grid;place-items:center;font-weight:700;color:#fff}
.hd{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;margin:6px 4px 18px}.live{display:inline-block;background:#fff;color:#06261c;border-radius:99px;padding:2px 12px;font-size:12px;font-weight:600}h1{font-size:34px;line-height:1.15;margin:8px 0 2px;letter-spacing:-.02em}.hd p{margin:0;color:var(--mu)}
#mn{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:16px;align-items:start}#main:focus,#hd h1:focus{outline:none}.card{padding:18px 20px}h3{margin:0;font-size:16px}.sub{color:var(--mu);font-size:12.5px;margin:2px 0 12px}.mu{color:var(--mu)}
.c3{grid-column:span 3}.c4{grid-column:span 4}.c6{grid-column:span 6}.c8{grid-column:span 8}.c12{grid-column:span 12}
@media(max-width:1180px){.c3{grid-column:span 6}.c4,.c8{grid-column:span 12}}@media(max-width:860px){#app{grid-template-columns:1fr}#sb{position:static;height:auto}.c6,.c3{grid-column:span 12}h1{font-size:26px}}
.kp .t{display:flex;justify-content:space-between;align-items:center}.ic{width:36px;height:36px;border-radius:50%;display:grid;place-items:center;background:rgba(255,255,255,.1)}.k{font-size:34px;font-weight:700;letter-spacing:-.02em;margin-top:10px;line-height:1.1}
.bd{font-size:11.5px;padding:2px 9px;border-radius:99px;background:rgba(61,220,151,.16);color:var(--ok)}.bd.r{background:rgba(255,122,107,.16);color:var(--bad)}.bd.a{background:rgba(242,184,75,.16);color:var(--wn)}
.tbar{display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;margin:2px 0 8px}.pl{display:inline-flex;background:rgba(0,0,0,.3);border-radius:99px;padding:3px}.pl button{background:none;border:0;color:var(--mu);padding:5px 12px;border-radius:99px;font:inherit;font-size:12px;cursor:pointer}.pl button.on{background:#06150f;color:#fff}
select{background:rgba(0,0,0,.28);color:var(--tx);border:1px solid var(--gb);border-radius:12px;padding:7px 12px;font:inherit}select option{background:#0b2b24;color:var(--tx)}
.br{display:grid;grid-template-columns:minmax(90px,210px) 1fr 62px;gap:10px;align-items:center;margin:4px 0;padding:5px 8px;border-radius:12px}.br[data-k]{cursor:pointer}.br[data-k]:hover{background:rgba(255,255,255,.08)}.bn{font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.bt{position:relative;height:12px;background:rgba(0,0,0,.28);border-radius:9px}.bt i{position:absolute;left:0;top:0;bottom:0;border-radius:9px;min-width:5px;box-shadow:0 0 12px currentColor}.bt u{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--tx);opacity:.8}.br b{font-size:13px;text-align:right}
.ax{font-size:11px;fill:var(--mu)}.lg{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--mu);margin-top:8px}.lg i{display:inline-block;width:16px;height:4px;border-radius:2px;margin-right:6px;vertical-align:middle}
.dn{display:flex;gap:18px;align-items:center;flex-wrap:wrap}.dn ul{list-style:none;padding:0;margin:0}.dn li{margin:7px 0}.sw{display:inline-block;width:11px;height:11px;border-radius:4px;margin-right:8px}.dn circle[data-tip]{transition:stroke-width .15s}.dn circle[data-tip]:hover{stroke-width:7.5}
li{margin:6px 0}.cs{display:flex;flex-wrap:wrap;gap:5px}.sq{width:28px;height:28px;border-radius:9px;background:rgba(0,0,0,.25);border:1px solid var(--gb);display:grid;place-items:center;font-size:11px;color:var(--mu)}.sq.on{background:linear-gradient(180deg,#2fbf84,#20a06b);color:#fff;border-color:transparent}
.mini{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:6px}.mini div{background:rgba(255,255,255,.08);border-radius:14px;padding:8px 10px}.mini b{display:block;font-size:19px}.mini small{color:var(--mu)}
.col{cursor:pointer}.col:hover{filter:brightness(1.25)}
#tip{position:fixed;z-index:50;pointer-events:none;background:rgba(6,21,15,.94);border:1px solid var(--gb);border-radius:12px;padding:8px 12px;font-size:12.5px;box-shadow:0 8px 24px rgba(0,0,0,.4);max-width:260px}#tip[hidden]{display:none}
.ln{stroke-dasharray:1;stroke-dashoffset:1;animation:dr 1.3s ease forwards}@keyframes dr{to{stroke-dashoffset:0}}.gv{animation:gd 1.2s ease}@keyframes gd{from{stroke-dasharray:0 252}}
.ov{overflow-x:auto}table{width:100%;border-collapse:collapse}th{font-size:11.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--mu);text-align:left;padding:8px 10px;font-weight:600}td{padding:9px 10px;border-top:1px solid rgba(255,255,255,.08);white-space:nowrap}tr[data-k]{cursor:pointer}tr[data-k]:hover td{background:rgba(255,255,255,.06)}
button.btn{background:rgba(0,0,0,.28);color:var(--tx);border:1px solid var(--gb);border-radius:99px;padding:6px 16px;font:inherit;cursor:pointer}.dot{cursor:pointer;transition:r .12s}.dot:hover{r:7.5}
.stk{display:flex;height:16px;border-radius:9px;overflow:hidden;background:rgba(0,0,0,.28)}.stk i{display:block;height:100%;min-width:3px}.hm{padding:10px 6px;border-radius:12px;text-align:center;font-weight:600}.hm.ok{background:rgba(61,220,151,.18);color:var(--ok)}.hm.bad{background:rgba(242,184,75,.18);color:var(--wn)}.hh{font-size:12px;color:var(--mu);text-align:center;padding:4px}
.dl{display:grid;grid-template-columns:130px 1fr;gap:6px 14px;font-size:13.5px}.dl dt{color:var(--mu)}.dl dd{margin:0;word-break:break-word}.fl{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.fl div{background:rgba(255,255,255,.07);border-radius:16px;padding:12px 14px}.fl b{display:block;margin-bottom:4px}@media(max-width:900px){.fl{grid-template-columns:1fr 1fr}}
input,textarea{background:rgba(0,0,0,.28);color:var(--tx);border:1px solid var(--gb);border-radius:12px;padding:8px 12px;font:inherit}textarea{width:100%;max-width:560px}button.btn.pri{background:var(--ac);color:#06261c;font-weight:600;border-color:transparent}button:disabled{opacity:.45;cursor:not-allowed}code{background:rgba(0,0,0,.3);border-radius:6px;padding:1px 6px;font-size:12px}
#toast{position:fixed;right:150px;bottom:22px;z-index:60;padding:12px 18px;border-radius:14px;background:rgba(6,21,15,.96);border:1px solid var(--gb);max-width:380px;opacity:0;transform:translateY(10px);transition:.25s;pointer-events:none}#toast.show{opacity:1;transform:none}#toast.g{border-color:rgba(61,220,151,.6)}#toast.x{border-color:rgba(255,122,107,.7);color:#ffd0ca}body.rm *{animation:none!important;transition:none!important}body.rm .ln{stroke-dashoffset:0}
body.ap #app{padding-right:436px}#pn{position:fixed;top:16px;right:16px;bottom:16px;width:408px;z-index:40;display:flex;flex-direction:column;padding:14px 16px}#pn[hidden]{display:none}
.ph{display:flex;justify-content:space-between;align-items:center;padding:6px 0 10px 104px;min-height:96px;border-bottom:1px solid var(--gb)}.ph b{font-size:16px}.ph small{display:block;color:var(--mu);font-size:11.5px}#lg{flex:1;overflow:auto;padding:8px 2px}.m{max-width:94%;padding:9px 13px;border-radius:16px;margin:9px 0;background:rgba(255,255,255,.09)}.m.u{margin-left:auto;background:var(--ac);color:#06261c}.m .chip{font-size:11px;margin:4px 0 0}
#ch{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}#ch button{font-size:12px;padding:5px 11px;border-radius:99px;background:rgba(0,0,0,.28);color:var(--tx);border:1px solid var(--gb);cursor:pointer}.in{display:flex;gap:6px}.in input{flex:1;min-width:0}.sr{position:absolute;left:-9999px}
.pt{outline:3px solid var(--wn);outline-offset:4px;animation:pl 1s ease-in-out 3;border-radius:22px}@keyframes pl{50%{outline-offset:9px}}
#fig{position:fixed;z-index:70;width:92px;transition:left .7s ease,top .7s ease;pointer-events:auto;cursor:pointer}#fig:focus-visible{outline:2px solid var(--ac);border-radius:18px}#fig.off{display:none}#fig img{display:block;width:100%;height:auto;filter:drop-shadow(0 6px 10px rgba(0,0,0,.45))}#fig.walk img{animation:bob .35s ease-in-out infinite alternate}@keyframes bob{to{transform:translateY(-6px) rotate(3deg)}}#fig.point img{animation:wave 1.1s ease-in-out infinite}@keyframes wave{0%,100%{transform:rotate(-4deg)}50%{transform:rotate(7deg) translateY(-4px)}}
#bub{pointer-events:none;position:absolute;top:0;width:210px;background:rgba(6,21,15,.96);color:var(--tx);border:1px solid var(--ac);border-radius:12px;padding:7px 10px;font-size:13px}#bub[hidden]{display:none}
@media(max-width:860px){body.ap #app{padding-right:16px}#pn{left:16px;width:auto}}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}.flow>span{color:var(--mu)}.fs{border:2px dashed rgba(255,255,255,.25);border-radius:12px;padding:8px 14px;font-size:13px}.fs.on{border:2px solid var(--ok);color:var(--ok);font-weight:600}.fs.bad{border:2px solid var(--bad);color:var(--bad);font-weight:600}.fs.nx{border:2px solid var(--ac);color:var(--ac)}
.skip{position:absolute;left:-999px;top:8px;z-index:100;background:var(--ac);color:#06261c;padding:8px 16px;border-radius:10px;font-weight:700;text-decoration:none}.skip:focus{left:12px}
h2.ct{margin:0 0 10px;font-size:16px}.lnk{background:none;border:0;color:inherit;font:inherit;font-weight:700;padding:2px 4px;margin:-2px -4px;cursor:pointer;text-align:left;border-radius:6px}.lnk:hover{text-decoration:underline}
.br[data-k]:focus-visible,.tsc:focus-visible,#fig:focus-visible{outline:2px solid var(--ac);outline-offset:2px;border-radius:14px}.tsc{border-radius:14px}
:focus-visible{outline:2px solid var(--ac);outline-offset:2px}@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.ln{stroke-dashoffset:0}}
</style></head><body>
<a class="skip" href="#main">Skip to main content</a>
<div id="app"><aside id="sb" class="glass"><div class="brand"><div class="logo">IA</div><div><b>Inventory AI</b><small>Planning board</small></div></div><nav id="nv" aria-label="Screens"></nav><div class="sbf">Items loaded<br><b style="color:var(--tx)" id="cb"></b><div class="bar2"><i id="cbi"></i></div></div></aside>
<section><div class="top glass" role="region" aria-label="Search and assistant"><label class="srch"><span aria-hidden="true">🔍</span><input id="sq" list="dl" placeholder="Search items, e.g. FOODS_3_090…" aria-label="Search items"><kbd>/</kbd></label><button class="btn pri" id="tg" aria-expanded="false" aria-controls="pn">✦ Ask the assistant</button><span class="chip g">● <span id="rb"></span></span><div class="av" id="av" aria-hidden="true"></div></div><main id="main" tabindex="-1"><div class="hd" id="hd"></div><div id="mn"></div></main></section></div>
<aside id="pn" class="glass" hidden aria-label="Assistant"><div class="ph"><div><b>Assistant</b><small id="gs"></small></div><button class="btn" id="cl" aria-label="Close assistant">✕</button></div><div id="lg"></div><div id="ch"></div><div class="in"><input id="qi" aria-label="Ask the assistant" placeholder="Ask anything about your data…"><button class="btn pri" id="sd">Send</button><button class="btn" id="sp" title="Stop pointing">Stop</button></div><div id="live" class="sr" aria-live="polite"></div></aside>
<div role="region" aria-label="Assistant helper and messages"><div id="fig" class="off" role="button" tabindex="0" aria-label="Open the assistant" title="Click to open the assistant"><div id="bub" hidden></div><img id="mascot" alt=""></div>
<datalist id="dl"></datalist><div id="tip" hidden></div><div id="toast" role="status"></div><div id="al" class="sr" aria-live="polite" aria-atomic="true"></div></div>
<script>
const D=__DATA__,$=s=>document.querySelector(s),E=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const IC={ov:'<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/>',fx:'<path d="M3 17l6-6 4 4 8-9"/><path d="M15 6h6v6"/>',sr:'<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',dc:'<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',tn:'<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',au:'<path d="M6 3h9l4 4v14H6z"/><path d="M9 12h7M9 16h7"/>',st:'<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>'};
const ic=(k,s=18)=>`<svg viewBox="0 0 24 24" width="${s}" height="${s}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${IC[k]}</svg>`;
const SC=[["ov","Overview","INVENTORY","How healthy the plan is right now, what may run out, and what needs a decision."],["fx","Forecast Explorer","INVENTORY","Sales history and the next 28 days for one item, with its likely range and reliability."],["sr","Stock Risk & Reorders","INVENTORY","The chance each item runs out within the lead time, and the stock level needed."],["dc","Data & Coverage","DATA","The active dataset, how much of it is loaded, and the checks before a new one can be used."],["tn","Tasks & Notifications","WORKSPACE","Proposals waiting for confirmation, jobs, and alerts."],["au","Audit & History","WORKSPACE","A read-only record of confirmed changes."],["st","Settings & Access","WORKSPACE","What each role may do, assistant status, and display settings."]];
const RH=D.rhos,S={sc:"ov",item:0,store:"All",cat:"All",L:D.lead,ri:Math.max(0,D.rhos.indexOf(D.rho)),sort:"c",more:15,si:null,su:[],suerr:"",ak:"All",am:40,rm:matchMedia("(prefers-reduced-motion: reduce)").matches,fig:true,chat:[],rid:0,greason:"",suBy:"",chk:null,own:0,pollSig:""},IT=D.items,N=IT.length,ALLD=[...D.dh,...D.df],CH={};let cn=0;
const fd=s=>new Date(s+"T00:00:00").toLocaleDateString("en-GB",{day:"numeric",month:"short"}),fdl=s=>new Date(s+"T00:00:00").toLocaleDateString("en-GB",{weekday:"short",day:"numeric",month:"short"});
const sum=a=>a.reduce((x,y)=>x+y,0),ma=a=>a.map((_,i)=>sum(a.slice(Math.max(0,i-6),i+1))/Math.min(7,i+1)),num=v=>v>=100?Math.round(v).toLocaleString():v.toFixed(1);
const pct=c=>(c*100).toFixed(c<.01?1:0)+"%",cl=c=>c>.2?"var(--bad)":c>.05?"var(--wn)":"var(--ok)",sparse=i=>i.z28>.8;
const why=i=>{const p=[];if(i.ch>.1)p.push("a "+pct(i.ch)+" chance of running out within "+D.lead+" days");if(i.drift)p.push("forecast off by about "+Math.round(Math.abs(i.bias)*100)+"% last time");if(i.nosales)p.push("no sales in 28 days");if(sparse(i))p.push("sparse seller");return p.length?p.join(", "):"no flags"};
const crv=p=>p.reduce((d,q,i,a)=>{if(!i)return`M${q[0].toFixed(1)},${q[1].toFixed(1)}`;const p0=a[i-2]||a[i-1],p1=a[i-1],p3=a[i+1]||q,c1=[p1[0]+(q[0]-p0[0])/6,p1[1]+(q[1]-p0[1])/6],c2=[q[0]-(p3[0]-p1[0])/6,q[1]-(p3[1]-p1[1])/6];return d+` C${c1[0].toFixed(1)},${c1[1].toFixed(1)} ${c2[0].toFixed(1)},${c2[1].toFixed(1)} ${q[0].toFixed(1)},${q[1].toFixed(1)}`},"");
const showTip=(h,e)=>{const t=$("#tip");t.innerHTML=h;t.hidden=false;t.style.left=Math.min(e.clientX+14,innerWidth-t.offsetWidth-8)+"px";t.style.top=Math.min(e.clientY+14,innerHeight-t.offsetHeight-8)+"px"},hideTip=()=>{$("#tip").hidden=true};
const ts=o=>{const id="c"+cn++;CH[id]=Object.assign({win:60,avg:true,band:!!o.hi},o);return `<div class="tsw" data-ch="${id}"></div>`};
function drawTS(el){const id=el.dataset.ch,o=CH[id],hb=!!o.hi,n=o.win,T=n+28,W=840,H=330,L=46,R=14,TP=18,B=30,hs=o.h.slice(120-n),av=ma(o.h).slice(120-n),DT=ALLD.slice(120-n),main=o.avg?av:hs,
mx=Math.max(4,Math.ceil(Math.max(...hs,...o.f,...(hb&&o.band?o.hi:[0]))*1.12)),X=i=>L+i*(W-L-R)/(T-1),Y=v=>H-B-v/mx*(H-B-TP),P=(a,s)=>a.map((v,i)=>[X(i+s),Y(v)]),pm=P(main,0),fp=P(o.f,n);
const bar=`<div class="tbar"><div class="pl" role="group" aria-label="How many days of history to show">${[28,60,120].map(w=>`<button data-w="${w}" class="${n==w?"on":""}" aria-pressed="${!!(n==w)}">${w}D</button>`).join("")}</div><div class="pl" role="group" aria-label="Chart options"><button data-t="avg" class="${o.avg?"on":""}" aria-pressed="${!!(o.avg)}">7-day average</button>${hb?`<button data-t="band" class="${o.band?"on":""}" aria-pressed="${!!(o.band)}">Likely range</button>`:""}<button data-t="tbl" class="${o.tbl?"on":""}" aria-pressed="${!!o.tbl}">Table</button></div></div>`;
const g=[0,1,2,3,4].map(q=>{const v=mx*q/4;return `<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(255,255,255,.08)"/><text x="${L-8}" y="${Y(v)+4}" text-anchor="end" class="ax">${Math.round(v)}</text>`}).join(""),
xl=[0,.25,.5,.75,1].map(q=>Math.round(q*(T-1))).map(i=>`<text x="${X(i)}" y="${H-8}" text-anchor="${i==T-1?"end":i?"middle":"start"}" class="ax">${fd(DT[i])}</text>`).join(""),
band=hb&&o.band?`<path d="${crv(P(o.hi,n))} L${crv(P(o.lo,n).reverse()).slice(1)} Z" fill="url(#gb${id})"/>`:"",
raw=o.avg?`<path d="${crv(P(hs,0))}" fill="none" stroke="#bfeedd" stroke-opacity=".28" stroke-width="1.2"/>`:"";
const tbl=o.tbl?`<div class="ov" style="max-height:260px;overflow:auto;margin-top:8px"><table aria-label="Chart values"><tr><th>Date</th><th>Kind</th><th>Value</th><th>${o.avg?"7-day average or range":"Range"}</th></tr>${DT.map((d,i)=>{const fc=i>=n;return `<tr><td>${fdl(d)}</td><td>${fc?"Forecast":"Sales"}</td><td>${num(fc?o.f[i-n]:hs[i])}</td><td>${fc?(hb?num(o.lo[i-n])+" to "+num(o.hi[i-n]):""):num(av[i])}</td></tr>`}).join("")}</table></div>`:"";
el.innerHTML=bar+`<div class="tsc" tabindex="0" role="group" aria-label="Sales history and forecast chart. Press the left and right arrow keys to read each day, Page Up and Page Down to jump a week, Home and End for the first and last day."><svg viewBox="0 0 ${W} ${H}" width="100%" aria-hidden="true"><defs><linearGradient id="ga${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3ddc97" stop-opacity=".38"/><stop offset="1" stop-color="#3ddc97" stop-opacity="0"/></linearGradient><linearGradient id="gb${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3ddc97" stop-opacity=".35"/><stop offset="1" stop-color="#3ddc97" stop-opacity=".08"/></linearGradient></defs>${g}${xl}
<rect x="${X(n)}" y="${TP}" width="${X(T-1)-X(n)}" height="${H-B-TP}" rx="10" fill="rgba(255,255,255,.04)"/>${raw}<path d="${crv(pm)} L${X(n-1)},${H-B} L${X(0)},${H-B} Z" fill="url(#ga${id})"/><path class="ln" pathLength="1" d="${crv(pm)}" fill="none" stroke="#d9f7ea" stroke-width="2.4" stroke-linecap="round"/>${band}
<path class="ln" pathLength="1" d="${crv([pm[n-1],...fp])}" fill="none" stroke="#3ddc97" stroke-width="3.2" stroke-linecap="round" style="filter:drop-shadow(0 0 6px rgba(61,220,151,.7))"/><line x1="${X(n)}" x2="${X(n)}" y1="${TP}" y2="${H-B}" stroke="var(--mu)" stroke-dasharray="4"/><text x="${X(n)+8}" y="${TP+12}" class="ax">forecast →</text><text x="12" y="${H/2}" class="ax" transform="rotate(-90 12 ${H/2})" text-anchor="middle">units per day</text>
<g class="hv" style="display:none"><line y1="${TP}" y2="${H-B}" stroke="#fff" stroke-opacity=".5"/><circle r="6" stroke="#06150f" stroke-width="2"/></g><rect class="ov" x="${L}" y="0" width="${W-L-R}" height="${H}" fill="transparent"/></svg></div>
<div class="lg"><span><i style="background:#d9f7ea"></i>${o.avg?"7-day average":"Daily sales"}</span><span><i style="background:#3ddc97"></i>Forecast</span>${hb&&o.band?'<span><i style="background:#3ddc97;opacity:.35;height:10px"></i>Likely range</span>':""}<span>Hover the chart or use the arrow keys for exact values</span></div>${tbl}`;
const svg=el.querySelector("svg"),hv=svg.querySelector(".hv"),ln=hv.querySelector("line"),dot=hv.querySelector("circle");
const at=(i,e)=>{const fc=i>=n,v=fc?o.f[i-n]:main[i];hv.style.display="";ln.setAttribute("x1",X(i));ln.setAttribute("x2",X(i));dot.setAttribute("cx",X(i));dot.setAttribute("cy",Y(v));dot.setAttribute("fill",fc?"#3ddc97":"#d9f7ea");
const dt=fdl(DT[i]),tx=fc?"Forecast "+num(o.f[i-n])+(hb?", likely range "+num(o.lo[i-n])+" to "+num(o.hi[i-n]):""):"Sales "+num(hs[i])+", 7-day average "+num(av[i]);
let ev=e;if(!ev){const r=svg.getBoundingClientRect();ev={clientX:r.left+X(i)/W*r.width,clientY:r.top+Y(v)/H*r.height}}
showTip(`<b>${dt}</b><br>`+(fc?`Forecast <b>${num(o.f[i-n])}</b>`+(hb?`<br><span class="mu">likely range ${num(o.lo[i-n])} to ${num(o.hi[i-n])}</span>`:""):`Sales <b>${num(hs[i])}</b><br><span class="mu">7-day average ${num(av[i])}</span>`),ev);return dt+": "+tx};
svg.addEventListener("mousemove",e=>{const r=svg.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*W;at(Math.max(0,Math.min(T-1,Math.round((x-L)/(W-L-R)*(T-1)))),e)});
svg.addEventListener("mouseleave",()=>{hv.style.display="none";hideTip()});
const wrap=el.querySelector(".tsc");let ki=n-1;
wrap.addEventListener("keydown",e=>{const k=e.key;if(k=="ArrowLeft")ki=Math.max(0,ki-1);else if(k=="ArrowRight")ki=Math.min(T-1,ki+1);else if(k=="Home")ki=0;else if(k=="End")ki=T-1;else if(k=="PageDown")ki=Math.min(T-1,ki+7);else if(k=="PageUp")ki=Math.max(0,ki-7);else return;e.preventDefault();$("#al").textContent=at(ki)});
wrap.addEventListener("focus",()=>{$("#al").textContent="Chart. "+at(ki)});wrap.addEventListener("blur",()=>{hv.style.display="none";hideTip()})}
const gauge=(v,lab)=>{const L=251.3,a=v*Math.PI,x=100-80*Math.cos(a),y=100-80*Math.sin(a);return `<svg viewBox="0 0 200 122" width="100%" role="img" aria-label="${lab}: ${Math.round(v*100)} percent"><defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#2f8f9d"/><stop offset="1" stop-color="#e9f5ee"/></linearGradient></defs><path d="M20,100 A80,80 0 0 1 180,100" fill="none" stroke="rgba(255,255,255,.12)" stroke-width="14" stroke-linecap="round"/><path class="gv" d="M20,100 A80,80 0 0 1 180,100" fill="none" stroke="url(#gg)" stroke-width="14" stroke-linecap="round" stroke-dasharray="${(v*L).toFixed(1)} ${L}"/><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9" fill="#06150f" stroke="#e9f5ee" stroke-width="3"/><text x="100" y="90" text-anchor="middle" font-size="30" font-weight="700" fill="currentColor">${Math.round(v*100)}%</text><text x="100" y="114" text-anchor="middle" class="ax">${lab}</text></svg>`};
const barc=rows=>rows.map(([n,v,c,t,m,k,tp])=>`<div class="br" ${k!=null?`data-k="${k}" role="button" tabindex="0"`:""} ${tp?`data-tip="${E(tp)}"`:""}><span class="bn">${E(n)}</span><span class="bt" aria-hidden="true"><i style="width:${Math.min(v,1)*100}%;background:${c};color:${c}"></i>${m!=null?`<u style="left:${Math.min(m,1)*100}%"></u>`:""}</span><b>${t}</b></div>`).join("");
const cols=(v,l)=>{const m=Math.max(...v)*1.2,mx=Math.max(...v);return `<svg viewBox="0 0 320 180" width="100%" role="img" aria-label="Expected sales by weekday: ${l.map((x,i)=>x+" "+v[i].toFixed(1)).join(", ")}"><defs><linearGradient id="gc" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3ddc97"/><stop offset="1" stop-color="#1b8f68"/></linearGradient></defs>${v.map((x,i)=>{const bh=x/m*120,bx=14+i*43;return `<rect class="col" data-tip="<b>${l[i]}</b><br>${x.toFixed(1)} units expected" x="${bx}" y="${142-bh}" width="30" height="${bh}" rx="9" fill="url(#gc)" opacity="${x==mx?1:.5}"/><text x="${bx+15}" y="${136-bh}" text-anchor="middle" class="ax">${x.toFixed(1)}</text><text x="${bx+15}" y="164" text-anchor="middle" class="ax">${l[i]}</text>`}).join("")}</svg>`};
const donut=(p,t)=>{let o=0;const tot=p.reduce((a,x)=>a+x[0],0)||1;return `<div class="dn"><svg viewBox="0 0 42 42" width="150" height="150" role="img" aria-label="${E(t)}: ${p.map(x=>x[0]+" "+x[2]).join(", ")}"><circle cx="21" cy="21" r="15.9155" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="6"/>${p.map(([v,c,l])=>{const q=v/tot*100,s=`<circle data-tip="<b>${v}</b> ${l}" cx="21" cy="21" r="15.9155" fill="none" stroke="${c}" stroke-width="6" stroke-dasharray="${Math.max(q-.8,0)} ${100-Math.max(q-.8,0)}" stroke-dashoffset="${25-o}"/>`;o+=q;return s}).join("")}<text x="21" y="23" text-anchor="middle" font-size="9" fill="currentColor" font-weight="700">${tot}</text></svg><ul>${p.map(([v,c,l])=>`<li><span class="sw" style="background:${c}"></span><b>${v}</b> ${l}</li>`).join("")}</ul></div>`};
const kp=(i,v,t,b,bc="")=>`<div class="card c3 kp"><div class="t"><span class="ic">${i}</span><span class="bd ${bc}">${b}</span></div><div class="k">${v}</div><div class="mu">${t}</div></div>`;
const can=p=>D.perms.includes(p),PW=(()=>{try{return window.parent&&window.parent.google&&window.parent.google.colab&&window.parent.google.colab.kernel?window.parent:null}catch(e){return null}})(),PY=PW?PW.google.colab.kernel:((window.google&&google.colab&&google.colab.kernel)?google.colab.kernel:null),mk=x=>PW?PW.JSON.parse(JSON.stringify(x)):x;D.offline=!PY;D.calc0=D.state.calc_rev;S.pollSig=JSON.stringify([D.state.fresh,D.state.calc_rev,D.state.props.length]);
const toast=(m,c)=>{const t=$("#toast");t.setAttribute("role",c=="x"?"alert":"status");t.textContent=m;t.className="show "+(c||"g");clearTimeout(toast.h);toast.h=setTimeout(()=>t.className="",c=="x"?12000:4500)};
function applyState(o){if(!o)return;if(o.state)D.state=o.state;if(o.stock_changed)S.own+=o.stock_changed;if(o.items)Object.entries(o.items).forEach(([k,v])=>{Object.assign(IT[k],v);IT[k].ch=v.c[D.lead-1]})}
async function pyCall(name,obj){const q=JSON.stringify(obj);let r;try{r=await PY.invokeFunction(name,mk([q]),mk({}))}catch(e1){r=await PY.invokeFunction(name,[q],{})}return r.data["application/json"]}
const SCN=Object.fromEntries(SC.map(x=>[x[0],x[1]]));
function addMsg(r,t,tag){const d=document.createElement("div");d.className="m"+(r=="u"?" u":"");d.innerHTML=E(t)+(tag?` <span class="chip">${E(tag)}</span>`:"");$("#lg").append(d);$("#lg").scrollTop=1e9;if(r!="u")$("#live").textContent=t;return d}
function homeFig(){const f=$("#fig"),p=$("#pn");if(!p.hidden){const r=p.getBoundingClientRect();f.style.left=(r.left+10)+"px";f.style.top=(r.top+6)+"px"}else{f.style.left=(innerWidth-120)+"px";f.style.top=(innerHeight-130)+"px"}}
function clrPt(){clearTimeout(S.ptm);document.querySelectorAll(".pt").forEach(e=>e.classList.remove("pt"));const f=$("#fig");f.classList.remove("walk","point");$("#bub").hidden=true;homeFig()}
function mvFig(el){if(!S.fig)return;const r=el.getBoundingClientRect(),f=$("#fig");let x=r.left-100,y=Math.max(8,Math.min(innerHeight-110,r.top+6));if(x<4){x=Math.min(r.left+10,innerWidth-100);y=Math.max(8,r.top-100)}f.style.left=x+"px";f.style.top=y+"px";f.classList.add("walk");setTimeout(()=>{f.classList.remove("walk");f.classList.add("point");const b=$("#bub");b.hidden=false;b.textContent=S.bt||"Here it is.";b.style.left=x>innerWidth-300?"-130px":"0px";if(y<120){b.style.top="104px";b.style.bottom="auto"}else{b.style.top="auto";b.style.bottom="104px"}},S.rm?0:750)}
function pointTo(lb){const m=D.pts[lb];if(!m)return;if(m.screen=="au"&&!can("audit")){addMsg("a","Your role ("+D.role+") can’t see audit records, so I can’t take you there.");return}
S.sc=m.screen;render();requestAnimationFrame(()=>{const el=document.querySelector('[data-g="'+lb+'"]');if(!el)return;el.classList.add("pt");el.scrollIntoView({block:"center",behavior:S.rm?"auto":"smooth"});S.bt=m.tip;setTimeout(()=>mvFig(el),S.rm?0:450);S.ptm=setTimeout(clrPt,10000)})}
function openP(){$("#pn").hidden=false;document.body.classList.add("ap");$("#tg").setAttribute("aria-expanded","true");$("#gs").textContent=D.offline?"Basic mode: Python not connected":D.gemini?"Powered by Gemini, in plain words":"Basic mode: no Gemini key found";homeFig()}
function closeP(){S.rid++;$("#pn").hidden=true;document.body.classList.remove("ap");$("#tg").setAttribute("aria-expanded","false");clrPt()}
const KW=[[/update.*stock|restock|enter.*stock|stock number|delivery/,"sr-stock"],[/audit|who changed|history of changes/,"au-table"],[/coverage|loaded|excluded/,"dc-coverage"],[/backtest|hold up|supported/,"dc-backtest"],[/role|permission/,"st-roles"],[/waiting|confirm|proposal|pending/,"tn-waiting"],[/lead time|accepted chance|pill/,"sr-controls"],[/weekday/,"fx-weekday"],[/calendar|snap/,"fx-calendar"],[/reliab|drift|sparse/,"fx-reliability"],[/forecast|chart/,"fx-chart"],[/gauge|target/,"ov-gauge"],[/job|recalc|export/,"tn-jobs"],[/stockout|run out|chance/,"sr-curve"]];
function local(q,reason){const t=q.toLowerCase(),tag="Basic answer"+(reason?" (Gemini unavailable)":""),m=t.match(/lead time (?:of |to |were |is )?(\d+)/);
if(m){S.L=Math.min(14,Math.max(1,+m[1]));S.sc="sr";render();return addMsg("a","What-if: showing a "+S.L+"-day lead time. Nothing is saved.",tag)}
if(/where|find|show me|take me|go to|open|point/.test(t))for(const[r,l]of KW)if(r.test(t)){addMsg("a","Here it is.",tag);return pointTo(l)}
if(/explain|what.*(screen|page|here)|this screen/.test(t))return addMsg("a",SC.find(x=>x[0]==S.sc)[3],tag);
addMsg("a","I’m in basic mode, so I can show you where things are (“where is the audit history?”), run a lead-time what-if, and explain the current screen. Full answers need Gemini.",tag)}
async function act(o){if(o.lead){S.L=o.lead;S.sc="sr";render()}
if(o.open){const k=IT.findIndex(x=>x.id==o.open);if(k>=0)openItem(k)}
if(o.propose){const k=IT.findIndex(x=>x.id==o.propose);if(k>=0){const r=await api("propose_level",{k,L:S.L,j:S.ri,by:"assistant"});addMsg("a",r.error?"I couldn’t create the proposal: "+r.error:"I created the proposal. Nothing changes until it is confirmed on Tasks & Notifications.")}}
if(o.job){const r=await api("propose_job",{job:o.job,by:"assistant"});addMsg("a",r.error?"I couldn’t propose that job: "+r.error:"I proposed the job. It runs only after someone confirms it.")}
if(o.stock_draft&&o.stock_draft.length){if(!can("stock"))addMsg("a","Only Admins can enter stock numbers, so I can’t draft that for you.");else{let er="";o.stock_draft.forEach(r=>{er=er||suAdd(r.id,r.oh,r.oo)});S.suBy="assistant";S.sc="sr";render();if(er)addMsg("a",er);else{addMsg("a","I added "+o.stock_draft.length+" item(s) to the review list. Check the numbers, then click Confirm stock update.");pointTo("sr-stock")}}}
if(o.point&&D.pts[o.point])pointTo(o.point);else if(o.screen&&SCN[o.screen]&&!o.lead&&!o.open){S.sc=o.screen;render()}}
async function ask(q){q=String(q).trim();if(!q)return;openP();addMsg("u",q);S.chat.push({r:"user",t:q});const id=++S.rid,th=addMsg("a","Thinking…");let o=null;
if(PY){try{o=await pyCall("dash_ask",{q,ui:{screen:S.sc,L:S.L,ri:S.ri,item:IT[S.item]&&IT[S.item].id},hist:S.chat.slice(-7,-1)})}catch(e){o={mode:"basic",reason:"Could not reach Python"}}}
if(id!=S.rid)return;th.remove();
if(o&&o.mode=="gemini"){S.greason="";S.gmodel=o.model;const a=o.answer||"I’m not sure how to answer that.";addMsg("a",a,o.general?"General knowledge, not from your data":"");S.chat.push({r:"assistant",t:a});await act(o)}
else{S.greason=(o&&o.reason)||(PY?"":"Python not connected");local(q,o&&o.reason)}}
async function api(op,args){if(!PY){toast("Python is not connected, so changes can’t be saved. Run the cell in Colab to enable them.","x");return{error:"offline"}}
try{const o=await pyCall("dash_api",Object.assign({op},args||{}));applyState(o);toast(o.error||o.ok||"Done",o.error?"x":"g");render();return o}catch(e){toast("Could not reach Python: "+e,"x");return{error:String(e)}}}
const realIds=()=>new Set(D.state.real),simChip=()=>{const n=D.state.real.length;return `<span class="chip w">⚠ ${n?"Stock partly simulated ("+n+" of "+N+" entered)":"Stock levels simulated"}</span>`};
const suCard=()=>{if(!can("stock"))return `<div class="card c12" data-g="sr-stock"><h2 class="ct">Update stock after a delivery</h2><p class="sub">Only Admins can enter stock numbers. Your role is ${E(D.role)}.</p></div>`;const su=S.su||[];
return `<div class="card c12" data-g="sr-stock"><h2 class="ct">Update stock after a delivery</h2><p class="sub">Enter the real numbers after stock arrives. Review the changes, then confirm. The numbers are saved, the risk figures for those items are recalculated, and each change is written to the audit history. Items you enter stop being simulated.</p>
<div style="display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end"><label class="mu">Item<br><input id="su_id" list="dl" placeholder="start typing an item ID" style="min-width:260px"></label><label class="mu">On hand<br><input id="su_oh" type="number" min="0" step="1" style="width:100px"></label><label class="mu">On order<br><input id="su_oo" type="number" min="0" step="1" style="width:100px"></label><button class="btn" data-su="add">Add to list</button></div>
<label class="mu" style="display:block;margin-top:12px">Or paste several lines, one item per line: item, on hand, on order<br><textarea id="su_ta" rows="3" placeholder="FOODS_3_090_CA_3, 24, 0"></textarea></label><button class="btn" data-su="paste" style="margin-top:6px">Add pasted lines</button>
${S.suerr?`<p style="color:var(--bad)">${E(S.suerr)}</p>`:""}${su.length?`<h3 style="margin-top:14px">Review (${su.length})</h3><div class="ov"><table aria-label="Stock changes to review"><tr><th>Item</th><th>On hand now → new</th><th>On order now → new</th></tr>${su.map(r=>`<tr><td><b>${E(IT[r.k].id)}</b></td><td>${IT[r.k].oh} → <b>${r.oh}</b></td><td>${IT[r.k].oo} → <b>${r.oo}</b></td></tr>`).join("")}</table></div><p><button class="btn pri" data-su="confirm">Confirm stock update</button> <button class="btn" data-su="clear">Clear list</button></p>`:""}</div>`};
function suAdd(id,oh,oo){const k=IT.findIndex(x=>x.id.toLowerCase()==String(id).trim().toLowerCase());if(k<0)return "Unknown item: "+id;if(![oh,oo].every(v=>Number.isInteger(v)&&v>=0))return id+": stock numbers must be whole numbers, zero or more.";S.su=(S.su||[]).filter(r=>r.k!=k).concat([{k,oh,oo}]);return ""}
function suAct(a){if(a=="clear"){S.su=[];S.suerr="";S.suBy="";return render()}
if(a=="add"){S.suerr=($("#su_oh").value===""||$("#su_oo").value==="")?"Enter both numbers.":suAdd($("#su_id").value,Number($("#su_oh").value),Number($("#su_oo").value));return render()}
if(a=="paste"){let er="";$("#su_ta").value.split("\n").map(x=>x.trim()).filter(Boolean).forEach(l=>{const p=l.split(/[,;\t]+/).map(x=>x.trim());if(p.length<3){er=er||"Each line needs: item, on hand, on order.";return}er=er||suAdd(p[0],Number(p[1]),Number(p[2]))});S.suerr=er;return render()}
if(a=="confirm"&&S.su.length)api("stock_update",{by:S.suBy||"person",rows:S.su.map(r=>({id:IT[r.k].id,oh:r.oh,oo:r.oo}))}).then(o=>{if(!o.error){S.su=[];S.suerr="";S.suBy=""}render()})}
const dayc=(v,l)=>{const m=Math.max(...v,1)*1.25;return `<svg viewBox="0 0 640 190" width="100%" role="img" aria-label="Changes per day: ${l.map((x,i)=>x+" "+v[i]).join(", ")}">${v.map((x,i)=>{const bh=x/m*130,bx=8+i*45;return `<rect class="col" data-tip="<b>${l[i]}</b><br>${x} change(s)" x="${bx}" y="${150-bh}" width="32" height="${Math.max(bh,2)}" rx="8" fill="#3ddc97" opacity=".85"/><text x="${bx+16}" y="${144-bh}" text-anchor="middle" class="ax">${x||""}</text><text x="${bx+16}" y="172" text-anchor="middle" class="ax">${l[i]}</text>`}).join("")}</svg>`};
const pageStale=()=>D.state.calc_rev>D.calc0+S.own,pageDiff=()=>D.state.calc_rev-D.calc0-S.own;
function freshList(){const l=D.state.fresh.slice(),ps=pageStale();l.unshift({name:"This page shows the latest calculations",ok:!ps,detail:ps?pageDiff()+" stock or dataset change(s) were saved after this page was built":"nothing was saved elsewhere since this page was built",action:"Run the dashboard cell again to reload the page."});if(D.offline)l.unshift({name:"This is a live page",ok:false,detail:"it is a saved snapshot made "+D.built,action:"Open the live dashboard in Colab for current numbers."});return l}
const staleN=()=>freshList().filter(x=>!x.ok).length;
function freshCard(){const l=freshList(),n=l.filter(x=>!x.ok).length,t=D.state.thresholds;return `<div class="card c12" data-g="dc-fresh"><h2 class="ct">Data freshness</h2><p class="sub">${n?`${n} thing${n>1?"s are":" is"} out of date.`:"Everything is up to date."} Limits: dataset ${t.dataset} days, entered stock ${t.stock} days, waiting proposals ${t.proposal} days.</p><ul style="list-style:none;padding:0;margin:0">${l.map(x=>`<li>${x.ok?'<span class="chip g">✓ fresh</span>':'<span class="chip w">⚠ stale</span>'} <b>${E(x.name)}</b><br><span class="mu" style="font-size:12.5px">${E(x.detail)}${!x.ok&&x.action?" → "+E(x.action):""}</span></li>`).join("")}</ul></div>`}
const freshStrip=()=>{const bad=freshList().filter(x=>!x.ok);return bad.length?`<div class="card c12" data-g="ov-fresh" style="border-color:rgba(242,184,75,.6)"><b>⚠ ${bad.length} thing${bad.length>1?"s are":" is"} out of date:</b> ${bad.map(x=>E(x.name)).join("; ")}. <button class="btn" data-go="dc">See details</button></div>`:`<div class="card c12" data-g="ov-fresh" style="border-color:rgba(61,220,151,.45)"><b>✓ All data is up to date.</b> <span class="mu">Dataset, entered stock, exported page and proposals are within their limits.</span></div>`};
const stockTag=i=>{const a=D.state.stock_age&&D.state.stock_age[i.id];if(a==null)return "";const old=a>D.state.thresholds.stock;return ` <span class="bd ${old?"r":""}" data-tip="Entered by an Admin ${a} day(s) ago">${old?"⚠ "+a+" d old":"entered"}</span>`};
function refreshState(){if(!PY||document.hidden)return;const t=document.activeElement&&document.activeElement.tagName;if(/INPUT|TEXTAREA|SELECT/.test(t||""))return;pyCall("dash_api",{op:"state"}).then(o=>{if(o&&o.state){const sig=JSON.stringify([o.state.fresh,o.state.calc_rev,o.state.props.length]),was=S.pollSig;S.pollSig=sig;D.state=o.state;if(was&&sig!==was)render()}}).catch(()=>{})}
const chkRow=r=>`<li>${r.ok?'<span class="chip g">✓ pass</span>':'<span class="chip x">✕ fail</span>'} <b>${E(r.name)}</b><br><span class="mu" style="font-size:12.5px">${E(r.detail)}</span></li>`;
function waiting(){const st=D.state,a=st.active,cands=st.candidates||[],pend=st.props.filter(p=>p.kind=="dataset"&&p.state=="waiting"),stale=a.version!=a.loaded,ck=S.chk,
steps=["Candidate arrives","Checks run","All checks pass","A person confirms"],cls=[cands.length?"on":"",ck?"on":"",ck?(ck.ok?"on":"bad"):"",pend.length?"nx":""];
return `<div class="card c12" data-g="dc-flow"><h2 class="ct">Waiting area for a new dataset</h2><p class="sub">A new forecast folder is checked here first. It can only become active if every check passes and an Admin confirms it. A dataset that fails can never replace the active one.</p>
<div class="flow">${steps.map((t,i)=>`<div class="fs ${cls[i]}">${i+1}. ${t}</div>`).join("<span>→</span>")}</div>
${stale?`<p><span class="chip w">⚠ ${E(a.version)} is now the active dataset. Run the dashboard cell again to load it. Changes are paused until then.</span></p>`:""}
<p class="mu" style="font-size:13px">Active: <b>${E(a.version)}</b> in folder <code>${E(a.folder)}</code>. Loaded in this page: <b>${E(a.loaded)}</b>.</p>
${cands.length?`<div class="ov"><table aria-label="Candidate datasets"><tr><th>Folder</th><th>Version</th><th>Created</th><th>Items</th><th><span class="sr">Actions</span></th></tr>${cands.map(c=>`<tr><td><code>${E(c.name)}</code></td><td>${E(c.version)}</td><td>${E(c.created||"—")}</td><td>${c.items==null?"—":c.items}</td><td><button class="btn" data-chk="${E(c.name)}">Run checks</button></td></tr>`).join("")}</table></div>`:'<p class="sub">No other forecast folders found next to the active one. To make a candidate, run notebook 09 again, save it to a new folder such as <code>.../app_data/forecast_v2</code>, and set its version to <code>forecast_v2</code>.</p>'}
${ck?`<h3 style="margin-top:14px">Checks for <code>${E(ck.name)}</code></h3><ul style="list-style:none;padding:0">${ck.results.map(chkRow).join("")}</ul>${ck.ok?`<button class="btn pri" data-pdset="${E(ck.name)}" ${can("propose")&&!stale?"":"disabled"}>Propose activation</button> <span class="mu">An Admin confirms it on Tasks & Notifications.</span>`:'<p style="color:var(--bad)">This dataset failed its checks, so it cannot be proposed or activated.</p>'}`:""}
${pend.length?`<p class="sub" style="margin-top:12px">Waiting for confirmation: ${pend.map(p=>E(p.label)).join("; ")}</p>`:""}</div>`}
const chL=(i,L)=>i.c[L-1],lvL=(i,L,j)=>i.lv[(L-1)*4+j],rqL=(i,L,j)=>i.q[(L-1)*4+j],pos=i=>i.oh+i.oo,dem=(i,L)=>sum(i.f.slice(0,L));
const hist=(v,l,c)=>{const m=Math.max(...v,1)*1.2;return `<svg viewBox="0 0 330 190" width="100%" role="img" aria-label="Items by chance of running out: ${l.map((x,i)=>x+" "+v[i]+" items").join(", ")}">${v.map((x,i)=>{const bh=x/m*130,bx=10+i*53;return `<rect class="col" data-tip="<b>${x}</b> items with a ${l[i]} chance" x="${bx}" y="${150-bh}" width="40" height="${bh}" rx="9" fill="${c[i]}" opacity=".9"/><text x="${bx+20}" y="${144-bh}" text-anchor="middle" class="ax">${x}</text><text x="${bx+20}" y="172" text-anchor="middle" class="ax">${l[i]}</text>`}).join("")}</svg>`};
const lcurve=(it,j)=>{const ys=[...Array(14)].map((_,k)=>chL(it,k+1)),rho=RH[j],mx=Math.max(.2,rho*1.5,...ys)*1.08,W=640,H=300,L0=46,X=l=>L0+(l-1)*(W-L0-16)/13,Y=c=>H-30-c/mx*(H-46),pts=ys.map((c,k)=>[X(k+1),Y(c)]);
return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Chance of running out by lead time for ${E(it.id)}: ${ys.map((c,k)=>(k+1)+" days "+pct(c)).join(", ")}"><defs><linearGradient id="gl" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff7a6b" stop-opacity=".35"/><stop offset="1" stop-color="#ff7a6b" stop-opacity="0"/></linearGradient></defs>${[0,1,2,3].map(q=>{const v=mx*q/3;return `<line x1="${L0}" x2="${W-16}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(255,255,255,.08)"/><text x="${L0-8}" y="${Y(v)+4}" text-anchor="end" class="ax">${Math.round(v*100)}%</text>`}).join("")}<line x1="${L0}" x2="${W-16}" y1="${Y(rho)}" y2="${Y(rho)}" stroke="#f2b84b" stroke-dasharray="5"/><text x="${W-16}" y="${Y(rho)-6}" text-anchor="end" class="ax" style="fill:#f2b84b">${Math.round(rho*100)}% target</text><path d="${crv(pts)} L${X(14)},${H-30} L${X(1)},${H-30} Z" fill="url(#gl)"/><path class="ln" pathLength="1" d="${crv(pts)}" fill="none" stroke="#ff7a6b" stroke-width="3" stroke-linecap="round" style="filter:drop-shadow(0 0 6px rgba(255,122,107,.6))"/>${ys.map((c,k)=>`<circle data-tip="<b>${k+1}-day lead time</b><br>chance of running out ${pct(c)}<br>level needed ${lvL(it,k+1,j)} · you hold ${pos(it)}" cx="${X(k+1)}" cy="${Y(c)}" r="${k+1==S.L?8:5}" fill="${k+1==S.L?"#fff":"#ff7a6b"}" stroke="#06150f" stroke-width="2"/><text x="${X(k+1)}" y="${H-10}" text-anchor="middle" class="ax">${k+1}</text>`).join("")}</svg>`};
const scat=rows=>{const W=640,H=350,L0=50,B=44,R0=14,mxv=Math.max(10,...rows.map(r=>Math.max(r.p,r.lv)))*1.04,sx=v=>L0+Math.sqrt(v/mxv)*(W-L0-R0),sy=v=>H-B-Math.sqrt(v/mxv)*(H-B-14),tk=[0,5,10,25,50,100,250,500,1000].filter(t=>t<=mxv);
return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Stock held against stock needed. ${rows.filter(r=>r.p<r.lv).length} of ${rows.length} items hold less than the level needed. The table below lists every item."><polygon points="${sx(0)},${sy(0)} ${sx(mxv)},${sy(mxv)} ${sx(0)},${sy(mxv)}" fill="rgba(61,220,151,.07)"/>${tk.map(t=>`<line x1="${L0}" x2="${W-R0}" y1="${sy(t)}" y2="${sy(t)}" stroke="rgba(255,255,255,.07)"/><text x="${L0-8}" y="${sy(t)+4}" text-anchor="end" class="ax">${t}</text><text x="${sx(t)}" y="${H-26}" text-anchor="middle" class="ax">${t}</text>`).join("")}<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(mxv)}" y2="${sy(mxv)}" stroke="rgba(255,255,255,.45)" stroke-dasharray="5"/><text x="${L0+10}" y="26" class="ax" style="fill:#3ddc97">above the line: enough stock</text><text x="${W-R0}" y="${H-52}" text-anchor="end" class="ax" style="fill:#ff7a6b">below the line: short</text><text x="${(L0+W)/2}" y="${H-6}" text-anchor="middle" class="ax">stock level needed (units, square-root scale)</text><text x="12" y="${(H-B)/2}" class="ax" transform="rotate(-90 12 ${(H-B)/2})" text-anchor="middle">stock held (units)</text>${rows.map(r=>`<circle class="dot" data-k="${r.k}" data-tip="<b>${E(r.i.id)}</b><br>chance ${pct(r.c)}<br>holds ${r.p} · needs ${r.lv}" cx="${sx(r.lv).toFixed(1)}" cy="${sy(r.p).toFixed(1)}" r="4.5" fill="${cl(r.c)}" fill-opacity=".8"/>`).join("")}</svg>`};
const R={
ov(){const ar=IT.filter(i=>i.ch>.1).length,dr=IT.filter(i=>i.drift).length,sp=IT.filter(sparse).length,ns=IT.filter(i=>i.nosales).length,sh=IT.filter(i=>i.hd<365).length,
agH=D.dh.map((_,k)=>sum(IT.map(i=>i.h[k]))),agF=D.df.map((_,k)=>sum(IT.map(i=>i.f[k]))),f28=sum(agF),h28=sum(agH.slice(-28)),dl=h28?(f28-h28)/h28*100:0,
ok=IT.filter(i=>i.ch<=D.rho).length,hi=IT.filter(i=>i.ch>.2).length,wt=IT.filter(i=>i.ch>.05&&i.ch<=.2).length,lo=IT.filter(i=>i.ch<=.05).length,
top=IT.map((x,k)=>[x,k]).sort((a,b)=>b[0].ch-a[0].ch).slice(0,10),att=IT.map((x,k)=>[x,k]).filter(([x])=>x.drift||x.nosales).sort((a,b)=>Math.abs(b[0].bias)-Math.abs(a[0].bias)).slice(0,7);
return `${freshStrip()}<div class="card c8" data-g="ov-chart"><h2 class="ct">Total demand, all ${N} items</h2><p class="sub">Past 120 days and the next 28 days, summed across every loaded item.</p>${ts({h:agH,f:agF})}</div>
<div class="card c4" data-g="ov-gauge"><h2 class="ct">Within risk target</h2><p class="sub">Items whose chance of running out is at most ${Math.round(D.rho*100)}% over ${D.lead} days.</p>${gauge(ok/N,"of "+N+" items")}<div class="mini"><div><b style="color:var(--bad)">${hi}</b><small>high risk</small></div><div><b style="color:var(--wn)">${wt}</b><small>watch</small></div><div><b style="color:var(--ok)">${lo}</b><small>low risk</small></div></div><p class="sub" style="margin:10px 0 0">Stock levels are simulated and low, so this shows how the engine behaves and is not a real shortage.</p></div>
${kp("🛒",Math.round(f28).toLocaleString(),"units forecast, next 28 days",(dl>=0?"▲ ":"▼ ")+Math.abs(dl).toFixed(1)+"% vs last 28 days",dl>=0?"":"r")}${kp("⚠️",ar,"items at risk, over "+Math.round(D.rho*100)+"% chance","of "+N,"r")}${kp("📉",dr,"drifting forecasts","off by over 30%","a")}${kp("🌫️",sp,"sparse sellers","over 80% zero days","a")}
<div class="card c6" data-g="ov-risk"><h2 class="ct">Most at risk of running out</h2><p class="sub">Top 10 of ${N} within ${D.lead} days. Click a row to open the item. The line marks the ${Math.round(D.rho*100)}% target.</p>${barc(top.map(([i,k])=>[i.id,i.ch,cl(i.ch),pct(i.ch),D.rho,k,"<b>"+i.id+"</b><br>"+why(i)]))}</div>
<div class="card c6" data-g="ov-review"><h2 class="ct">Forecasts to review</h2><p class="sub">Drifting forecasts and items with no recent sales. Click to open.</p>${att.map(([i,k])=>`<div class="br" data-k="${k}" role="button" tabindex="0" style="grid-template-columns:1fr"><span><b>${E(i.id)}</b><br><span class="mu">${why(i)}</span></span></div>`).join("")}</div>
<div class="card c4"><h2 class="ct">Risk at a glance</h2><p class="sub">Hover a segment.</p>${donut([[hi,"#ff7a6b","high risk"],[wt,"#f2b84b","watch"],[lo,"#3ddc97","low risk"]],"Items by risk level")}</div>
<div class="card c4"><h2 class="ct">Reliability of the ${N} items</h2><p class="sub">Real counts from notebook 09.</p>${barc([["Drifting forecast",dr/N,"var(--wn)",dr],["Sparse seller",sp/N,"var(--wn)",sp],["No sales in 28 days",ns/N,"var(--bad)",ns],["History under 365 days",sh/N,"var(--ok)",sh]])}</div>
<div class="card c4"><h2 class="ct">Quality checks</h2><p class="sub">From the notebook 09 manifest.</p><span class="chip g">✓ Replication: ${D.man.replication_check_mean_abs_diff} difference</span><span class="chip g">✓ Backtest: ${Math.round(D.bt_share*100)}% of ${D.bt_rows} targets supported</span>${D.dbt.map(r=>`<span class="chip ${r.supported?"g":"w"}">${r.supported?"✓":"⚠"} ${E(r.kind)}: ${(r.realized*100).toFixed(1)}%</span>`).join("")}<p class="sub">Stock: ${E(D.man.inventory||"simulated")}. Weather: ${E(D.man.weather||"not used")}.</p></div>`},
fx(){const stores=[...new Set(IT.map(i=>i.store))].sort(),cats=[...new Set(IT.map(i=>i.cat))].sort(),list=IT.map((x,k)=>[x,k]).filter(([x])=>(S.store=="All"||x.store==S.store)&&(S.cat=="All"||x.cat==S.cat));
if(!list.some(([,k])=>k==S.item))S.item=list.length?list[0][1]:0;const it=IT[S.item],T=sum(it.f),wd=Array(7).fill(0),wc=Array(7).fill(0),DN=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"];
D.df.forEach((d,i)=>{const k=(new Date(d+"T00:00:00").getDay()+6)%7;wd[k]+=it.f[i];wc[k]++});const wa=wd.map((v,k)=>wc[k]?v/wc[k]:0),un=sum(it.hi.map((v,i)=>v-it.lo[i]))/(2*it.f.length),ev=[...new Set(D.cal.map(c=>c.ev).filter(Boolean))],pk=DN[wa.indexOf(Math.max(...wa))];
const op=(a,v)=>a.map(x=>`<option ${x==v?"selected":""}>${x}</option>`).join("");
return `<div class="card c12"><label class="mu">Store <select id="fs">${op(["All",...stores],S.store)}</select></label> <label class="mu">Category <select id="fc">${op(["All",...cats],S.cat)}</select></label> <label class="mu">Item <select id="fi">${list.map(([x,k])=>`<option value="${k}" ${k==S.item?"selected":""}>${E(x.id)}</option>`).join("")}</select></label> <span class="mu">${list.length} items</span></div>
<div class="card c8" data-g="fx-chart"><h2 class="ct">${E(it.id)}</h2><p class="sub">${E(it.dtype)} · ${it.store} · ${it.dept} · ${it.hd} days of history</p>${ts({h:it.h,f:it.f,lo:it.lo,hi:it.hi})}</div>
<div class="card c4" data-g="fx-weekday"><h2 class="ct">Which weekdays sell most?</h2><p class="sub">Expected units per weekday from this item’s forecast. Busiest: ${pk}.</p>${cols(wa,DN)}</div>
${kp("🛒",Math.round(T),"units forecast, next 28 days",(T/28).toFixed(1)+" per day")}${kp("🕘",it.m28.toFixed(1),"units per day, last 28 days","actual")}${kp("📦",it.oh+" + "+it.oo,"on hand + on order",realIds().has(it.id)?"entered by Admin":"simulated",realIds().has(it.id)?"":"a")}${kp("↔️","±"+un.toFixed(1),"typical daily uncertainty","80% range")}
<div class="card c6" data-g="fx-reliability"><h2 class="ct">Reliability</h2><p class="sub">Flags from the item catalog.</p>${[it.drift?`<span class="chip w">⚠ drifting (off by ${Math.round(Math.abs(it.bias)*100)}% last time)</span>`:"",sparse(it)?'<span class="chip w">⚠ sparse seller</span>':"",it.nosales?'<span class="chip x">✕ no sales in 28 days</span>':"",it.hd<365?'<span class="chip w">⚠ short history</span>':""].join("")||'<span class="chip g">✓ no flags</span>'}<p class="sub" style="margin-top:12px">The low estimate is often 0 because sales are whole numbers and often zero. That is safe, not an error. Weather is not used because it showed no measurable benefit.</p></div>
<div class="card c6" data-g="fx-calendar"><h2 class="ct">Forecast calendar</h2><p class="sub">Green = SNAP day in ${it.state} (days government food benefits are paid, which lift food sales). Hover a day.</p><div class="cs" role="list" aria-label="Forecast calendar, 28 days">${D.cal.map(c=>`<span class="sq ${c[it.state]?"on":""}" role="listitem" aria-label="${fdl(c.d)}${c[it.state]?", SNAP day":""}${c.ev?", "+E(c.ev):""}" data-tip="<b>${fdl(c.d)}</b>${c[it.state]?"<br>SNAP day":""}${c.ev?"<br>"+E(c.ev):""}">${new Date(c.d+"T00:00:00").getDate()}${c.ev?"•":""}</span>`).join("")}</div><p class="sub" style="margin-top:10px">SNAP days in ${it.state}: ${D.cal.filter(c=>c[it.state]).map(c=>fd(c.d)).join(", ")||"none"}.</p><p class="sub" style="margin-top:4px">${ev.length?"Events: "+ev.map(E).join(", "):"No events in these 28 days."}</p></div>`},
sr(){const L=S.L,j=S.ri,rho=RH[j],all=IT.map((x,k)=>[x,k]).filter(([x])=>(S.store=="All"||x.store==S.store)&&(S.cat=="All"||x.cat==S.cat)),rows=all.map(([i,k])=>({i,k,c:chL(i,L),lv:lvL(i,L,j),q:rqL(i,L,j),p:pos(i),d:dem(i,L)}));
const stores=[...new Set(IT.map(i=>i.store))].sort(),cats=[...new Set(IT.map(i=>i.cat))].sort(),op=(a,v)=>a.map(x=>`<option ${x==v?"selected":""}>${x}</option>`).join(""),sp=D.sup[L+"|"+rho],
sb=sp===true?'<span class="chip g">✓ backtest: well supported</span>':sp===false?'<span class="chip w">⚠ backtest: not well supported</span>':'<span class="chip">backtest: not checked at this lead time</span>';
const ctl=`<div class="card c12" data-g="sr-controls"><div style="display:flex;flex-wrap:wrap;gap:20px;align-items:flex-end"><div><div class="mu" style="font-size:12px;margin-bottom:4px">Lead time: days between ordering and delivery</div><div class="pl" role="group" aria-label="Lead time in days" style="flex-wrap:wrap">${[...Array(14)].map((_,n)=>`<button data-lead="${n+1}" class="${n+1==L?"on":""}" aria-pressed="${!!(n+1==L)}">${n+1}</button>`).join("")}</div></div><div><div class="mu" style="font-size:12px;margin-bottom:4px">Accepted chance of running out</div><div class="pl" role="group" aria-label="Accepted chance of running out">${RH.map((r,n)=>`<button data-ri="${n}" class="${n==j?"on":""}" aria-pressed="${!!(n==j)}">${Math.round(r*100)}%</button>`).join("")}</div></div><label class="mu">Store <select id="fs">${op(["All",...stores],S.store)}</select></label><label class="mu">Category <select id="fc">${op(["All",...cats],S.cat)}</select></label>${sb}</div><p class="sub" style="margin:10px 0 0">Stock levels are simulated (fixed seed 42), so the risks below show how the engine behaves, not real shortages. Proposing a level records a planning decision only and never places an order. An Approver or Admin confirms it on Tasks & Notifications.</p></div>`;
if(!rows.length)return ctl+`<div class="card c12"><h2 class="ct">No items match these filters</h2></div>`;
const srt={c:(a,b)=>b.c-a.c,q:(a,b)=>b.q-a.q,s:(a,b)=>(b.lv-b.p)-(a.lv-a.p),n:(a,b)=>a.i.id.localeCompare(b.i.id)},tab=rows.slice().sort(srt[S.sort]),byc=rows.slice().sort(srt.c),cur=rows.find(r=>r.k==S.si)||byc[0];S.si=cur.k;
const opt=byc.slice(0,40);if(!opt.some(r=>r.k==cur.k))opt.unshift(cur);
const over=rows.filter(r=>r.c>rho).length,need=rows.filter(r=>r.q>0).length,units=sum(rows.map(r=>r.q)),avg=sum(rows.map(r=>r.c))/rows.length,
short=rows.filter(r=>r.q>0).sort(srt.s).slice(0,12),mx=Math.max(1,...short.map(r=>Math.max(r.p,r.lv)))*1.05,
bins=[[0,.02,"0–2%",.01],[.02,.05,"2–5%",.035],[.05,.1,"5–10%",.075],[.1,.2,"10–20%",.15],[.2,.5,"20–50%",.35],[.5,1.01,"50–100%",.75]],hc=bins.map(b=>rows.filter(r=>r.c>=b[0]&&r.c<b[1]).length);
return ctl+`${kp("⚠️",over,"items over the "+Math.round(rho*100)+"% target","of "+rows.length,"r")}${kp("📦",need,"items to reorder","to reach the level","a")}${kp("🧮",units.toLocaleString(),"units to order","rounded to pack sizes")}${kp("📊",pct(avg),"average chance of running out",L+"-day lead time","a")}
<div class="card c6" data-g="sr-enough"><h2 class="ct">Do we have enough stock?</h2><p class="sub">The 12 biggest shortfalls. Bar = stock on hand plus on order. Line = level needed. Click a row to open the item.</p>${barc(short.map(r=>[r.i.id,r.p/mx,r.p>=r.lv?"var(--ok)":"var(--bad)",r.p+" / "+r.lv,r.lv/mx,r.k,"<b>"+E(r.i.id)+"</b><br>holds "+r.p+", needs "+r.lv+"<br>order "+r.q]))||'<p class="sub">Nothing to reorder.</p>'}</div>
<div class="card c6" data-g="sr-curve"><h2 class="ct">How the risk grows with lead time</h2><p class="sub">Pick an item. Each dot is a lead time; the white dot is your choice. Hover for the level needed.</p><label class="mu">Item <select id="si">${opt.map(r=>`<option value="${r.k}" ${r.k==cur.k?"selected":""}>${E(r.i.id)} (${pct(r.c)})</option>`).join("")}</select></label>${lcurve(cur.i,j)}</div>
<div class="card c4" data-g="sr-hist"><h2 class="ct">How many items at each risk level</h2><p class="sub">Number of items by chance of running out in ${L} days.</p>${hist(hc,bins.map(b=>b[2]),bins.map(b=>cl(b[3])))}</div>
<div class="card c8" data-g="sr-scatter"><h2 class="ct">Stock held against stock needed</h2><p class="sub">One dot per item. Dots below the dashed line are short. Hover for details, click to open.</p>${scat(rows)}</div>
${suCard()}<div class="card c12 ov" data-g="sr-table"><div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px"><div><h2 class="ct">All items</h2><p class="sub">${rows.length} items · showing ${Math.min(S.more,rows.length)}. Click a row to open it.</p></div><label class="mu">Sort by <select id="ss">${[["c","Chance of running out"],["q","Units to order"],["s","Shortfall"],["n","Item"]].map(([v,t])=>`<option value="${v}" ${S.sort==v?"selected":""}>${t}</option>`).join("")}</select></label></div>
<table aria-label="All items"><tr><th>Item</th><th>Store</th><th>On hand</th><th>On order</th><th>Arrives in</th><th>Demand, ${L} d</th><th>Chance</th><th>Level needed</th><th>To order</th><th>Status</th><th>Action</th></tr>${tab.slice(0,S.more).map(r=>`<tr data-k="${r.k}"><td><button class="lnk" data-k="${r.k}">${E(r.i.id)}</button></td><td>${r.i.store}</td><td>${r.i.oh}${stockTag(r.i)}</td><td>${r.i.oo}</td><td>${r.i.oo?r.i.eta+" d":"—"}</td><td>${r.d.toFixed(1)}</td><td>${pct(r.c)}</td><td>${r.lv}</td><td>${r.q}</td><td>${r.c>rho?'<span class="bd r">▲ over target</span>':'<span class="bd">✓ within target</span>'}</td><td><button class="btn" data-prop="${r.k}" ${can("propose")?"":'disabled title="Your role cannot propose changes"'}>Propose ${r.lv}</button></td></tr>`).join("")}</table>${rows.length>S.more?'<p><button class="btn" data-more="1">Show 15 more</button></p>':""}</div>`},
dc(){const m=D.man,cv=D.cov,tot=k=>sum(cv.map(r=>r[k])),sd=tot("series_in_dataset"),ld=tot("loaded_in_this_version"),ex=tot("excluded_ineligible"),nl=tot("eligible_not_loaded"),
info=[["Version",E(m.version)],["Created",m.created?E(String(m.created).replace("T"," ")):"—"],["History ends",fd(m.history_ends)+" 2016"],["Forecast",fd(m.forecast_start)+" to "+fd(m.forecast_end)+" 2016 (28 days)"],["Items loaded",m.items],["Model",E(m.model||"")],["Replication check",E(m.replication_check_mean_abs_diff)+" units difference"],["Backtest",Math.round((m.backtest_supported_share!=null?m.backtest_supported_share:D.bt_share)*100)+"% of targets well supported"],["Stock",E(m.inventory||"")],["Weather",E(m.weather||"")],["Fingerprint",m.forecast_sha256?E(String(m.forecast_sha256).slice(0,16))+"…":"—"]],
bt=D.btab,leads=[...new Set(bt.map(r=>r.L))].sort((a,b)=>a-b),tg=[...new Set(bt.map(r=>r.t))].sort((a,b)=>b-a);
return `${freshCard()}<div class="card c6" data-g="dc-active"><h2 class="ct">Active dataset</h2><p class="sub">Facts from the notebook 09 manifest.</p><dl class="dl">${info.map(([a,b])=>`<dt>${a}</dt><dd>${b}</dd>`).join("")}</dl></div>
<div class="card c6" data-g="dc-coverage"><h2 class="ct">How much of the data is loaded</h2><p class="sub">All ${sd.toLocaleString()} series in the dataset. Hover a segment.</p>${donut([[ld,"#3ddc97","loaded in this version"],[nl,"#5b8fa8","eligible, not loaded"],[ex,"#ff7a6b","excluded (not eligible)"]],"Series by coverage")}<p class="sub" style="margin-top:10px">Only ${(ld/sd*100).toFixed(1)}% of series are loaded in this version. Excluded series are ones the forecast cannot handle, such as too little history.</p></div>
<div class="card c12" data-g="dc-stores"><h2 class="ct">Coverage by store</h2><p class="sub">Each bar is all series in that store: loaded (green), eligible but not loaded (blue), excluded (coral).</p>${cv.map(r=>{const t=r.series_in_dataset,w=v=>(v/t*100)+"%";return `<div class="br" style="grid-template-columns:70px 1fr 250px"><span class="bn">${E(r.store_id)}</span><span class="stk" aria-hidden="true"><i data-tip="<b>${r.loaded_in_this_version}</b> loaded" style="width:${w(r.loaded_in_this_version)};background:#3ddc97"></i><i data-tip="<b>${r.eligible_not_loaded}</b> eligible, not loaded" style="width:${w(r.eligible_not_loaded)};background:#5b8fa8"></i><i data-tip="<b>${r.excluded_ineligible}</b> excluded" style="width:${w(r.excluded_ineligible)};background:#ff7a6b"></i></span><span class="mu" style="font-size:13px">${t.toLocaleString()} series · ${r.loaded_in_this_version} loaded · ${r.excluded_ineligible} excluded</span></div>`}).join("")}</div>
<div class="card c6" data-g="dc-backtest"><h2 class="ct">Do the risk numbers hold up?</h2><p class="sub">Backtest: how often stock really ran out when ordering at the start of a window, against the target. Green = within 2 points of the target.</p><div style="display:grid;gap:6px;grid-template-columns:90px repeat(${tg.length},minmax(0,1fr))"><div></div>${tg.map(t=>`<div class="hh">target ${Math.round(t*100)}%</div>`).join("")}${leads.map(L=>`<div class="hh" style="text-align:left;align-self:center">${L}-day lead</div>`+tg.map(t=>{const r=bt.find(x=>x.L==L&&x.t==t);return r?`<div class="hm ${r.s?"ok":"bad"}" role="img" aria-label="${L}-day lead, ${Math.round(t*100)}% target: really ran out ${(r.r*100).toFixed(1)}% of the time, ${r.s?"well supported":"not well supported"}" data-tip="<b>${L}-day lead, ${Math.round(t*100)}% target</b><br>really ran out ${(r.r*100).toFixed(1)}% of the time<br>${r.s?"well supported":"not well supported"}">${(r.r*100).toFixed(1)}%</div>`:"<div></div>"}).join("")).join("")}</div></div>
<div class="card c6" data-g="dc-daily"><h2 class="ct">Do the daily ranges hold up?</h2><p class="sub">How often sales landed beyond the estimate. The line marks the target.</p>${barc(D.dbt.map(r=>[r.kind,Math.min(r.realized*2.5,1),r.supported?"var(--ok)":"var(--wn)",(r.realized*100).toFixed(1)+"%",Math.min(r.target_exceed*2.5,1),null,"<b>"+E(r.kind)+"</b><br>"+(r.realized*100).toFixed(1)+"% (target "+Math.round(r.target_exceed*100)+"%)"]))}<p class="sub">The low estimate is crossed less than 10% of the time because sales are often zero. That makes it safe, not wrong.</p></div>
${waiting()}`},
tn(){const st=D.state,w=st.props.filter(p=>p.state=="waiting"),nd=p=>({level:"confirm",job:"job",dataset:"dataset"})[p.kind];
return `${kp("⏳",w.length,"waiting for confirmation",can("confirm")?"needs you":"needs an approver",w.length?"a":"")}${kp("✔️",st.tasks.filter(t=>t.state=="done").length,"jobs finished","last "+D.ret.task+" days")}${kp("🎯",Object.keys(st.planned).length,"planned levels recorded","planning only, no orders")}${kp("🔔",st.notes.length,"notifications","last "+D.ret.notif+" days")}
<div class="card c12" data-g="tn-waiting"><h2 class="ct">Waiting for confirmation</h2><p class="sub">Proposals do nothing until someone with permission confirms them.</p>${w.length?w.map(p=>`<div class="br" style="grid-template-columns:1fr auto;margin:6px 0"><span>${E(p.label)} ${p.stale?`<span class="chip w">⚠ ${E(p.stale_why)}</span>`:""}<br><span class="mu" style="font-size:12px">proposed by a ${E(p.started_by)} (${E(p.proposer_role)}) · ${p.ts}</span></span><span><button class="btn pri" data-dec="${p.id}:1" ${can(nd(p))?"":'disabled title="Your role cannot confirm this"'}>Confirm</button> <button class="btn" data-dec="${p.id}:0" ${can("confirm")?"":"disabled"}>Reject</button></span></div>`).join(""):'<p class="sub">Nothing is waiting.</p>'}</div>
<div class="card c6" data-g="tn-jobs"><h2 class="ct">Heavy jobs</h2><p class="sub">Propose a job. An Approver or Admin confirms it, then it runs.</p><p><button class="btn" data-job="recalc" ${can("propose")?"":"disabled"}>Propose: recalculate risk numbers</button></p><p><button class="btn" data-job="export" ${can("propose")?"":"disabled"}>Propose: export the dashboard page</button></p><p class="sub">${E((D.state.fresh.find(x=>/exported page/.test(x.name))||{}).detail||"")}</p></div>
<div class="card c6" data-g="tn-notes"><h2 class="ct">Notifications</h2><p class="sub">Alerts for your role. They disappear after ${D.ret.notif} days.</p>${st.notes.length?st.notes.slice(0,8).map(n=>`<div class="br" style="grid-template-columns:1fr auto;margin:4px 0"><span>${E(n.text)}<br><span class="mu" style="font-size:12px">${n.ts}</span></span><button class="btn" data-dis="${n.id}">Dismiss</button></div>`).join(""):'<p class="sub">No notifications.</p>'}</div>
<div class="card c12 ov" data-g="tn-history"><h2 class="ct">Task history</h2><p class="sub">Kept ${D.ret.task} days, then archived.</p>${st.tasks.length?`<table aria-label="Task history"><tr><th>When</th><th>Task</th><th>State</th><th>Result</th><th>Started by</th></tr>${st.tasks.map(t=>`<tr><td>${t.ts}</td><td>${E(t.label)}</td><td><span class="bd ${t.state=="done"?"":"r"}">${t.state}</span></td><td>${E(t.result||"")}</td><td>${E(t.started_by)}</td></tr>`).join("")}</table>`:'<p class="sub">No tasks yet.</p>'}</div>`},
au(){if(!can("audit"))return `<div class="card c12"><h2 class="ct">Audit & History</h2><p class="sub">Your role (${E(D.role)}) cannot see audit records.</p></div>`;
const A=D.state.audit||[],kinds=[...new Set(A.map(a=>a.kind))],f=A.filter(a=>S.ak=="All"||a.kind==S.ak),ld=d=>d.getFullYear()+"-"+String(d.getMonth()+1).padStart(2,"0")+"-"+String(d.getDate()).padStart(2,"0"),
days=[...Array(14)].map((_,k)=>{const d=new Date();d.setDate(d.getDate()-13+k);return ld(d)}),pd=days.map(d=>A.filter(a=>a.ts.slice(0,10)==d).length),byk=kinds.map((k,i)=>[A.filter(a=>a.kind==k).length,["#3ddc97","#5b8fa8","#f2b84b","#ff7a6b"][i%4],k]);
return `${kp("🧾",A.length,"audit records","most recent 300")}${kp("📅",pd[13],"changes today","since midnight")}${kp("🤖",A.filter(a=>a.started_by=="assistant").length,"started by the assistant","proposals and drafts it made","a")}${kp("📦",A.filter(a=>a.kind=="Stock update").length,"stock updates","entered by Admins")}
<div class="card c8" data-g="au-chart"><h2 class="ct">Changes per day</h2><p class="sub">Last 14 days. Hover a bar.</p>${dayc(pd,days.map(d=>d.slice(5)))}</div>
<div class="card c4"><h2 class="ct">What kind of changes</h2><p class="sub">Hover a segment.</p>${A.length?donut(byk,"Changes by kind"):'<p class="sub">No confirmed changes yet. Confirm a proposal or update stock to see this.</p>'}</div>
<div class="card c12 ov" data-g="au-table"><div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px"><div><h2 class="ct">Confirmed changes</h2><p class="sub">Records can only be added. They can never be edited or deleted.</p></div><label class="mu">Kind <select id="ak">${["All",...kinds].map(k=>`<option ${k==S.ak?"selected":""}>${E(k)}</option>`).join("")}</select></label></div>
${f.length?`<table aria-label="Confirmed changes"><tr><th>ID</th><th>Time</th><th>Confirmed by</th><th>Started by</th><th>Kind</th><th>Item</th><th>What</th><th>Before</th><th>After</th><th>Dataset</th><th>Request</th></tr>${f.slice(0,S.am).map(a=>`<tr><td>${a.id}</td><td>${a.ts}</td><td>${E(a.who_role)}</td><td>${E(a.started_by)}</td><td>${E(a.kind)}</td><td>${E(a.item)}</td><td>${E(a.what)}</td><td>${E(a.before)}</td><td>${E(a.after)}</td><td>${E(a.dataset)}</td><td>${E(a.request_id)}</td></tr>`).join("")}</table>${f.length>S.am?'<p><button class="btn" data-am="1">Show 40 more</button></p>':""}`:'<p class="sub">No confirmed changes yet.</p>'}</div>`},
st(){const roles=Object.keys(D.roles),pn=D.pn;
return `<div class="card c8 ov" data-g="st-roles"><h2 class="ct">Roles and permissions</h2><p class="sub">Your role comes from <code>ROLE</code> in the notebook and can’t be changed from this page. The assistant can only do what your role may do.</p><table aria-label="Roles and permissions"><tr><th>Permission</th>${roles.map(r=>`<th style="text-align:center">${r}${r==D.role?" (you)":""}</th>`).join("")}</tr>${Object.keys(pn).map(p=>`<tr><td>${pn[p]}</td>${roles.map(r=>`<td style="text-align:center;${D.roles[r].includes(p)?"background:rgba(61,220,151,.18);color:var(--ok);font-weight:600":"color:var(--mu)"}">${D.roles[r].includes(p)?"✓":"—"}</td>`).join("")}</tr>`).join("")}</table></div>
<div class="card c4" data-g="st-connections"><h2 class="ct">Connections</h2><p class="sub">What this page relies on.</p><p>${D.offline?'<span class="chip x">✕ Python not connected</span>':'<span class="chip g">✓ Python connected</span>'}</p><p>${D.gemini?'<span class="chip g">✓ Gemini key found in Colab Secrets</span>':'<span class="chip w">⚠ No Gemini key in Colab Secrets</span>'}</p><p class="sub">The key stays on the Python side and is never sent to this page. Model: <code>${E(S.gmodel||D.model)}</code>.${S.greason?` Last Gemini problem: ${E(S.greason)}.`:""} Saved changes live in <code>${E(D.db)}</code>.</p><p><button class="btn" data-gtest="1">Test Gemini</button></p></div>
<div class="card c4" data-g="st-display"><h2 class="ct">Display</h2><p><label><input type="checkbox" id="crm" ${S.rm?"checked":""}> Reduce motion</label></p><p><label><input type="checkbox" id="cfg" ${S.fig?"checked":""}> Show the animated figure</label></p><p class="sub">Reduce motion also follows your device setting.</p></div>
<div class="card c12" data-g="st-keys"><h2 class="ct">Keyboard and accessibility</h2><p class="sub">Everything in this dashboard can be done without a mouse.</p><dl class="dl"><dt>Tab, Shift+Tab</dt><dd>Move to the next or previous control. A focus ring shows where you are.</dd><dt>Enter or Space</dt><dd>Press a button, open a row, or switch an on/off pill.</dd><dt>/</dt><dd>Jump to the search box.</dd><dt>Escape</dt><dd>Close the assistant and return to its button, and stop the robot pointing.</dd><dt>Charts</dt><dd>Tab to a time chart. Left and Right arrows read one day at a time, Page Up and Page Down jump a week, Home and End go to the first and last day. Switch on Table to see the same values as a table.</dd><dt>Skip link</dt><dd>The first Tab stop is “Skip to main content”.</dd><dt>Screen readers</dt><dd>Every chart has a spoken summary of its numbers, statuses use words as well as colours and symbols, and changes are announced.</dd><dt>Motion</dt><dd>Reduce motion stops animations. It also follows your device setting.</dd></dl><p class="sub">Known limit: hover-only details, such as the dots in the scatter chart, can’t be reached one by one with the keyboard. The All items table on Stock Risk lists the same information.</p></div>
<div class="card c8" data-g="st-retention"><h2 class="ct">How long things are kept</h2><p class="sub">Each kind of record has its own rule.</p><dl class="dl"><dt>Conversations</dt><dd>Session only. They are gone when the session ends.</dd><dt>Notifications</dt><dd>${D.ret.notif} days, then they disappear.</dd><dt>Tasks</dt><dd>${D.ret.task} days of history, then archived.</dd><dt>Audit records</dt><dd>Kept longest. They can never be edited or deleted.</dd></dl></div>`}};
function focusKey(){const a=document.activeElement;if(!a||a===document.body||!a.closest||!a.closest("#mn,#hd,#nv"))return null;if(a.id)return"#"+a.id;const ks=Object.keys(a.dataset||{});if(!ks.length)return null;const k=ks[0];return`[data-${k.replace(/[A-Z]/g,c=>"-"+c.toLowerCase())}="${CSS.escape(String(a.dataset[k]))}"]`}
function restoreFocus(k){if(!k)return;const e=document.querySelector(k);if(e)e.focus({preventScroll:true})}
const focusMain=()=>{const h=$("#hd h1");if(h)h.focus({preventScroll:true})};
function render(){const fk=focusKey(),s=SC.find(x=>x[0]==S.sc);Object.keys(CH).forEach(k=>delete CH[k]);let last="";$("#nv").innerHTML=SC.map(x=>{const h=x[2]!=last?`<div class="sec">${x[2]}</div>`:"";last=x[2];return h+`<button data-go="${x[0]}" ${x[0]==S.sc?'aria-current="page"':""}>${ic(x[0])}${x[1]}</button>`}).join("");
const hr=new Date().getHours(),gr=hr<12?"Good morning":hr<18?"Good afternoon":"Good evening";$("#hd").innerHTML=`<div><span class="live">● Live · ${E(D.man.version)} · ${N} items</span><h1 tabindex="-1">${S.sc=="ov"?gr+", "+E(D.user):s[1]}</h1><p>${s[3]}</p></div><div>${simChip()}${D.offline?'<span class="chip x">Python not connected: changes can’t be saved · snapshot made '+E(D.built)+'</span>':""}${staleN()?`<span class="chip w" data-go="dc" role="button" tabindex="0" style="cursor:pointer">⚠ ${staleN()} out of date</span>`:""}</div>`;
$("#rb").textContent=D.role;$("#av").textContent=(D.user||"U")[0];$("#cb").textContent=N+" of 30,490 series";$("#cbi").style.width=Math.max(2,N/30490*100)+"%";
$("#mn").innerHTML=R[S.sc]?R[S.sc]():`<div class="card c12"><h2 class="ct">Coming in the next steps</h2><p class="sub">${E(s[3])}</p></div>`;document.body.classList.toggle("rm",!!S.rm);$("#fig").classList.toggle("off",!S.fig);document.querySelectorAll(".tsw").forEach(drawTS);restoreFocus(fk)}
const openItem=k=>{S.item=k;S.store="All";S.cat="All";S.sc="fx";render();scrollTo(0,0);focusMain()};
document.addEventListener("click",e=>{const p=e.target.closest(".tsw [data-w],.tsw [data-t]");if(p){const el=p.closest(".tsw"),o=CH[el.dataset.ch];if(p.dataset.w)o.win=+p.dataset.w;else o[p.dataset.t]=!o[p.dataset.t];const sel=p.dataset.w?`[data-w="${p.dataset.w}"]`:`[data-t="${p.dataset.t}"]`;drawTS(el);const nf=el.querySelector(sel);if(nf)nf.focus();return}
const ak=e.target.closest("[data-ask]");if(ak){ask(ak.dataset.ask);return}
const gt=e.target.closest("[data-gtest]");if(gt){(async()=>{if(!PY)return toast("Python is not connected.","x");gt.disabled=true;gt.textContent="Testing… (up to 30 s)";let o;try{o=await pyCall("dash_ask",{q:"Reply with a short friendly greeting.",ui:{}})}catch(err){o={mode:"basic",reason:String(err&&err.message||err)}}S.greason=o.mode=="gemini"?"":(o.reason||"unknown");if(o.model)S.gmodel=o.model;toast(o.mode=="gemini"?"Gemini answered: "+(o.answer||"").slice(0,120):"Gemini unavailable: "+o.reason,o.mode=="gemini"?"g":"x");render()})();return}
const ck=e.target.closest("[data-chk]");if(ck){api("check_candidate",{name:ck.dataset.chk}).then(o=>{if(o.checks)S.chk=o.checks;render()});return}
const pd2=e.target.closest("[data-pdset]");if(pd2){api("propose_dataset",{name:pd2.dataset.pdset});return}
const pr=e.target.closest("[data-prop]");if(pr){api("propose_level",{k:+pr.dataset.prop,L:S.L,j:S.ri});return}
const dcb=e.target.closest("[data-dec]");if(dcb){const[a,c]=dcb.dataset.dec.split(":");api("decide",{id:+a,ok:c=="1"});return}
const jb=e.target.closest("[data-job]");if(jb){api("propose_job",{job:jb.dataset.job});return}
const sb=e.target.closest("[data-su]");if(sb){suAct(sb.dataset.su);return}
const ds=e.target.closest("[data-dis]");if(ds){api("dismiss",{id:+ds.dataset.dis});return}
const am=e.target.closest("[data-am]");if(am){S.am+=40;render();return}
const lb=e.target.closest("[data-lead],[data-ri],[data-more]");if(lb){const d=lb.dataset;if(d.lead)S.L=+d.lead;else if(d.ri!=null)S.ri=+d.ri;else S.more+=15;render();return}const b=e.target.closest("[data-go]");if(b){S.sc=b.dataset.go;render();focusMain();return}const r=e.target.closest("[data-k]");if(r)openItem(+r.dataset.k)});
document.addEventListener("change",e=>{const i=e.target.id;if(i=="fs"){S.store=e.target.value}else if(i=="fc"){S.cat=e.target.value}else if(i=="fi"){S.item=+e.target.value}else if(i=="ss"){S.sort=e.target.value}else if(i=="si"){S.si=+e.target.value}else if(i=="ak"){S.ak=e.target.value}else if(i=="crm"){S.rm=e.target.checked}else if(i=="cfg"){S.fig=e.target.checked;clrPt()}else if(i=="sq"){const q=e.target.value.trim().toLowerCase(),k=IT.findIndex(x=>x.id.toLowerCase()==q);const j=k>=0?k:IT.findIndex(x=>x.id.toLowerCase().includes(q));if(q&&j>=0){openItem(j);e.target.value=""}return}else return;render()});
document.addEventListener("mousemove",e=>{const t=e.target.closest&&e.target.closest("[data-tip]");if(t)showTip(t.dataset.tip,e);else if(!(e.target.closest&&e.target.closest(".tsw svg")))hideTip()});
document.addEventListener("keydown",e=>{if(e.key=="/"&&document.activeElement.tagName!="INPUT"&&document.activeElement.tagName!="SELECT"){e.preventDefault();$("#sq").focus()}});
$("#dl").innerHTML=IT.map(i=>`<option value="${E(i.id)}">`).join("");render();
$("#ch").innerHTML=["What’s on this screen?","Which items need attention and why?","What is safety stock?","Where can I update stock?","What if lead time were 10 days?"].map(c=>`<button data-ask="${c}">${c}</button>`).join("");
$("#tg").onclick=()=>$("#pn").hidden?(openP(),$("#qi").focus()):closeP();$("#cl").onclick=()=>{closeP();$("#tg").focus()};$("#sp").onclick=clrPt;const figGo=()=>{if($("#pn").hidden)openP();$("#qi").focus()};$("#fig").onclick=figGo;$("#fig").addEventListener("keydown",e=>{if(e.key=="Enter"||e.key==" "){e.preventDefault();figGo()}});
const send=()=>{const v=$("#qi").value.trim();if(v){$("#qi").value="";ask(v)}};$("#sd").onclick=send;$("#qi").addEventListener("keydown",e=>{if(e.key=="Enter")send()});
$("#mascot").src=D.mascot;setInterval(refreshState,20000);addEventListener("resize",homeFig);document.addEventListener("keydown",e=>{if(e.key=="Escape"){clrPt();if(!$("#pn").hidden&&$("#pn").contains(document.activeElement)){closeP();$("#tg").focus()}}
const t=e.target;if((e.key=="Enter"||e.key==" ")&&t.getAttribute&&t.getAttribute("role")=="button"&&t.hasAttribute("tabindex")&&!/^(BUTTON|INPUT|SELECT|TEXTAREA|A)$/.test(t.tagName)&&t.id!="fig"){e.preventDefault();t.click()}});$(".skip").onclick=e=>{e.preventDefault();$("#main").focus()};homeFig();
addMsg("a","Hi! Ask me about your forecasts and stock, what a term means, or where something is. I can show you around, run a lead-time what-if and prepare proposals. Nothing changes until a person confirms it.");
</script></body></html>'''

payload = json.dumps(build_payload(), default=_num, separators=(',', ':')).replace('</', '<\\/')
print(f'Dashboard data ready: {len(payload)/1024:.0f} KB for {len(cat)} items. Role: {ROLE}.')
import html as _h

page = TEMPLATE.replace('__DATA__', payload)
PREVIEW_PATH = globals().get('PREVIEW_PATH', '/content/dashboard_preview.html')
try: open(PREVIEW_PATH, 'w', encoding='utf-8').write(page)   # standalone copy
except OSError: pass

def export_page():
    # Used by the "export the dashboard page" job: saves a standalone, read-only copy next to the database.
    path = os.path.join(os.path.dirname(DB_PATH), 'dashboard_export.html')
    pl = json.dumps(build_payload(), default=_num, separators=(',', ':')).replace('</', '<\\/')
    open(path, 'w', encoding='utf-8').write(TEMPLATE.replace('__DATA__', pl)); return path
display(HTML(f'<iframe title="Inventory AI dashboard" srcdoc="{_h.escape(page, quote=True)}" style="width:100%;height:{HEIGHT}px;border:0;border-radius:14px"></iframe>'))
print('Tip: to open it full screen, run:  from google.colab import files; files.download("/content/dashboard_preview.html")')
