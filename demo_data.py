"""Creates each visitor's private working folder: a copy of forecast_v1 plus three clearly labelled DEMO candidate datasets
for the waiting area (one good, two broken). Nothing here changes your real files."""
import hashlib, json, os, shutil, datetime
from pathlib import Path
import numpy as np
import pandas as pd

CHANGED = {'forecast_28d.npy', 'manifest.json', 'forecast_calendar.csv'}      # files a candidate rewrites; everything else is linked or copied as is


def _link_or_copy(src, dst):
    if os.path.basename(src) in CHANGED:
        return shutil.copy2(src, dst)
    try:
        os.link(src, dst); return dst
    except OSError:
        return shutil.copy2(src, dst)


def make_candidate(src: Path, dst: Path, name: str, shift_days: int, scale: float = 1.0, nan: bool = False):
    shutil.copytree(src, dst / name, copy_function=_link_or_copy)
    d = dst / name
    m = json.load(open(d / 'manifest.json'))
    hist = pd.Timestamp(m['history_ends']) + pd.Timedelta(days=shift_days)
    fs = hist + pd.Timedelta(days=1)
    F = np.load(d / 'forecast_28d.npy').astype(np.float32) * np.float32(scale)
    if nan:
        F[0, 0] = np.nan
    np.save(d / 'forecast_28d.npy', F)
    cal = pd.read_csv(d / 'forecast_calendar.csv')
    cal['date'] = pd.date_range(fs, periods=28).strftime('%Y-%m-%d')
    cal.to_csv(d / 'forecast_calendar.csv', index=False)
    m.update(version=name, history_ends=str(hist.date()), forecast_start=str(fs.date()), forecast_end=str((fs + pd.Timedelta(days=27)).date()),
             forecast_sha256=hashlib.sha256((d / 'forecast_28d.npy').read_bytes()).hexdigest(), created=datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
             model=str(m.get('model', '')) + ' [DEMO candidate made from forecast_v1 to show the waiting area]')
    json.dump(m, open(d / 'manifest.json', 'w'))


def prepare(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst / 'forecast_v1', copy_function=shutil.copy2)
    make_candidate(src, dst, 'demo_v2_good', shift_days=28, scale=1.05)                  # passes every check
    make_candidate(src, dst, 'demo_v2_broken_numbers', shift_days=28, nan=True)           # has an invalid number, so it must be refused
    make_candidate(src, dst, 'demo_v2_older', shift_days=-90)                             # older than the active dataset, so it must be refused
