# Loads the forecast files and defines the engine. This is steps 1 and 2 of the Colab notebook, without Google Drive.
# It needs one variable, APP: the folder that holds the notebook 09 files (manifest.json, catalog.csv, forecast_28d.npy ...).
import os, json
import numpy as np
import pandas as pd

manifest = json.load(open(f'{APP}/manifest.json'))
cat = pd.read_csv(f'{APP}/catalog.csv')
cov = pd.read_csv(f'{APP}/coverage.csv', index_col=0)
bt = pd.read_csv(f'{APP}/probability_backtest.csv')
cal_days = pd.read_csv(f'{APP}/forecast_calendar.csv')
F = np.load(f'{APP}/forecast_28d.npy')
H120 = np.load(f'{APP}/history_120d.npy')
CAL = dict(np.load(f'{APP}/calibration.npz'))
try:
    dbt = pd.read_csv(f'{APP}/daily_range_backtest.csv')
except FileNotFoundError:
    dbt = None

ERR = {L: (CAL[f'L{L}_edges'], [CAL[f'L{L}_bin{i}'] for i in range(5)]) for L in range(1, 15)}
D_EDGES = CAL['daily_edges']
D_ERR = [CAL[f'daily_bin{i}'] for i in range(5)]
ONH = cat.on_hand.to_numpy(); ONO = cat.on_order_qty.to_numpy()
MOQ = cat.min_order_qty.to_numpy(); PACK = cat.pack_size.to_numpy()

def lead_demand(i, L):
    """Forecast total demand for item i over the next L days."""
    return float(F[i, :L].sum())

def _errors(i, L):
    """Past forecast misses for items with a forecast of this size."""
    edges, arrs = ERR[L]
    return arrs[int(np.digitize(lead_demand(i, L), edges))]

def stockout_chance(i, L, position=None):
    """Chance that demand over L days is bigger than the stock position (on hand + on order)."""
    e = _errors(i, L)
    pos = ONH[i] + ONO[i] if position is None else position
    spare = pos - lead_demand(i, L)
    return float(1 - np.searchsorted(e, spare, side='right') / len(e))

def order_up_to(i, L, rho):
    """Stock level at which the chance of running out equals rho."""
    e = _errors(i, L)
    return float(np.ceil(lead_demand(i, L) + max(np.quantile(e, 1 - rho), 0)))

def reorder_qty(i, L, rho):
    gap = max(order_up_to(i, L, rho) - (ONH[i] + ONO[i]), 0)
    return 0 if gap == 0 else int(np.ceil(max(gap, MOQ[i]) / PACK[i]) * PACK[i])

def daily_range(i, rho=0.10):
    """Low, forecast and high for each of the 28 days (an 80% range by default)."""
    f = F[i]; b = np.digitize(f, D_EDGES)
    hi = f + np.array([max(np.quantile(D_ERR[k], 1 - rho), 0) for k in b])
    lo = np.maximum(f + np.array([np.quantile(D_ERR[k], rho) for k in b]), 0)
    return lo, f, hi

def support_label(L, rho):
    r = bt[(bt.lead_days == L) & np.isclose(bt.target_stockout_chance, rho) & (bt.calibrated_on == 'first 7 start days')]
    if r.empty: return 'not checked'
    return 'well supported' if bool(r.supported.iloc[0]) else 'not well supported'
