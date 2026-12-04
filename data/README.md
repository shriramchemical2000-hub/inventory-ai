# Forecast files

`forecast_v1/` holds the files that notebook 09 (`09_forward_forecast_and_engine_inputs`) saved. The app needs these:

| File | What it is |
|---|---|
| `manifest.json` | Version, dates, model, quality checks and the fingerprint of the forecast |
| `catalog.csv` | One row per item: flags, stock and order settings |
| `coverage.csv` | How many series each store has, and how many are loaded or excluded |
| `forecast_28d.npy` | The 28-day forecast for every item |
| `history_120d.npy` | The last 120 days of sales for every item |
| `calibration.npz` | The error distributions behind every chance of running out |
| `probability_backtest.csv` | Which risk targets held up in the backtest |
| `forecast_calendar.csv` | The 28 forecast dates with SNAP days and events |
| `daily_range_backtest.csv` | (optional) Whether the daily ranges held up |
