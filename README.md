# Inventory AI: demand forecasting and inventory planning dashboard

A working dashboard built on real **Walmart M5** sales data. It shows forecasts with honest uncertainty ranges, the chance each item runs out of stock, and the stock level needed to keep that chance at a chosen target. People with the right role can propose and confirm planning decisions, and every confirmed change is written to an audit log that cannot be edited. An AI assistant (Gemini) answers questions about the numbers, points at things on screen, and prepares proposals. It never makes a change on its own.

**Live demo:** *add your Streamlit link here after you deploy*

## What is real and what is simulated
| Real | Simulated |
|---|---|
| Sales history, forecasts, error distributions, item flags, coverage and backtest results (all from the M5 data, built in notebooks 01 to 09) | Stock on hand, stock on order and arrival dates. M5 records only what sold, never what sat on the shelf, so notebook 09 created stock with a fixed random seed. The dashboard labels it, and an Admin can replace it with real numbers |

## Using the demo
1. Open the link. You start as **Admin** with your own private copy of the data. Nothing you do affects anyone else, and **Reset demo** starts clean.
2. The demo has no login, so a small bar above the dashboard lets you choose who you are signed in as: **Admin, Approver, Planner or Viewer**. Switching keeps your saved changes, so you can propose as a Planner and then switch to Approver to confirm.
3. Things to try:
   - **Stock Risk & Reorders**: change the lead time and accepted risk, open an item, and propose a planning level.
   - **Admin: update stock after a delivery** (Stock Risk screen), then look at **Audit & History**.
   - **Tasks & Notifications**: confirm or reject proposals.
   - **Data & Coverage → waiting area**: three clearly labelled *demo* datasets show the checks passing and failing. A broken dataset can never be activated.
   - **Ask the assistant** (or click the robot): "which items need attention and why?", "where can I update stock?", "what if the lead time were 10 days?".

## How it is built
```
inventory-ai/
├── app.py               Streamlit entry point: demo bar, one private session per visitor, bridge to the page
├── backend.py           Runs the dashboard's Python side for one visitor
├── dashboard_cell.py    The dashboard page and its Python back office (roles, saved changes, audit log, waiting area, freshness flags, assistant)
├── engine_prelude.py    Loads the forecast files and the engine (chance of running out, stock levels, ranges)
├── demo_data.py         Creates each visitor's private folder and the three demo candidate datasets
├── frontend/index.html  Connects the dashboard page to Python through Streamlit
├── data/forecast_v1/    The forecast files saved by notebook 09
├── notebooks/           The Colab notebooks 01 to 09, and 10_dashboard_colab (the same dashboard inside Colab)
├── .streamlit/config.toml, requirements.txt, .gitignore
```
The same `dashboard_cell.py` runs in Colab and on Streamlit. The engine is the method tested in notebook 09. Only the stock numbers are simulated.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (the folder's contents at the top level, so `app.py` is in the root).
2. Go to https://share.streamlit.io, choose **New app**, pick the repository and branch, and set the main file to `app.py`.
3. Under **Advanced settings → Secrets**, add your Gemini key. Never put it in the repository:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
   Without a key the assistant still works in basic mode (it can point and explain screens).
   Optional settings go in the same place (shown with their defaults):
   ```toml
   DATASET_STALE_DAYS = 365        # how old the forecast files may get before the dashboard flags them as out of date
   GEMINI_TIMEOUT_SECONDS = 20     # how long to wait for Gemini before answering in basic mode
   ```
4. Deploy. Free apps go to sleep after a while without visitors, and the first load afterwards takes a few seconds.

Run it on your own computer with `pip install -r requirements.txt` and `streamlit run app.py`.

## Limits worth knowing
- Gemini answers share one key and its quota. If quota runs out the assistant switches to basic mode and says so.
- Each visitor's data lives in temporary storage, which is wiped when the app restarts. That is intended for a demo, not for real operations.
- The demo has no login. A real deployment would take each person's role from a sign-in, and would use a permanent database.
- Keyboard and screen-reader support was tested with an automated scanner and by driving the page with the keyboard only. It has not yet been tested with a real screen reader.
