"""Inventory AI: the demand-forecasting and inventory dashboard, hosted on Streamlit.
The dashboard page and its Python side are the same code as the Colab notebook (dashboard_cell.py)."""
import os, shutil, uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import backend, demo_data

HERE = Path(__file__).parent
DATA = HERE / 'data' / 'forecast_v1'
ROLES = ['Admin', 'Approver', 'Planner', 'Viewer']

st.set_page_config(page_title='Inventory AI · demand forecasting dashboard', page_icon='📦', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {display:none !important}
.block-container {padding: .5rem .9rem 0 .9rem !important; max-width: 100% !important}
[data-testid="stAppViewContainer"], .stApp {background: #07241d}
.demobar, .demobar label, .demobar p {color: #b9d3c6 !important; font-size: 13px !important}
iframe {border: 0 !important}
/* Streamlit fades the whole page while Python is busy; the dashboard shows its own progress, so keep it at full brightness */
[data-stale="true"], .st-key-dash, .st-key-dash [data-stale="true"] {opacity: 1 !important; transition: none !important}
[data-testid="stStatusWidget"] {display: none !important}
</style>''', unsafe_allow_html=True)

if not (DATA / 'manifest.json').exists():
    st.error('The forecast files are missing. Copy your notebook 09 folder (forecast_v1) into data/forecast_v1 in this repository. See the README.')
    st.stop()

dash = components.declare_component('inventory_dash', path=str(HERE / 'frontend'))

# ---- demo bar: there is no login in this hosted demo, so the visitor picks who they are signed in as ----
with st.container():
    c1, c2, c3 = st.columns([6, 2, 1.4])
    c1.markdown('<div class="demobar"><b>Demo mode.</b> Real M5 sales and forecasts; stock levels are simulated. Everything you change is private to this browser session. '
                'With no login in this demo, choose who you are signed in as →</div>', unsafe_allow_html=True)
    role = c2.selectbox('Signed in as (demo only)', ROLES, key='role', label_visibility='collapsed')
    reset = c3.button('Reset demo', use_container_width=True)

if st.session_state.get('notice'):
    st.toast(st.session_state.pop('notice'), icon='✅')

sid = st.session_state.setdefault('sid', uuid.uuid4().hex[:12])
sdir = backend.session_dir(sid)
if reset:
    shutil.rmtree(sdir, ignore_errors=True); st.session_state.pop('be', None); st.session_state.pop('done', None)

try:
    gkey = st.secrets.get('GEMINI_API_KEY')
except Exception:
    gkey = None
gkey = gkey or os.environ.get('GEMINI_API_KEY')


def setting(name, default):
    # optional settings: Streamlit secrets first, then environment variables, then the default
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return v if v not in (None, '') else os.environ.get(name, default)


EXTRA = {'DATASET_STALE_DAYS_OVERRIDE': int(setting('DATASET_STALE_DAYS', 365)), 'GEMINI_TIMEOUT_OVERRIDE': float(setting('GEMINI_TIMEOUT_SECONDS', 20))}

be = st.session_state.get('be')
if be is None or be.role != role:
    with st.spinner('Loading the dashboard and your private copy of the data…'):
        backend.cleanup_old()
        if not sdir.exists():
            demo_data.prepare(DATA, sdir)
        be = backend.build(role, sdir, gkey, EXTRA)
        st.session_state['be'] = be

# ---- answer the page's request (if it sent one), then show the page ----
val = st.session_state.get('dash')
resp = None
if isinstance(val, dict) and val.get('pid') == be.page_id:
    done = st.session_state.setdefault('done', {})
    if val['id'] > done.get(be.page_id, 0):
        done[be.page_id] = val['id']
        try:
            resp = {'id': val['id'], 'result': be.call(val['name'], val['payload'])}
        except Exception as e:
            resp = {'id': val['id'], 'error': f'{type(e).__name__}: {e}'}

# A confirmed dataset activation switches the active pointer. In Colab you run the cell again; here the app reloads by itself.
if resp is not None and 'error' not in resp:
    try:
        active = be.call('dash_api', '{"op": "state"}')['state']['active']
        if active['version'] != active['loaded']:
            st.session_state.pop('be', None); st.session_state['notice'] = f"Dataset {active['version']} is now the active dataset and has been loaded."
            st.rerun()
    except st.errors.StreamlitAPIException:
        raise
    except Exception:
        pass

send_page = st.session_state.get('sent_page') != be.page_id
dash(page=be.page if send_page else None, page_id=be.page_id, resp=resp, key='dash', default=None)
st.session_state['sent_page'] = be.page_id
