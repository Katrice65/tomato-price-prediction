"""App shell: sidebar, status banner and navigation. Run: streamlit run app/app.py"""
from pathlib import Path

import streamlit as st

import helpers

st.set_page_config(page_title="Tomato Price App", layout="wide")

PAGES = [
    ("1_Forecast.py", "Forecast"),
    ("2_Market_comparison.py", "Market comparison"),
    ("3_Model_performance.py", "Model performance"),
    ("4_Forecast_vs_actual.py", "Forecast vs actual"),
    ("5_Add_actual_prices.py", "Add actual prices"),
    ("6_Explore.py", "Explore the data"),
    ("7_About.py", "About"),
]
PAGE_DIR = Path(__file__).parent / "pages"

# Only files that exist are listed, so teammates' pages appear once merged.
page = st.navigation(
    [st.Page(PAGE_DIR / f, title=t) for f, t in PAGES if (PAGE_DIR / f).exists()]
)

st.session_state.setdefault("model", helpers.MODELS[0])
st.session_state.setdefault("market", helpers.get_markets()[0])
st.session_state.setdefault("data_mode", "original")

with st.sidebar:
    st.selectbox("Model", helpers.MODELS, key="model")
    st.selectbox("Market", helpers.get_markets(), key="market")

# Pages 4 and 5 call helpers.render_banner() themselves (matched by file name, not title).
SELF_BANNER_FILES = {"4_Forecast_vs_actual.py", "5_Add_actual_prices.py"}
SELF_BANNER_TITLES = {t for f, t in PAGES if f in SELF_BANNER_FILES}
if page.title not in SELF_BANNER_TITLES:
    helpers.render_banner()

page.run()
