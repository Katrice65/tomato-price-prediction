"""Add actual prices: enter the real prices of the next month, then forecast the one after.

Optional feature. With the original data (latest month Jun 2026) it accepts Jul 2026
and then forecasts Aug 2026. Entries live only in this browser session; use the
download button to keep them.

Run on its own:   streamlit run app/pages/5_Add_actual_prices.py
Inside the app:   streamlit run app/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
for folder in (str(APP_DIR), str(ROOT)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import accuracy as acc  # noqa: E402
import forecast_log as flog  # noqa: E402
import rollforward as rf  # noqa: E402
from src import config  # noqa: E402

try:
    st.set_page_config(page_title="Add actual prices", layout="wide")
except Exception:  # already set by the main app
    pass

try:
    from helpers import render_banner
except Exception:
    def render_banner():
        latest = st.session_state.get("latest_data_month", "Jun 2026")
        target = st.session_state.get("forecast_month", "Jul 2026")
        st.caption(f"Latest data: {latest} · Forecasting: {target}")


# ------------------------------------------------------------ session

@st.cache_data(show_spinner="Computing the original forecast...")
def original_forecast():
    """The forecast made from the original data, before anything is entered."""

    result = rf.forecast_with_entries(rf.load_clean())
    return result.table, result.forecast_month, result.typhoon_used, result.note


def init_state(force=False):
    """Create the session data on first visit, or reset it to the original data."""

    if "clean_data" in st.session_state and not force:
        return
    clean = rf.load_clean()
    table, month, typhoon_used, _ = original_forecast()
    st.session_state["clean_data"] = clean
    st.session_state["entered_actuals"] = pd.DataFrame(columns=["date", "market", "price"])
    st.session_state["forecast_log"] = flog.wide_to_log(
        table, month, made_at="original data", typhoon_used=typhoon_used
    )
    st.session_state["latest_forecast"] = None
    st.session_state["data_mode"] = "original"
    st.session_state["latest_data_month"] = acc.month_label(clean["date"].max())
    st.session_state["forecast_month"] = acc.month_label(month)


def reset():
    for key in list(st.session_state.keys()):
        if key.startswith(("price_", "confirmed_", "upload_file_")):
            del st.session_state[key]
    init_state(force=True)


# -------------------------------------------------------------- page

st.title("Add actual prices")
render_banner()
init_state()

clean = st.session_state["clean_data"]
month = rf.next_month_date(clean)
month_text = acc.month_label(month)
last = rf.last_prices(clean)
markets = list(config.SELECTED_MARKETS)

st.write(
    f"Enter the real retail price of tomatoes for **{month_text}** in all 10 markets. "
    f"The app then forecasts the following month. Only {month_text} can be added next, "
    "so the data never has gaps."
)
st.caption(
    "Entries are kept for this browser session only. Download the updated data below "
    "if you want to keep them."
)

# ---- how the prices are entered
method = st.radio("How do you want to enter the prices?", ["Type them", "Upload a CSV"],
                  horizontal=True)

entry = {}
if method == "Type them":
    columns = st.columns(2)
    for i, market in enumerate(markets):
        with columns[i % 2]:
            entry[market] = st.number_input(
                f"{market} (₱/kg)",
                min_value=0.0,
                value=None,
                step=0.25,
                format="%.2f",
                placeholder=f"last month: {last[market]:.2f}",
                key=f"price_{market}_{month_text}",
            )
else:
    upload = st.file_uploader("CSV with two columns: market, price", type="csv",
                              key=f"upload_file_{month_text}")
    if upload is not None:
        parsed, problems = rf.parse_upload(pd.read_csv(upload))
        for problem in problems:
            st.error(problem)
        entry = parsed
        if entry:
            st.dataframe(
                pd.DataFrame({"Market": list(entry), "Price (₱/kg)": list(entry.values())}),
                hide_index=True,
            )

# ---- checks
filled = any(v is not None and not pd.isna(v) for v in entry.values())
check = rf.validate_entry(entry, last) if filled else None
confirmed = True

if check is not None:
    for message in check.errors:
        st.error(message)
    if check.warnings:
        st.warning(
            "These prices are more than double or less than half of last month's. "
            "Check them for a typing mistake:\n\n" + "\n".join(f"- {w}" for w in check.warnings)
        )
        confirmed = st.checkbox("I checked these prices and they are correct.",
                                key=f"confirmed_{month_text}")

can_save = check is not None and check.ok and confirmed

col_save, col_reset = st.columns([3, 1])
with col_save:
    save = st.button(f"Save {month_text} and forecast the next month", type="primary",
                     disabled=not can_save)
with col_reset:
    if st.button("Reset to original data"):
        reset()
        st.rerun()

# ---- save, retrain, forecast
if save and can_save:
    try:
        with st.spinner("Adding the prices, rebuilding features and retraining the models..."):
            new_clean = rf.append_actuals(clean, entry, month)
            result = rf.forecast_with_entries(new_clean)
        st.session_state["clean_data"] = new_clean
        st.session_state["entered_actuals"] = pd.concat(
            [st.session_state["entered_actuals"], rf.entry_to_actuals(entry, month)],
            ignore_index=True,
        )
        st.session_state["forecast_log"] = flog.merge_log(
            st.session_state["forecast_log"],
            flog.wide_to_log(result.table, result.forecast_month,
                             made_at=f"after adding {month_text}",
                             typhoon_used=result.typhoon_used),
        )
        st.session_state["latest_forecast"] = result
        st.session_state["data_mode"] = "original + entries"
        st.session_state["latest_data_month"] = month_text
        st.session_state["forecast_month"] = acc.month_label(result.forecast_month)
        st.rerun()
    except Exception as error:  # show it, do not lose the typed prices
        st.error(f"Could not forecast: {error}")

# ---- latest forecast after an entry
latest = st.session_state.get("latest_forecast")
if latest is not None:
    st.success(
        f"Latest data is now {st.session_state['latest_data_month']}; "
        f"forecast for {st.session_state['forecast_month']} is ready."
    )
    st.caption(latest.note)
    names = {k: v for k, v in flog.FORECAST_COLUMN_TO_MODEL.items()}
    forecast_table = latest.table.rename(columns={"market": "Market",
                                                   "last_price": "Last price (₱/kg)", **names})
    st.subheader(f"Forecast for {st.session_state['forecast_month']} (₱/kg)")
    st.dataframe(forecast_table.round(2), hide_index=True)
    st.info("Compare the earlier forecast with the real prices on the "
            "'Forecast vs actual' page, Live month view.")

# ---- keep the data
if len(st.session_state["entered_actuals"]):
    st.download_button(
        "Download updated data (CSV)",
        st.session_state["clean_data"].to_csv(index=False),
        file_name="tomato_clean_with_entries.csv",
        mime="text/csv",
    )
    st.caption(f"Data mode: {st.session_state['data_mode']}")
