"""Forecast vs actual: predicted price, real price and percent error.

Two views:
  * Backtest (default): the test period Jul 2025 to Jun 2026, predictions saved in
    reports/tables/test_predictions.csv (all prices are real).
  * Live month: forecasts made in this session, scored once the real prices are
    entered on the "Add actual prices" page.

Run on its own:   streamlit run app/pages/4_Forecast_vs_actual.py
Inside the app:   streamlit run app/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
for folder in (str(APP_DIR), str(ROOT)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import accuracy as acc  # noqa: E402
import forecast_log as flog  # noqa: E402

try:
    st.set_page_config(page_title="Forecast vs actual", layout="wide")
except Exception:  # already set by the main app
    pass

# Member 1's shared banner, if it exists yet; otherwise a simple stand-in.
try:
    from helpers import render_banner
except Exception:
    def render_banner():
        latest = st.session_state.get("latest_data_month", "Jun 2026")
        target = st.session_state.get("forecast_month", "Jul 2026")
        st.caption(f"Latest data: {latest} · Forecasting: {target}")

GOOD = "#2a7f62"
BAD = "#c9822b"
GREY = "#6b7280"


# ------------------------------------------------------------------ data

@st.cache_data
def load_backtest() -> pd.DataFrame:
    return acc.load_backtest()


def pick_model(options: list[str]) -> str:
    """Model selector; starts on the shared choice from the sidebar if there is one."""

    default = acc.match_model(st.session_state.get("model"), options)
    return st.selectbox("Model", options, index=options.index(default))


# -------------------------------------------------------------- display

def show_view(df: pd.DataFrame, source: str) -> None:
    """Metrics, per-market table, chart and model comparison for one dataset."""

    models = acc.ordered_models(df)
    if acc.NAIVE not in models:
        st.error("The data has no Naive rows, so nothing can be compared with it.")
        return

    left, right = st.columns(2)
    with left:
        model = pick_model(models)
    months = acc.months_available(df)
    labels = {acc.month_label(m): m for m in months}
    with right:
        if len(months) > 1:
            period = st.selectbox("Period", ["All months"] + list(labels))
        else:
            period = acc.month_label(months[0])
            st.selectbox("Period", [period], disabled=True)

    single = len(months) == 1 or period != "All months"   # one month -> one row per market
    month = months[0] if len(months) == 1 else labels.get(period)
    data = df[df["date"] == month] if single else df
    span = acc.month_label(month) if single else (
        f"{acc.month_label(months[0])} to {acc.month_label(months[-1])}"
    )

    overall = acc.model_vs_naive(data, model)

    # ---- headline numbers
    st.subheader(f"{model} · {span}")
    c1, c2, c3, c4 = st.columns(4)
    delta = None if model == acc.NAIVE else f"{overall['MAE'] - overall['naive_MAE']:+.2f} vs naive"
    c1.metric("MAE (PHP/kg)", f"{overall['MAE']:.2f}", delta, delta_color="inverse")
    c2.metric("Average % error", f"{overall['MAPE']:.1f}%")
    c3.metric("Naive MAE (PHP/kg)", f"{overall['naive_MAE']:.2f}")
    c4.metric("Naive average % error", f"{overall['naive_MAPE']:.1f}%")

    if model == acc.NAIVE:
        st.info("Naive is the reference: the price of last month, unchanged.")
    elif overall["beats_naive"]:
        st.success(
            f"{model} beats the naive last-month price: MAE ₱{overall['MAE']:.2f} vs "
            f"₱{overall['naive_MAE']:.2f}/kg ({overall['mae_gain_pct']:.1f}% lower)."
        )
    else:
        st.warning(
            f"{model} does not beat the naive last-month price here: MAE "
            f"₱{overall['MAE']:.2f} vs ₱{overall['naive_MAE']:.2f}/kg."
        )

    # ---- per-market table
    if single:
        table = acc.per_market_month(df, model, month)
        shown = table.rename(columns={
            "market": "Market",
            "actual": "Actual (₱/kg)",
            "predicted": "Predicted (₱/kg)",
            "difference": "Difference (₱/kg)",
            "pct_error": "% error",
            "naive_predicted": "Naive prediction (₱/kg)",
            "naive_pct_error": "Naive % error",
            "beats_naive": "Beats naive",
        })
        error_field, naive_field = "pct_error", "naive_pct_error"
        chart_title = "Percent error by market"
    else:
        table = acc.per_market(data, model)
        shown = table.rename(columns={
            "market": "Market",
            "months": "Months",
            "MAE": "MAE (₱/kg)",
            "MAPE": "Average % error",
            "naive_MAE": "Naive MAE (₱/kg)",
            "naive_MAPE": "Naive average % error",
            "beats_naive": "Beats naive",
        })
        error_field, naive_field = "MAPE", "naive_MAPE"
        chart_title = "Average percent error by market"

    wins = table["beats_naive"].dropna()
    if model != acc.NAIVE and len(wins):
        st.caption(f"Beats naive in {int(wins.sum())} of {len(wins)} markets "
                   "(lower absolute error than the last-month price).")

    display = shown.copy()
    display["Beats naive"] = display["Beats naive"].map(
        lambda v: "–" if pd.isna(v) else ("✓" if bool(v) else "✗")
    )
    display = display.round(2)
    st.dataframe(display, hide_index=True)

    # ---- chart: bars = model, dashed line = naive average
    if model != acc.NAIVE:
        fig = go.Figure()
        for flag, name, color in ((True, "Beats naive", GOOD), (False, "Does not beat naive", BAD)):
            part = table[table["beats_naive"].astype(bool) == flag]
            if len(part):
                fig.add_bar(x=part["market"], y=part[error_field],
                            name=name, marker_color=color)
        naive_level = table[naive_field].mean()
        fig.add_hline(
            y=naive_level, line_dash="dash", line_color=GREY,
            annotation_text=f"Naive average {naive_level:.1f}%",
            annotation_position="top left",
        )
        fig.update_layout(
            title=chart_title,
            yaxis_title="% error (lower is better)",
            xaxis_title=None,
            legend_title=None,
            margin=dict(t=60, b=40),
            height=380,
        )
        st.plotly_chart(fig)

    # ---- all models on the same rows
    with st.expander("All models on the same rows"):
        comparison = acc.compare_models(data).copy()
        comparison["Beats naive (MAE)"] = comparison["Beats naive (MAE)"].map(
            lambda v: "–" if v is None or pd.isna(v) else ("yes" if bool(v) else "no")
        )
        comparison["Markets beating naive"] = comparison["Markets beating naive"].map(
            lambda v: "–" if v is None or pd.isna(v) else str(int(v))
        )
        st.dataframe(comparison.round(2), hide_index=True)

    st.download_button(
        "Download the market table (CSV)",
        display.to_csv(index=False),
        file_name=f"forecast_vs_actual_{model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------------ page

st.title("Forecast vs actual")
render_banner()

view = st.radio(
    "Data",
    ["Backtest: Jul 2025 to Jun 2026", "Live month: prices you entered"],
    horizontal=True,
)

if view.startswith("Backtest"):
    try:
        backtest = load_backtest()
    except FileNotFoundError as error:
        st.error(str(error))
    else:
        st.caption(
            "Each forecast uses only data from before its month. The prices shown are "
            "the real prices for these 12 months."
        )
        show_view(backtest, "backtest")
else:
    log = st.session_state.get("forecast_log", flog.empty_log())
    actuals = st.session_state.get("entered_actuals", pd.DataFrame())
    scored = flog.join_actuals(log, actuals) if len(actuals) else pd.DataFrame()

    if scored.empty:
        target = st.session_state.get("forecast_month", "the next month")
        st.info(
            f"Waiting for actual prices. Forecast for {target} is ready. "
            "Add the real prices on the 'Add actual prices' page, and the comparison "
            "appears here."
        )
    else:
        st.caption(
            "The two Linear Regression rows here are fitted on the price, as in the "
            "forecast script. They are not the change-based Linear Regression of the backtest."
        )
        show_view(scored, "live")

st.caption(
    "One month is a single data point, not a measure of accuracy. The full test "
    "period (Model performance page) is the main result."
)
