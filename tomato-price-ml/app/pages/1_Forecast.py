"""Forecast tab. Owner: Member 1. Reads data only through helpers."""
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
import streamlit as st

import helpers

model = st.session_state["model"]
market = st.session_state["market"]
month = helpers.forecast_month()

row = helpers.get_forecast(model, market).iloc[0]
forecast, last = float(row["forecast"]), float(row["last_price"])
naive = float(row["naive_last_month"])
error = helpers.typical_error(model, market)
change = (forecast - last) / last * 100

st.title(f"{market}: {month:%B %Y} forecast")
st.caption(f"Model: {model} · prices in PHP/kg")

c1, c2, c3 = st.columns(3)
c1.metric("Forecast", f"₱{forecast:.2f}", f"{change:+.1f}% vs last month",
          delta_color="off")
c2.metric(f"Last month ({helpers.latest_month():%b %Y})", f"₱{last:.2f}")
c3.metric("Naive forecast", f"₱{naive:.2f}")
if error is None:
    st.warning("No range or beats-naive badge for Linear Regression: this forecast "
               "version predicts the price, but the saved test results are for the "
               "version that predicts the monthly change.")
else:
    st.write(f"Typical-error range (test MAE ± ₱{error:.2f}): "
             f"**₱{max(forecast - error, 0):.2f} to ₱{forecast + error:.2f}**. "
             "This is not a guaranteed limit.")

wins = helpers.beats_naive(market, model)
if model == "Naive":
    st.info("This is the naive baseline: next month equals last month.")
elif wins:
    st.success(f"{model} beats naive in {market} on the test period "
               "(Jul 2025 to Jun 2026, MAE).")
elif wins is not None:
    st.error(f"{model} does NOT beat naive in {market} on the test period "
             "(Jul 2025 to Jun 2026, MAE).")
if helpers.latest_month().to_period("M") > pd.Period("2026-06", freq="M"):
    st.caption("Using prices entered in this session. Typical errors and badges "
               "still come from the Jul 2025 to Jun 2026 test period.")

# 24-month chart
data = helpers.load_clean()
hist = data[data["market"] == market].sort_values("date").tail(24)
fig = go.Figure()
fig.add_scatter(x=hist["date"], y=hist["price"], mode="lines+markers", name="Actual")
band = None
if error is not None:
    band = dict(type="data", symmetric=False, array=[error],
                arrayminus=[min(error, forecast)])
fig.add_scatter(x=[month + (hist["date"].iloc[-1] - helpers.latest_month())],
                y=[forecast], mode="markers", name="Forecast",
                marker=dict(size=12, symbol="diamond"), error_y=band)
fig.update_layout(title="Last 24 months and forecast", yaxis_title="PHP/kg")
st.plotly_chart(fig)

# Model strip: all models on one price axis
st.subheader("How the models compare")
values = {m: float(row[col]) for m, col in helpers.MODEL_COLUMNS.items()}
strip = go.Figure()
palette = qualitative.Plotly
for i, (name, value) in enumerate(values.items()):
    colour = palette[i % len(palette)]
    strip.add_scatter(x=[value], y=[0], mode="markers", name=name,
                      marker=dict(size=11, color=colour),
                      hovertemplate=f"{name}: ₱{value:.2f}<extra></extra>")
    if name == model:
        # larger hollow ring around the selected model's dot, so nothing is hidden
        strip.add_scatter(x=[value], y=[0], mode="markers", showlegend=False,
                          hoverinfo="skip",
                          marker=dict(size=22, color="rgba(0,0,0,0)",
                                      line=dict(width=3, color=colour)))
strip.update_layout(height=240, xaxis_title="PHP/kg",
                    yaxis=dict(visible=False, range=[-1, 1]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                xanchor="left", x=0),
                    margin=dict(t=60))
st.plotly_chart(strip)
st.dataframe(pd.DataFrame({"model": list(values), "forecast (PHP/kg)": list(values.values())}),
             hide_index=True)

# CSV: all markets for the selected model
table = helpers.get_forecast(model)
out = pd.DataFrame({
    "month": f"{month:%Y-%m}", "market": table["market"], "model": model,
    "last_price": table["last_price"], "naive_forecast": table["naive_last_month"],
    "forecast": table["forecast"],
    "change_pct": ((table["forecast"] / table["last_price"] - 1) * 100).round(2),
    "typical_error": [helpers.typical_error(model, m) for m in table["market"]],
})
st.download_button("Download forecast table (CSV)",
                   out.round(2).to_csv(index=False),
                   file_name=f"forecast_{month:%Y_%m}_{model.lower().replace(' ', '_')}.csv",
                   mime="text/csv")