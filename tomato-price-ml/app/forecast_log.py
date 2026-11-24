"""Forecast log: what the app predicted, kept so it can be scored later.

Optional feature (roll-forward). No Streamlit here; the page keeps the log in
st.session_state, and these functions only work on DataFrames.

Log format, one row per forecast month x market x model:
    forecast_month, market, model, predicted, made_at, typhoon_used

Model names in the log
----------------------
src/predict_next_month.py fits the two Linear Regressions on the PRICE, but the
validated Linear Regression in the backtest is fitted on the CHANGE (price minus
last month). They are different models, so the live log names them
"... (price target)" and never mixes them with the backtest names.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LOG_COLUMNS = [
    "forecast_month", "market", "model", "predicted", "made_at", "typhoon_used",
]

# columns of forecast_next_month.csv -> model names used in the live log
FORECAST_COLUMN_TO_MODEL = {
    "naive_last_month": "Naive",
    "linear_regression": "Linear Regression (price target)",
    "linear_regression_no_year_month": "Linear Regression (no year/month, price target)",
    "rf_standard": "RF Standard",
    "rf_residual": "RF Residual",
    "hybrid": "Hybrid",
}

# columns that are not models
NON_MODEL_COLUMNS = {"market", "last_price"}


def empty_log() -> pd.DataFrame:
    return pd.DataFrame(columns=LOG_COLUMNS)


def wide_to_log(forecast: pd.DataFrame, forecast_month, made_at="app",
                typhoon_used=True) -> pd.DataFrame:
    """Turn a forecast table (market, last_price, one column per model) into log rows."""

    value_columns = [c for c in forecast.columns if c not in NON_MODEL_COLUMNS]
    unknown = [c for c in value_columns if c not in FORECAST_COLUMN_TO_MODEL]
    if unknown:
        raise ValueError(f"Unknown forecast columns: {unknown}")

    long = forecast.melt(
        id_vars="market", value_vars=value_columns,
        var_name="model", value_name="predicted",
    )
    long["model"] = long["model"].map(FORECAST_COLUMN_TO_MODEL)
    long["forecast_month"] = pd.Timestamp(forecast_month)
    long["made_at"] = made_at
    long["typhoon_used"] = bool(typhoon_used)
    return long[LOG_COLUMNS]


def merge_log(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Add new rows; a newer forecast for the same month, market and model replaces the old."""

    both = pd.concat([old, new], ignore_index=True)
    both["forecast_month"] = pd.to_datetime(both["forecast_month"])
    both = both.drop_duplicates(
        subset=["forecast_month", "market", "model"], keep="last"
    )
    return both.sort_values(["forecast_month", "market", "model"]).reset_index(drop=True)


def join_actuals(log: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Match logged forecasts with entered actual prices.

    actuals: columns date, market, price (the real price of that month).
    Returns the long table used by accuracy.py: date, market, model, actual,
    predicted. Months without an actual price are left out. The naive forecast
    is part of the log, so every scored month has its naive comparison.
    """

    if log.empty or actuals.empty:
        return pd.DataFrame(columns=["date", "market", "model", "actual", "predicted"])

    forecasts = log.assign(date=pd.to_datetime(log["forecast_month"]))
    real = actuals.assign(date=pd.to_datetime(actuals["date"]))[["date", "market", "price"]]
    joined = forecasts.merge(real, on=["date", "market"], how="inner")
    joined = joined.rename(columns={"price": "actual"})
    return joined[["date", "market", "model", "actual", "predicted"]].reset_index(drop=True)


def save_log(log: pd.DataFrame, path) -> None:
    """Optional: write the log to disk (useful for a local run; hosted apps forget it)."""

    log.to_csv(path, index=False)


def load_log(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return empty_log()
    return pd.read_csv(path, parse_dates=["forecast_month"])
