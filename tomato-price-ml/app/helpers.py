"""Shared functions for all pages. Owner: Member 1.

Reads the saved project files. If prices were entered on the "Add actual prices"
page, the session's data and forecast are used instead.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"

# Sidebar name -> column in forecast_next_month.csv
MODEL_COLUMNS = {
    "Hybrid": "hybrid",
    "RF standard": "rf_standard",
    "RF residual": "rf_residual",
    "Linear Regression": "linear_regression",
    "Naive": "naive_last_month",
}
MODELS = list(MODEL_COLUMNS)

# The forecast file's Linear Regression predicts the price. The one in the test
# tables predicts the monthly change, so its test error does not apply.
NO_TEST_ERROR = {"Linear Regression"}


@st.cache_data
def _read_csv(path: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(path)  # "modified" refreshes the cache when a file changes


def _table(path: Path) -> pd.DataFrame:
    return _read_csv(str(path), path.stat().st_mtime).copy()


def _live():
    """The roll-forward result from this session, or None for the original data."""
    if st.session_state.get("data_mode") == "original + entries":
        return st.session_state.get("latest_forecast")
    return None


def load_clean() -> pd.DataFrame:
    """Cleaned prices (740 rows, plus any entered in this session)."""
    if _live() is not None:
        df = st.session_state["clean_data"].copy()
    else:
        df = _table(ROOT / "data" / "interim" / "tomato_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["market", "date"]).reset_index(drop=True)


def get_markets() -> list:
    return sorted(load_clean()["market"].unique())


def latest_month() -> pd.Timestamp:
    return load_clean()["date"].max()


def forecast_month() -> pd.Timestamp:
    return latest_month() + pd.DateOffset(months=1)


def forecast_table() -> pd.DataFrame:
    """All markets, same columns as forecast_next_month.csv."""
    live = _live()
    if live is not None:
        return live.table.copy()
    return _table(TABLES / "forecast_next_month.csv")


def get_forecast(model: str, market: str = None) -> pd.DataFrame:
    """forecast_next_month.csv columns plus 'forecast' (the chosen model).

    One row if a market is given, otherwise all markets.
    """
    table = forecast_table()
    table["forecast"] = table[MODEL_COLUMNS[model]]
    if market is not None:
        table = table[table["market"] == market]
        if table.empty:
            raise ValueError(f"Unknown market: {market}")
    return table.reset_index(drop=True)


def _test_row(model: str, market: str):
    """Row of final_per_market_comparison.csv, or None if it does not apply."""
    if model in NO_TEST_ERROR:
        return None
    t = _table(TABLES / "final_per_market_comparison.csv")
    row = t[(t["Model"].str.lower() == model.lower()) & (t["Market"] == market)]
    if row.empty:
        raise ValueError(f"No test result for {model}, {market}")
    return row.iloc[0]


def typical_error(model: str, market: str):
    """Test MAE in PHP/kg, or None if there is no matching test result."""
    row = _test_row(model, market)
    return None if row is None else float(row["MAE"])


def beats_naive(market: str, model: str = "Hybrid"):
    """True/False on the test period; None for Naive or when there is no result."""
    row = None if model == "Naive" else _test_row(model, market)
    if row is None:
        return None
    return str(row["beats_naive"]).lower() == "true"


def render_banner():
    st.info(f"Latest data: {latest_month():%b %Y} · "
            f"Forecasting: {forecast_month():%b %Y}")
