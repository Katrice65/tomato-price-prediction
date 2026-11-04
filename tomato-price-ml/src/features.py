# src/features.py
"""Feature engineering for tomato price prediction (Phase 3).

Member A: time features (add_time_features) and the t_index redundancy check.
Members B and C: add lag / rolling / one-hot functions in the marked section.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from src.config import BASE_MONTH


# --------------------------------------------------------------------------
# Phase 3, Member A: time features
# --------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add year, month, month_sin, month_cos and t_index from the date column.

    t_index counts months since BASE_MONTH (2020-05 -> 0, 2026-06 -> 73) and
    is an exact linear function of year and month:
    t_index = 12 * (year - base.year) + (month - base.month).

    Args:
        df: DataFrame with a date column (string or datetime).
        date_col: Name of the date column.

    Returns:
        A copy of df with the five new columns; the input is not modified.
    """
    base = pd.Period(BASE_MONTH, freq="M")
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out["year"] = out[date_col].dt.year
    out["month"] = out[date_col].dt.month
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["t_index"] = 12 * (out["year"] - base.year) + (out["month"] - base.month)
    return out


def check_t_index_redundancy(df: pd.DataFrame) -> dict:
    """Show that t_index is a linear function of year and month.

    Fits LinearRegression(t_index ~ year + month) and checks the exact
    identity row by row.

    Args:
        df: DataFrame already passed through add_time_features.

    Returns:
        Dict with r2, coef_year, coef_month, intercept and identity_holds.
    """
    base = pd.Period(BASE_MONTH, freq="M")
    x, y = df[["year", "month"]], df["t_index"]
    lr = LinearRegression().fit(x, y)
    identity = 12 * (df["year"] - base.year) + (df["month"] - base.month)
    return {
        "r2": float(lr.score(x, y)),
        "coef_year": float(lr.coef_[0]),
        "coef_month": float(lr.coef_[1]),
        "intercept": float(lr.intercept_),
        "identity_holds": bool((identity == df["t_index"]).all()),
    }


# --------------------------------------------------------------------------
# Phase 3, Members B / C: lags, rolling mean, region encoding
# (keep your existing functions here; merge, do not overwrite)
# --------------------------------------------------------------------------