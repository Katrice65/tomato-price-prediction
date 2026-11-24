"""Accuracy helpers for the Forecast vs actual page.

Plain pandas, no Streamlit, so it can be tested on its own.

Input format ("long" table), one row per date x market x model:
    date, market, model, actual, predicted

Definitions (PHP/kg):
    difference   = predicted - actual
    % error      = |predicted - actual| / actual * 100
    MAE / MAPE   = mean of |difference| / mean of % error
A model "beats naive" when its error is smaller than the naive
(last month's price) error on the same rows. A tie is not a win.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NAIVE = "Naive"
DEFAULT_MODEL = "Hybrid"
MODEL_ORDER = [
    "Hybrid",
    "RF Standard",
    "RF Residual",
    "Linear Regression",
    "Linear Regression (no year/month)",
    NAIVE,
]
REQUIRED_COLUMNS = ["date", "market", "model", "actual", "predicted"]

ROOT = Path(__file__).resolve().parents[1]
BACKTEST_PATH = ROOT / "reports" / "tables" / "test_predictions.csv"


# --------------------------------------------------------------- loading

def load_backtest(path=None) -> pd.DataFrame:
    """Read the backtest (test period) predictions file."""

    path = Path(path) if path else BACKTEST_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create it from the tomato-price-ml folder with: "
            "python -m src.make_test_predictions"
        )
    return check_long(pd.read_csv(path, parse_dates=["date"]))


def check_long(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the long table and return a clean copy."""

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    out = df[REQUIRED_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"])
    for column in ("actual", "predicted"):
        out[column] = pd.to_numeric(out[column], errors="raise")
    if not np.isfinite(out[["actual", "predicted"]].to_numpy()).all():
        raise ValueError("actual / predicted contain missing or infinite values")
    if (out["actual"] <= 0).any():
        raise ValueError("actual prices must be positive (percent error divides by them)")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- errors

def add_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Add difference, abs_error and pct_error columns."""

    out = check_long(df)
    out["difference"] = out["predicted"] - out["actual"]
    out["abs_error"] = out["difference"].abs()
    out["pct_error"] = out["abs_error"] / out["actual"] * 100
    return out


def match_model(name, options, default=DEFAULT_MODEL):
    """Find `name` in `options` ignoring case ("RF standard" = "RF Standard").

    Falls back to `default`, then to the first option.
    """

    options = list(options)
    if name:
        wanted = str(name).strip().lower()
        for option in options:
            if option.lower() == wanted:
                return option
    for option in options:
        if option.lower() == default.lower():
            return option
    return options[0]


def ordered_models(df: pd.DataFrame) -> list[str]:
    """Models present in df: known ones in MODEL_ORDER first, then others."""

    present = list(pd.unique(df["model"]))
    known = [m for m in MODEL_ORDER if m in present]
    return known + [m for m in present if m not in known]


def month_label(value) -> str:
    return pd.Timestamp(value).strftime("%b %Y")


def months_available(df: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(df["date"]).unique())


# --------------------------------------------------------------- metrics

def metrics(df: pd.DataFrame) -> dict:
    """MAE, RMSE, MAPE and bias for the rows in df (one model)."""

    d = add_errors(df)
    return {
        "n": int(len(d)),
        "MAE": float(d["abs_error"].mean()),
        "RMSE": float(np.sqrt((d["difference"] ** 2).mean())),
        "MAPE": float(d["pct_error"].mean()),
        "bias": float(d["difference"].mean()),
    }


def model_vs_naive(df: pd.DataFrame, model: str) -> dict:
    """Overall scores of `model` next to naive on the same rows."""

    mine = metrics(df[df["model"] == model])
    naive = metrics(df[df["model"] == NAIVE])
    result = {
        "model": model,
        "n": mine["n"],
        "MAE": mine["MAE"],
        "MAPE": mine["MAPE"],
        "naive_MAE": naive["MAE"],
        "naive_MAPE": naive["MAPE"],
    }
    if model == NAIVE:
        result.update(mae_gain=0.0, mae_gain_pct=0.0, beats_naive=None)
    else:
        gain = naive["MAE"] - mine["MAE"]  # positive = better than naive
        result.update(
            mae_gain=gain,
            mae_gain_pct=gain / naive["MAE"] * 100,
            beats_naive=bool(mine["MAE"] < naive["MAE"]),
        )
    return result


def _pair_with_naive(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per date x market with the model and naive side by side."""

    d = add_errors(df)
    keys = ["date", "market"]
    mine = d[d["model"] == model]
    naive = d[d["model"] == NAIVE][
        keys + ["predicted", "pct_error", "abs_error"]
    ].rename(columns={
        "predicted": "naive_predicted",
        "pct_error": "naive_pct_error",
        "abs_error": "naive_abs_error",
    })
    return mine.merge(naive, on=keys, how="left")


def per_market_month(df: pd.DataFrame, model: str, month) -> pd.DataFrame:
    """Table for one month: one row per market."""

    paired = _pair_with_naive(df, model)
    paired = paired[paired["date"] == pd.Timestamp(month)]
    out = paired[[
        "market", "actual", "predicted", "difference", "pct_error",
        "naive_predicted", "naive_pct_error",
    ]].copy()
    out["beats_naive"] = (paired["abs_error"] < paired["naive_abs_error"]).to_numpy()
    if model == NAIVE:
        out["beats_naive"] = np.nan
    return out.sort_values("market").reset_index(drop=True)


def per_market(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """Table over all months in df: one row per market (MAE, MAPE, naive)."""

    paired = _pair_with_naive(df, model)
    grouped = paired.groupby("market").agg(
        months=("date", "nunique"),
        MAE=("abs_error", "mean"),
        MAPE=("pct_error", "mean"),
        naive_MAE=("naive_abs_error", "mean"),
        naive_MAPE=("naive_pct_error", "mean"),
    ).reset_index()
    grouped["beats_naive"] = grouped["MAE"] < grouped["naive_MAE"]
    if model == NAIVE:
        grouped["beats_naive"] = np.nan
    return grouped.sort_values("market").reset_index(drop=True)


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    """All models on the same rows, sorted by MAE (lowest first)."""

    rows = []
    for model in ordered_models(df):
        overall = model_vs_naive(df, model)
        markets = per_market(df, model)
        rows.append({
            "Model": model,
            "MAE (PHP/kg)": overall["MAE"],
            "MAPE (%)": overall["MAPE"],
            "Beats naive (MAE)": overall["beats_naive"],
            "Markets beating naive": (
                None if model == NAIVE else int(markets["beats_naive"].sum())
            ),
            "Markets": int(len(markets)),
        })
    return pd.DataFrame(rows).sort_values("MAE (PHP/kg)").reset_index(drop=True)
