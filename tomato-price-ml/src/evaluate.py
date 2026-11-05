"""Evaluation helpers for the tomato price models."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def regression_metrics(y_true, y_pred):
    """Return MAE, RMSE and R2 in PHP/kg for a prediction array."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def naive_baseline(test_df):
    """Return the naive last-month baseline for each test row."""

    if "price_lag1" not in test_df.columns:
        raise KeyError("price_lag1 is required for the naive baseline")
    return test_df["price_lag1"].to_numpy()


def per_market_metrics(test_df, predictions, target_col=config.TARGET_COLUMN):
    """Compute MAE/RMSE/R2 per market for each model, including naive baseline."""

    rows = []
    for model_name, pred in predictions.items():
        model_df = test_df.assign(pred=pred)
        for market, part in model_df.groupby(config.MARKET_COLUMN):
            scores = regression_metrics(part[target_col], part["pred"])
            naive_mae = mean_absolute_error(part[target_col], part["price_lag1"])
            rows.append(
                {
                    "model": model_name,
                    "market": market,
                    "n": len(part),
                    "MAE": float(scores["MAE"]),
                    "RMSE": float(scores["RMSE"]),
                    "R2": float(scores["R2"]),
                    "naive_MAE": float(naive_mae),
                    "beats_naive": bool(scores["MAE"] < naive_mae),
                }
            )
    return pd.DataFrame(rows)


def compare_to_naive(metrics_df):
    """Add a `Beats naive?` flag to a model-level metrics table."""

    metrics = metrics_df.copy()
    if "Model" not in metrics.columns:
        raise KeyError("Expected a 'Model' column in the metrics table")
    if "MAE" not in metrics.columns:
        raise KeyError("Expected an 'MAE' column in the metrics table")

    naive_row = metrics.iloc[0].to_dict()
    naive_mae = naive_row["MAE"]
    metrics["Beats naive?"] = np.where(metrics["MAE"] < naive_mae, "yes", "no")
    metrics.loc[metrics["Model"] == naive_row["Model"], "Beats naive?"] = "-"
    return metrics

