
"""Metrics and naive baseline evaluation."""

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def calculate_metrics(y_true, y_pred):
    """
    Calculate MAE, RMSE, and R-squared.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_predictions(y_true, y_pred):
    """
    Evaluate predictions overall and separately for each market.

    Returns:
        overall_metrics: Dictionary of overall evaluation metrics.
        market_metrics: DataFrame of metrics per market.
    """

    overall_metrics = calculate_metrics(y_true, y_pred)

    return overall_metrics


def evaluate_by_market(df, actual_col, predicted_col):
    """
    Calculate MAE, RMSE, and R2 for each market.
    """

    results = []

    for market, group in df.groupby(config.MARKET_COLUMN):

        metrics = calculate_metrics(
            group[actual_col],
            group[predicted_col]
        )

        metrics[config.MARKET_COLUMN] = market
        results.append(metrics)

    return pd.DataFrame(results)


def naive_predictions(df):
    """
    Use the previous month's price in the same market
    as the prediction for the current month.
    """

    result = df.copy()

    result["naive_prediction"] = (
        result.groupby(config.MARKET_COLUMN)[config.TARGET_COLUMN]
        .shift(1)
    )

    return result


def evaluate_naive_baseline(df):
    """
    Evaluate the naive forecast using price_lag1.

    The naive prediction is the previous month's price
    from the same market.
    """

    result = df.copy()

    if "price_lag1" not in result.columns:
        raise ValueError("price_lag1 is required for naive evaluation.")

    metrics = calculate_metrics(
        result[config.TARGET_COLUMN],
        result["price_lag1"]
    )

    return metrics


def compare_models(y_true, model_predictions, naive_predictions):
    """
    Compare model MAE against the naive baseline MAE.

    Returns a DataFrame showing whether each model
    beats the naive baseline.
    """

    naive_metrics = calculate_metrics(
        y_true,
        naive_predictions
    )

    results = []

    for model_name, predictions in model_predictions.items():

        model_metrics = calculate_metrics(
            y_true,
            predictions
        )

        results.append({
            "model": model_name,
            "MAE": model_metrics["MAE"],
            "RMSE": model_metrics["RMSE"],
            "R2": model_metrics["R2"],
            "naive_MAE": naive_metrics["MAE"],
            "beats_naive": model_metrics["MAE"] < naive_metrics["MAE"],
        })

    return pd.DataFrame(results)
