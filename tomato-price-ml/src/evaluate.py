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


def naive_predictions(df):
    """Predict using the previous month's price."""

    if "price_lag1" not in df.columns:
        raise ValueError("Missing price_lag1 column.")

    return df["price_lag1"].to_numpy()


def calculate_metrics(actual, predicted):
    """Calculate MAE, RMSE, and R2."""

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def evaluate_predictions(df, predictions, model_name):
    """Evaluate predictions overall and per market."""

    actual = df[config.TARGET_COLUMN]

    overall = {
        "Model": model_name,
        **calculate_metrics(actual, predictions),
    }

    evaluation = df[[config.MARKET_COLUMN]].copy()
    evaluation["actual"] = actual.to_numpy()
    evaluation["predicted"] = np.asarray(predictions)

    market_results = []

    for market, group in evaluation.groupby(config.MARKET_COLUMN):
        market_results.append({
            "Model": model_name,
            "Market": market,
            **calculate_metrics(
                group["actual"],
                group["predicted"],
            ),
        })

    return overall, pd.DataFrame(market_results)


def evaluate_naive(validation_1, validation_2, test):
    """Evaluate naive baseline on both validation years and test."""

    datasets = {
        "Validation 1": validation_1,
        "Validation 2": validation_2,
        "Test": test,
    }

    overall_results = []
    market_results = []

    for period, data in datasets.items():
        predictions = naive_predictions(data)

        overall, per_market = evaluate_predictions(
            data,
            predictions,
            "Naive",
        )

        overall["Period"] = period
        per_market["Period"] = period

        overall_results.append(overall)
        market_results.append(per_market)

    return (
        pd.DataFrame(overall_results),
        pd.concat(market_results, ignore_index=True),
    )


def run():
    """Run naive baseline evaluation."""

    from src.models import load_features
    from src.split import chronological_split, validation_folds

    print("Starting naive baseline evaluation...")

    df = load_features()

    _, test = chronological_split(df)
    folds = validation_folds(df)

    validation_1 = folds[0][1]
    validation_2 = folds[1][1]

    overall_df, market_df = evaluate_naive(
        validation_1,
        validation_2,
        test,
    )

    print("\nNAIVE BASELINE RESULTS")
    print(overall_df.to_string(index=False))

    print("\nNAIVE BASELINE PER-MARKET RESULTS")
    print(market_df.to_string(index=False))

    config.ensure_dirs()

    overall_df.to_csv(
        config.TABLES_DIR / "naive_metrics.csv",
        index=False,
    )

    market_df.to_csv(
        config.TABLES_DIR / "naive_per_market_metrics.csv",
        index=False,
    )

    print("\nEvaluation completed successfully.")
    print("Results saved in reports/tables/")


if __name__ == "__main__":
    run()

