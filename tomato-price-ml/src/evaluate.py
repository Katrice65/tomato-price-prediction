
"""Phase 4 - Naive baseline and model evaluation utilities."""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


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
