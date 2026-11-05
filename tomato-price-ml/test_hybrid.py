
"""Phase 4 - Hybrid model evaluation (Member C).

Hybrid = 50% Naive + 50% best validation model.
The best model is Linear Regression without year/month,
selected using the two validation folds only.
"""

import numpy as np
import pandas as pd

from src import config
from src.models import load_features
from src.split import chronological_split, validation_folds
from src.lr_model import make_change_target, fit_and_predict, regression_metrics


def hybrid_predictions(naive_pred, best_pred):
    """Combine Naive and best-model predictions equally."""
    return 0.5 * np.asarray(naive_pred) + 0.5 * np.asarray(best_pred)


def evaluate_hybrid(data, predictions, period):
    """Calculate overall and per-market Hybrid metrics."""

    actual = data[config.TARGET_COLUMN]
    overall = {
        "Model": "Hybrid (50/50 Naive + LR no year/month)",
        "Period": period,
        **regression_metrics(actual, predictions),
    }

    rows = []
    evaluation = data[[config.MARKET_COLUMN]].copy()
    evaluation["actual"] = actual.to_numpy()
    evaluation["predicted"] = np.asarray(predictions)
    evaluation["naive"] = data["price_lag1"].to_numpy()

    for market, group in evaluation.groupby(config.MARKET_COLUMN):
        scores = regression_metrics(
            group["actual"],
            group["predicted"],
        )
        naive_mae = regression_metrics(
            group["actual"],
            group["naive"],
        )["MAE"]

        rows.append({
            "Model": "Hybrid",
            "Period": period,
            "Market": market,
            **scores,
            "naive_MAE": naive_mae,
            "beats_naive": scores["MAE"] < naive_mae,
        })

    return overall, pd.DataFrame(rows)


def run():
    print("Starting Hybrid evaluation...")

    config.ensure_dirs()
    df = load_features()

    overall_results = []
    market_results = []

    # Evaluate both validation years.
    folds = validation_folds(df)

    for fold_number, (train_df, valid_df) in enumerate(folds, start=1):
        train_change = make_change_target(train_df)
        valid_change = make_change_target(valid_df)

        model, best_pred, _ = fit_and_predict(
            train_change,
            valid_change,
            exclude=("year", "month"),
        )

        naive_pred = valid_df["price_lag1"].to_numpy()
        hybrid_pred = hybrid_predictions(naive_pred, best_pred)

        overall, per_market = evaluate_hybrid(
            valid_df,
            hybrid_pred,
            f"Validation {fold_number}",
        )

        overall_results.append(overall)
        market_results.append(per_market)

    # Final model: train once on all 590 training rows.
    train_df, test_df = chronological_split(df)

    train_change = make_change_target(train_df)
    test_change = make_change_target(test_df)

    final_model, best_test_pred, _ = fit_and_predict(
        train_change,
        test_change,
        exclude=("year", "month"),
    )

    naive_test_pred = test_df["price_lag1"].to_numpy()
    hybrid_test_pred = hybrid_predictions(
        naive_test_pred,
        best_test_pred,
    )

    overall, per_market = evaluate_hybrid(
        test_df,
        hybrid_test_pred,
        "Test",
    )

    overall_results.append(overall)
    market_results.append(per_market)

    # Save results.
    overall_df = pd.DataFrame(overall_results)
    market_df = pd.concat(market_results, ignore_index=True)

    overall_df.to_csv(
        config.TABLES_DIR / "hybrid_metrics.csv",
        index=False,
    )

    market_df.to_csv(
        config.TABLES_DIR / "hybrid_per_market_metrics.csv",
        index=False,
    )

    print("\nHYBRID RESULTS")
    print(overall_df.to_string(index=False))

    print("\nHYBRID PER-MARKET RESULTS")
    print(market_df.to_string(index=False))

    print("\nSaved hybrid_metrics.csv")
    print("Saved hybrid_per_market_metrics.csv")
    print("Hybrid evaluation completed successfully.")


if __name__ == "__main__":
    run()
