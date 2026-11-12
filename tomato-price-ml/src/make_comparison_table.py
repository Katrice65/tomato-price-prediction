"""Build a test-accuracy summary from saved results and saved model artifacts."""

import joblib
import numpy as np
import pandas as pd

from src import config
from src.evaluate import naive_predictions
from src.lr_model import build_lr_pipeline
from src.models import load_features, numeric_columns
from src.split import chronological_split


MODEL_ROWS = [
    {
        "label": "Naive (last month)",
        "comparison_model": "Naive",
        "validation_model": "Naive (last month)",
        "per_market_model": "Naive",
    },
    {
        "label": "Linear Regression on change",
        "comparison_model": "Linear Regression (no year/month)",
        "validation_model": "Linear Regression on change",
        "per_market_model": "Linear Regression (no year/month)",
    },
    {
        "label": "RF standard on price",
        "comparison_model": "RF Standard",
        "validation_model": "RF standard on price",
        "per_market_model": "RF Standard",
    },
    {
        "label": "RF residual on change",
        "comparison_model": "RF Residual",
        "validation_model": "RF residual on change",
        "per_market_model": "RF Residual",
    },
    {
        "label": "Hybrid (50/50 naive + Linear Regression)",
        "comparison_model": "Hybrid",
        "validation_model": "Hybrid (50/50 naive + best model)",
        "per_market_model": "Hybrid",
    },
]

EXPECTED_TEST_MAE = {
    "Naive (last month)": 12.397,
    "Linear Regression on change": 16.592,
    "RF standard on price": 11.995,
    "RF residual on change": 13.186,
    "Hybrid (50/50 naive + Linear Regression)": 11.989,
}


def _read_unique_row(table, model_column, model_name, path):
    rows = table.loc[table[model_column] == model_name]
    if len(rows) != 1:
        raise ValueError(
            f"Expected exactly one {model_name!r} row in {path}, got {len(rows)}."
        )
    return rows.iloc[0]


def _load_test_predictions():
    """Recreate evaluate.py's test predictions using saved, already-fitted models."""
    data = load_features()
    _, test = chronological_split(data)

    if len(test) != 120:
        raise ValueError(f"Expected 120 test rows, got {len(test)}.")
    test_dates = pd.to_datetime(test[config.DATE_COLUMN])
    if (
        test_dates.min().strftime("%Y-%m") != config.TEST_START[:7]
        or test_dates.max().strftime("%Y-%m") != config.TEST_END[:7]
    ):
        raise ValueError(
            "Test rows do not span the configured 2025-07 to 2026-06 period."
        )

    predictions = {
        "Naive": naive_predictions(test),
    }

    lr_model = joblib.load(config.MODELS_DIR / "lr_no_year_month.joblib")
    _, lr_features = build_lr_pipeline(exclude=("year", "month"))
    predictions["Linear Regression (no year/month)"] = (
        lr_model.predict(test[lr_features])
        + test["price_lag1"].to_numpy()
    )

    rf_standard = joblib.load(config.MODELS_DIR / "rf_standard.joblib")
    predictions["RF Standard"] = rf_standard.predict(test[config.FEATURES])

    rf_residual = joblib.load(config.MODELS_DIR / "rf_residual.joblib")
    residual_features = numeric_columns() + config.CATEGORICAL_FEATURES
    predictions["RF Residual"] = rf_residual.predict(test[residual_features])

    metadata_path = config.TABLES_DIR / "training_metadata.csv"
    metadata = pd.read_csv(metadata_path)
    if metadata.empty:
        raise ValueError(f"No training metadata found in {metadata_path}.")
    metadata = metadata.iloc[0]
    if metadata["selected_lr"] != "LR_no_year_month":
        raise ValueError(
            "Saved metadata does not identify Linear Regression without "
            "year/month as the selected hybrid partner."
        )

    naive_weight = float(metadata["hybrid_weight_naive"])
    partner_weight = float(metadata["hybrid_weight_best_lr"])
    if not np.isclose(naive_weight + partner_weight, 1.0):
        raise ValueError("Saved hybrid weights do not sum to 1.")
    predictions["Hybrid"] = (
        naive_weight * predictions["Naive"]
        + partner_weight * predictions["Linear Regression (no year/month)"]
    )

    actual = test[config.TARGET_COLUMN].to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual <= 0).any():
        raise ValueError("Test actual prices must be finite and positive for MAPE.")
    for model_name, values in predictions.items():
        if len(values) != len(test) or not np.isfinite(values).all():
            raise ValueError(
                f"Invalid predictions for {model_name}: expected "
                f"{len(test)} finite values."
            )

    return test, actual, predictions


def build_table():
    tables_dir = config.TABLES_DIR
    comparison_path = tables_dir / "final_model_comparison.csv"
    validation_path = tables_dir / "results_table.csv"
    per_market_path = tables_dir / "final_per_market_comparison.csv"

    comparison = pd.read_csv(comparison_path)
    validation = pd.read_csv(validation_path)
    per_market = pd.read_csv(per_market_path)
    test, actual, predictions = _load_test_predictions()

    output_rows = []
    mae_differences = []

    for row in MODEL_ROWS:
        label = row["label"]
        saved = _read_unique_row(
            comparison, "Model", row["comparison_model"], comparison_path
        )
        validation_saved = _read_unique_row(
            validation, "Model", row["validation_model"], validation_path
        )
        market_rows = per_market.loc[
            per_market["Model"] == row["per_market_model"]
        ]
        if len(market_rows) != 10:
            raise ValueError(
                f"Expected 10 per-market rows for {row['per_market_model']!r}, "
                f"got {len(market_rows)}."
            )

        model_predictions = predictions[row["comparison_model"]]
        predicted_mae = float(np.mean(np.abs(actual - model_predictions)))
        saved_mae = float(saved["MAE"])
        expected_mae = EXPECTED_TEST_MAE[label]
        if round(saved_mae, 3) != expected_mae:
            mae_differences.append(
                f"{label}: final_model_comparison.csv MAE "
                f"{saved_mae:.3f}, expected {expected_mae:.3f}"
            )
        if round(predicted_mae, 3) != round(saved_mae, 3):
            mae_differences.append(
                f"{label}: reconstructed prediction MAE {predicted_mae:.3f}, "
                f"saved MAE {saved_mae:.3f}"
            )

        mape = float(np.mean(np.abs(actual - model_predictions) / actual) * 100)
        error_accuracy = 100.0 - mape
        beats_count = int(market_rows["beats_naive"].astype(bool).sum())

        output_rows.append(
            {
                "Model": label,
                "Val 1 MAE": float(validation_saved["Val 1 MAE"]),
                "Val 2 MAE": float(validation_saved["Val 2 MAE"]),
                "Test MAE": saved_mae,
                "Test RMSE": float(saved["RMSE"]),
                "Test R2": float(saved["R2"]),
                "Markets beating naive (of 10)": (
                    "-" if label == "Naive (last month)" else f"{beats_count}/10"
                ),
                "Error accuracy": round(error_accuracy, 1),
            }
        )

    if mae_differences:
        print("Test MAE check failed; no output CSV was written:")
        for difference in mae_differences:
            print(f"- {difference}")
        return None

    return pd.DataFrame(
        output_rows,
        columns=[
            "Model",
            "Val 1 MAE",
            "Val 2 MAE",
            "Test MAE",
            "Test RMSE",
            "Test R2",
            "Markets beating naive (of 10)",
            "Error accuracy",
        ],
    )


def main():
    output_path = config.TABLES_DIR / "phase5_accuracy_summary.csv"
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists; refusing to overwrite a saved result."
        )

    table = build_table()
    if table is None:
        return 1

    formatted = table.copy()
    for column in (
        "Val 1 MAE",
        "Val 2 MAE",
        "Test MAE",
        "Test RMSE",
        "Test R2",
    ):
        formatted[column] = formatted[column].map(lambda value: f"{value:.3f}")
    formatted["Error accuracy"] = formatted["Error accuracy"].map(
        lambda value: f"{value:.1f}"
    )

    formatted.to_csv(output_path, index=False)
    print(formatted.to_string(index=False))
    print(f"\nSaved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
