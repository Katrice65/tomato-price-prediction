"""Save the test-period predictions of every model to one CSV.

Run from the tomato-price-ml folder:
    python -m src.make_test_predictions

Output: reports/tables/test_predictions.csv
Columns: date, market, model, actual, predicted   (120 test rows x 6 models)

How it works
------------
It reuses the saved, already-fitted models (same recipe as
src/make_comparison_table.py) and nothing is retrained or tuned:
    Naive                              last month's price
    Linear Regression                  models/lr.joblib (change model) + price_lag1
    Linear Regression (no year/month)  models/lr_no_year_month.joblib + price_lag1
    RF Standard                        models/rf_standard.joblib
    RF Residual                        models/rf_residual.joblib
    Hybrid                             0.5 * Naive + 0.5 * LR (no year/month)

Before it writes anything it checks that the MAE of every model equals the
MAE in reports/tables/final_model_comparison.csv. If one differs, it stops.
"""

import sys

import joblib
import numpy as np
import pandas as pd

from src import config
from src.make_comparison_table import _load_test_predictions
from src.models import make_lr

MODEL_ORDER = [
    "Hybrid",
    "RF Standard",
    "RF Residual",
    "Linear Regression",
    "Linear Regression (no year/month)",
    "Naive",
]

OUTPUT_PATH = config.TABLES_DIR / "test_predictions.csv"
COMPARISON_PATH = config.TABLES_DIR / "final_model_comparison.csv"
TOLERANCE = 0.0005  # PHP/kg


def build_predictions():
    """Return the long table of test predictions for all models."""

    test, actual, predictions = _load_test_predictions()

    # Plain Linear Regression (all time features): a change model, so the
    # last month's price is added back, the same way as the other LR.
    lr = joblib.load(config.MODELS_DIR / "lr.joblib")
    _, lr_columns = make_lr()
    predictions["Linear Regression"] = (
        lr.predict(test[lr_columns]) + test["price_lag1"].to_numpy()
    )

    frames = []
    for model in MODEL_ORDER:
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(test[config.DATE_COLUMN]).to_numpy(),
            "market": test[config.MARKET_COLUMN].to_numpy(),
            "model": model,
            "actual": actual,
            "predicted": np.asarray(predictions[model], dtype=float),
        }))

    table = pd.concat(frames, ignore_index=True)
    table["model"] = pd.Categorical(table["model"], MODEL_ORDER, ordered=True)
    table = table.sort_values(["date", "market", "model"]).reset_index(drop=True)
    table["model"] = table["model"].astype(str)
    table["predicted"] = table["predicted"].round(4)
    return table


def check_against_paper(table):
    """Stop if any model's MAE differs from final_model_comparison.csv."""

    saved = pd.read_csv(COMPARISON_PATH).set_index("Model")["MAE"]
    problems = []
    for model in MODEL_ORDER:
        part = table[table["model"] == model]
        mae = float((part["actual"] - part["predicted"]).abs().mean())
        expected = float(saved[model])
        status = "ok " if abs(mae - expected) <= TOLERANCE else "BAD"
        print(f"  {status} {model:<36} MAE {mae:7.3f}   paper {expected:7.3f}")
        if status == "BAD":
            problems.append(model)
    if problems:
        raise SystemExit(f"MAE differs from the paper for: {problems}")


def main():
    config.ensure_dirs()
    table = build_predictions()

    expected_rows = config.EXPECTED_TEST_ROWS * len(MODEL_ORDER)
    if len(table) != expected_rows:
        raise SystemExit(f"Expected {expected_rows} rows, got {len(table)}.")

    print("Check against reports/tables/final_model_comparison.csv:")
    check_against_paper(table)

    table.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(table)} rows to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
