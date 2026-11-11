"""Final evaluation workflow for all Phase 4 tomato price models."""

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.models import load_features, numeric_columns
from src.lr_model import build_lr_pipeline, make_change_target
from src.split import chronological_split, validation_folds


def regression_metrics(y_true, y_pred):
    """Return MAE, RMSE and R2 in PHP/kg."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def naive_predictions(df):
    """Predict using the previous month's price."""

    return df["price_lag1"].to_numpy()


def evaluate_predictions(df, predictions, model_name):
    """Evaluate predictions overall and per market."""

    overall = {
        "Model": model_name,
        **regression_metrics(df[config.TARGET_COLUMN], predictions),
    }

    evaluation = df[[config.MARKET_COLUMN]].copy()
    evaluation["actual"] = df[config.TARGET_COLUMN].to_numpy()
    evaluation["predicted"] = np.asarray(predictions)

    rows = []

    for market, group in evaluation.groupby(config.MARKET_COLUMN):
        rows.append({
            "Model": model_name,
            "Market": market,
            "n": len(group),
            **regression_metrics(group["actual"], group["predicted"]),
        })

    return overall, pd.DataFrame(rows)


def evaluate_naive(validation_1, validation_2, test):
    """Evaluate the naive baseline on both validation folds and test."""

    datasets = {
        "Validation 1": validation_1,
        "Validation 2": validation_2,
        "Test": test,
    }

    overall_rows = []
    market_rows = []

    for period, data in datasets.items():
        overall, market = evaluate_predictions(
            data,
            naive_predictions(data),
            "Naive",
        )

        overall["Period"] = period
        market["Period"] = period

        overall_rows.append(overall)
        market_rows.append(market)

    return (
        pd.DataFrame(overall_rows),
        pd.concat(market_rows, ignore_index=True),
    )


def run():
    """Evaluate all final models once on the untouched test period."""

    config.ensure_dirs()

    df = load_features()
    train, test = chronological_split(df)
    folds = validation_folds(df)

    target = config.TARGET_COLUMN

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")

    # Load the validation-selected model information.
    metadata_path = config.TABLES_DIR / "training_metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(
            "Training metadata not found. Run python -m src.train first."
        )

    metadata = pd.read_csv(metadata_path).iloc[0]

    predictions = {}

    # 1. Naive baseline.
    predictions["Naive"] = naive_predictions(test)

    # 2. Linear Regression models.
    test_lr = make_change_target(test)

    for name, filename, exclude in [
        ("Linear Regression", "lr.joblib", ()),
        (
            "Linear Regression (no year/month)",
            "lr_no_year_month.joblib",
            ("year", "month"),
        ),
    ]:
        model = joblib.load(config.MODELS_DIR / filename)

        # Same feature list the model was trained with (includes storm
        # columns when USE_TYPHOON is True).
        _, features = build_lr_pipeline(exclude=exclude)

        delta = model.predict(test_lr[features])
        predictions[name] = (
            test_lr["price_lag1"].to_numpy() + delta
        )

    # 3. RF Standard.
    rf_standard = joblib.load(
        config.MODELS_DIR / "rf_standard.joblib"
    )

    predictions["RF Standard"] = rf_standard.predict(
        test[config.FEATURES]
    )

    # 4. RF Residual.
    rf_residual = joblib.load(
        config.MODELS_DIR / "rf_residual.joblib"
    )

    residual_features = numeric_columns() + config.CATEGORICAL_FEATURES

    predictions["RF Residual"] = rf_residual.predict(
        test[residual_features]
    )

    # 5. Hybrid: 50% Naive + 50% validation-selected LR.
    if metadata["selected_lr"] == "LR_no_year_month":
        selected_lr_name = "Linear Regression (no year/month)"
    else:
        selected_lr_name = "Linear Regression"

    predictions["Hybrid"] = (
        0.5 * predictions["Naive"]
        + 0.5 * predictions[selected_lr_name]
    )

    # Evaluate overall test performance.
    overall_rows = []
    market_rows = []

    for model_name, pred in predictions.items():
        overall, market = evaluate_predictions(
            test,
            pred,
            model_name,
        )

        overall_rows.append(overall)
        market_rows.append(market)

    overall = pd.DataFrame(overall_rows)

    naive_mae = overall.loc[
        overall["Model"] == "Naive", "MAE"
    ].iloc[0]

    overall["Beats naive?"] = np.where(
        overall["MAE"] < naive_mae,
        "yes",
        "no",
    )

    overall.loc[
        overall["Model"] == "Naive", "Beats naive?"
    ] = "-"

    overall = overall.sort_values("MAE").reset_index(drop=True)

    per_market = pd.concat(market_rows, ignore_index=True)

    per_market["naive_MAE"] = per_market["Market"].map(
        test.groupby(config.MARKET_COLUMN).apply(
            lambda group: mean_absolute_error(
                group[target],
                group["price_lag1"],
            ),
            include_groups=False,
        )
    )

    per_market["beats_naive"] = (
        per_market["MAE"] < per_market["naive_MAE"]
    )

    # Save final test metrics.
    overall.to_csv(
        config.TABLES_DIR / "final_model_comparison.csv",
        index=False,
    )

    per_market.to_csv(
        config.TABLES_DIR / "final_per_market_comparison.csv",
        index=False,
    )

    # Save individual model metric files.
    for _, row in overall.iterrows():
        safe_name = (
            row["Model"]
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
        )

        pd.DataFrame([row]).to_csv(
            config.TABLES_DIR / f"{safe_name}_metrics.csv",
            index=False,
        )

    # Preserve naive validation and test results.
    naive_overall, naive_market = evaluate_naive(
        folds[0][1],
        folds[1][1],
        test,
    )

    naive_overall.to_csv(
        config.TABLES_DIR / "naive_metrics.csv",
        index=False,
    )

    naive_market.to_csv(
        config.TABLES_DIR / "naive_per_market_metrics.csv",
        index=False,
    )

    print("\nFINAL MODEL COMPARISON")
    print(overall.round(4).to_string(index=False))

    print("\nFINAL PER-MARKET COMPARISON")
    print(per_market.round(4).to_string(index=False))

    print("\nEvaluation completed successfully.")
    print("Results saved in reports/tables/")


if __name__ == "__main__":
    run()