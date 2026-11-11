"""Final evaluation workflow for all Phase 4 tomato price models."""

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.models import build_rf_residual, load_features, numeric_columns
from src.lr_model import build_lr_pipeline, fit_and_predict, make_change_target
from src.rf_model import build_rf_standard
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


def validation_runs(folds, lr_name, lr_exclude, rf_standard, rf_residual):
    """Refit each selected setting on every validation fold's training part.

    Same procedure as 04_results.ipynb: the settings are read back from the
    saved final models, each fold is fitted on its own training rows only,
    and the test period is never used. Returns a list of (validation rows,
    {model name: predictions}), one item per fold.
    """

    target = config.TARGET_COLUMN
    market, date = config.MARKET_COLUMN, config.DATE_COLUMN

    rfs_forest = rf_standard.named_steps["rf"]
    rfr_forest = rf_residual.estimator_.named_steps["m"]

    runs = []

    for fit_part, val_part in folds:
        val = val_part.sort_values([market, date]).reset_index(drop=True)

        _, lr_pred, _ = fit_and_predict(
            make_change_target(fit_part),
            make_change_target(val),
            exclude=lr_exclude,
        )

        rfs = build_rf_standard(
            rfs_forest.max_depth,
            rfs_forest.min_samples_leaf,
        )
        rfs.fit(fit_part[config.FEATURES], fit_part[target])

        rfr, rfr_features = build_rf_residual(
            rfr_forest.max_depth,
            rfr_forest.min_samples_leaf,
        )
        rfr.fit(fit_part[rfr_features], fit_part[target])

        runs.append((
            val,
            {
                "Naive": naive_predictions(val),
                lr_name: lr_pred,
                "RF Standard": rfs.predict(val[config.FEATURES]),
                "RF Residual": rfr.predict(val[rfr_features]),
            },
        ))

    return runs


def validation_table(runs):
    """MAE per model for each validation fold, plus the mean over folds."""

    target = config.TARGET_COLUMN

    table = pd.DataFrame({
        f"Val {number}": {
            name: regression_metrics(val[target], pred)["MAE"]
            for name, pred in preds.items()
        }
        for number, (val, preds) in enumerate(runs, start=1)
    })
    table["Mean val MAE"] = table.mean(axis=1)

    return table


def run():
    """Evaluate all final models once on the untouched test period."""

    config.ensure_dirs()

    df = load_features()
    train, test = chronological_split(df)
    folds = validation_folds(train)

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

    # 5. Hybrid: 50% Naive + 50% of the algorithm with the lowest mean
    #    validation MAE (same rule as 04_results.ipynb; never the test set).
    if metadata["selected_lr"] == "LR_no_year_month":
        selected_lr_name = "Linear Regression (no year/month)"
        selected_lr_exclude = ("year", "month")
    else:
        selected_lr_name = "Linear Regression"
        selected_lr_exclude = ()

    runs = validation_runs(
        folds,
        selected_lr_name,
        selected_lr_exclude,
        rf_standard,
        rf_residual,
    )
    validation = validation_table(runs)

    candidates = [selected_lr_name, "RF Standard", "RF Residual"]
    hybrid_partner = validation.loc[candidates, "Mean val MAE"].idxmin()

    predictions["Hybrid"] = (
        0.5 * predictions["Naive"]
        + 0.5 * predictions[hybrid_partner]
    )

    # Hybrid validation row: same 50/50 rule on each validation fold.
    for _, preds in runs:
        preds["Hybrid"] = 0.5 * preds["Naive"] + 0.5 * preds[hybrid_partner]
    validation = validation_table(runs)

    validation.round(3).to_csv(
        config.TABLES_DIR / "final_validation_comparison.csv"
    )

    print(f"\nHybrid partner (lowest mean validation MAE): {hybrid_partner}")
    print("\nVALIDATION MAE (PHP/kg)")
    print(validation.round(3).to_string())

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

    # Reference numbers from 04_results.ipynb (baseline, no typhoon features).
    # They only apply when USE_TYPHOON is False; with typhoon on, differences
    # are expected.
    reference_validation = {
        "Naive": (13.600, 27.146),
        selected_lr_name: (13.628, 22.150),
        "RF Standard": (13.991, 23.752),
        "RF Residual": (13.545, 23.642),
        "Hybrid": (12.225, 23.056),
    }
    reference_test = {
        "Naive": 12.397,
        selected_lr_name: 15.652,
        "RF Standard": 13.644,
        "RF Residual": 14.092,
        "Hybrid": 12.036,
    }

    print("\nCHECK AGAINST 04_results.ipynb (baseline numbers)")
    print(f"Typhoon features on: {config.USE_TYPHOON}")

    for name, (val_1, val_2) in reference_validation.items():
        ok = (
            round(validation.loc[name, "Val 1"], 3) == val_1
            and round(validation.loc[name, "Val 2"], 3) == val_2
        )
        print(f"{'PASS' if ok else 'DIFF'}  validation  {name}")

    for name, expected in reference_test.items():
        actual = overall.loc[overall["Model"] == name, "MAE"].iloc[0]
        print(
            f"{'PASS' if round(actual, 3) == expected else 'DIFF'}  "
            f"test MAE    {name}: {actual:.3f} (notebook {expected:.3f})"
        )

    print("\nEvaluation completed successfully.")
    print("Results saved in reports/tables/")


if __name__ == "__main__":
    run()