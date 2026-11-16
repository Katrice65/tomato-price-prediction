"""Forecast tomato prices for the month after the latest available data.

Run from the tomato-price-ml directory:
    python predict_next_month.py

All model variants are retrained on the complete feature dataset. The
Random Forests use the settings selected for the paper on the two validation
folds (read from reports/tables/training_metadata.csv): RF standard depth 5,
leaf 5; RF residual depth 3, leaf 5. No new tuning is done here.
The hybrid combines the last-month baseline with the validated LR
no-year/month change model.
"""

import numpy as np
import pandas as pd

from src import config
from src.features import add_typhoon_features
from src.lr_model import fit_and_predict, make_change_target
from src.models import (
    NO_YEAR_MONTH,
    ResidualRegressor,
    load_features,
    make_lr,
    make_rf,
)


def build_next_month_features(data):
    """Create one feature row per market using the latest observed prices."""

    if data.empty:
        raise ValueError("The feature dataset is empty.")

    latest_date = data[config.DATE_COLUMN].max()
    last = data.loc[data[config.DATE_COLUMN].eq(latest_date)].copy()

    if last[config.MARKET_COLUMN].duplicated().any():
        raise ValueError(f"Duplicate market rows found for {latest_date:%Y-%m}.")
    if last[config.MARKET_COLUMN].nunique() != config.EXPECTED_MARKETS:
        raise ValueError(
            f"Expected {config.EXPECTED_MARKETS} markets in the latest month "
            f"({latest_date:%Y-%m}), found "
            f"{last[config.MARKET_COLUMN].nunique()}."
        )

    last = last.sort_values(config.MARKET_COLUMN).reset_index(drop=True)
    next_date = (
        (latest_date.to_period("M") + 1).to_timestamp()
        + pd.Timedelta(days=14)
    )
    new = last[[config.MARKET_COLUMN]].copy()
    new[config.DATE_COLUMN] = next_date

    new["price_lag1"] = last[config.TARGET_COLUMN].to_numpy()
    new["price_lag2"] = last["price_lag1"].to_numpy()
    new["price_lag3"] = last["price_lag2"].to_numpy()
    new["price_roll3_mean"] = new[
        ["price_lag1", "price_lag2", "price_lag3"]
    ].mean(axis=1)
    new["dev_roll3"] = new["price_lag1"] - new["price_roll3_mean"]
    new["momentum"] = new["price_lag1"] - new["price_lag2"]
    new["national_lag1"] = new["price_lag1"].mean()
    new["gap_national"] = new["price_lag1"] - new["national_lag1"]

    base = pd.Period(config.BASE_MONTH, freq="M")
    new["year"] = next_date.year
    new["month"] = next_date.month
    new["month_sin"] = np.sin(2 * np.pi * new["month"] / 12)
    new["month_cos"] = np.cos(2 * np.pi * new["month"] / 12)
    new["t_index"] = (
        12 * (new["year"] - base.year) + (new["month"] - base.month)
    )

    if config.USE_TYPHOON:
        storms = pd.read_csv(
            config.STORM_FILE,
            parse_dates=["STORM_START_DATE", "STORM_END_DATE"],
        )
        new = add_typhoon_features(new, storms)

    return new, next_date


def paper_rf_settings():
    """Random Forest settings chosen on the validation folds (the paper's settings)."""

    meta = pd.read_csv(config.TABLES_DIR / "training_metadata.csv").iloc[0]
    return {
        "standard": (int(meta["rf_standard_max_depth"]),
                     int(meta["rf_standard_min_samples_leaf"])),
        "residual": (int(meta["rf_residual_max_depth"]),
                     int(meta["rf_residual_min_samples_leaf"])),
    }


def forecast(data):
    """Fit every project model and return next-month prices by market."""

    training = data.sort_values(
        [config.DATE_COLUMN, config.MARKET_COLUMN]
    ).reset_index(drop=True)
    future, next_date = build_next_month_features(training)
    predictions = {
        "naive_last_month": future["price_lag1"].to_numpy(),
    }

    for name, exclude in (
        ("linear_regression", ()),
        ("linear_regression_no_year_month", NO_YEAR_MONTH),
    ):
        model, features = make_lr(exclude=exclude)
        model.fit(training[features], training[config.TARGET_COLUMN])
        predictions[name] = model.predict(future[features])

    settings = paper_rf_settings()

    rf_standard, rf_features = make_rf()
    depth, leaf = settings["standard"]
    rf_standard.named_steps["m"].set_params(
        max_depth=depth, min_samples_leaf=leaf
    )
    rf_standard.fit(training[rf_features], training[config.TARGET_COLUMN])
    predictions["rf_standard"] = rf_standard.predict(future[rf_features])

    residual_pipe, _ = make_rf()
    depth, leaf = settings["residual"]
    residual_pipe.named_steps["m"].set_params(
        max_depth=depth, min_samples_leaf=leaf
    )
    rf_residual = ResidualRegressor(residual_pipe)
    rf_residual.fit(training[rf_features], training[config.TARGET_COLUMN])
    predictions["rf_residual"] = rf_residual.predict(future[rf_features])

    hybrid_training = make_change_target(training)
    _, hybrid_prediction, _ = fit_and_predict(
        hybrid_training,
        future,
        exclude=NO_YEAR_MONTH,
    )
    predictions["hybrid"] = (
        0.5 * predictions["naive_last_month"] + 0.5 * hybrid_prediction
    )

    result = pd.DataFrame({
        config.MARKET_COLUMN: future[config.MARKET_COLUMN],
        "last_price": future["price_lag1"],
        **predictions,
    })
    prediction_columns = list(predictions)
    if not np.isfinite(result[prediction_columns].to_numpy()).all():
        raise ValueError("A model produced a non-finite forecast.")

    return result.round(2), next_date


def main():
    config.ensure_dirs()
    data = load_features()
    result, next_date = forecast(data)

    output_path = config.TABLES_DIR / "forecast_next_month.csv"
    result.to_csv(output_path, index=False)

    print(f"Forecast month: {next_date:%Y-%m} (PHP/kg)")
    print(result.to_string(index=False))
    print("\nAverage across markets (PHP/kg):")
    print(result.drop(columns=config.MARKET_COLUMN).mean().to_string())
    print(f"\nSaved forecast to {output_path}")


if __name__ == "__main__":
    main()