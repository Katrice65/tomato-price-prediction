"""Linear Regression pipeline for Member A (Phase 4, change model).

This module trains a linear model to estimate monthly price change,
price - price_lag1, with a chronological train/test split and saves the
resulting metrics and plots.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.split import chronological_split


def make_change_target(df):
    """Add the change target used by Member A: price - price_lag1."""

    result = df.copy().sort_values([config.MARKET_COLUMN, config.DATE_COLUMN]).reset_index(drop=True)
    if "price_lag1" not in result.columns:
        raise KeyError("Feature table must contain price_lag1 before fitting the change model")
    result["price_change"] = result[config.TARGET_COLUMN] - result["price_lag1"]
    return result


def build_lr_pipeline(exclude=(), ridge=False, alpha=1.0):
    """Build a Linear Regression or Ridge pipeline with one-hot market encoding."""

    numeric = [c for c in config.NUMERIC_FEATURES if c not in set(exclude)]

    if config.USE_TYPHOON:
        numeric += config.TYPHOON_FEATURES

    estimator = Ridge(alpha=alpha, random_state=config.RANDOM_STATE) if ridge else LinearRegression()

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), config.CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline([
        ("pre", preprocessor),
        ("model", estimator),
    ]), numeric + config.CATEGORICAL_FEATURES


def regression_metrics(y_true, y_pred):
    """Return MAE, RMSE and R2 as a dict in PHP/kg."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def per_market_metrics(test_df, predictions):
    """MAE per market for the main model family, compared with the naive baseline."""

    rows = []
    for model_name, pred in predictions.items():
        part = test_df.assign(pred=pred)
        for market, market_df in part.groupby(config.MARKET_COLUMN):
            scores = regression_metrics(market_df[config.TARGET_COLUMN], market_df["pred"])
            naive_mae = mean_absolute_error(market_df[config.TARGET_COLUMN], market_df["price_lag1"])
            rows.append(
                {
                    "model": model_name,
                    "market": market,
                    "MAE": float(scores["MAE"]),
                    "RMSE": float(scores["RMSE"]),
                    "R2": float(scores["R2"]),
                    "naive_MAE": float(naive_mae),
                    "beats_naive": bool(scores["MAE"] < naive_mae),
                }
            )
    return pd.DataFrame(rows)


def fit_and_predict(train_df, test_df, exclude=(), ridge=False, alpha=1.0):
    """Fit a change-model and return predictions in price space."""

    model, features = build_lr_pipeline(exclude=exclude, ridge=ridge, alpha=alpha)
    model.fit(train_df[features], train_df["price_change"])
    delta_pred = model.predict(test_df[features])
    return model, test_df["price_lag1"].to_numpy() + delta_pred, features


def save_coefficients(model, feature_names, output_path):
    """Save the fitted coefficients, if available, to CSV."""

    pre = model.named_steps["pre"]
    if hasattr(model.named_steps["model"], "coef_"):
        coefs = model.named_steps["model"].coef_
        names = pre.get_feature_names_out()
        df = pd.DataFrame({"feature": names, "coefficient": coefs})
        df.to_csv(output_path, index=False)
    else:
        pd.DataFrame({"feature": feature_names, "coefficient": np.nan}, index=[0]).to_csv(output_path, index=False)


def save_actual_vs_pred(test_df, pred, path):
    """Save a simple actual-vs-predicted plot."""

    plt.figure(figsize=(8, 6))
    plt.scatter(test_df[config.TARGET_COLUMN], pred, alpha=0.7)
    plt.plot([test_df[config.TARGET_COLUMN].min(), test_df[config.TARGET_COLUMN].max()],
             [test_df[config.TARGET_COLUMN].min(), test_df[config.TARGET_COLUMN].max()],
             color="black", linestyle="--", linewidth=1)
    plt.xlabel("Actual price (PHP/kg)")
    plt.ylabel("Predicted price (PHP/kg)")
    plt.title("Linear regression: actual vs predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def extrapolation_table(train_df, test_df, predictions):
    """Report maximum price versus the training range by market."""

    market = config.MARKET_COLUMN
    target = config.TARGET_COLUMN
    train_max = train_df.groupby(market)[target].max()
    test_max = test_df.groupby(market)[target].max()
    table = pd.DataFrame({
        "train_max": train_max,
        "test_max": test_max,
    })
    for name, pred in predictions.items():
        table[f"max_pred_{name}"] = pd.Series(pred, index=test_df.index).groupby(test_df[market]).max()
    return table.reset_index().rename(columns={"index": market})


def run():
    """Train the Member A linear models and save results to CSV/PNG."""

    config.ensure_dirs()
    features_path = config.FEATURES_DATA_PATH
    if not features_path.exists():
        raise FileNotFoundError(f"Missing features table: {features_path}")

    df = pd.read_csv(features_path, parse_dates=[config.DATE_COLUMN])
    train_df, test_df = chronological_split(df)
    train_df = make_change_target(train_df)
    test_df = make_change_target(test_df)

    def safe_model_name(name: str) -> str:
        return name.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").replace("-", "_")

    predictions = {"Naive (last month)": test_df["price_lag1"].to_numpy()}

    for name, exclude in [
        ("Linear Regression", ()),
        ("Linear Regression (no year/month)", ["year", "month"]),
    ]:
        model, pred, features = fit_and_predict(train_df, test_df, exclude=exclude)
        predictions[name] = pred
        path = config.MODELS_DIR / f"{safe_model_name(name)}.joblib"
        joblib.dump(model, path)
        save_coefficients(model, features, config.TABLES_DIR / f"{safe_model_name(name)}_coefficients.csv")

    metrics = pd.DataFrame([
        {"Model": name, **regression_metrics(test_df[config.TARGET_COLUMN], pred)}
        for name, pred in predictions.items()
    ])
    naive_mae = metrics.loc[metrics["Model"] == "Naive (last month)", "MAE"].iloc[0]
    metrics["Beats naive?"] = np.where(metrics["MAE"] < naive_mae, "yes", "no")
    metrics.loc[metrics["Model"] == "Naive (last month)", "Beats naive?"] = "-"
    metrics = metrics.round(3)
    metrics.to_csv(config.TABLES_DIR / "lr_metrics.csv", index=False)

    market_metrics = per_market_metrics(test_df, predictions).round(3)
    market_metrics.to_csv(config.TABLES_DIR / "lr_per_market.csv", index=False)

    save_actual_vs_pred(test_df, predictions["Linear Regression"], config.FIGURES_DIR / "lr_actual_vs_pred.png")
    extrap = extrapolation_table(train_df, test_df, predictions).round(3)
    extrap.to_csv(config.TABLES_DIR / "lr_extrapolation.csv", index=False)

    print(metrics.to_markdown(index=False))
    print("\nPer-market MAE:")
    print(market_metrics.to_markdown(index=False))
    print("\nExtrapolation check:")
    print(extrap.to_markdown(index=False))


if __name__ == "__main__":
    run()

