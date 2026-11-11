"""Random Forest models for tomato price prediction (Phase 4).

RF standard predicts the price directly. The model is a sklearn Pipeline so
the market one-hot encoder is fitted on training rows only. No scaling is
needed for trees.
"""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config

# Grid from the team plan (tuned on validation folds inside the training set)
PARAM_GRID = {"max_depth": [3, 5], "min_samples_leaf": [5, 10]}
N_ESTIMATORS = 300


def build_rf_standard(max_depth=5, min_samples_leaf=5, numeric_features=None):
    """Build the RF standard pipeline (predicts price directly).

    Market is one-hot encoded inside the pipeline (D13); latitude and
    longitude are not used with it. Unknown markets are ignored, not an error.

    Args:
        max_depth: Maximum tree depth.
        min_samples_leaf: Minimum rows per leaf.
        numeric_features: Numeric columns; defaults to config.NUMERIC_FEATURES.

    Returns:
        An unfitted sklearn Pipeline.
    """

    numeric = list(
        config.NUMERIC_FEATURES if numeric_features is None else numeric_features
    )

    if config.USE_TYPHOON:
        numeric += [
            feature for feature in config.TYPHOON_FEATURES
            if feature not in numeric
        ]

    prep = ColumnTransformer(
        [
            (
                "market",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", numeric),
        ]
    )

    forest = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline([("prep", prep), ("rf", forest)])


def regression_metrics(y_true, y_pred):
    """Return MAE and RMSE (PHP/kg) and R2 as a dict."""

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def tune_rf_standard(folds, param_grid=None):
    """Grid search on validation folds inside the training set only.

    Never touches the test set (D09). Lowest mean validation MAE wins.

    Args:
        folds: List of (train_df, validation_df) from split.validation_folds().
        param_grid: Dict of max_depth and min_samples_leaf lists.

    Returns:
        DataFrame with one row per combination, best first.
    """

    grid = param_grid or PARAM_GRID
    rows = []
    for depth, leaf in product(grid["max_depth"], grid["min_samples_leaf"]):
        maes, rmses, r2s = [], [], []
        for fit_part, val_part in folds:
            model = build_rf_standard(depth, leaf)
            model.fit(fit_part[config.FEATURES], fit_part[config.TARGET_COLUMN])
            scores = regression_metrics(
                val_part[config.TARGET_COLUMN],
                model.predict(val_part[config.FEATURES]),
            )
            maes.append(scores["MAE"])
            rmses.append(scores["RMSE"])
            r2s.append(scores["R2"])
        rows.append(
            {
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "mean_MAE": np.mean(maes),
                "fold_MAEs": " / ".join(f"{m:.2f}" for m in maes),
                "mean_RMSE": np.mean(rmses),
                "mean_R2": np.mean(r2s),
                "folds": len(folds),
            }
        )
    table = pd.DataFrame(rows).sort_values(["mean_MAE", "max_depth"])
    return table.reset_index(drop=True)


def per_market_metrics(test, pred):
    """MAE, RMSE, R2 per market, plus the naive MAE and a beats_naive flag.

    Naive = last month's price in the same market (price_lag1).
    """

    rows = []
    for market, part in test.assign(pred=pred).groupby(config.MARKET_COLUMN):
        model_scores = regression_metrics(part[config.TARGET_COLUMN], part["pred"])
        naive_mae = mean_absolute_error(
            part[config.TARGET_COLUMN], part["price_lag1"]
        )
        rows.append(
            {
                "market": market,
                "n": len(part),
                **model_scores,
                "naive_MAE": float(naive_mae),
                "beats_naive": model_scores["MAE"] < naive_mae,
            }
        )
    return pd.DataFrame(rows)


def rf_importance_table(model):
    """Feature importances of a fitted RF pipeline, largest first."""

    names = model.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    importances = model.named_steps["rf"].feature_importances_
    table = pd.DataFrame({"feature": names, "importance": importances})
    table["group"] = np.where(
        table["feature"].str.startswith("market_"), "market (one-hot)", table["feature"]
    )
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def extrapolation_table(train, test, pred):
    """Compare each market's test maximum and predicted maximum with its training max.

    A Random Forest cannot predict above the highest price it saw in training.
    """

    train_max = train.groupby(config.MARKET_COLUMN)[config.TARGET_COLUMN].max()
    test_part = test.assign(pred=pred).groupby(config.MARKET_COLUMN)
    table = pd.DataFrame(
        {
            "train_max": train_max,
            "test_max": test_part[config.TARGET_COLUMN].max(),
            "pred_max": test_part["pred"].max(),
        }
    )
    table["test_above_train_max"] = table["test_max"] > table["train_max"]
    table["pred_above_train_max"] = table["pred_max"] > table["train_max"] + 1e-9
    return table.reset_index().rename(columns={"index": "market"})