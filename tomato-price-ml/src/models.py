# src/models.py
"""Phase 4 - Split, train, evaluate and save the tomato price models.

Models compared on the test period (all against the naive baseline):
    - Naive: price = last month's price in the same market
    - Linear Regression (all time features)
    - Linear Regression (without year and month, see SKILL.md section 4)
    - Random Forest standard: predicts the price
    - Random Forest residual: predicts price - price_lag1, adds the lag back

Input:  data/processed/tomato_features.csv (built by src/features.py)
Output: models/*.joblib and reports/tables/*.csv

Run:
    python -m src.models
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

LAG_COLUMN = "price_lag1"

EXPERIMENT_SUFFIX = (
    "typhoon" if config.USE_TYPHOON else "baseline"
)

# latitude/longitude repeat the market one-hot (D05), so they are left out.
USE_LAT_LON = False

# Extra columns removed for the second Linear Regression (redundant with t_index).
NO_YEAR_MONTH = ["year", "month"]

RF_GRID = {
    "m__max_depth": [None, 5, 10],
    "m__min_samples_leaf": [1, 3, 5],
}

RF_RESIDUAL_GRID = {
    "max_depth": [3, 5],
    "min_samples_leaf": [5, 10],
}

class ResidualRegressor(BaseEstimator, RegressorMixin):
    """Predict the change from last month, then add last month's price back.

    The wrapped estimator is trained on (price - lag). Because the final
    prediction is lag + predicted change, it can go above the training
    maximum, which a plain Random Forest cannot do.
    """

    def __init__(self, estimator, lag_column=LAG_COLUMN):
        self.estimator = estimator
        self.lag_column = lag_column

    def fit(self, X, y):
        """Fit the wrapped estimator on the price change."""
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.asarray(y) - X[self.lag_column].to_numpy())
        return self

    def predict(self, X):
        """Return lag + predicted change."""
        return self.estimator_.predict(X) + X[self.lag_column].to_numpy()


# ------------------------------------------------------------------ data

def load_features():
    """Read the feature table and check that it has what the models need."""

    if not config.FEATURES_DATA_PATH.exists():
        raise FileNotFoundError(
            f"{config.FEATURES_DATA_PATH} not found. "
            "Run Phase 3 first: python -m src.features"
        )

    df = pd.read_csv(config.FEATURES_DATA_PATH, parse_dates=[config.DATE_COLUMN])

    model_numeric = config.NUMERIC_FEATURES + (
    config.TYPHOON_FEATURES if config.USE_TYPHOON else []
)

    needed = (
    [config.DATE_COLUMN, config.MARKET_COLUMN, config.TARGET_COLUMN]
    + model_numeric
)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Feature table is missing columns: {missing}")

    # No leakage: the naive baseline and the residual model need price_lag1.
    df = df.dropna(subset=model_numeric).reset_index(drop=True)
    return df


def chrono_split(df):
    """Train = before TEST_START, test = from TEST_START. Never shuffle."""

    test_start = pd.Timestamp(config.TEST_START)
    train = df[df[config.DATE_COLUMN] < test_start]
    test = df[df[config.DATE_COLUMN] >= test_start]

    if train.empty or test.empty:
        raise ValueError("Empty train or test set; check TEST_START in config.")
    if train[config.DATE_COLUMN].max() >= test[config.DATE_COLUMN].min():
        raise ValueError("Train period overlaps the test period.")

    # TimeSeriesSplit needs rows in time order (the file is sorted by market).
    sort_cols = [config.DATE_COLUMN, config.MARKET_COLUMN]
    return (
        train.sort_values(sort_cols).reset_index(drop=True),
        test.sort_values(sort_cols).reset_index(drop=True),
    )


def numeric_columns(exclude=()):
    """Numeric features from config, including typhoon features when enabled."""

    skip = set(exclude)

    if not USE_LAT_LON:
        skip |= set(config.COORDINATE_COLUMNS)

    columns = [
        c for c in config.NUMERIC_FEATURES
        if c not in skip
    ]

    if config.USE_TYPHOON:
        columns += [
            c for c in config.TYPHOON_FEATURES
            if c not in skip and c not in columns
        ]

    return columns


# ---------------------------------------------------------------- models

def make_preprocessor(num_cols, scale):
    """Market one-hot plus numeric columns (fitted inside the pipeline)."""

    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         config.CATEGORICAL_FEATURES),
    ])


def make_lr(exclude=()):
    """Linear Regression pipeline. Returns (pipeline, feature columns)."""

    cols = numeric_columns(exclude)
    pipe = Pipeline([
        ("pre", make_preprocessor(cols, scale=True)),
        ("m", LinearRegression()),
    ])
    return pipe, cols + config.CATEGORICAL_FEATURES


def make_rf():
    """Random Forest pipeline. Returns (pipeline, feature columns)."""

    cols = numeric_columns()
    pipe = Pipeline([
        ("pre", make_preprocessor(cols, scale=False)),
        ("m", RandomForestRegressor(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1)),
    ])
    return pipe, cols + config.CATEGORICAL_FEATURES


def tune(estimator, grid, train, features):
    """Legacy grid search with TimeSeriesSplit on the training set only.

    The reported results do not use this function. They use the two
    expanding-window validation folds (split.validation_folds) with
    tune_rf_standard / tune_rf_residual.
    """

    search = GridSearchCV(
        estimator,
        grid,
        cv=TimeSeriesSplit(n_splits=config.N_SPLITS),
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    search.fit(train[features], train[config.TARGET_COLUMN])
    cv = pd.DataFrame(search.cv_results_)[
        ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    ]
    cv["cv_mae"] = -cv.pop("mean_test_score")
    return search.best_estimator_, cv.sort_values("rank_test_score")


# ------------------------------------------------------------ evaluation

def score(y_true, y_pred):
    """MAE and RMSE in PHP/kg, plus R2."""

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def per_market_mae(test, predictions):
    """MAE per market for every model (rows = markets)."""

    out = {}
    for name, pred in predictions.items():
        err = (test[config.TARGET_COLUMN] - pred).abs()
        out[name] = err.groupby(test[config.MARKET_COLUMN]).mean()
    return pd.DataFrame(out)


def extrapolation_table(train, test, predictions):
    """Compare test prices with the training range, per market."""

    market = config.MARKET_COLUMN
    target = config.TARGET_COLUMN
    train_max = train.groupby(market)[target].max()
    above = test[test[target] > test[market].map(train_max)]

    table = pd.DataFrame({
        "train_max": train_max,
        "test_max": test.groupby(market)[target].max(),
        "test_rows_above_train_max": above.groupby(market).size(),
    }).fillna({"test_rows_above_train_max": 0})
    table["test_rows_above_train_max"] = table["test_rows_above_train_max"].astype(int)

    for name, pred in predictions.items():
        table[f"max_pred_{name}"] = (
            pd.Series(pred, index=test.index).groupby(test[market]).max()
        )
    return table


# ------------------------------------------------------------------- run

def run():
    """Train all models, compare against naive, save tables and models."""

    config.ensure_dirs()
    df = load_features()
    train, test = chrono_split(df)
    target = config.TARGET_COLUMN
    print(f"train {len(train)} rows "
          f"({train[config.DATE_COLUMN].min():%Y-%m} to "
          f"{train[config.DATE_COLUMN].max():%Y-%m}) | "
          f"test {len(test)} rows "
          f"({test[config.DATE_COLUMN].min():%Y-%m} to "
          f"{test[config.DATE_COLUMN].max():%Y-%m})")

    predictions = {"Naive (last month)": test[LAG_COLUMN].to_numpy()}

    # Linear Regression, with and without year/month
    for name, exclude, file in [
        ("Linear Regression", (), "lr"),
        ("Linear Regression (no year/month)", NO_YEAR_MONTH, "lr_no_year_month"),
    ]:
        pipe, cols = make_lr(exclude)
        pipe.fit(train[cols], train[target])
        predictions[name] = pipe.predict(test[cols])

        joblib.dump(
            pipe,
            config.MODELS_DIR / f"{file}_{EXPERIMENT_SUFFIX}.joblib"
        )

    # Random Forest standard (tuned on train only)
    pipe, cols = make_rf()
    rf_std, cv_std = tune(pipe, RF_GRID, train, cols)
    predictions["RF standard"] = rf_std.predict(test[cols])

    joblib.dump(
        rf_std,
        config.MODELS_DIR / f"rf_standard_{EXPERIMENT_SUFFIX}.joblib"
    )
    cv_std.to_csv(
        config.TABLES_DIR / f"rf_standard_cv_{EXPERIMENT_SUFFIX}.csv",
        index=False
    )

    # Random Forest residual (tuned on train only)
    pipe, cols = make_rf()
    residual = ResidualRegressor(pipe)
    grid = {f"estimator__{k}": v for k, v in RF_GRID.items()}
    rf_res, cv_res = tune(residual, grid, train, cols)
    predictions["RF residual"] = rf_res.predict(test[cols])

    joblib.dump(
        rf_res,
        config.MODELS_DIR / f"rf_residual_{EXPERIMENT_SUFFIX}.joblib"
    )
    cv_res.to_csv(
        config.TABLES_DIR / f"rf_residual_cv_{EXPERIMENT_SUFFIX}.csv",
        index=False
    )

    # Tables
    rows = [{"Model": n, **score(test[target], p)}
            for n, p in predictions.items()]
    overall = pd.DataFrame(rows)
    naive_mae = overall.loc[0, "MAE"]
    overall["Beats naive?"] = np.where(overall["MAE"] < naive_mae, "yes", "no")
    overall.loc[0, "Beats naive?"] = "-"
    overall = overall.round(3)

    by_market = per_market_mae(test, predictions)
    wins = (by_market.drop(columns="Naive (last month)")
            .lt(by_market["Naive (last month)"], axis=0).sum())
    extrap = extrapolation_table(train, test, predictions)

    overall.to_csv(
        config.TABLES_DIR / f"results_overall_{EXPERIMENT_SUFFIX}.csv",
        index=False
    )
    by_market.round(3).to_csv(
        config.TABLES_DIR / f"results_per_market_mae_{EXPERIMENT_SUFFIX}.csv"
    )
    extrap.round(3).to_csv(
        config.TABLES_DIR / f"extrapolation_{EXPERIMENT_SUFFIX}.csv"
    )


def build_rf_residual(max_depth=5, min_samples_leaf=5):
    """Build a shallow RF residual model."""

    pipe, features = make_rf()

    forest = pipe.named_steps["m"]
    forest.set_params(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )

    return ResidualRegressor(pipe), features


def tune_rf_residual(folds):
    """Select RF residual settings using the two validation years only."""

    from itertools import product

    rows = []

    for depth, leaf in product(
        RF_RESIDUAL_GRID["max_depth"],
        RF_RESIDUAL_GRID["min_samples_leaf"],
    ):
        fold_maes = []

        for fit_part, val_part in folds:
            model, features = build_rf_residual(depth, leaf)

            model.fit(
                fit_part[features],
                fit_part[config.TARGET_COLUMN],
            )

            predictions = model.predict(val_part[features])

            mae = mean_absolute_error(
                val_part[config.TARGET_COLUMN],
                predictions,
            )

            fold_maes.append(mae)

        rows.append({
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "Validation_1_MAE": fold_maes[0],
            "Validation_2_MAE": fold_maes[1],
            "Mean_Validation_MAE": np.mean(fold_maes),
        })

    return (
        pd.DataFrame(rows)
        .sort_values("Mean_Validation_MAE")
        .reset_index(drop=True)
    )


def train_final_rf_residual(train, best_params):
    """Train the selected RF residual model on all training data."""

    model, features = build_rf_residual(
        max_depth=int(best_params["max_depth"]),
        min_samples_leaf=int(best_params["min_samples_leaf"]),
    )

    model.fit(
        train[features],
        train[config.TARGET_COLUMN],
    )

    return model, features



def evaluate_rf_residual(model, data, features):
    """Evaluate RF residual overall and per market."""

    from src.evaluate import evaluate_predictions

    predictions = model.predict(data[features])

    overall, per_market = evaluate_predictions(
        data,
        predictions,
        "RF Residual",
    )

    return overall, per_market, predictions


def run_final_rf_residual():
    """Train and evaluate the final RF residual model."""

    config.ensure_dirs()

    df = load_features()
    train, test = chrono_split(df)

    from src.split import validation_folds

    folds = validation_folds(df)

    # Select the best parameters using validation results.
    validation_results = tune_rf_residual(folds)
    best_params = validation_results.iloc[0]

    print("\nSelected RF Residual parameters:")
    print(best_params.to_string())

    # Train final model on all training data.
    model, features = train_final_rf_residual(train, best_params)

    # Evaluate once on the test set.
    overall, per_market, predictions = evaluate_rf_residual(
        model,
        test,
        features,
    )

    print("\nRF RESIDUAL TEST RESULTS")
    print(pd.DataFrame([overall]).to_string(index=False))

    print("\nRF RESIDUAL PER-MARKET RESULTS")
    print(per_market.to_string(index=False))


    # Save model.
    joblib.dump(
        model,
        config.MODELS_DIR / f"rf_residual_final_{EXPERIMENT_SUFFIX}.joblib",
    )

    # Save overall metrics.
    pd.DataFrame([overall]).to_csv(
        config.TABLES_DIR / f"rf_residual_metrics_{EXPERIMENT_SUFFIX}.csv",
        index=False,
    )

    # Save per-market metrics.
    per_market.to_csv(
        config.TABLES_DIR / f"rf_residual_per_market_metrics_{EXPERIMENT_SUFFIX}.csv",
        index=False,
    )

    print(f"\nRF Residual {EXPERIMENT_SUFFIX} training completed successfully.")
    print(f"Model saved: models/rf_residual_final_{EXPERIMENT_SUFFIX}.joblib")
    print("Metrics saved in reports/tables/")


if __name__ == "__main__":
    run()