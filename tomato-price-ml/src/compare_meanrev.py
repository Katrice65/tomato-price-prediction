# src/compare_meanrev.py
"""Phase 4 (experiment): do the new features help? Validation folds ONLY.

Compares the same three models with the base features and with base + new
features, next to the naive baseline. The test year (2025-07 to 2026-06) is
never loaded into a model here, so nothing is tuned on test.

Run from the project root:  python -m src.compare_meanrev
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.meanrev_features import NEW_FEATURES, add_meanrev_features
from src.models import load_features

CLEAN_PATH = config.CLEAN_DATA_PATH
TARGET, MARKET, DATE = config.TARGET_COLUMN, config.MARKET_COLUMN, config.DATE_COLUMN

# Expanding-window validation years (same as 04_results.ipynb). Test is excluded.
FOLDS = {"Val 1": ("2023-07-01", "2024-06-30"), "Val 2": ("2024-07-01", "2025-06-30")}
TEST_START = pd.Timestamp(config.TEST_START)
# Three of the new columns are identical to features the team already has
# (checked: max difference 0.0), so only the remaining ones are tested here.
ALREADY_IN_MODEL = {"price_diff1": "momentum", "nat_lag1": "national_lag1",
                    "gap_nat": "gap_national"}
EXTRA = [f for f in NEW_FEATURES
         if ALREADY_IN_MODEL.get(f, f) not in config.NUMERIC_FEATURES]
LR_EXCLUDE = ["year", "month"]            # LR variant chosen in 03_modeling_lr
# name: (kind, target, max_depth, min_samples_leaf); settings read from 04_results.ipynb
MODELS = {
    "Linear Regression on change": ("lr", "change", None, None),
    "RF standard on price": ("rf", "price", 5, 5),
    "RF residual on change": ("rf", "change", 3, 5),
}


def build_table() -> pd.DataFrame:
    """Base feature table plus the new columns, with rows missing any new value removed."""
    base = load_features()
    clean = pd.read_csv(CLEAN_PATH, parse_dates=[DATE])
    new = add_meanrev_features(clean, TARGET, MARKET, DATE)[[DATE, MARKET] + EXTRA]
    df = base.merge(new, on=[DATE, MARKET], how="left").dropna(subset=EXTRA)
    return df[df[DATE] < TEST_START].reset_index(drop=True)   # test rows never used


def make_pipeline(kind: str, numeric: list, depth, leaf) -> Pipeline:
    """Preprocessing (fit on the fit-part only) plus the model."""
    cat = config.CATEGORICAL_FEATURES
    if kind == "lr":
        pre = ColumnTransformer([("num", StandardScaler(), numeric),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        model = LinearRegression()
    else:
        pre = ColumnTransformer([("num", "passthrough", numeric),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        model = RandomForestRegressor(n_estimators=300, max_depth=depth,
                                      min_samples_leaf=leaf, random_state=42, n_jobs=-1)
    return Pipeline([("pre", pre), ("m", model)])


def fold_mae(df: pd.DataFrame, start: str, end: str, name: str, extra: list) -> float:
    """Fit on all rows before the fold, predict the fold year, return MAE (PHP/kg)."""
    kind, target, depth, leaf = MODELS[name]
    numeric = list(config.NUMERIC_FEATURES) + extra
    if kind == "lr":
        numeric = [c for c in numeric if c not in LR_EXCLUDE]
    fit = df[df[DATE] < pd.Timestamp(start)]
    val = df[(df[DATE] >= pd.Timestamp(start)) & (df[DATE] <= pd.Timestamp(end))]
    cols = numeric + list(config.CATEGORICAL_FEATURES)
    y_fit = fit[TARGET] - fit["price_lag1"] if target == "change" else fit[TARGET]
    pipe = make_pipeline(kind, numeric, depth, leaf).fit(fit[cols], y_fit)
    pred = pipe.predict(val[cols])
    if target == "change":
        pred = pred + val["price_lag1"].to_numpy()
    return float(np.abs(val[TARGET].to_numpy() - pred).mean())


def main() -> None:
    """Print and save the base vs base+new comparison."""
    config.ensure_dirs()
    df = build_table()
    rows = []
    naive = {}
    for fold, (start, end) in FOLDS.items():
        val = df[(df[DATE] >= pd.Timestamp(start)) & (df[DATE] <= pd.Timestamp(end))]
        naive[fold] = float((val[TARGET] - val["price_lag1"]).abs().mean())
    rows.append({"Model": "Naive (last month)", "Features": "-", **naive})
    for name in MODELS:
        for label, extra in [("base", []), ("base + new", EXTRA)]:
            rows.append({"Model": name, "Features": label,
                         **{f: fold_mae(df, s, e, name, extra) for f, (s, e) in FOLDS.items()}})
    table = pd.DataFrame(rows)
    table["Mean val MAE"] = table[list(FOLDS)].mean(axis=1)
    table = table.round(3)
    table.to_csv(config.TABLES_DIR / "meanrev_validation_compare.csv", index=False)
    print(table.to_string(index=False))
    print("\nSanity check: naive Val 1 / Val 2 should be about 13.600 / 27.146 "
          "(04_results.ipynb). Rows used:", len(df))


if __name__ == "__main__":
    main()