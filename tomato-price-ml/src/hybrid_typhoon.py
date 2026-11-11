"""Hybrid (50/50 naive + best model): main vs typhoon-only. No ENSO.

Run from the tomato-price-ml folder:
    python hybrid_typhoon.py

Needs data/processed/tomato_features.csv built with USE_TYPHOON = True
(it must contain storm_lag1, storm_lag2, storm_roll3).

Rules followed:
- best model inside the hybrid is chosen on mean validation MAE only
- weights fixed at 0.5 / 0.5, nothing tuned
- same split, same seed (42), same settings as the team's final models
- test numbers are printed for the table, never used to choose anything
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

SEED = 42
# Team's final settings (validation-selected in train.py / 04_results)
RFS_DEPTH, RFS_LEAF = 5, 5      # RF standard on price
RFR_DEPTH, RFR_LEAF = 3, 5      # RF residual on change
N_TREES = 300

BASE = ["year", "month", "month_sin", "month_cos", "t_index",
        "price_lag1", "price_lag2", "price_lag3", "price_roll3_mean",
        "dev_roll3", "momentum", "national_lag1", "gap_national"]
STORM = ["storm_lag1", "storm_lag2", "storm_roll3"]
SETS = {"A main (no external)": BASE, "B typhoon": BASE + STORM}

LR, RFS, RFR = "LR on change", "RF standard on price", "RF residual on change"
MODELS = [LR, RFS, RFR]

MARKET = config.MARKET_COLUMN
PRICE = config.TARGET_COLUMN


def make_pipe(num_cols, scale, estimator):
    num = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer([
        ("num", num, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [MARKET]),
    ])
    return Pipeline([("pre", pre), ("m", estimator)])


def fit_predict(model, cols, train, ev):
    """Return price predictions for `ev`, fitted on `train`."""
    lag_tr, lag_ev = train["price_lag1"].to_numpy(), ev["price_lag1"].to_numpy()
    y_tr = train[PRICE].to_numpy()
    feats = cols + [MARKET]

    if model == LR:                              # change target, no year/month
        use = [c for c in cols if c not in ("year", "month")]
        pipe = make_pipe(use, True, LinearRegression())
        pipe.fit(train[use + [MARKET]], y_tr - lag_tr)
        return lag_ev + pipe.predict(ev[use + [MARKET]])

    if model == RFS:                             # price target
        rf = RandomForestRegressor(n_estimators=N_TREES, max_depth=RFS_DEPTH,
                                   min_samples_leaf=RFS_LEAF,
                                   random_state=SEED, n_jobs=-1)
        pipe = make_pipe(cols, False, rf)
        pipe.fit(train[feats], y_tr)
        return pipe.predict(ev[feats])

    rf = RandomForestRegressor(n_estimators=N_TREES, max_depth=RFR_DEPTH,
                               min_samples_leaf=RFR_LEAF,
                               random_state=SEED, n_jobs=-1)   # RF residual
    pipe = make_pipe(cols, False, rf)
    pipe.fit(train[feats], y_tr - lag_tr)
    return lag_ev + pipe.predict(ev[feats])


def main():
    df = pd.read_csv(config.FEATURES_DATA_PATH, parse_dates=["date"])
    df = df.sort_values([MARKET, "date"]).reset_index(drop=True)

    missing = [c for c in STORM if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Feature table has no {missing}. Set USE_TYPHOON = True in "
            "src/config.py and run: python -m src.features")
    assert len(df) == config.EXPECTED_FEATURE_ROWS, f"rows = {len(df)}, expected 710"
    assert df[STORM].notna().all().all(), "NaN in storm columns"

    d = df["date"]
    splits = {
        "Val 1": (df[d < "2023-07-01"], df[(d >= "2023-07-01") & (d < "2024-07-01")]),
        "Val 2": (df[d < "2024-07-01"], df[(d >= "2024-07-01") & (d < "2025-07-01")]),
        "Test":  (df[d < "2025-07-01"], df[d >= "2025-07-01"]),
    }
    assert [len(v[1]) for v in splits.values()] == [120, 120, 120]

    # Naive row (same for every set)
    naive = {s: mean_absolute_error(ev[PRICE], ev["price_lag1"])
             for s, (_, ev) in splits.items()}
    t_ev = splits["Test"][1]
    naive_rmse = mean_squared_error(t_ev[PRICE], t_ev["price_lag1"]) ** 0.5
    naive_r2 = r2_score(t_ev[PRICE], t_ev["price_lag1"])

    rows, detail = [], []
    for name, cols in SETS.items():
        preds = {(m, s): fit_predict(m, cols, tr, ev)
                 for m in MODELS for s, (tr, ev) in splits.items()}

        def mae(m, s):
            return mean_absolute_error(splits[s][1][PRICE], preds[(m, s)])

        mean_val = {m: np.mean([mae(m, "Val 1"), mae(m, "Val 2")]) for m in MODELS}
        best = min(MODELS, key=mean_val.get)         # validation only

        for m in MODELS:                             # each model alone, for the record
            detail.append({"set": name, "model": m,
                           "Val 1": mae(m, "Val 1"), "Val 2": mae(m, "Val 2"),
                           "Mean val": mean_val[m], "Test MAE": mae(m, "Test")})

        hyb = {s: 0.5 * ev["price_lag1"].to_numpy() + 0.5 * preds[(best, s)]
               for s, (_, ev) in splits.items()}
        y_t = t_ev[PRICE].to_numpy()
        sub = t_ev[[MARKET, PRICE, "price_lag1"]].assign(h=hyb["Test"])
        wins = sum(mean_absolute_error(g[PRICE], g["h"]) <
                   mean_absolute_error(g[PRICE], g["price_lag1"])
                   for _, g in sub.groupby(MARKET))
        v1 = mean_absolute_error(splits["Val 1"][1][PRICE], hyb["Val 1"])
        v2 = mean_absolute_error(splits["Val 2"][1][PRICE], hyb["Val 2"])
        rows.append({
            "Hybrid version": f"Hybrid - {name}", "Best model (by val)": best,
            "Val 1": v1, "Val 2": v2, "Mean val": (v1 + v2) / 2,
            "Test MAE": mean_absolute_error(y_t, hyb["Test"]),
            "Test RMSE": mean_squared_error(y_t, hyb["Test"]) ** 0.5,
            "Test R2": r2_score(y_t, hyb["Test"]),
            "Markets beating naive (of 10)": int(wins),
        })

    naive_row = {"Hybrid version": "Naive (last month)", "Best model (by val)": "-",
                 "Val 1": naive["Val 1"], "Val 2": naive["Val 2"],
                 "Mean val": (naive["Val 1"] + naive["Val 2"]) / 2,
                 "Test MAE": naive["Test"], "Test RMSE": naive_rmse,
                 "Test R2": naive_r2, "Markets beating naive (of 10)": "-"}
    table = pd.DataFrame([naive_row] + rows)

    # ---- Check that set A reproduces the team's numbers -------------------
    a = rows[0]
    checks = {
        "A hybrid Val 1 = 12.225": round(a["Val 1"], 3) == 12.225,
        "A hybrid Val 2 = 23.056": round(a["Val 2"], 3) == 23.056,
        "A hybrid mean val = 17.640": round(a["Mean val"], 3) == 17.640,
        "A hybrid test MAE = 12.036": round(a["Test MAE"], 3) == 12.036,
        "naive test MAE = 12.397": round(naive["Test"], 3) == 12.397,
    }

    # ---- Decision rule (validation only) ----------------------------------
    b = rows[1]
    d1, d2 = b["Val 1"] - a["Val 1"], b["Val 2"] - a["Val 2"]
    if d1 < -0.05 and d2 < -0.05:
        verdict = "Lower in BOTH validation years: may adopt (report small-sample caveat)."
    elif (d1 < -0.05) != (d2 < -0.05) and max(abs(d1), abs(d2)) > 0.05:
        verdict = "Lower in one year, not the other: INCONCLUSIVE. Keep A as main."
    else:
        verdict = "No measurable validation benefit. Keep A as main; typhoon = tested extra."

    pd.set_option("display.width", 200)
    print("\nHYBRID RESULTS (PHP/kg)")
    print(table.round(3).to_string(index=False))
    print("\nEACH MODEL ALONE")
    print(pd.DataFrame(detail).round(3).to_string(index=False))
    print("\nCHECK: set A vs team's numbers")
    for k, ok in checks.items():
        print(("PASS " if ok else "FAIL "), k)
    print(f"\nTyphoon vs main, validation change: Val 1 {d1:+.3f}, Val 2 {d2:+.3f}")
    print("Decision:", verdict)

    config.ensure_dirs()
    table.round(3).to_csv(config.TABLES_DIR / "hybrid_typhoon_comparison.csv", index=False)
    pd.DataFrame(detail).round(3).to_csv(
        config.TABLES_DIR / "hybrid_typhoon_models_alone.csv", index=False)
    print("\nSaved reports/tables/hybrid_typhoon_comparison.csv")


if __name__ == "__main__":
    main()