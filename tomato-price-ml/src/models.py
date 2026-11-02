"""Steps 4-6 - Split, train, evaluate. Naive baseline is always included."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import feature_columns


def chrono_split(df: pd.DataFrame):
    """Last TEST_MONTHS distinct months = test. Never shuffle."""
    months = np.sort(df["date"].unique())
    cutoff = months[-config.TEST_MONTHS]
    return df[df["date"] < cutoff], df[df["date"] >= cutoff]


def make_models(num_cols):
    """Pipelines; scaler/encoder are fitted on train only."""
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [config.GROUP]),
    ])
    rs = config.RANDOM_STATE
    return {
        "Linear Regression": Pipeline([("pre", pre), ("m", LinearRegression())]),
        "Random Forest": Pipeline([("pre", pre), ("m", RandomForestRegressor(n_estimators=300, random_state=rs))]),
        "Gradient Boosting": Pipeline([("pre", pre), ("m", GradientBoostingRegressor(random_state=rs))]),
    }


def score(y, p) -> dict:
    """MAE and RMSE in PHP/kg, plus R2."""
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def run() -> None:
    """Train all models, compare against naive, save table + models."""
    df = pd.read_csv(config.FEATURES_CSV, parse_dates=["date"])
    df = df.dropna(subset=["price_lag3", "price_roll3_mean", "national_lag1"])
    train, test = chrono_split(df)
    cols = feature_columns(df)
    print(f"train {len(train)} | test {len(test)} | features: {cols}")

    rows = [{"Model": "Naive (last month)", **score(test[config.TARGET], test["price_lag1"])}]
    for name, pipe in make_models(cols).items():
        pipe.fit(train[cols + [config.GROUP]], train[config.TARGET])
        pred = pipe.predict(test[cols + [config.GROUP]])
        rows.append({"Model": name, **score(test[config.TARGET], pred)})
        joblib.dump(pipe, config.MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    res = pd.DataFrame(rows).round(3)
    res.to_csv(config.TABLES_DIR / "results_overall.csv", index=False)
    print(res.to_markdown(index=False))
    print("\nDoes any model beat naive MAE? If not, say so honestly.")


if __name__ == "__main__":
    run()
