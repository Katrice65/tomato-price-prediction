"""Build the tomato feature table."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src import config


MARKET_TO_ISLAND = {
    "Metro Manila": "Luzon",
    "Batangas": "Luzon",
    "Ilocos Norte": "Luzon",
    "Masbate": "Luzon",
    "Cebu": "Visayas",
    "Iloilo": "Visayas",
    "Eastern Samar": "Visayas",
    "Basilan": "Mindanao",
    "Davao del Sur": "Mindanao",
    "Lanao del Norte": "Mindanao",
}


def add_typhoon_features(df, storms):
    """Add past-month typhoon counts per island group."""

    rows = []

    for _, s in storms.iterrows():
        groups = [
            g.strip()
            for g in s["AFFECTED_ISLAND_GROUPS"].split(",")
        ]

        for month in pd.period_range(
            s["STORM_START_DATE"],
            s["STORM_END_DATE"],
            freq="M"
        ):
            for group in groups:
                rows.append({
                    "month": month,
                    "island_group": group
                })

    counts = (
        pd.DataFrame(rows)
        .groupby(["month", "island_group"])
        .size()
        .rename("n")
    )

    full = pd.MultiIndex.from_product(
        [
            pd.period_range("2020-05", "2026-10", freq="M"),
            ["Luzon", "Visayas", "Mindanao"]
        ],
        names=["month", "island_group"]
    )

    t = (
        counts.reindex(full, fill_value=0)
        .reset_index()
        .sort_values(["island_group", "month"])
    )

    grouped = t.groupby("island_group")["n"]

    t["storm_lag1"] = grouped.shift(1)
    t["storm_lag2"] = grouped.shift(2)

    t["storm_roll3"] = grouped.transform(
        lambda x: x.shift(1).rolling(3, min_periods=3).sum()
    )

    t = t.drop(columns="n")

    out = df.copy()
    out["month"] = out["date"].dt.to_period("M")
    out["island_group"] = out["market"].map(MARKET_TO_ISLAND)

    assert out["island_group"].notna().all(), (
        out.loc[out["island_group"].isna(), "market"].unique()
    )

    original_rows = len(out)

    out = out.merge(
        t,
        on=["month", "island_group"],
        how="left"
    )

    assert len(out) == original_rows, "Merge changed the row count"

    return out.drop(columns=["month", "island_group"]).assign(
    month=df["date"].dt.month
)



def add_lag_features(df):
    """
    Add past-price features separately for each market.

    Uses previous observations only to prevent target leakage.
    """

    result = df.copy()

    # Sort chronologically within each market
    result = result.sort_values(
        [config.MARKET_COLUMN, config.DATE_COLUMN]
    ).reset_index(drop=True)

    # Group prices by market
    grouped_price = result.groupby(config.MARKET_COLUMN)[
        config.TARGET_COLUMN
    ]

    # Previous monthly prices
    result["price_lag1"] = grouped_price.shift(1)
    result["price_lag2"] = grouped_price.shift(2)
    result["price_lag3"] = grouped_price.shift(3)

    # Mean of the previous 3 months (current month excluded)
    result["price_roll3_mean"] = (
        result.groupby(config.MARKET_COLUMN)[config.TARGET_COLUMN]
        .transform(
            lambda series: series.shift(1).rolling(
                window=3,
                min_periods=3
            ).mean()
        )
    )

    # Deviation from previous 3-month average
    result["dev_roll3"] = (
        result["price_lag1"] - result["price_roll3_mean"]
    )

    # Difference between the previous two monthly prices
    result["momentum"] = (
        result["price_lag1"] - result["price_lag2"]
    )

    return result


def add_region_features(df):
    """
    Keep one region encoding (Phase 3, Member B; D05, D12).

    ``market`` is the only region column, one-hot encoded inside the model
    Pipeline (not here, so the encoder is fitted on training data only).
    ``latitude`` and ``longitude`` are kept in the table for models that do
    not use the market one-hot; they must not be used together with it.
    ``admin1`` and ``admin2`` repeat ``market`` one-to-one and are dropped.
    """

    result = df.copy()

    # admin1 / admin2 are 1:1 copies of market (perfect multicollinearity)
    result = result.drop(columns=config.REGION_ID_COLUMNS, errors="ignore")

    needed = [config.MARKET_COLUMN] + config.COORDINATE_COLUMNS
    missing = [col for col in needed if col not in result.columns]
    if missing:
        raise ValueError(f"Region columns missing: {missing}")

    # Each market must have exactly one location
    pairs_per_market = (
        result.groupby(config.MARKET_COLUMN)[config.COORDINATE_COLUMNS]
        .apply(lambda part: len(part.drop_duplicates()))
    )
    if (pairs_per_market != 1).any():
        raise ValueError("A market has more than one latitude/longitude pair")

    return result


def add_national_features(df):
    """
    Add cross-market features from the previous month (Phase 3, Member B).

    national_lag1: mean of ``price_lag1`` over all markets in the same month
        (previous-month prices only, so the current price is never used).
    gap_national: ``price_lag1`` minus ``national_lag1``, how far this market
        was above or below the national average last month.

    Needs ``price_lag1``; run ``add_lag_features`` first.
    """

    if "price_lag1" not in df.columns:
        raise ValueError(
            "price_lag1 is missing: call add_lag_features(df) first"
        )

    result = df.copy()

    # Same-month mean across markets of last month's price. Months where a
    # market has no price_lag1 (its first month) are averaged over the
    # markets that have one; with a complete panel all 10 have it or none.
    result["national_lag1"] = result.groupby(config.DATE_COLUMN)[
        "price_lag1"
    ].transform("mean")

    result["gap_national"] = result["price_lag1"] - result["national_lag1"]

    return result


def add_time_features(df, date_col=config.DATE_COLUMN):
    """
    Add calendar and time-trend features from the date (Phase 3, Member A).

    Adds ``year``, ``month``, ``month_sin``, ``month_cos`` and ``t_index``.
    ``t_index`` counts months since ``config.BASE_MONTH`` (2020-05 -> 0,
    2026-06 -> 73) and is an exact linear function of year and month:
    t_index = 12 * (year - base.year) + (month - base.month).
    Only the date is used, never the price, so there is no target leakage.

    Args:
        df: DataFrame with a date column (string or datetime).
        date_col: Name of the date column.

    Returns:
        A copy of df with the five new columns; the input is not modified.
    """

    base = pd.Period(config.BASE_MONTH, freq="M")

    result = df.copy()
    result[date_col] = pd.to_datetime(result[date_col])

    result["year"] = result[date_col].dt.year
    result["month"] = result[date_col].dt.month
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    result["t_index"] = (
        12 * (result["year"] - base.year) + (result["month"] - base.month)
    )

    return result


def check_t_index_redundancy(df):
    """
    Show that t_index is a linear function of year and month (Member A).

    Fits LinearRegression(t_index ~ year + month) and checks the exact
    identity row by row. Used in notebooks/02_features.ipynb Part 1 and
    logged in D15.

    Args:
        df: DataFrame already passed through add_time_features.

    Returns:
        Dict with r2, coef_year, coef_month, intercept and identity_holds.
    """

    base = pd.Period(config.BASE_MONTH, freq="M")

    inputs, target = df[["year", "month"]], df["t_index"]
    model = LinearRegression().fit(inputs, target)

    identity = 12 * (df["year"] - base.year) + (df["month"] - base.month)

    return {
        "r2": float(model.score(inputs, target)),
        "coef_year": float(model.coef_[0]),
        "coef_month": float(model.coef_[1]),
        "intercept": float(model.intercept_),
        "identity_holds": bool((identity == df["t_index"]).all()),
    }



def build_features(df):
    """
    Build and save the complete tomato feature dataset.

    Processing order:
    lag -> region -> national -> time -> drop NaN -> save.
    """

    result = add_lag_features(df)
    result = add_region_features(result)
    result = add_national_features(result)
    result = add_time_features(result)

    if config.USE_TYPHOON:
         storms = pd.read_csv(
        config.STORM_FILE,
        parse_dates=["STORM_START_DATE", "STORM_END_DATE"]
         )
         result = add_typhoon_features(result, storms)

    # Remove rows with unavailable historical features
    result = result.dropna().reset_index(drop=True)

    # Keep the agreed output columns
    result = result[config.OUTPUT_COLUMNS].copy()

    # Save the feature dataset
    config.ensure_dirs()
    result.to_csv(config.FEATURES_DATA_PATH, index=False)

    return result

if __name__ == "__main__":
    df = pd.read_csv(config.CLEAN_DATA_PATH, parse_dates=["date"])
    result = build_features(df)

    print("Feature dataset successfully built!")
    print("Rows:", len(result))
    print("Columns:", result.columns.tolist())
