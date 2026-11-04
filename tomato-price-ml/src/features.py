"""Build the tomato feature table."""

import pandas as pd

from src import config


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