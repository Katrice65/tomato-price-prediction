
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
    Keep market as the only region identifier,
    together with latitude and longitude.
    """

    result = df.copy()

    columns_to_drop = [
        col for col in config.REGION_ID_COLUMNS
        if col in result.columns
    ]

    result = result.drop(columns=columns_to_drop)

    return result


def add_national_features(df):
    """
    Calculate the previous month's national average
    and each market's difference from that average.
    """

    result = df.copy()

    result["national_lag1"] = (
        result.groupby(config.DATE_COLUMN)["price_lag1"]
        .transform("mean")
    )

    result["gap_national"] = (
        result["price_lag1"] - result["national_lag1"]
    )

    return result


def add_time_features(df):
    """
    Create calendar and trend features from the date column.
    t_index counts months since BASE_MONTH (May 2020).
    """

    import numpy as np

    result = df.copy()

    result[config.DATE_COLUMN] = pd.to_datetime(
        result[config.DATE_COLUMN]
    )

    result["year"] = result[config.DATE_COLUMN].dt.year
    result["month"] = result[config.DATE_COLUMN].dt.month

    result["month_sin"] = np.sin(
        2 * np.pi * result["month"] / 12
    )

    result["month_cos"] = np.cos(
        2 * np.pi * result["month"] / 12
    )

    base_year, base_month = map(
        int, config.BASE_MONTH.split("-")
    )

    result["t_index"] = (
        (result["year"] - base_year) * 12
        + (result["month"] - base_month)
    )

    return result


def build_features(df):
    """
    Build the complete feature dataset.

    Applies lag, region, national, and time features
    in the order specified in the team plan.
    """

    result = add_lag_features(df)
    result = add_region_features(result)
    result = add_national_features(result)
    result = add_time_features(result)

    # Remove rows with missing lag features.
    result = result.dropna().reset_index(drop=True)

    # Keep only the agreed output columns.
    result = result[config.OUTPUT_COLUMNS]

    # Save the processed feature dataset.
    config.ensure_dirs()
    result.to_csv(config.FEATURES_DATA_PATH, index=False)

    return result
