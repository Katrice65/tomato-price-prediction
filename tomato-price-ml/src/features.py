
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
