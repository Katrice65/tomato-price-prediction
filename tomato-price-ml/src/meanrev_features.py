# src/meanrev_features.py
"""Phase 3 (experiment): mean-reversion, momentum and national-level features.

Every feature uses only information from BEFORE the month being predicted
(the shift happens before any rolling window), so nothing leaks from the future.

Call add_meanrev_features() on the FULL clean table (740 rows) before the step
in src/features.py that drops rows with missing lags, otherwise the rolling
windows lose extra months.
"""
import pandas as pd

WINDOW = 6
NEW_FEATURES = ["price_diff1", "dev_roll6", "vol_roll6", "nat_lag1", "gap_nat"]


def _check_no_month_gaps(dates: pd.Series) -> None:
    """Raise if the monthly dates are not consecutive (shift(1) = previous month)."""
    ordinals = pd.Series(sorted(dates.unique())).dt.to_period("M").map(lambda p: p.ordinal)
    if not (ordinals.diff().dropna() == 1).all():
        raise ValueError("Months are not consecutive; shift-based lags would be wrong.")


def add_meanrev_features(df: pd.DataFrame, price_col: str = "price",
                         market_col: str = "market", date_col: str = "date") -> pd.DataFrame:
    """Return a copy of df with the five new columns in NEW_FEATURES.

    price_diff1 : last month's price change (lag1 - lag2)
    dev_roll6   : last month's price minus the market's mean of the last 6 months
                  (the window ends at last month, so it includes last month)
    vol_roll6   : standard deviation of those same 6 months
    nat_lag1    : mean price of all markets last month
    gap_nat     : the market's last price minus nat_lag1
    """
    _check_no_month_gaps(df[date_col])
    out = df.sort_values([market_col, date_col]).reset_index(drop=True)
    grouped = out.groupby(market_col)[price_col]

    lag1 = grouped.shift(1)
    out["price_diff1"] = lag1 - grouped.shift(2)
    out["dev_roll6"] = lag1 - grouped.transform(lambda s: s.shift(1).rolling(WINDOW).mean())
    out["vol_roll6"] = grouped.transform(lambda s: s.shift(1).rolling(WINDOW).std())

    national = out.groupby(date_col)[price_col].mean().sort_index().shift(1)
    out["nat_lag1"] = out[date_col].map(national)
    out["gap_nat"] = lag1 - out["nat_lag1"]
    return out