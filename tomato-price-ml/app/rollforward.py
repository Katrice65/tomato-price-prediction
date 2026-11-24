"""Roll-forward logic: add one month of real prices, then forecast the month after.

Optional feature. No Streamlit here, so it can be tested on its own.

Flow used by the "Add actual prices" page:
    1. validate_entry()          check the 10 typed prices
    2. append_actuals()          add them to the clean data (in memory)
    3. forecast_with_entries()   rebuild features and run src/predict_next_month.py

Nothing is written to disk: the saved data/processed/tomato_features.csv and
every model file stay untouched. Model settings are the validated ones from
reports/tables/training_metadata.csv (read by predict_next_month.py); nothing is
tuned on the new months.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src import features as feat  # noqa: E402

try:  # the script lives in src/ in the zip; the README and its test expect the project root
    from src import predict_next_month as pnm  # noqa: E402
except ImportError:
    import predict_next_month as pnm  # noqa: E402

FORECAST_CSV = config.TABLES_DIR / "forecast_next_month.csv"

# A price is flagged (needs the user to confirm) when it is more than double,
# or less than half, of last month's price in the same market.
JUMP_UP = 2.0
JUMP_DOWN = 0.5
# A price above this is treated as a typing mistake (the highest price in the
# data is PHP 213.45/kg).
HARD_MAX = 1000.0

# predict_next_month.py reads config.USE_TYPHOON while it runs, so switching it
# is done under a lock: two browser sessions must not flip it at the same time.
_LOCK = threading.Lock()


# --------------------------------------------------------------- data

def load_clean() -> pd.DataFrame:
    """Read data/interim/tomato_clean.csv (740 rows, May 2020 to Jun 2026)."""

    df = pd.read_csv(config.CLEAN_DATA_PATH, parse_dates=["date"])
    return df.sort_values(["market", "date"]).reset_index(drop=True)


def next_month_date(clean: pd.DataFrame) -> pd.Timestamp:
    """The 15th of the month after the latest month in the data."""

    last = clean["date"].max().to_period("M")
    return (last + 1).to_timestamp() + pd.Timedelta(days=14)


def last_prices(clean: pd.DataFrame) -> pd.Series:
    """Latest price per market, indexed by market."""

    latest = clean[clean["date"] == clean["date"].max()]
    return latest.set_index("market")["price"]


# --------------------------------------------------------- validation

@dataclass
class Validation:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    flagged: list = field(default_factory=list)  # markets that need confirming

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def needs_confirmation(self) -> bool:
        return bool(self.warnings)


def validate_entry(entry: dict, last: pd.Series) -> Validation:
    """Check typed prices: {market: price or None}.

    Errors block saving: a market is missing, a price is not a number, is zero
    or negative, or is above HARD_MAX.
    Warnings need the user to confirm: more than double or less than half of
    last month's price (this catches ₱720 typed instead of ₱72).
    """

    result = Validation()
    markets = list(config.SELECTED_MARKETS)

    unknown = sorted(set(entry) - set(markets))
    if unknown:
        result.errors.append(f"Unknown market(s): {', '.join(unknown)}")

    missing = []
    for market in markets:
        raw = entry.get(market)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            missing.append(market)
            continue
        try:
            price = float(raw)
        except (TypeError, ValueError):
            result.errors.append(f"{market}: '{raw}' is not a number")
            continue
        if not np.isfinite(price) or price <= 0:
            result.errors.append(f"{market}: price must be greater than 0")
            continue
        if price > HARD_MAX:
            result.errors.append(
                f"{market}: ₱{price:,.2f}/kg is far above any price in the data "
                f"(highest is ₱213.45). Check for a typing mistake."
            )
            continue
        previous = float(last[market])
        ratio = price / previous
        if ratio > JUMP_UP or ratio < JUMP_DOWN:
            result.flagged.append(market)
            result.warnings.append(
                f"{market}: ₱{price:,.2f} vs ₱{previous:,.2f} last month "
                f"({(ratio - 1) * 100:+.0f}%)"
            )
    if missing:
        result.errors.insert(0, f"Missing price for: {', '.join(missing)}")
    return result


def parse_upload(upload: pd.DataFrame) -> tuple[dict, list]:
    """Read an uploaded CSV with columns market, price -> ({market: price}, problems)."""

    problems = []
    columns = {str(c).strip().lower(): c for c in upload.columns}
    if "market" not in columns or "price" not in columns:
        return {}, ["The CSV needs two columns: market, price"]

    entry = {}
    for _, row in upload.iterrows():
        market = str(row[columns["market"]]).strip()
        if market in entry:
            problems.append(f"{market} appears more than once")
        entry[market] = pd.to_numeric(row[columns["price"]], errors="coerce")
    return entry, problems


# ------------------------------------------------------------ append

def append_actuals(clean: pd.DataFrame, entry: dict, month) -> pd.DataFrame:
    """Return clean data with one new month added (the input is not changed).

    Only the next missing month is accepted, so there are never gaps in the lags.
    """

    month = pd.Timestamp(month)
    expected = next_month_date(clean)
    if month != expected:
        raise ValueError(
            f"Only {expected:%b %Y} can be added next (got {month:%b %Y})."
        )

    template = (
        clean.sort_values("date").groupby("market").tail(1).set_index("market")
    )
    rows = []
    for market in config.SELECTED_MARKETS:
        base = template.loc[market]
        rows.append({
            "date": month,
            "admin1": base["admin1"],
            "admin2": base["admin2"],
            "market": market,
            "latitude": base["latitude"],
            "longitude": base["longitude"],
            "price": float(entry[market]),
        })
    new = pd.DataFrame(rows, columns=list(clean.columns))
    both = pd.concat([clean, new], ignore_index=True)
    return both.sort_values(["market", "date"]).reset_index(drop=True)


def entry_to_actuals(entry: dict, month) -> pd.DataFrame:
    """The entered prices as rows: date, market, price."""

    return pd.DataFrame({
        "date": pd.Timestamp(month),
        "market": list(config.SELECTED_MARKETS),
        "price": [float(entry[m]) for m in config.SELECTED_MARKETS],
    })


# ---------------------------------------------------------- features

def build_features_in_memory(clean: pd.DataFrame, use_typhoon: bool) -> pd.DataFrame:
    """Same steps as src/features.build_features, but nothing is saved.

    (build_features writes data/processed/tomato_features.csv; the app must not
    overwrite the team's saved feature file.)
    """

    result = feat.add_lag_features(clean)
    result = feat.add_region_features(result)
    result = feat.add_national_features(result)
    result = feat.add_time_features(result)

    columns = list(config.OUTPUT_COLUMNS)
    if use_typhoon:
        storms = pd.read_csv(
            config.STORM_FILE, parse_dates=["STORM_START_DATE", "STORM_END_DATE"]
        )
        result = feat.add_typhoon_features(result, storms)
    else:
        columns = [c for c in columns if c not in config.TYPHOON_FEATURES]

    result = result.dropna().reset_index(drop=True)
    return result[columns].copy()


# ---------------------------------------------------------- forecast

@dataclass
class ForecastResult:
    table: pd.DataFrame          # market, last_price, one column per model
    forecast_month: pd.Timestamp
    typhoon_used: bool
    note: str


def forecast_with_entries(clean: pd.DataFrame) -> ForecastResult:
    """Rebuild features from `clean` and forecast the month after its last month.

    Typhoon features are used while the storm table covers the forecast month
    (src/features.py builds it for May 2020 to Oct 2026). Beyond that they are
    switched off for this forecast and the result says so.
    """

    with _LOCK:
        original = config.USE_TYPHOON
        try:
            config.USE_TYPHOON = True
            features = build_features_in_memory(clean, use_typhoon=True)
            try:
                future, _ = pnm.build_next_month_features(features)
                typhoon_ok = not future[config.TYPHOON_FEATURES].isna().any().any()
            except Exception:
                typhoon_ok = False

            if not typhoon_ok:
                config.USE_TYPHOON = False
                features = build_features_in_memory(clean, use_typhoon=False)

            table, next_date = pnm.forecast(features)
        finally:
            config.USE_TYPHOON = original

    if typhoon_ok:
        note = "Typhoon features used (storm records cover this month)."
    else:
        note = (
            f"Typhoon features switched off for {next_date:%b %Y}: the storm "
            "records end before this month. Models were refitted without them."
        )
    return ForecastResult(
        table=table,
        forecast_month=pd.Timestamp(next_date),
        typhoon_used=typhoon_ok,
        note=note,
    )
