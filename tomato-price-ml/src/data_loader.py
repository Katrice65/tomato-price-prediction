"""Load, validate and clean the raw WFP tomato price dataset (Phase 1).

The clean file keeps the same 7 columns as coconut_clean.csv:
date, admin1, admin2, market, latitude, longitude, price.

Run:
    python -m src.data_loader --inspect   # look at the raw file only
    python -m src.data_loader             # clean, validate, save
"""

import argparse
import sys

import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    CLEAN_DATA_PATH,
    INTERIM_DATA_DIR,
    DATE_COLUMN,
    TARGET_COLUMN,
    MARKET_COLUMN,
    DROP_COLUMNS,
    SORT_COLUMNS,
    SELECTED_MARKETS,
    EXPECTED_MONTHS,
    EXPECTED_ROWS,
    FIRST_MONTH,
    LAST_MONTH,
    REGION_ID_COLUMNS,
    COORDINATE_COLUMNS,
    KEEP_COLUMNS,
)


# ---------------------------------------------------------------- load

def load_raw():
    """Load the original tomato price dataset (read-only, D01)."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Raw dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def inspect_raw(df):
    """Print a quick look at the raw file. Changes nothing."""

    print("\n========== RAW INSPECTION ==========")
    print(f"Shape: {df.shape}")
    print("\nColumns (dtype, unique values, missing):")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "unique": df.nunique(dropna=False),
        "missing": df.isnull().sum(),
    })
    print(summary)
    print("\nFirst rows:")
    print(df.head())


# ------------------------------------------------------ market selection

def select_markets(df):
    """Keep the 10 selected markets and stop if any is incomplete (D02)."""

    found = set(df[MARKET_COLUMN].unique())
    missing = [m for m in SELECTED_MARKETS if m not in found]
    if missing:
        raise ValueError(f"Selected markets missing from raw file: {missing}")

    df = df[df[MARKET_COLUMN].isin(SELECTED_MARKETS)].copy()

    months = df.groupby(MARKET_COLUMN)[DATE_COLUMN].nunique()
    incomplete = months[months != EXPECTED_MONTHS]
    if not incomplete.empty:
        raise ValueError(
            f"Markets without {EXPECTED_MONTHS} months:\n{incomplete}"
        )

    print(f"Markets kept: {df[MARKET_COLUMN].nunique()} "
          f"x {EXPECTED_MONTHS} months")
    return df


# ------------------------------------------------------------- cleaning

def clean(df):
    """Clean the tomato dataset. Works on a copy; the raw file is untouched."""

    df = df.copy()
    original_rows, original_columns = len(df), len(df.columns)

    print("\n========== DATA CLEANING ==========")

    df = select_markets(df)

    # Keep only the agreed columns, in the agreed order (D03).
    missing_cols = [c for c in KEEP_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns missing from raw file: {missing_cols}")

    removed = [c for c in df.columns if c not in KEEP_COLUMNS]
    unnamed_columns = [c for c in removed if str(c).lower().startswith("unnamed")]
    leak_columns = [c for c in removed if c in DROP_COLUMNS]
    other_columns = [c for c in removed
                     if c not in unnamed_columns and c not in leak_columns]
    df = df[KEEP_COLUMNS]

    # Dates and sorting
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="raise")
    df = df.sort_values(by=SORT_COLUMNS).reset_index(drop=True)

    # Price must be numeric
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise")

    print(f"Rows:    {original_rows} -> {len(df)}")
    print(f"Columns: {original_columns} -> {len(df.columns)}")
    print("Removed unnamed columns:     ", unnamed_columns)
    print("Removed leakage (usdprice):  ", leak_columns)
    print("Removed other columns:       ", other_columns)

    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print(f"\nPrice dtype: {df[TARGET_COLUMN].dtype}, "
          f"min {df[TARGET_COLUMN].min():.2f}, "
          f"max {df[TARGET_COLUMN].max():.2f}")
    print("\nColumn data types:")
    print(df.dtypes)

    return df


# ----------------------------------------------------------- validation

def validate(df):
    """Run the Phase 1 health checks. Raises ValueError if any check fails."""

    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    n_markets = len(SELECTED_MARKETS)
    per_market = df.groupby(MARKET_COLUMN).size()
    dates = df[DATE_COLUMN]

    # Columns
    check("columns are exactly the agreed 7, in order",
          list(df.columns) == KEEP_COLUMNS, str(list(df.columns)))
    check("no missing values in any column", not df.isnull().any().any(),
          f"{int(df.isnull().sum().sum())} missing")

    # Shape and coverage
    check("rows = markets x months", len(df) == EXPECTED_ROWS,
          f"{len(df)} (expected {EXPECTED_ROWS})")
    check("exactly the 10 selected markets",
          set(df[MARKET_COLUMN]) == set(SELECTED_MARKETS),
          f"{df[MARKET_COLUMN].nunique()} markets")
    check("74 rows per market", (per_market == EXPECTED_MONTHS).all(),
          f"min {per_market.min()}, max {per_market.max()}")
    check("no duplicate rows", not df.duplicated().any(),
          f"{df.duplicated().sum()} duplicates")
    check("no duplicate market/month",
          not df.duplicated(subset=[MARKET_COLUMN, DATE_COLUMN]).any())

    # Time axis
    check("first month is 2020-05",
          dates.min().strftime("%Y-%m") == FIRST_MONTH,
          dates.min().strftime("%Y-%m-%d"))
    check("last month is 2026-06",
          dates.max().strftime("%Y-%m") == LAST_MONTH,
          dates.max().strftime("%Y-%m-%d"))
    gaps = (
        df.groupby(MARKET_COLUMN)[DATE_COLUMN]
        .apply(lambda s: s.dt.to_period("M").astype(int).diff().dropna())
    )
    check("no month gaps in any market", (gaps == 1).all(),
          f"{int((gaps != 1).sum())} gaps")
    check("all dates on the 15th (info)", (dates.dt.day == 15).all(),
          f"days seen: {sorted(int(d) for d in dates.dt.day.unique())}")

    # Target
    price = df[TARGET_COLUMN]
    check("price is numeric", pd.api.types.is_numeric_dtype(price),
          str(price.dtype))
    check("no missing price", price.notna().all(),
          f"{price.isna().sum()} missing")
    check("no zero or negative price", (price > 0).all(),
          f"min {price.min():.2f}, max {price.max():.2f}")

    # Leakage and redundancy
    check("usdprice removed", "usdprice" not in df.columns)
    present_ids = [c for c in REGION_ID_COLUMNS if c in df.columns]
    one_to_one = all(
        df.groupby(c)[MARKET_COLUMN].nunique().max() == 1
        and df.groupby(MARKET_COLUMN)[c].nunique().max() == 1
        for c in present_ids
    )
    check("region columns map 1:1 to market (D05)", one_to_one,
          f"checked {present_ids}")
    if all(c in df.columns for c in COORDINATE_COLUMNS):
        pairs = df[COORDINATE_COLUMNS].drop_duplicates()
        check("lat/lon: one unique pair per market",
              len(pairs) == n_markets, f"{len(pairs)} unique pairs")

    print("\n========== VALIDATION ==========")
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              f"{'  (' + detail + ')' if detail else ''}")

    # The 15th-of-month check is informational only
    failed = [n for n, ok, _ in results
              if not ok and not n.endswith("(info)")]
    if failed:
        raise ValueError(f"Validation failed: {failed}")
    print("\nAll checks passed.")
    return results


# ----------------------------------------------------------------- save

def save_clean(df):
    """Save the cleaned dataset to data/interim/ (D01)."""

    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"\nCleaned dataset saved to: {CLEAN_DATA_PATH}")


def main(argv=None):
    """Run the complete Phase 1 pipeline: load, clean, validate, save."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true",
                        help="only print a summary of the raw file")
    args = parser.parse_args(argv)

    df = load_raw()

    if args.inspect:
        inspect_raw(df)
        return

    cleaned_df = clean(df)
    validate(cleaned_df)   # stops before saving if anything is wrong
    save_clean(cleaned_df)

    print("\n========== CLEANING COMPLETE ==========")


if __name__ == "__main__":
    sys.exit(main())