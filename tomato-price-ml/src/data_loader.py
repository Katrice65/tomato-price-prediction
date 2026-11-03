
"""Load and clean the raw WFP tomato price dataset."""

import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    CLEAN_DATA_PATH,
    INTERIM_DATA_DIR,
    DATE_COLUMN,
    DROP_COLUMNS,
    SORT_COLUMNS,
)


def load_raw():
    """Load the original tomato price dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    print(f"Raw dataset loaded: {df.shape[0]} rows, "
          f"{df.shape[1]} columns")

    return df


def clean(df):
    """Clean the tomato dataset."""

    df = df.copy()

    original_rows = len(df)
    original_columns = len(df.columns)

    print("\n========== DATA CLEANING ==========")

    # Remove unnecessary unnamed columns
    unnamed_columns = [
        col for col in df.columns
        if str(col).lower().startswith("unnamed")
    ]

    df = df.drop(columns=unnamed_columns)

    # Remove specified unnecessary columns
    existing_drop_columns = [
        col for col in DROP_COLUMNS if col in df.columns
    ]

    df = df.drop(columns=existing_drop_columns)

    # Remove constant columns
    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]

    df = df.drop(columns=constant_columns)

    # Convert date column to datetime
    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="raise"
    )

    # Sort by market and date
    df = df.sort_values(
        by=SORT_COLUMNS
    ).reset_index(drop=True)

    print(f"Original rows: {original_rows}")
    print(f"Original columns: {original_columns}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Cleaned columns: {len(df.columns)}")

    print("\nRemoved unnamed columns:", unnamed_columns)
    print("Removed specified columns:", existing_drop_columns)
    print("Removed constant columns:", constant_columns)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nColumn data types:")
    print(df.dtypes)

    return df


def save_clean(df):
    """Save the cleaned dataset."""

    INTERIM_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(CLEAN_DATA_PATH, index=False)

    print(f"\nCleaned dataset saved to: {CLEAN_DATA_PATH}")


def main():
    """Execute the complete data-loading and cleaning pipeline."""

    df = load_raw()

    cleaned_df = clean(df)

    save_clean(cleaned_df)

    print("\n========== CLEANING COMPLETE ==========")


if __name__ == "__main__":
    main()
