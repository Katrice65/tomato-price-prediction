
"""Chronological train/validation/test splitting."""

import pandas as pd

from src import config


def chronological_split(df):
    """
    Split the feature dataset chronologically.

    Returns:
        train_df: August 2020 to June 2025
        test_df: July 2025 to June 2026
    """

    data = df.copy()
    data[config.DATE_COLUMN] = pd.to_datetime(
        data[config.DATE_COLUMN]
    )

    test_start = pd.Timestamp(config.TEST_START)

    train_df = data[
        data[config.DATE_COLUMN] < test_start
    ].copy()

    test_df = data[
        data[config.DATE_COLUMN] >= test_start
    ].copy()

    return (
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def validation_folds(df):
    """
    Create two chronological validation folds.

    Validation 1:
        Train: August 2020 to June 2023
        Validate: July 2023 to June 2024

    Validation 2:
        Train: August 2020 to June 2024
        Validate: July 2024 to June 2025

    Returns:
        A list containing two (train_df, validation_df) tuples.
    """

    data = df.copy()
    data[config.DATE_COLUMN] = pd.to_datetime(
        data[config.DATE_COLUMN]
    )

    folds = [
        {
            "train_end": "2023-06-30",
            "validation_start": "2023-07-01",
            "validation_end": "2024-06-30",
        },
        {
            "train_end": "2024-06-30",
            "validation_start": "2024-07-01",
            "validation_end": "2025-06-30",
        },
    ]

    results = []

    for fold in folds:
        train_df = data[
            data[config.DATE_COLUMN]
            <= pd.Timestamp(fold["train_end"])
        ].copy()

        validation_df = data[
            (data[config.DATE_COLUMN]
             >= pd.Timestamp(fold["validation_start"]))
            &
            (data[config.DATE_COLUMN]
             <= pd.Timestamp(fold["validation_end"]))
        ].copy()

        results.append((
            train_df.reset_index(drop=True),
            validation_df.reset_index(drop=True)
        ))

    return results
