
"""Chronological train/test split and validation folds."""

import pandas as pd

from src import config


def chronological_split(df):
    """Split the feature dataset into chronological training and test sets."""

    data = df.copy()
    data[config.DATE_COLUMN] = pd.to_datetime(data[config.DATE_COLUMN])

    train = data[
        data[config.DATE_COLUMN] <= pd.to_datetime(config.TRAIN_END)
    ].copy()

    test = data[
        data[config.DATE_COLUMN] >= pd.to_datetime(config.TEST_START)
    ].copy()

    return train.reset_index(drop=True), test.reset_index(drop=True)


def validation_folds(df):
    """Create two expanding-window chronological validation folds."""

    data = df.copy()
    data[config.DATE_COLUMN] = pd.to_datetime(data[config.DATE_COLUMN])

    fold_1_train = data[
        data[config.DATE_COLUMN] < "2023-07-01"
    ].copy()

    fold_1_valid = data[
        (data[config.DATE_COLUMN] >= "2023-07-01")
        & (data[config.DATE_COLUMN] < "2024-07-01")
    ].copy()

    fold_2_train = data[
        data[config.DATE_COLUMN] < "2024-07-01"
    ].copy()

    fold_2_valid = data[
        (data[config.DATE_COLUMN] >= "2024-07-01")
        & (data[config.DATE_COLUMN] < "2025-07-01")
    ].copy()

    return [
        (
            fold_1_train.reset_index(drop=True),
            fold_1_valid.reset_index(drop=True)
        ),
        (
            fold_2_train.reset_index(drop=True),
            fold_2_valid.reset_index(drop=True)
        )
    ]
