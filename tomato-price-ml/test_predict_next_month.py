"""Tests for the next-month forecast feature builder."""

import unittest

import numpy as np
import pandas as pd

from predict_next_month import build_next_month_features
from src import config
from src.models import load_features


class TestNextMonthForecastFeatures(unittest.TestCase):
    def test_july_2026_features_include_typhoon_lags(self):
        data = load_features()

        future, forecast_date = build_next_month_features(data)

        self.assertEqual(forecast_date.to_period("M"), pd.Period("2026-07"))
        self.assertEqual(len(future), config.EXPECTED_MARKETS)
        self.assertTrue(future[config.TYPHOON_FEATURES].notna().all().all())
        self.assertTrue(
            np.isfinite(future[config.TYPHOON_FEATURES].to_numpy()).all()
        )


if __name__ == "__main__":
    unittest.main()
