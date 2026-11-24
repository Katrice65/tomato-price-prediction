"""Checks for app/accuracy.py and the saved backtest file.

Run from the tomato-price-ml folder:
    python test_accuracy.py          (or: pytest test_accuracy.py)

The backtest numbers must equal the paper's tables
(reports/tables/final_model_comparison.csv and final_per_market_comparison.csv).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import accuracy as acc  # noqa: E402

TABLES = ROOT / "reports" / "tables"


def toy():
    """Two markets, one month, model vs naive (hand-checkable)."""

    return pd.DataFrame({
        "date": pd.to_datetime(["2026-01-15"] * 4),
        "market": ["A", "B", "A", "B"],
        "model": ["Hybrid", "Hybrid", "Naive", "Naive"],
        "actual": [100.0, 50.0, 100.0, 50.0],
        "predicted": [90.0, 55.0, 80.0, 50.0],
    })


def test_percent_error_and_difference():
    d = acc.add_errors(toy())
    h = d[d["model"] == "Hybrid"].set_index("market")
    assert h.loc["A", "difference"] == -10.0
    assert h.loc["A", "pct_error"] == 10.0          # 10 / 100
    assert abs(h.loc["B", "pct_error"] - 10.0) < 1e-9  # 5 / 50


def test_metrics_and_beats_naive():
    r = acc.model_vs_naive(toy(), "Hybrid")
    assert r["MAE"] == 7.5                           # (10 + 5) / 2
    assert r["naive_MAE"] == 10.0                    # (20 + 0) / 2
    assert r["beats_naive"] is True
    assert abs(r["mae_gain_pct"] - 25.0) < 1e-9
    assert acc.model_vs_naive(toy(), "Naive")["beats_naive"] is None


def test_per_market_month_ties_do_not_count_as_wins():
    t = acc.per_market_month(toy(), "Hybrid", "2026-01-15").set_index("market")
    assert bool(t.loc["A", "beats_naive"]) is True   # 10 < 20
    assert bool(t.loc["B", "beats_naive"]) is False  # 5 > 0


def test_bad_input_is_rejected():
    bad = toy()
    bad.loc[0, "actual"] = 0.0
    try:
        acc.add_errors(bad)
    except ValueError:
        return
    raise AssertionError("actual = 0 should be rejected")


def test_match_model_ignores_case():
    options = ["Hybrid", "RF Standard", "Naive"]
    assert acc.match_model("rf standard", options) == "RF Standard"
    assert acc.match_model("Linear Regression", options) == "Hybrid"  # not present
    assert acc.match_model(None, options) == "Hybrid"


def test_backtest_matches_paper():
    bt = acc.load_backtest()
    assert len(bt) == 720
    assert bt["market"].nunique() == 10 and bt["date"].nunique() == 12
    assert bt["date"].min() == pd.Timestamp("2025-07-15")
    assert bt["date"].max() == pd.Timestamp("2026-06-15")

    paper = pd.read_csv(TABLES / "final_model_comparison.csv").set_index("Model")
    table = acc.compare_models(bt).set_index("Model")
    for model in acc.MODEL_ORDER:
        assert abs(table.loc[model, "MAE (PHP/kg)"] - paper.loc[model, "MAE"]) < 5e-4, model

    # sorted best first, and the numbers the demo quotes
    assert table.index[0] == "Hybrid"
    assert round(table.loc["Hybrid", "MAE (PHP/kg)"], 2) == 11.99
    assert round(table.loc["Naive", "MAE (PHP/kg)"], 2) == 12.40


def test_markets_beating_naive_match_paper():
    bt = acc.load_backtest()
    per_market = pd.read_csv(TABLES / "final_per_market_comparison.csv")
    names = {  # paper name -> backtest name
        "Hybrid": "Hybrid", "RF Standard": "RF Standard", "RF Residual": "RF Residual",
        "Linear Regression": "Linear Regression",
        "Linear Regression (no year/month)": "Linear Regression (no year/month)",
    }
    table = acc.compare_models(bt).set_index("Model")
    for paper_name, ours in names.items():
        part = per_market[per_market["Model"] == paper_name]
        assert len(part) == 10, paper_name
        expected = int(part["beats_naive"].astype(bool).sum())
        got = int(table.loc[ours, "Markets beating naive"])
        assert got == expected, f"{ours}: {got} vs paper {expected}"


def test_per_market_view_has_ten_rows():
    bt = acc.load_backtest()
    t = acc.per_market(bt, "Hybrid")
    assert len(t) == 10 and (t["months"] == 12).all()
    m = acc.per_market_month(bt, "Hybrid", "2025-07-15")
    assert len(m) == 10 and np.isfinite(m["pct_error"]).all()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(tests)} checks passed.")
