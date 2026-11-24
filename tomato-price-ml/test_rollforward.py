"""Checks for app/rollforward.py and app/forecast_log.py (the optional feature).

Run from the tomato-price-ml folder:
    python test_rollforward.py       (or: pytest test_rollforward.py)

Takes about a minute: it retrains the models several times.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import accuracy as acc  # noqa: E402
import forecast_log as flog  # noqa: E402
import rollforward as rf  # noqa: E402
from src import config  # noqa: E402


def entry_from(last, factor=1.02):
    return {m: round(float(last[m]) * factor, 2) for m in config.SELECTED_MARKETS}


# ------------------------------------------------------ validation

def test_validation_rules():
    clean = rf.load_clean()
    last = rf.last_prices(clean)
    good = entry_from(last)
    assert rf.validate_entry(good, last).ok
    assert not rf.validate_entry(good, last).needs_confirmation

    typo = dict(good, **{"Metro Manila": 720.0 if last["Metro Manila"] < 100 else 7200.0})
    typo["Metro Manila"] = round(float(last["Metro Manila"]) * 10, 2)  # 72 -> 720
    r = rf.validate_entry(typo, last)
    assert r.ok and r.needs_confirmation and r.flagged == ["Metro Manila"]

    missing = dict(good)
    missing["Cebu"] = None
    r = rf.validate_entry(missing, last)
    assert not r.ok and "Cebu" in r.errors[0]

    negative = dict(good, Basilan=-5.0)
    assert not rf.validate_entry(negative, last).ok

    huge = dict(good, Basilan=5000.0)
    assert not rf.validate_entry(huge, last).ok

    unknown = dict(good, Atlantis=50.0)
    assert not rf.validate_entry(unknown, last).ok


def test_only_the_next_month_is_accepted():
    clean = rf.load_clean()
    entry = entry_from(rf.last_prices(clean))
    assert rf.next_month_date(clean) == pd.Timestamp("2026-07-15")
    new = rf.append_actuals(clean, entry, "2026-07-15")
    assert len(new) == len(clean) + 10 and len(clean) == 740  # input untouched
    for wrong in ("2026-08-15", "2026-06-15"):
        try:
            rf.append_actuals(clean, entry, wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong} should be refused")


def test_upload_parsing():
    csv = pd.DataFrame({"Market": [" Cebu ", "Basilan"], "Price": ["80", "x"]})
    entry, problems = rf.parse_upload(csv)
    assert entry["Cebu"] == 80 and np.isnan(entry["Basilan"]) and not problems
    _, problems = rf.parse_upload(pd.DataFrame({"a": [1]}))
    assert problems


# ---------------------------------------------- features and forecast

def test_in_memory_features_equal_the_saved_file():
    """Same steps as src/features.py, so the same table, and nothing is written."""

    saved_path = config.FEATURES_DATA_PATH
    before = saved_path.stat().st_mtime_ns
    built = rf.build_features_in_memory(rf.load_clean(), use_typhoon=True)
    saved = pd.read_csv(saved_path, parse_dates=["date"])
    assert saved_path.stat().st_mtime_ns == before, "saved features file was modified"

    keys = ["market", "date"]
    a = built.sort_values(keys).reset_index(drop=True)
    b = saved.sort_values(keys).reset_index(drop=True)[list(a.columns)]
    assert a.shape == b.shape == (710, len(config.OUTPUT_COLUMNS))
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-9)


def test_baseline_forecast_equals_the_projects_own_forecast():
    """Roll-forward on the ORIGINAL data must give what predict_next_month.py gives
    when run the project's own way (saved feature file)."""

    from src.models import load_features

    mine = rf.forecast_with_entries(rf.load_clean())
    theirs, next_date = rf.pnm.forecast(load_features())
    assert mine.forecast_month == pd.Timestamp(next_date) == pd.Timestamp("2026-07-15")
    assert mine.typhoon_used is True
    got = mine.table.sort_values("market").reset_index(drop=True)
    want = theirs.sort_values("market").reset_index(drop=True)
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got, want, check_dtype=False, atol=0.011)
    assert config.USE_TYPHOON is True  # flag restored


def test_saved_forecast_csv_is_current():
    """SOFT check (prints a note, never fails): is forecast_next_month.csv what the
    current script produces? If not, re-run the forecast script to refresh it."""

    mine = rf.forecast_with_entries(rf.load_clean()).table.sort_values("market")
    saved = pd.read_csv(rf.FORECAST_CSV).sort_values("market")
    diff = (mine.drop(columns="market").to_numpy()
            - saved.drop(columns="market").to_numpy())
    worst = np.abs(diff).max()
    if worst > 0.011:
        columns = [c for c, d in zip(mine.columns[1:], np.abs(diff).max(axis=0)) if d > 0.011]
        print(f"NOTE forecast_next_month.csv is out of date: differs by up to "
              f"{worst:.2f} PHP/kg in {columns}. Re-run the forecast script to refresh it.")


def test_roll_forward_one_month_and_score_it():
    clean = rf.load_clean()
    last = rf.last_prices(clean)

    # the log starts with the original July forecast (computed with the current code)
    first = rf.forecast_with_entries(clean)
    log = flog.wide_to_log(first.table, first.forecast_month, made_at="original data")
    assert len(log) == 10 * 6 and log["forecast_month"].nunique() == 1

    # enter July, forecast August
    entry = entry_from(last, 1.03)
    new_clean = rf.append_actuals(clean, entry, "2026-07-15")
    result = rf.forecast_with_entries(new_clean)
    assert result.forecast_month == pd.Timestamp("2026-08-15")
    assert result.typhoon_used is True
    assert np.isfinite(result.table.drop(columns="market").to_numpy()).all()
    assert (result.table["last_price"].to_numpy()
            == pd.Series(entry).reindex(result.table["market"]).to_numpy()).all()

    log = flog.merge_log(log, flog.wide_to_log(result.table, result.forecast_month))
    assert log["forecast_month"].nunique() == 2

    # score July: predicted (made before) vs the entered actual
    actuals = rf.entry_to_actuals(entry, "2026-07-15")
    scored = flog.join_actuals(log, actuals)
    assert scored["date"].nunique() == 1 and len(scored) == 60
    view = acc.compare_models(scored)
    assert "Naive" in set(view["Model"]) and len(view) == 6
    # naive error = |last month price - actual| = 3% for every market
    naive = acc.model_vs_naive(scored, "Naive")
    assert abs(naive["MAPE"] - 100 * 0.03 / 1.03) < 0.05


def test_typhoon_features_switch_off_after_the_storm_table_ends():
    """Storm table covers May 2020 to Oct 2026; forecasting Nov 2026 must still work."""

    clean = rf.load_clean()
    for month in ("2026-07-15", "2026-08-15", "2026-09-15", "2026-10-15"):
        last = rf.last_prices(clean)
        clean = rf.append_actuals(clean, entry_from(last, 1.01), month)
    result = rf.forecast_with_entries(clean)
    assert result.forecast_month == pd.Timestamp("2026-11-15")
    assert result.typhoon_used is False and "switched off" in result.note
    assert np.isfinite(result.table.drop(columns="market").to_numpy()).all()
    assert config.USE_TYPHOON is True  # restored


def test_log_replaces_duplicates():
    month = pd.Timestamp("2026-07-15")
    table = pd.read_csv(rf.FORECAST_CSV)
    a = flog.wide_to_log(table, month, made_at="first")
    b = flog.wide_to_log(table.assign(hybrid=table["hybrid"] + 1), month, made_at="second")
    merged = flog.merge_log(a, b)
    assert len(merged) == 60
    assert (merged[merged["model"] == "Hybrid"]["made_at"] == "second").all()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(tests)} checks passed.")
