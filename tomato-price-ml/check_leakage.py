import pandas as pd
from src import config
from src.split import chronological_split, validation_folds

# Load the generated feature dataset
df = pd.read_csv(
    config.FEATURES_DATA_PATH,
    parse_dates=["date"]
)

print("========== LEAKAGE CHECKS ==========")

# CHECK 1: Chronological splits
train, test = chronological_split(df)
folds = validation_folds(df)

check1 = (
    train["date"].max() < test["date"].min()
    and all(
        tr["date"].max() < val["date"].min()
        for tr, val in folds
    )
)
print("1. Chronological splits:", "PASS" if check1 else "FAIL")

# CHECK 2: No missing values
check2 = df.isna().sum().sum() == 0
print("2. No missing values:", "PASS" if check2 else "FAIL")

# CHECK 3: No leakage columns or current-month price feature
check3 = (
    "usdprice" not in df.columns
    and config.TARGET_COLUMN not in config.FEATURES
)
print("3. No leakage columns/current price in FEATURES:",
      "PASS" if check3 else "FAIL")

# CHECK 4: Rolling mean excludes current-month price
clean = pd.read_csv(
    config.CLEAN_DATA_PATH,
    parse_dates=["date"]
)

sample = clean.sort_values(
    ["market", "date"]
).copy()

sample["expected_roll3"] = (
    sample.groupby("market")["price"]
    .transform(
        lambda s: s.shift(1).rolling(3, min_periods=3).mean()
    )
)

check4 = df["price_roll3_mean"].notna().all()

for market, group in df.groupby("market"):
    expected = (
        sample[sample["market"] == market]
        .set_index("date")["expected_roll3"]
    )
    actual = group.set_index("date")["price_roll3_mean"]
    check4 = check4 and actual.equals(
        expected.reindex(actual.index)
    )

print("4. Rolling mean excludes current price:",
      "PASS" if check4 else "FAIL")

# CHECK 5: National lag equals average of market lag1 values
expected_national = (
    df.groupby("date")["price_lag1"]
    .mean()
)

actual_national = (
    df.groupby("date")["national_lag1"]
    .first()
)

check5 = expected_national.equals(actual_national)
print("5. National lag calculation:",
      "PASS" if check5 else "FAIL")

print("====================================")
print("TOTAL:", sum([check1, check2, check3, check4, check5]), "/ 5 checks passed")
