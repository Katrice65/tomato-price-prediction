# Decision Log – Tomato Price Prediction

Numbers re-checked on 3 Nov 2026 with `python -m src.data_loader` on the real raw file (all 20 validation checks passed).

## D01 – Raw Data Read-Only

**Decision:** The raw file is never edited or overwritten.

**Raw file:** `data/raw/tomato_retail_price_2020_2026.csv` (set in `RAW_DATA_PATH`, `src/config.py`).

**Verified:** 740 rows, 14 columns in the raw file (7 in the clean file, D03); 10 markets x 74 months (May 15, 2020 – Jun 15, 2026); target `price` (PHP/kg, retail). Source: [WFP Food Prices for Philippines (HDX)](https://data.humdata.org/dataset/wfp-food-prices-for-philippines).

**Preparation:** Taken from the original WFP Excel file `tomato_retail_prices_2020-05_2026-06_.xlsx` (5,697 rows, 21 columns, 97 markets) by selecting 10 markets (D02) and removing 7 columns (D03). The Excel file stays as the source of truth. This replaces an earlier 740-row CSV with no continuous series per market.

**Output:** `data/interim/tomato_clean.csv`

---

## D02 – Market Selection

**Decision:** 10 markets, one per region, each with a price in all 74 months.

**Reason:** Lags, the naive baseline and chronological splits need a continuous series per market. 63 of 97 markets are complete and every region has at least one.

**Rule:** 4 Luzon, 3 Visayas, 3 Mindanao regions; in each, the complete market whose average price is closest to the region's median.

| Region | Market |
|---|---|
| National Capital region | Metro Manila |
| Region I | Ilocos Norte |
| Region IV-A | Batangas |
| Region V | Masbate |
| Region VI | Iloilo |
| Region VII | Cebu |
| Region VIII | Eastern Samar |
| Autonomous region in Muslim Mindanao | Basilan |
| Region X | Lanao del Norte |
| Region XI | Davao del Sur |

**Where:** `SELECTED_MARKETS` in `src/config.py`; `select_markets()` in `src/data_loader.py` stops with an error if a market is missing or lacks 74 months.

**Limitation:** 10 of 63 complete markets, so results describe these markets, not the whole Philippines.

---

## D03 – Columns Kept (same 7 as coconut_clean.csv)

**Decision:** `tomato_clean.csv` keeps exactly the columns of `coconut_clean.csv`, in the same order and dtypes:

`date, admin1, admin2, market, latitude, longitude, price`

**Removed in `clean()` (raw file has 14 columns, clean file 7):**

| Removed column | Reason |
|---|---|
| market_id | Repeats `market` (D05) |
| priceflag | Only differs for 10 Metro Manila rows; partial copy of `market` (D07) |
| year, month, quarter | `features.py` builds calendar features from `date` (Phase 3) |
| lag_1m, lag_2m | Lags are built in `features.py` per market (Phase 3); no second copy |

Already removed when the raw CSV was prepared from the Excel file: `usdprice` (price / exchange rate, target leakage) and six constant columns (category, commodity, commodity_id, unit, pricetype, currency). `clean()` also drops any `Unnamed:` column and never allows `usdprice`.

**Where:** `KEEP_COLUMNS` in `src/config.py`; `clean()` in `src/data_loader.py` selects those columns and errors if one is missing.

**Other cleaning:** `date` to datetime, `price` to numeric, sort by market and date, reset index. No rows dropped (740 -> 740).

**Effect:** the clean file has no missing values at all (the raw lag columns had 10 and 20).

---

## D04 – Data Validation

**Decision:** Validation is code. `validate()` runs after cleaning and stops before saving if any check fails.

| Check | Result |
|---|---:|
| Rows / columns | 740 / 7 |
| Markets x months, gaps | 10 x 74, 0 gaps |
| First / last date | 2020-05-15 / 2026-06-15 |
| Duplicate rows | 0 |
| Price range | PHP 18.75 – 213.45 |
| Zero/negative or missing price | 0 / 0 |
| Missing values in any column | 0 |
| Unchanged month-to-month prices | 22 of 730 (3.0 %), first look only; see EDA B |

Also checked: columns equal `KEEP_COLUMNS`, no `usdprice`, `admin1`/`admin2` 1:1 with `market`, 10 unique lat/lon pairs. The lag and `market_id` checks done on the 14-column file passed before those columns were removed.

---

## D05 – One Encoding of Region

**Decision:** Use only `market` as the region feature.

**Reason:** `admin1`, `admin2` and `market` describe the same 10 places (`market_id` was removed, D03); using them together causes perfect multicollinearity. Latitude/longitude also identify each market exactly, so use them only where market one-hot is not used (Phase 3). With one market per region, "regional" differences are market differences.

---

## D06 – One Commodity Only

**Decision:** The report states that commodity and category are constants (tomato, retail, PHP, KG). The real predictors are region, location and time.

**Reason:** One commodity in the file, so no variation is invented.

---

## D07 – High Prices Kept

**Decision:** Keep high prices; check them in EDA A before any removal.

**Verified:** Highest values are Metro Manila 213.45 (Dec 2024), Ilocos Norte 183.75 (Jan 2025), Masbate 178.75 (Aug and Dec 2024). In the raw file `priceflag` was 730 `actual` and 10 `actual,aggregate` (averaged), all Metro Manila. The column is not in the clean file (D03), so the averaged rows can no longer be identified there.

**EDA A result:** All six top prices fall between Aug 2024 and Jan 2025. In each case the other nine markets were also 34% to 59% above their own +/- 3 month level, so these are part of a market-wide spike, not entry errors. Ilocos Norte Jan 2025 is the most market-specific (+160% against its own neighbours, +50% for the others, from a low base of 70.6). All are kept. Where: `notebooks/01_eda_A_data_check_and_trends.ipynb` (Part 6), `reports/tables/a_top_price_check.csv`.

---

## D08 – Shared Configuration

**Decision:** Paths, column names, the market list and constants live in one `src/config.py`; other files import from it. The tomato config and the coconut-style config were merged into this one file.

**Contents:** tomato paths and `KEEP_COLUMNS` (D03); `SELECTED_MARKETS`, `EXPECTED_*`, `FIRST_MONTH`, `LAST_MONTH` (D02, D04); `TEST_START`, `TEST_END`, `TRAIN_END` (D09); `BASE_MONTH = 2020-05` and the feature lists for Phase 3. Expected sizes are derived from the market and month counts, so they cannot drift: 740 clean rows, 710 feature rows (first 3 months per market dropped for `price_lag3`), 590 train, 120 test.

**Aliases:** the short names from the team plan (`RAW_FILE`, `INTERIM_FILE`, `PROCESSED_FILE`, `TARGET`) and the older coconut-style names (`RAW`, `INTERIM`, `KEEP_COLS`, `FIG_DIR`, ...) point to the same values, so existing files import without edits.

**Check:** `features.py`, `lr_model.py`, `rf_model.py` and `evaluate.py` import without errors against this config. Their own coconut leftovers (paths, hard-coded dates) are fixed in Phase 3 and 4, not here.

---

## D09 – Split Date Provisional

**Decision:** `TEST_START = "2025-07-01"` (test 2025-07 to 2026-06) is a placeholder. The final split and `price_lag12` are decided at the Nov 7 gate after EDA C, and never changed after seeing test results.

---

## D10 – EDA C: Time Patterns and Naive Baseline

**Decision:** Treat seasonality as present and propose `price_lag12` as a candidate feature. The yes/no is decided at the Nov 7 gate using validation results inside the training period only, never the test set (D09). The naive MAE of PHP 12.398/kg is the number all models must beat. The split was not changed because of any test-period result below.

**Seasonality (training period, price minus market-year mean):** highest in January (+PHP 21.28/kg) and December (+19.96), lowest in April (-16.80). The year x month heatmap shows average prices also differ across years ([name the high/low years from the heatmap]).

**Autocorrelation (pooled over 10 markets, lags in months):** lag 1 = 0.747, lag 2 = 0.406, lag 3 = 0.194, lag 6 = 0.099, lag 12 = 0.401. The rise at lag 12 after the dip at lag 6 is consistent with a yearly pattern, though part of it may come from the upward price trend found in EDA B. Per-market values: `c_lag_correlation.csv`.

**Month-to-month change:** 730 valid changes: 355 increases, 353 decreases, 22 unchanged (3.0%). Mean absolute change PHP 14.37/kg, median 9.00, largest 151.87.

**Naive baseline ("price = last month's price, same market"):** test 2025-07 to 2026-06, 120 rows. MAE 12.398, RMSE 18.185, R² 0.520. This is lower than the whole-period mean absolute change of 14.37.

**Range check:** no test row exceeds its market's training maximum; all 10 test maxima are below their training maxima. The Dec 2024 – Jan 2025 spikes (D07) raised the training maxima.

**Feature proposal:**
- Add month features (form decided in Phase 3) because of the Dec–Jan / April pattern.
- Test `price_lag12` as a candidate. Cost: first 12 months per market lost, training rows 590 -> 500 (test stays 120).
- Redundancy plan: month features and `price_lag12` overlap in seasonal information. Compare (a) month only, (b) lag12 only, (c) both, on validation, and keep the simplest set that is not worse.
- Retain `price_lag12` only if it lowers validation error and the team approves at the Nov 7 gate.

**Files:** `notebooks/01_eda_C_time_patterns_and_baseline.ipynb`; figures c_seasonality.png, c_year_month_heatmap.png, c_lag_correlation.png, c_change_distribution.png in `reports/figures/`; tables c_seasonality.csv, c_lag_correlation.csv, c_monthly_changes.csv, c_change_summary.csv, c_naive_baseline.csv, c_range_check.csv in `reports/tables/`.

**Status:** EDA C complete. Final split dates and `price_lag12` decision pending the Nov 7 gate.

---

## D11 – EDA B: Tomato Prices Are Not Step-Like

**Decision:** Treat tomato prices as changing every month. Do not copy the coconut "step-like prices" conclusion (SKILL.md section 5).

**Verified (EDA B, Part 3):** 22 of 730 month-to-month changes (3.0%) are exactly zero. Cebu, Ilocos Norte, Iloilo and Metro Manila never repeat a price; Basilan repeats most (11 months, 15.1%, median change PHP 3.12/kg). Median absolute change PHP 9.00/kg, mean 14.37. For six of ten markets the largest one-month move is a drop in Feb 2025 (Ilocos Norte -151.87).

**Where:** `notebooks/01_eda_B_regional_differences.ipynb` (Part 3), `reports/tables/b_step_behaviour.csv`, `reports/figures/b_step_behaviour.png`.

---

## D12 – EDA B: Market Is the Region Feature; Lat/Lon Not Used With It

**Decision:** `market` (one-hot) is the region feature. Latitude and longitude are not used together with it (supports D05).

**Reason:** Market medians run from PHP 51.26 (Ilocos Norte) to 96.76 (Basilan), a gap of about 45.5; CV from 0.19 (Basilan) to 0.57 (Ilocos Norte). So market identity carries information. Location does not explain the level: Spearman -0.01 (latitude) and -0.21 (longitude) against mean price, n = 10, so "no evidence", not "proven no effect". Lat/lon identify each market exactly, so they only repeat it.

**Also measured (no decision, for Phase 3 and the report):** rank stability between consecutive years averages 0.65 (0.39 to 0.89; 2020 and 2026 are partial years); trend is positive in all 10 markets, mean +PHP 6.33/kg per year, 9 of 10 significant at 5% (Ilocos Norte +2.54, p = 0.29). The p-values are optimistic because prices are autocorrelated (lag 1 = 0.747, D10).

**Where:** `notebooks/01_eda_B_regional_differences.ipynb` (Parts 1, 4, 5, 6), `reports/tables/b_market_summary.csv`, `b_rank_by_year.csv`, `b_rank_spearman.csv`, `b_trend_per_market.csv`, `reports/figures/b_boxplot_by_market.png`, `b_location_vs_price.png`, `b_trend_per_market.png`.

---

## D13 – Phase 3: Region Encoding (Member B)

**Decision:** `add_region_features()` drops `admin1` and `admin2` and keeps `market`, `latitude`, `longitude`. `market` is one-hot encoded inside the model Pipeline (training rows only). Latitude/longitude are not used in any model that has the market one-hot.

**Reason:** `admin1`, `admin2` and `market` are 1:1 (D05); coordinates give one unique pair per market (10 pairs, D04), so they repeat the market. EDA B found no relation between location and price level (D12). The function stops with an error if a market has more than one lat/lon pair.

**Where:** `add_region_features()` in `src/features.py`; `notebooks/02_features.ipynb` Part 2.

---

## D14 – Phase 3: National Features (Member B)

**Decision:** `add_national_features()` adds `national_lag1` (mean over markets of `price_lag1` in the same month) and `gap_national` (`price_lag1` minus `national_lag1`). It needs `price_lag1`, so `build_features()` calls `add_lag_features()` first.

**Reason:** the 10 markets move together (the Aug 2024 - Feb 2025 spike, EDA A and D07) and differ in level by up to about PHP 45.5/kg (EDA B), so last month's national average and a market's distance from it are usable signals. Only previous-month prices are used, so the current price is never a feature.

**Note:** `gap_national = price_lag1 - national_lag1`, so the three are collinear. Linear Regression should not use all three together; compare feature sets in Phase 4 and log the choice.

**Where:** `add_national_features()` in `src/features.py`; leakage checks in `notebooks/02_features.ipynb` Part 2c.

---

## D15 – Phase 3: Time Features and t_index Redundancy (Member A)

**Decision:** `add_time_features()` builds `year`, `month`, `month_sin`, `month_cos` and `t_index` from `date` only. `t_index` = months since `BASE_MONTH` (2020-05): 0 for 2020-05, 73 for 2026-06 on the clean file (3 to 73 in the final feature file after the first 3 months per market are dropped).

**Verified (real clean file, 740 rows):** `t_index = 12*(year-2020) + (month-5)` holds exactly (`identity_holds = True`). Regression `t_index ~ year + month` gives R² = 1.0, coefficient for year 12, for month 1, intercept -24245 (printed values differ only by floating-point noise, about 1e-12).

**Why it matters:** `year`, `month` and `t_index` are perfectly collinear, so Linear Regression coefficients on all three are unreliable. Random Forest is not hurt.

**Feature sets for Phase 4 (compared on validation data inside the training period only, never on test, D09):**
- Set A: `year`, `month`, `month_sin`, `month_cos`, `t_index` (`TIME_FEATURES_A`)
- Set B: `month_sin`, `month_cos`, `t_index`, no `year` / `month` (`TIME_FEATURES_B`)

Keep the simplest set that is not worse. This is decided together with the month vs `price_lag12` comparison (D10). No winner is chosen here; Set A is only the provisional default in `NUMERIC_FEATURES`.

**Config update (handoff from Member B):** `src/config.py` feature lists updated to the Phase 3 plan. `latitude` and `longitude` are removed from `NUMERIC_FEATURES` (they repeat the market one-hot, D13); `price_lag2`, `dev_roll3`, `momentum`, `national_lag1` and `gap_national` are added. `OUTPUT_COLUMNS` now has 18 columns and still keeps latitude/longitude in the table for models without the market one-hot. New lists: `TIME_FEATURES_A`, `TIME_FEATURES_B`, `LAG_FEATURES`, `NATIONAL_FEATURES`.

**Where:** `add_time_features()` and `check_t_index_redundancy()` in `src/features.py`; `TIME_FEATURES_*` and the feature lists in `src/config.py`; `notebooks/02_features.ipynb` Part 1.

---

## D17 – Phase 4: Extra Mean-Reversion Features Tested, Not Adopted

**Decision:** Do not add `dev_roll6` or `vol_roll6` to the feature set. `src/features.py`, `src/config.py` and the saved models are unchanged.

**Why tested:** no single algorithm beat the naive baseline on the test year (see the proposed D16 in `04_results.ipynb`), so two extra signals for spike reversal were checked: `dev_roll6` (last month's price minus the market's mean of the last 6 months) and `vol_roll6` (standard deviation of the same 6 months). Both use previous months only (shift before rolling), so the current price is never used.

**Duplicates found:** three other candidates were identical to features that already exist (maximum absolute difference 0.0): `price_diff1` = `momentum`, `nat_lag1` = `national_lag1`, `gap_nat` = `gap_national`. They were not tested again. `dev_roll6` is correlated 0.80 with the existing `dev_roll3`.

**Method:** the two expanding-window validation folds from `04_results.ipynb` (Val 1 = 2023-07 to 2024-06, Val 2 = 2024-07 to 2025-06). The test year was not used. Settings as in `04_results.ipynb`: Linear Regression on change without `year` and `month`, RF standard `max_depth=5, min_samples_leaf=5`, RF residual `max_depth=3, min_samples_leaf=5`, 300 trees, `random_state=42`. Rows with a missing new value were removed for both feature sets, so training rows fall from 590 to 560 (fit parts 320 and 440 rows instead of 350 and 470). With all rows kept, the script reproduces the `04_results.ipynb` validation numbers (naive 13.600 / 27.146, Linear Regression mean 17.889, RF residual Val 1 13.545).

**Result (validation MAE, PHP/kg):**

| Model | Features | Val 1 | Val 2 | Mean |
|---|---|---:|---:|---:|
| Naive (last month) | - | 13.600 | 27.146 | 20.373 |
| Linear Regression on change | base | 14.571 | 22.274 | 18.423 |
| Linear Regression on change | base + new | 16.869 | 23.105 | 19.987 |
| RF standard on price | base | 14.065 | 23.834 | 18.949 |
| RF standard on price | base + new | 14.001 | 24.839 | 19.420 |
| RF residual on change | base | 13.512 | 23.564 | 18.538 |
| RF residual on change | base + new | 13.240 | 23.466 | 18.353 |

Linear Regression got worse (+1.56 on the mean), RF standard got worse (+0.47), and RF residual improved by 0.19. That is a gain for one model out of three, from one validation period, with fewer training rows, so it is not treated as a real improvement. The features are not added. The report should say that additional mean-reversion and volatility features were tested and gave no consistent gain.

**Note on how this was run:** the comparison was run in a separate Python environment on the project's `tomato_clean.csv` and `tomato_features.csv`, because the author's laptop blocks pandas and scikit-learn (Windows Application Control). It should be re-run on a team machine to confirm the numbers before they are quoted in the final report.

**Where:** `reports/tables/meanrev_validation_compare.csv`. Experiment code (not used by any model): `src/meanrev_features.py`, `src/compare_meanrev.py`.

---

## Status of Phase 1

Cleaning and validation are complete: `data/interim/tomato_clean.csv` has 740 rows and 7 columns. SKILL.md section 2 and README.md are updated to match. Open: phases.md / team plan PDF (raw file name, `market_id`, cleaning wording) and confirm everyone can run `python -m src.data_loader`.

## Status of Phase 2, EDA A

`01_eda_A_data_check_and_trends.ipynb` is complete: 15 of 15 health checks pass, 6 figures in `reports/figures/` and 5 tables in `reports/tables/`. All-market mean rose from PHP 53.71 (May 2020) to 83.01 (Jun 2026), +54.5%, with a minimum of 46.25 (Apr 2021) and a maximum of 160.86 (Jan 2025).

## Status of Phase 2, EDA B

`01_eda_B_regional_differences.ipynb` is complete: 15 of 15 checks pass, 4 figures in `reports/figures/` and 5 tables in `reports/tables/`. Decisions D11 and D12 logged. Awaiting review by Member C (review policy). Open: the "[name the high/low years from the heatmap]" placeholder in D10 (EDA C) is still unfilled.

## Status of Phase 3, Member B

`add_region_features()` and `add_national_features()` are in `src/features.py` and passed tests on a synthetic 10 x 74 table (national_lag1 matches an independent rebuild, gaps sum to 0 per month, changing a current price does not change its row, 710 rows remain after dropping NaN). `02_features.ipynb` Part 2 is written but has not been run on the real clean file yet. D13 and D14 logged. The `config.py` feature-list update is done by Member A (D15).

## Status of Phase 3, Member A

`add_time_features()` and `check_t_index_redundancy()` are in `src/features.py` and checked on the real clean file (740 rows, `t_index` 0 to 73, R² = 1.0). `src/config.py` feature lists updated (D15). `02_features.ipynb` Part 1 is written. D15 logged. Open: run the notebook top to bottom on the real file, then commit and push.

## Status of Phase 4, extra-feature experiment

Extra mean-reversion features (`dev_roll6`, `vol_roll6`) tested on the validation folds and not adopted (D17). Feature set and saved models unchanged. Open: D16 (final comparison and verdict, proposed in `04_results.ipynb`) is not in this log yet; Member A or C should paste it in. Confirm the D17 numbers on a team machine.