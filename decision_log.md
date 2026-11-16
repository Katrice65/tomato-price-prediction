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

**Not recorded (TO CONFIRM):** how the 10 regions were chosen from all regions that have a complete market. Write the reason here, or state that the list was fixed by hand. The list is hard-coded in `SELECTED_MARKETS` in `src/config.py`. The 97 / 63 counts come from the WFP Excel file, which is not in the repo because of its size; `python -m src.market_completeness <excel file>` rebuilds `reports/tables/market_completeness.csv` from it so the selection can be checked.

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

**Decision:** Treat seasonality as present and propose `price_lag12` as a candidate feature. The yes/no is decided at the Nov 7 gate using validation results inside the training period only, never the test set (D09). The naive MAE of PHP 12.397/kg is the number all models must beat. The split was not changed because of any test-period result below.

**Seasonality (training rows, 2020-08 to 2025-06, price minus market-year mean):** highest in January (+PHP 18.90/kg), December (+18.48) and November (+17.62), lowest in April (-18.62) and May (-17.53). This replaces the first version, which used all 74 months (see D21). The year x month heatmap (all 74 months) shows average prices also differ across years: the yearly mean is highest in 2024 (PHP 101.76/kg) and lowest in 2021 (PHP 67.50/kg); 2020 and 2026 are partial years.

**Autocorrelation (pooled over 10 markets, lags in months):** lag 1 = 0.747, lag 2 = 0.406, lag 3 = 0.194, lag 6 = 0.099, lag 12 = 0.401. The rise at lag 12 after the dip at lag 6 is consistent with a yearly pattern, though part of it may come from the upward price trend found in EDA B. Per-market values: `c_lag_correlation.csv`.

**Month-to-month change:** 730 valid changes: 355 increases, 353 decreases, 22 unchanged (3.0%). Mean absolute change PHP 14.37/kg, median 9.00, largest 151.87.

**Naive baseline ("price = last month's price, same market"):** test 2025-07 to 2026-06, 120 rows. MAE 12.397, RMSE 18.185, R² 0.520. This is lower than the whole-period mean absolute change of 14.37.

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
## D16 – Phase 4: Final Comparison and Verdict

**Decision:** Report naive, Linear Regression on change (without `year` and `month`), RF standard on price, RF residual on change and the 50/50 hybrid on the same 120 test rows (2025-07 to 2026-06), all with the three typhoon features (D18). State that the gain over naive is small and not shown to be reliable.

**Test results (PHP/kg):**

| Model | MAE | RMSE | R² | MASE | Bias | Markets beating naive (of 10) |
|---|---:|---:|---:|---:|---:|---:|
| Naive (last month) | 12.397 | 18.185 | 0.520 | 0.821 | -0.121 | - |
| Linear Regression on change | 16.592 | 20.113 | 0.412 | 1.099 | +13.290 | 1 |
| RF standard on price | 11.995 | 16.616 | 0.599 | 0.795 | +2.249 | 4 |
| RF residual on change | 13.186 | 17.465 | 0.557 | 0.873 | +6.892 | 4 |
| Hybrid (50/50 naive + Linear Regression) | 11.989 | 16.207 | 0.618 | 0.794 | +6.585 | 7 |

**Validation MAE used for selection (settings fixed on the two folds, test not used):**

| Model | Val 1 | Val 2 | Mean |
|---|---:|---:|---:|
| Naive (last month) | 13.600 | 27.146 | 20.373 |
| Linear Regression on change | 12.923 | 20.462 | 16.693 |
| RF standard on price | 14.067 | 23.831 | 18.949 |
| RF residual on change | 13.554 | 23.618 | 18.586 |
| Hybrid | 11.990 | 22.552 | 17.271 |

**Hybrid rule:** weights fixed at 0.5 / 0.5 before the test results were seen; the partner is the algorithm with the lowest mean validation MAE (Linear Regression, 16.693). Nothing was tuned and the bias was not corrected, because that would use test information.

**Findings:**
- RF standard and the hybrid beat naive on test MAE by about 0.40 and 0.41 PHP/kg (3.2% and 3.3%). RF residual and Linear Regression do not.
- The hybrid is the only model that beats naive in all three periods (Val 1, Val 2, test). It wins in 7 of 10 markets and 8 of 12 months.
- Validation did not predict the test ranking: Linear Regression had the lowest mean validation MAE of the algorithms and the worst test MAE. RF standard lost to naive in Val 1 (14.067 vs 13.600) and was not the validation choice. On validation, Linear Regression alone was ahead of the hybrid in Val 2 and on the mean.
- The hybrid over-forecasts on average (+6.585 PHP/kg, inherited from Linear Regression's +13.290).

**Verdict:** narrowly, and not reliably. A small improvement over naive is possible, especially when blended with naive, but one 120-row test year (12 months of 10 markets that move together) does not prove it. A paired bootstrap over the 12 test months (D19) gives a 95% CI of PHP -2.258 to 3.117/kg for the Hybrid’s improvement over naive, which includes zero.

**Cross-checks:** `python -m src.evaluate` reproduces the notebook's test MAE, RMSE, R² and per-market beats-naive results (run on 11 Nov 2026). The notebook's checks pass, including a leakage check that rebuilds `price_lag1`, `price_lag3` and `price_roll3_mean` from the prices (680 of 710 rows verifiable).

**Caveats:** one test year; per-market results rest on 12 months each; several feature sets were compared on the same two validation folds (D17, D18); the bootstrap (D19) uses only 12 test months; the rolling-origin check (D20) uses three validation folds and does not include the test year.

**Where:** `notebooks/04_results.ipynb`; `src/evaluate.py`; `reports/tables/final_model_comparison.csv`, `final_per_market_comparison.csv`, `results_table.csv`.

---

## D17 – Phase 4: Extra Mean-Reversion Features Tested, Not Adopted

**Decision:** Do not add `dev_roll6` or `vol_roll6` to the feature set. `src/features.py`, `src/config.py` and the saved models are unchanged (at the time of this experiment; typhoon features were adopted afterwards, D18).

**Why tested:** no single algorithm beat the naive baseline on the test year in the run without typhoon features (see D16 in `04_results.ipynb`), so two extra signals for spike reversal were checked: `dev_roll6` (last month's price minus the market's mean of the last 6 months) and `vol_roll6` (standard deviation of the same 6 months). Both use previous months only (shift before rolling), so the current price is never used.

**Disclosure for the report:** the idea of looking for more features followed a test-year result (no algorithm beat naive in the run without typhoon features). Adoption rules used validation only, but the report states this order of events (Limitations; D22).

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

## D18 – Phase 4: Typhoon Features Adopted

**Decision:** `USE_TYPHOON = True` in `src/config.py`. Linear Regression and both Random Forests use three extra features: `storm_lag1`, `storm_lag2`, `storm_roll3`. Each market is mapped to Luzon, Visayas or Mindanao, and the features count storms affecting that island group in the previous one, two and three months (`add_typhoon_features()` in `src/features.py`). Only previous months are used, so the current month is never a feature. The feature table has 710 rows and 21 columns.

**Rule (set before the run, validation only):** adopt typhoon only if the typhoon hybrid has a lower validation MAE than the baseline hybrid in both validation years by more than 0.05 PHP/kg (`hybrid_typhoon.py`).

**Result:**

| Hybrid | Val 1 | Val 2 | Mean val |
|---|---:|---:|---:|
| Baseline (no typhoon) | 12.225 | 23.056 | 17.640 |
| With typhoon | 11.990 | 22.552 | 17.271 |
| Change | -0.235 | -0.504 | -0.369 |

Both years pass the 0.05 threshold, so typhoon is adopted. The baseline hybrid reproduced the earlier numbers exactly (Val 1 12.225, Val 2 23.056, test 12.036), so the comparison is like for like.

**Honest reading:** on validation the gain comes mostly from Linear Regression (mean 17.889 → 16.693); the Random Forests show no meaningful change. On test the picture is mixed: Linear Regression got worse (15.652 → 16.592) while RF standard (13.644 → 11.995), RF residual (14.092 → 13.186) and the hybrid (12.036 → 11.989) improved. Validation did not predict these test changes, so they are not evidence of a typhoon effect. The without-typhoon test numbers are for comparison only and were not used to decide.

**Source:** storm file `data/raw/ibtracs_philippines_unique_storms_2020_2026.csv`. The citation and who prepared it still need to be confirmed and written in the README (a placeholder is in `README.md`). The paper cites IBTrACS [2], [3]; keep that only after the source is confirmed.

**Where:** `src/config.py`, `src/features.py`, `hybrid_typhoon.py`, `reports/tables/hybrid_typhoon_comparison.csv`, `hybrid_typhoon_models_alone.csv`.

---

## D19 – Phase 4: Bootstrap Check of Hybrid vs. Naive

**Decision:** Report a paired bootstrap as a supplementary uncertainty check on the Hybrid's test improvement over the Naive baseline. Do not treat the observed improvement as conclusive evidence of superiority.

**Method:** Paired bootstrap, 10,000 repetitions, random seed 42, resampling the 12 monthly test periods (2025-07 to 2026-06) rather than individual rows, because the 10 markets move together within a month. For each month, improvement = Naive MAE minus Hybrid MAE; positive means the Hybrid is better.

**Result:**
- Mean monthly MAE improvement: PHP 0.408/kg (equals the test MAE difference in D16, 12.397 - 11.989).
- 95% bootstrap confidence interval: PHP -2.258 to 3.117/kg.
- Share of bootstrap samples with a positive improvement: 61.8% (this is not a p-value).

**Interpretation:** The Hybrid beats naive in 8 of 12 months (D16), so the direction is positive, but the 95% interval includes zero. The data do not show that the improvement is consistent across months. Treat the result cautiously because it rests on only 12 test months.

**Where:** `notebooks/04_results.ipynb`, section "Bootstrap Check: Hybrid vs. Naive".

---

## D20 – Phase 4: Rolling-Origin Evaluation

**Decision:** Report a rolling-origin comparison as a stability check on the final comparison (D16). Use it descriptively; it does not change the model choice.

**Method:** Three expanding-window folds, each 120 rows (12 months x 10 markets), with the same fixed settings as `04_results.ipynb` (typhoon features, D18) and no retuning. The hybrid partner is Linear Regression on change in every fold, as selected in D16.

| Fold | Validation period | Training rows | Naive MAE | Hybrid MAE | Naive minus Hybrid |
|---|---|---:|---:|---:|---:|
| 1 | 2022-07 to 2023-06 | 230 | 10.185 | 9.019 | +1.166 |
| 2 | 2023-07 to 2024-06 | 350 | 13.600 | 11.990 | +1.610 |
| 3 | 2024-07 to 2025-06 | 470 | 27.146 | 22.552 | +4.594 |

**Average MAE across folds (PHP/kg):** Linear Regression 14.358, Hybrid 14.520, RF residual 15.498, RF standard 15.772, Naive 16.977.

**Findings:**
- The Hybrid beats naive in all 3 folds. RF standard loses to naive in Fold 2 (14.067 vs 13.600); RF residual beats it there only by 0.046.
- The advantage grows with volatility: the naive MAE rises from 10.2 to 13.6 to 27.1, and the Hybrid's gain rises from 1.2 to 1.6 to 4.6. Models still win slightly in the calmest fold, so the data support "small gains in calm periods, larger gains in volatile ones", not "models lose in calm periods".
- Linear Regression has the lowest average MAE (14.358, Hybrid 14.520), but it is the worst model on the test year (D16), so it is not used alone.

**Caveats:** Folds 2 and 3 are the same periods as Val 1 and Val 2 in D16, and the settings and hybrid partner were chosen on them, so only Fold 1 is new. Three folds are too few for a significance claim. The test year (D16) is not one of the folds.

**Where:** `notebooks/04_results.ipynb` (rolling-origin section).

---


## D21 – Seasonality Corrected to Training Rows

**Decision:** Seasonality (`c_seasonality.csv`, Fig. 2) is measured on the training rows only, 2020-08 to 2025-06, so the test year does not inform the calendar features.

**What was wrong:** the first version was computed on all 74 months (including the test year) but was labelled "training period" in D10, in the notebook and in the report draft. Cell 3 of `01_eda_C` now filters to training rows before computing the market-year means. The year x month heatmap still uses all 74 months and is descriptive only.

**Corrected values (PHP/kg):**

| Month | Old (all 74 months) | New (training rows) |
|---|---|---|
| January | +21.28 | +18.90 |
| February | -0.61 | -1.43 |
| March | -14.22 | -14.92 |
| April | -16.80 | -18.62 |
| May | -16.47 | -17.53 |
| June | -14.32 | -13.79 |
| July | -4.20 | +2.40 |
| August | +2.30 | +3.97 |
| September | +3.43 | +1.67 |
| October | +6.90 | +3.73 |
| November | +17.87 | +17.62 |
| December | +19.96 | +18.48 |

**Effect:** descriptive EDA only. No model, split, feature or test result changed. The pattern is the same (high in November to January, low in March to June), so adding month features (D10, D15) is still justified. January and December are nearly tied, so the report does not rank them. The first and last years are partial in the training rows (2020-08 to 2020-12 and 2025-01 to 2025-06), so their market-year means cover fewer months. The lag-12 autocorrelation and the other EDA statistics use all 74 months, and the report labels them so.

**Where:** `notebooks/01_eda_C_time_patterns_and_baseline.ipynb` (cells 2, 3, 4, 6, 23, 25), `reports/tables/c_seasonality.csv`, `reports/figures/c_seasonality.png`.

---

## D22 – Terminology and Validation Comparisons (for the Report)

**Decision:** The report compares five forecasts: the naive baseline (learns nothing), two learning algorithms (Linear Regression, and Random Forest in two variants, standard and residual), and a hybrid. The hybrid is a forecast combination, 0.5 x naive + 0.5 x LR (Eq. 3), not a separate algorithm. "Algorithm" means LR or RF; "model" or "forecast" can cover all five.

**Comparisons made on the same two validation folds (state this in the report):** (1) calendar features with and without year and month (LR); (2) typhoon features on and off (D18); (3) extra mean-reversion features on and off (D17); (4) a grid of four settings (max_depth 3 or 5 and min_samples_leaf 5 or 10) for each of the two Random Forest variants. Because the same two folds are reused, small validation differences are indicative only.

**Order of events to disclose:** the typhoon and mean-reversion experiments followed a run without typhoon features in which no algorithm beat naive on the test year (D16, D17). Adoption used a validation-only rule (D18), and the without-typhoon test numbers were not used to decide. The report's Limitations section states this.

---

## D23 – Next-Month Forecast Uses the Paper's Settings

**Decision:** `src/predict_next_month.py` no longer re-tunes the Random Forests with `TimeSeriesSplit`. It reads the settings chosen on the two validation folds from `reports/tables/training_metadata.csv` (RF standard depth 5, leaf 5; RF residual depth 3, leaf 5), so the forecast uses the same settings as the report.

**Effect:** `reports/tables/forecast_next_month.csv` was regenerated. The naive, Linear Regression and hybrid columns are unchanged. RF standard changed by up to 4.92 PHP/kg and RF residual by up to 1.31 PHP/kg in single markets. Test-year results are not affected.

**Legacy:** `N_SPLITS` in `src/config.py` and `models.tune()` (GridSearchCV with TimeSeriesSplit) are kept but are not used for any reported result. README.md and SKILL.md now describe the two-fold validation.

**Where:** `src/predict_next_month.py`, `src/config.py`, `src/models.py`, `README.md`, `skill/tomato-price-ml/SKILL.md`. New file: `src/market_completeness.py` (see D02).

---

## D24 – Lag and Cross-Market Features Are Exactly Collinear

**Finding:** the 8 lag and cross-market columns (`price_lag1`, `price_lag2`, `price_lag3`, `price_roll3_mean`, `dev_roll3`, `momentum`, `national_lag1`, `gap_national`) span only 4 independent directions (rank 4 of 8, checked on the standardized training rows). The identities are exact:
- `price_roll3_mean` = mean of `price_lag1`, `price_lag2`, `price_lag3`
- `dev_roll3` = `price_lag1` - `price_roll3_mean`
- `momentum` = `price_lag1` - `price_lag2`
- `gap_national` = `price_lag1` - `national_lag1`

**Decision:** keep the feature set as it is (fixed in D13 to D15). The models still fit and predict. Individual Linear Regression coefficients are NOT interpreted in the report. This is separate from the year / month / `t_index` collinearity in D15, which was handled by dropping year and month for LR.

**Effect:** none on any result table. The Random Forests are not harmed by correlated inputs, but their importance is shared among related features, so the report reads importances by group (own history, calendar, typhoon, cross-market, market), not feature by feature.

**Where it is stated in the report:** Section III.B (Features) and the Discussion (V).

---

## Status of Phase 1

Cleaning and validation are complete: `data/interim/tomato_clean.csv` has 740 rows and 7 columns. SKILL.md section 2 and README.md are updated to match. Open: phases.md / team plan PDF (raw file name, `market_id`, cleaning wording) and confirm everyone can run `python -m src.data_loader`.

## Status of Phase 2, EDA A

`01_eda_A_data_check_and_trends.ipynb` is complete: 15 of 15 health checks pass, 6 figures in `reports/figures/` and 5 tables in `reports/tables/`. All-market mean rose from PHP 53.71 (May 2020) to 83.01 (Jun 2026), +54.5%, with a minimum of 46.25 (Apr 2021) and a maximum of 160.86 (Jan 2025).

## Status of Phase 2, EDA B

`01_eda_B_regional_differences.ipynb` is complete: 15 of 15 checks pass, 4 figures in `reports/figures/` and 5 tables in `reports/tables/`. Decisions D11 and D12 logged. Awaiting review by Member C (review policy). The D10 placeholder for the high and low years is filled (2024 highest, 2021 lowest), and the seasonality table was corrected to training rows (D21).

## Status of Phase 3, Member B

`add_region_features()` and `add_national_features()` are in `src/features.py` and passed tests on a synthetic 10 x 74 table (national_lag1 matches an independent rebuild, gaps sum to 0 per month, changing a current price does not change its row, 710 rows remain after dropping NaN). `02_features.ipynb` Part 2 is written but has not been run on the real clean file yet. D13 and D14 logged. The `config.py` feature-list update is done by Member A (D15).

## Status of Phase 3, Member A

`add_time_features()` and `check_t_index_redundancy()` are in `src/features.py` and checked on the real clean file (740 rows, `t_index` 0 to 73, R² = 1.0). `src/config.py` feature lists updated (D15). `02_features.ipynb` Part 1 is written. D15 logged. Open: run the notebook top to bottom on the real file, then commit and push.

## Status of Phase 4

Typhoon features adopted by the validation rule (D18); final comparison and verdict in D16; extra mean-reversion features tested and not adopted (D17); bootstrap check of Hybrid vs. Naive added (D19); rolling-origin evaluation completed (D20). `04_results.ipynb` runs with all checks passing, including the bootstrap and rolling-origin evaluations, and `python -m src.evaluate` reproduces its test numbers. Open: confirm the D17 numbers on a team machine; name the source of the storm file in the README; state in the report how many comparisons were made on the two validation folds (listed in D22); the lag collinearity is recorded in D24; confirm how the 10 regions were chosen (D02) and run `src/market_completeness.py` where the Excel file is; the other `03_modeling_*` notebooks still show the run without typhoon features unless re-run.

## Status of Phase 5 (Reviewing and Replacing old data)

 check_rf_importance.py is currently in src/. It works with python -m src.check_rf_importance. Unblock-File on .venv resolved the Application Control block on the author’s laptop