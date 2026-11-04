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
## D10 – Partial Years Compared Like-for-Like

**Decision:** 2020 (8 mo., May to Dec) and 2026 (6 mo., Jan to Jun) are labelled as partial and are not compared directly with full years. Comparisons use the same calendar months: Jan to Jun (2021 to 2026), Jul to Dec (2020 to 2025) and May to Jun (2020 to 2026).

**Reason:** Jul to Dec is higher than Jan to Jun in all five complete years (2021 to 2025), so a mean that lacks Jan to Apr or Jul to Dec is biased by the calendar alone.

**Where:** `notebooks/01_eda_A_data_check_and_trends.ipynb` (Part 3), `reports/tables/a_yearly_mean.csv`, `reports/figures/a_yearly_mean.png`.

---

## D11 – Jump and Crash Definition

**Decision:** A jump or crash is a month-on-month % change in the all-market mean beyond +/- 2 standard deviations of all such changes (threshold +/- 35.2%). Result: 3 jumps (Nov 2020, Jul 2024, Nov 2024) and 1 crash (Feb 2025).

**Reason:** A simple, repeatable rule based on the data's own volatility (SD of monthly change = 17.6%). The 2 SD cut-off is a team choice and is set in Part 6 of the notebook. Member C's per-market jump counts should state whether they use the same rule.

**Where:** `notebooks/01_eda_A_data_check_and_trends.ipynb` (Part 6), `reports/tables/a_trend_summary.csv`.

---

## D12 – Seasonality Passed to EDA C

**Decision:** No seasonal feature or `price_lag12` is added on EDA A evidence alone. Member C tests seasonality per market before the Nov 7 gate (see D09).

**Reason:** Jul to Dec was above Jan to Jun in 5 of 5 complete years, but this uses only the all-market mean and 5 years.

**Where:** `notebooks/01_eda_A_data_check_and_trends.ipynb` (Part 3); carried to `01_eda_C_*.ipynb`.

## Status of Phase 1

Cleaning and validation are complete: `data/interim/tomato_clean.csv` has 740 rows and 7 columns. SKILL.md section 2 and README.md are updated to match. Open: phases.md / team plan PDF (raw file name, `market_id`, cleaning wording) and confirm everyone can run `python -m src.data_loader`.

## Status of Phase 2, EDA A

`01_eda_A_data_check_and_trends.ipynb` is complete: 15 of 15 health checks pass, 6 figures in `reports/figures/` and 5 tables in `reports/tables/`. All-market mean rose from PHP 53.71 (May 2020) to 83.01 (Jun 2026), +54.5%, with a minimum of 46.25 (Apr 2021) and a maximum of 160.86 (Jan 2025).