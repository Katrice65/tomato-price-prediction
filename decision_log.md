# Decision Log – Tomato Price Prediction

## D01 – Raw Data Read-Only

**Decision:** Preserve the original WFP tomato dataset without modifying its contents.

**Raw File:** `data/raw/tomato_retail_prices_2020_2026 - Sheet1.csv`

**Verified Details:**
- Original rows: 740
- Original columns: 21
- Date coverage: May 15, 2020 – June 15, 2026
- Target variable: `price`
- Currency: PHP
- Commodity: Tomatoes
- Original file remains unchanged.

**Data Source:** WFP Food Prices for Philippines (HDX)  
https://data.humdata.org/dataset/wfp-food-prices-for-philippines

**Reason:** The raw dataset must be preserved as the original source of information. All cleaning operations are performed on a separate copy. The raw CSV is read-only and must never be overwritten.

**Output:** `data/interim/tomato_clean.csv`

---

## D02 – Dropped Columns

**Decision:** Remove unnecessary and constant columns during data cleaning.

**Original Columns:** 21  
**Removed Columns:** 7  
**Remaining Columns:** 14

| Removed Column | Reason |
|---|---|
| usdprice | Unnecessary duplicate price representation; excluded based on project instructions |
| category | Constant value |
| commodity | Constant value |
| commodity_id | Constant value |
| unit | Constant value |
| pricetype | Constant value |
| currency | Constant value |

**Additional Cleaning Operations:**
- Converted `date` into datetime format.
- Sorted records by market and date.
- Reset the dataframe index.
- Preserved all 740 rows.
- Removed no duplicate rows because none were detected.
- Retained missing values in `lag_1m` (13) and `lag_2m` (26).

**Reason:** Remove unnecessary information and constant columns while preserving useful records and features.

**Output:** `data/interim/tomato_clean.csv`

---

## D03 – Data Validation Results

**Decision:** Verify the cleaned dataset to ensure that the cleaning process preserved the records and maintained valid price values.

**Verified Results:**

| Validation | Result |
|---|---:|
| Cleaned rows | 740 |
| Cleaned columns | 14 |
| Duplicate rows | 0 |
| Unique markets | 91 |
| Minimum price | PHP 17.79 |
| Maximum price | PHP 262.88 |
| Invalid prices (zero or negative) | 0 |
| Missing values in lag_1m | 13 |
| Missing values in lag_2m | 26 |
| Total missing values | 39 |

**Date Coverage:** May 15, 2020 – June 15, 2026

**Data Types:**
- `date`: datetime
- `price`: float
- `market_id`: integer
- `latitude` and `longitude`: float
- Other categorical columns: string

**Reason:** Confirm that the cleaned dataset contains valid prices, no duplicate records, and preserved observations.

**Note:** The actual dataset contains 91 unique markets, while the SKILL.md initially expected 10 markets. This discrepancy requires further investigation before updating the official project facts.

---

## Summary of Phase 1

The original WFP tomato dataset containing 740 rows and 21 columns was successfully loaded and cleaned. Seven columns were removed, leaving 14 columns. All 740 records were preserved, the date column was converted to datetime format, and the records were sorted by market and date. No duplicate rows or invalid prices were detected. The cleaned dataset was saved as `data/interim/tomato_clean.csv`.

**Current Status:** Data cleaning and initial validation completed. Dataset market-count discrepancy still requires investigation.