# Decisions log

Short record of choices made in the project and why. Newest entries at the bottom.
Format: **what** was decided, **why**, and **where** it shows up.

## D01. Raw data is read-only
- **Decision:** the raw file `data/raw/tomato_retail_prices_2020_2026 - Sheet1.csv` is never edited or overwritten. Cleaning writes to `data/interim/tomato_clean.csv`.
- **Why:** keeps the analysis reproducible and lets anyone re-run cleaning from the original WFP/HDX file.
- **Where:** `src/data_loader.py` (`load_raw()` only reads the file) and `RAW_DATA_PATH` in `src/config.py`.
- **Owner:** Member A.

## D02. Drop junk, constant and leakage columns
- **Decision:** `clean()` drops three groups of columns:
  1. `Unnamed:` columns (junk), found automatically.
  2. `DROP_COLUMNS` in `src/config.py`: `usdprice` and `market_id`.
  3. Constant columns (one unique value), found automatically.
- **Why:** junk and constant columns carry no information. `usdprice` is price divided by an exchange rate, so it would leak the target. `market_id` repeats `market`.
- **Where:** `clean()` in `src/data_loader.py` and `DROP_COLUMNS` in `src/config.py`.
- **Owner:** Member A.
- **To fill in:** run `python -m src.data_loader` and copy the printed "Removed constant columns" list here. Expected: category, commodity, commodity_id, unit, priceflag, pricetype, currency. The clean file should end with 7 columns: date, admin1, admin2, market, latitude, longitude, price.

## D03. Use one encoding of region
- **Decision:** `admin1`, `admin2` and `market` describe the same places, so only one of them (`market`, set as `REGION_COLUMN` in `src/config.py`) is used as the region feature.
- **Why:** one-hot encoding all of them together gives perfect multicollinearity.
- **Where:** `REGION_COLUMN` in `src/config.py`, and Phase 3 region features.
- **Owner:** Member B.
- **To fill in:** after checking the raw file, write the confirmed market count (expected 10) and that the three columns are 1:1.

## D04. Be honest that there is one commodity
- **Decision:** the report states that commodity type and category are constants. The real predictors are region, location and time.
- **Why:** the project title mentions commodity type and category, but the file has a single commodity (tomato). We do not invent variation.
- **Where:** Data and Limitations sections of the report, and `SKILL.md` section 2.
- **Owner:** Member C.
- **To fill in:** after checking the raw file, confirm that category, commodity and unit have one value each.