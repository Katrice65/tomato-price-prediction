---
name: tomato-price-ml
description: Project rules for the "Predicting Food Commodity Prices in the Philippines Using Regional and Temporal Features" thesis/project, specifically TOMATO retail prices (WFP data, 740 rows, 10 markets expected, May 2020 - Jun 2026) using Random Forest Regressor and Linear Regression in Python (pandas, scikit-learn, matplotlib/seaborn). Use this skill whenever the user mentions tomato prices, Philippines food prices, WFP/HDX price data, regional or temporal price features, Random Forest vs Linear Regression for prices, or asks for code, EDA, features, evaluation, plots, or report text for this project, even if they do not say "skill" or "tomato" explicitly.
---

# Tomato Price Prediction (Philippines) - Project Skill

## 0. Context
This is the second attempt. The first project (coconut) failed: no model beat the naive last-month baseline. Rules in sections 4 and 5 exist because of that. Follow them strictly.

## 1. Fixed project facts (do not re-ask the user)
- Goal: predict monthly retail price of tomato (PHP per KG) by market and date.
- Algorithms: Linear Regression (interpretable baseline) and Random Forest Regressor. Always also report a naive baseline (last month's price in the same market).
- Tools: Python, pandas, scikit-learn, matplotlib, seaborn, joblib. No other ML libraries unless the user asks.
- Raw file: `data/raw/tomato_prices_raw.csv` (never edit it).
- Team: 3 members. Roles, phases and deadline (Nov 15, 2026) are in `docu.md`; step-by-step phase instructions are in `phases.md`.
- Repo structure is fixed: `data/`, `models/`, `notebooks/`, `reports/`, `skill/`, `src/`, `state/`, `decisions_log.md`, `docu.md`.

## 2. Dataset facts

The raw tomato dataset was inspected and validated. Use the verified findings below instead of the original assumptions. Anything under "To determine in EDA" is NOT yet verified and must not be stated as fact in the report.

### 2.1 Verified dataset overview
- Total records: 740. Original columns: 21.
- Date coverage: May 15, 2020 to June 15, 2026, with 74 unique dates.
- Unique markets: 91 (not 10 as originally expected).
- Target variable: `price` (PHP per KG). Min 17.79, max 262.88.
- Invalid or non-positive prices: 0.
- The 74 dates are the dates that exist in the data. They do not mean every market appears on every date (see 2.2).

### 2.2 Verified geographic information
- Unique `market` names: 91. Unique `market_id` values: 91. `market` and `market_id` are 1:1.
- Unique `admin1` values: 17. Unique `admin2` values: 78.
- Each market maps to exactly one `admin1` and exactly one `admin2`.
- Because there are 78 `admin2` values for 91 markets, some provinces contain more than one market. `admin2` and `market` are NOT the same thing.
- Market coverage is uneven: 1 to 42 records per market. Do not assume every market has all 74 monthly observations.

### 2.3 Verified data quality
- Duplicate full rows: 0. Duplicate market-date records: 0.
- Missing values: `lag_1m` = 13, `lag_2m` = 26. No missing values in the other original columns.

### 2.4 Priceflag distribution
- `actual`: 723, `aggregate`: 12, `actual,aggregate`: 5.
- `priceflag` is not constant and was retained during cleaning.

### 2.5 Verified cleaning results
- Cleaned dataset: 740 rows x 14 columns. Final columns: <fill in from df.columns>.
- Removed columns: `usdprice` (target leakage), and the constant columns `category`, `commodity`, `commodity_id`, `unit`, `pricetype`, `currency`.
- No `Unnamed` columns were found.
- Missing lag values were preserved during cleaning and must be handled in feature engineering.
- The raw dataset must remain unchanged.

### 2.6 To determine in EDA (not yet verified)
- How `lag_1m` and `lag_2m` were constructed: calendar month vs previous record, per market vs global. Only 13 and 26 values are missing even though the market-by-month panel is sparse (740 of 6,734 possible market-date cells, about 11%), so check this before using the lags. Also confirm they use no future information.
- What `aggregate` and `actual,aggregate` rows represent. Check whether they duplicate information in `actual` rows before deciding which records to model on.
- Whether latitude and longitude add anything beyond market-level encoding.
- Seasonality, trend, price jumps, and market differences for tomato. Do not copy findings from the coconut project.

### 2.7 Modeling rules
- Do not treat `admin1`, `admin2`, and `market` as interchangeable. Use ONE geographic encoding per model and avoid redundant ones.
- With 91 markets and about 8 records per market on average, one-hot encoding `market` is sparse. For Linear Regression, prefer `admin1` (17 values). Test `market` or lat/lon for Random Forest only.
- Use a time-based train/test split. Do not shuffle randomly, because that leaks time and market information.
- The title mentions "commodity type and category". With one commodity these are constants. State this honestly in the report: the real predictors are region, location, and time.
- Do not assume the dataset has only 10 markets or complete monthly records.
- Do not state unverified dataset assumptions in the final report.

## 3. Workflow (5 phases, follow in order)
1. **Phase 1, Clean** -> `src/data_loader.py` -> `data/interim/tomato_clean.csv`
2. **Phase 2, EDA** -> `notebooks/01_eda_A/B/C_*.ipynb`
   - A (Member A): data health, price over time, yearly averages, market co-movement
   - B (Member B): regional differences, step behaviour, location vs price
   - C (Member C): seasonality, lag correlation, price-jump counts, **naive baseline**, train/test range check
3. **Phase 3, Features and split** -> `src/features.py`, `src/split.py` -> `data/processed/tomato_features.csv`
   - year, month, month_sin/month_cos, t_index (months since 2020-05), region one-hot, latitude, longitude
   - price_lag1, price_lag3, price_roll3_mean per market with `groupby('market')['price'].shift(...)`
   - Optional: price_lag12 (tomato has 74 months, so a 12-month lag is affordable). Only add it if EDA C shows seasonality; log the decision.
   - Chronological split. Proposed: train 2020-05 .. 2025-06, test 2025-07 .. 2026-06 (12 months). Confirm in `decisions_log.md` before modelling. Never `train_test_split(shuffle=True)`.
4. **Phase 4, Train and evaluate**
   - Models: naive baseline, Linear Regression, RF standard (predicts price), **RF residual (predicts price - price_lag1, adds lag back)**.
   - Tune RF only with `TimeSeriesSplit` on the training set.
   - Evaluate on test: MAE, RMSE, R2 overall AND per market. Plot actual vs predicted per market.
   - Interpret: LR coefficients, RF `feature_importances_`, extrapolation check.
5. **Phase 5, Results, report, documentation**
   - `notebooks/04_results.ipynb`: one combined comparison table and figures.
   - Final report and updated README and `decisions_log.md`.
   - Save: models `models/*.joblib`, tables `reports/tables/`, figures `reports/figures/`.

## 4. Do
- Put paths and constants in `src/config.py`; import them, never hard-code.
- Set `random_state=42` everywhere.
- Fit scalers and encoders on train only (sklearn `Pipeline` + `ColumnTransformer`).
- **Compute the naive baseline in Phase 2 and write down the number to beat before training.**
- **Check the extrapolation risk in EDA C:** compare each market's test max with its train max. Report that Random Forest cannot predict above the training max; Linear Regression can extrapolate a trend.
- **Report per-market metrics next to overall metrics.** Flag every market where a model is worse than naive.
- Compare every model to the naive baseline; if a model does not beat it, say so plainly.
- Keep `year`, `month` and `t_index` redundancy in mind (`t_index` is a linear function of year and month). Test removing `year` and `month` and log the result.
- Latitude and longitude repeat the market encoding. Use them only in a model where market one-hot is not used, or log why both are used.
- Use clear figure titles, axis labels with units (PHP/kg), saved at dpi=150.
- Keep code in `src/`; notebooks are for exploration and presentation only.
- Log every real decision in `decisions_log.md` with what, why and where.
- Explain results in plain language for a student audience when asked.

## 5. Don't
- Don't use random shuffled splits or plain K-fold (leaks the future).
- Don't use `usdprice`, or the current month's price, as a feature.
- Don't one-hot `admin1`, `admin2` and `market` together (perfect multicollinearity).
- Don't claim "high accuracy" from R2 alone on autocorrelated data; show MAE in PHP/kg.
- Don't tune on the test set, and don't change the split after seeing test results.
- Don't copy coconut conclusions (step-like prices, no seasonality, Abra extrapolation) into the tomato report. Measure them again.
- Don't fabricate commodity/category variation or extra data; only use what is in the file unless the user adds data.
- Don't hide a negative result. If nothing beats naive, the report says that and explains why.
- Don't edit raw data or overwrite `data/raw`.
- Don't invent citations. Data source: WFP Price Database via HDX (https://data.humdata.org/dataset/wfp-food-prices-for-philippines).

## 6. Output format when prompted
- Code: complete runnable Python, PEP8, docstring on each function, grouped by the workflow phase, with the file path it belongs to as a comment on top.
- Results: a small markdown table (model | MAE | RMSE | R2) first, then 3-5 sentence interpretation.
- Report text: Introduction, Data, Methodology, Results, Discussion, Limitations, Conclusion. Limitations must mention the sample size (740 rows), 10 markets only (if verified), price behaviour found in EDA, and no external drivers (weather, typhoons, fuel, transport costs, supply shocks).
- Always state which phase of the workflow the answer belongs to.

## 7. Optional extensions (only if the user asks)
- Add external features: fuel prices, typhoon months, PHP/USD rate.
- Add more commodities from the HDX file for a comparison study.
- Gradient Boosting as a third model.
- A classifier for "will the price change next month?" combined with a size model.