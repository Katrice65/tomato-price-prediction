---
name: tomato-price-ml
description: Project rules for the "Predicting Food Commodity Prices in the Philippines Using Regional and Temporal Features" thesis/project, specifically TOMATO retail prices (WFP data, 740 rows, 10 markets, May 2020 - Jun 2026) using Random Forest Regressor and Linear Regression in Python (pandas, scikit-learn, matplotlib/seaborn). Use this skill whenever the user mentions tomato prices, Philippines food prices, WFP/HDX price data, regional or temporal price features, Random Forest vs Linear Regression for prices, or asks for code, EDA, features, evaluation, plots, or report text for this project, even if they do not say "skill" or "tomato" explicitly.
---

# Tomato Price Prediction (Philippines) - Project Skill

## 0. Context
This is the second attempt. The first project (coconut) failed: no model beat the naive last-month baseline. Rules in sections 4 and 5 exist because of that. Follow them strictly.

## 1. Fixed project facts (do not re-ask the user)
- Goal: predict monthly retail price of tomato (PHP per KG) by market and date.
- Algorithms: Linear Regression (interpretable baseline) and Random Forest Regressor. Always also report a naive baseline (last month's price in the same market).
- Tools: Python, pandas, scikit-learn, matplotlib, seaborn, joblib. No other ML libraries unless the user asks.
- Raw file: `data/raw/tomato_retail_price_2020_2026.csv` (never edit it).
- Team: 3 members. Roles, phases and deadline (Nov 15, 2026) are in `docu.md`; step-by-step phase instructions are in `phases.md`.
- Repo structure is fixed: `data/`, `models/`, `notebooks/`, `reports/`, `skill/`, `src/`, `state/`, `decisions_log.md`, `docu.md`.

## 2. Dataset facts
All facts below were verified by `python -m src.data_loader` (Phase 1, see `decisions_log.md` D01-D05).
- Raw file: 740 rows, 14 columns. 10 markets x 74 months (May 15, 2020 - Jun 15, 2026), one market per region, no gaps. Prices: PHP 18.75 - 213.45 per KG.
- No missing values, no duplicates, no zero or negative prices.
- The clean file `data/interim/tomato_clean.csv` has 740 rows and the same 7 columns as `coconut_clean.csv`: `date, admin1, admin2, market, latitude, longitude, price` (target).
- Removed from the raw file: `usdprice` (price / FX rate, target leakage), the constant columns (category, commodity, commodity_id, unit, pricetype, currency), and `market_id`, `priceflag`, `year`, `month`, `quarter`, `lag_1m`, `lag_2m`. Calendar features and lags are built in `src/features.py` (Phase 3), not taken from the raw file.
- `admin1`, `admin2` and `market` are 1:1 duplicates (10 values each). Use ONE encoding of region (`market`). `latitude`/`longitude` also identify each market exactly (10 unique pairs).
- The title mentions "commodity type and category". With one commodity these are constants. State this honestly in the report; the real predictors are region, location and time.
- Highest prices: Metro Manila 213.45 (Dec 2024), Ilocos Norte 183.75 (Jan 2025), Masbate 178.75. They are kept; check them in EDA A.
- Do NOT assume tomato behaves like coconut. Step-like prices, seasonality, trend and jump size must be measured in EDA, not copied from the coconut project. (First look: only 22 of 730 monthly changes are zero; EDA B measures this properly.)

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
   - Tune RF only on the two expanding-window validation folds inside the training period (`split.validation_folds`).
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
- Report text: Introduction, Data, Methodology, Results, Discussion, Limitations, Conclusion. Limitations must mention the sample size (740 rows), 10 markets only, price behaviour found in EDA, and no external drivers (weather, typhoons, fuel, transport costs, supply shocks).
- Always state which phase of the workflow the answer belongs to.

## 7. Optional extensions (only if the user asks)
- Add external features: fuel prices, typhoon months, PHP/USD rate.
- Add more commodities from the HDX file for a comparison study.
- Gradient Boosting as a third model.
- A classifier for "will the price change next month?" combined with a size model.