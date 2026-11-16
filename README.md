# Tomato Price Predictor (Philippines)

Predict the monthly retail price of tomatoes (PHP/kg) per market.

- **Baseline:** naive (last month's price in the same market)
- **Algorithms:** Linear Regression and Random Forest Regressor

Data: WFP Food Prices for Philippines (HDX), tomato subset, 2020 to 2026 - https://data.humdata.org/dataset/wfp-food-prices-for-philippines
(source file `tomato_retail_prices_2020-05_2026-06_.xlsx`, accessed Nov 2026; not included in this repo because of its size. `python -m src.market_completeness` rebuilds the market-completeness table from it.)

Storm records: `data/raw/ibtracs_philippines_unique_storms_2020_2026.csv`, described as derived from NOAA IBTrACS. TO CONFIRM: who prepared the file and the exact citation.

Model selection: Random Forest settings and feature choices are made on two expanding-window validation folds inside the training period (`src/split.py`), never on the test year.

---

## 1. What to install

| Tool | Version | Why |
|---|---|---|
| Python | 3.10+ | everything |
| pip + venv | bundled with Python | isolated environment |
| VS Code or JupyterLab | latest | code + notebooks |
| Git (optional) | any | version control, team work |

Python packages (`requirements.txt`):

| Package | Used for |
|---|---|
| pandas, numpy | load, clean, feature building |
| scikit-learn | models, pipelines, metrics |
| matplotlib, seaborn | plots |
| joblib | save/load models |
| tabulate | print markdown tables |
| jupyterlab | notebooks |

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_loader        # creates data/interim/tomato_clean.csv
```

---

## 2. Architecture

```
HDX csv  ->  data_loader.py  ->  features.py  ->  models.py  ->  reports/
(raw)        (clean tomato)      (lags, cross-    (split, train,   tables, figures,
data/raw     data/interim        market, calendar) evaluate)        saved models
                                 data/processed    models/
                    ^                 ^                ^
                    +---------- config.py (paths, constants) ----------+
```

| Folder / file | Role |
|---|---|
| `data/raw/` | untouched file `tomato_retail_price_2020_2026.csv` (14 columns). Never edit. |
| `data/interim/` | `tomato_clean.csv`: 740 rows, 7 columns (see below) |
| `data/processed/` | model-ready feature table |
| `src/config.py` | all paths and constants (`random_state=42`, test months) |
| `src/data_loader.py` | inspect, clean, validate |
| `src/features.py` | build features (past data only) |
| `src/models.py` | chronological split, train, evaluate, save |
| `notebooks/` | `01_eda`, `02_features`, `03_modeling`, `04_results` (exploration and presentation only) |
| `models/` | saved `.joblib` models |
| `reports/tables`, `reports/figures` | results for the paper (figures at dpi=150) |
| `skill/tomato-price-ml/SKILL.md` | project rules for Claude |

Rule: logic lives in `src/`, notebooks only import and show it.

### Clean data columns

`tomato_clean.csv` has the same 7 columns as the coconut project's `coconut_clean.csv`:

| Column | Meaning |
|---|---|
| `date` | 15th of each month, May 2020 to Jun 2026 (74 months) |
| `admin1` | region |
| `admin2` | province |
| `market` | market name (10 markets, one per region) |
| `latitude`, `longitude` | market location |
| `price` | retail tomato price, PHP/kg (target) |

Calendar features (year, month, t_index) and lags are built from these in `src/features.py`.

---


## 3. Workflow (5 phases)
| Phase | What | Main files |
|---|---|---|
| 1 | Setup and cleaning | `src/data_loader.py`, `src/config.py` |
| 2 | EDA | `notebooks/01_eda_A/B/C_*.ipynb` |
| 3 | Features and chronological split | `src/features.py`, `src/split.py`, `notebooks/02_features.ipynb` |
| 4 | Training and evaluation | `src/lr_model.py`, `src/rf_model.py`, `notebooks/03_modeling_*.ipynb` |
| 5 | Results, report and documentation | `notebooks/04_results.ipynb`, `reports/` |
 
## Notebooks (create in order)
1. `01_eda_A_data_check_and_trends.ipynb`
2. `01_eda_B_regional_differences.ipynb`
3. `01_eda_C_time_patterns_and_baseline.ipynb`
4. `02_features.ipynb`
5. `03_modeling_lr.ipynb`
6. `03_modeling_rf.ipynb`
7. `04_results.ipynb` (combined comparison table, figures and final interpretation)

## Non-negotiable rules (short version)
- Raw data is never edited.
- No `usdprice`, no current-month price as a feature.
- Chronological split only. No shuffled split, no plain K-fold.
- Every model is compared with the naive last-month baseline, and we say so when it loses.
- `random_state=42` everywhere.
- Metrics are always shown in PHP/kg (MAE first). R2 alone is never used to claim accuracy.

## 5. Quick run order
```bash
python -m src.data_loader --inspect
python -m src.data_loader
python -m src.features
python -m src.models
jupyter lab
```