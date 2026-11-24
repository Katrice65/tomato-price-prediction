# Tomato Price Forecast App (UI)

A Streamlit web app on top of the models in this repository. It forecasts the next month's retail tomato price (PHP/kg) for 10 Philippine markets and compares every model with the naive "same as last month" baseline.

> The modelling work is described in [`README.md`](README.md) and `decision_log.md`. This file covers only the app.

- **Live app:** _add the Streamlit Community Cloud link here after deployment_
- **Data and forecast month:** data runs through **Jun 2026**, so the app forecasts **Jul 2026**. Every page says so in a banner.

---

## What the app shows

| # | Tab | What it shows |
|---|---|---|
| 1 | Forecast | Forecast for the selected market with a ± typical-error range, last month's price, the naive forecast, change %, a "beats naive here" badge, a 24-month price chart, a strip comparing all models, and a CSV download |
| 2 | Market comparison | Map of the 10 markets coloured by forecast change, plus a sortable table |
| 3 | Model performance | `final_model_comparison.csv` with Naive first, and the existing result figures |
| 4 | Forecast vs actual | Predicted vs actual price with percent error: the backtest (Jul 2025 to Jun 2026) by default, and a live month once real prices are entered |
| 5 | Add actual prices _(optional)_ | Enter the real prices for the next month so the app can forecast the month after |
| 6 | Explore the data | Trend, seasonality, year-month heatmap and typhoon counts, with market and date filters |
| 7 | About | Data sources, method, limitations |

**Model switcher (sidebar):** Hybrid (default), RF standard, RF residual, Linear Regression, Naive. It applies to every tab.

### How to read the results

- Units are **PHP/kg**. Accuracy is shown as **MAE first**, percent error (MAPE) second. R² appears only in the performance table.
- Test-period result (Jul 2025 to Jun 2026): **Hybrid MAE 11.99 vs Naive 12.40**. This is a small improvement, not a large one, and the hybrid beats naive in 7 of 10 markets. The app says so on the Model performance tab.
- The ± range on the Forecast tab is the model's typical error (test MAE) for that market. It is a typical error, not a guaranteed limit.
- One month of percent error on the Forecast vs actual tab is a single data point. The full test-period result is the main accuracy claim.

---

## Run it locally

From this folder (`tomato-price-ml/`):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # includes streamlit and plotly
streamlit run app/app.py
```

The app opens in your browser at `http://localhost:8501`. Stop it with `Ctrl + C` in the terminal. It reads only local files, so it also works offline.

## Deploy (Streamlit Community Cloud)

1. Push the repository to GitHub (no `.venv`, no `__pycache__`).
2. Sign in at https://share.streamlit.io with GitHub.
3. Choose **New app**, pick the repo and branch, and set the main file to `app/app.py`.
4. In Advanced settings choose the same Python version used for training.
5. Deploy, then paste the link at the top of this file.

Free apps go to sleep after inactivity. Open the link a few minutes before presenting.

---

## Folder layout

```
tomato-price-ml/
├── app/
│   ├── app.py                       # entry point: sidebar, model switcher, banner
│   ├── helpers.py                   # shared functions (see below)
│   ├── accuracy.py                  # percent error, MAE, MAPE
│   ├── forecast_log.py              # saved forecasts (optional feature)
│   ├── assets/                      # figures copied from reports/figures
│   └── pages/
│       ├── 1_Forecast.py
│       ├── 2_Market_comparison.py
│       ├── 3_Model_performance.py
│       ├── 4_Forecast_vs_actual.py
│       ├── 5_Add_actual_prices.py
│       ├── 6_Explore.py
│       └── 7_About.py
├── reports/tables/test_predictions.csv   # backtest: date, market, model, actual, predicted
├── requirements.txt                 # pinned versions, including scikit-learn
└── README_UI.md                     # this file
```

## Data the app reads

| File | Used for |
|---|---|
| `data/interim/tomato_clean.csv` | price history, market coordinates |
| `reports/tables/forecast_next_month.csv` | next-month forecast per market and model |
| `reports/tables/final_model_comparison.csv` | model performance table |
| `reports/tables/final_per_market_comparison.csv` | "beats naive" badge per market |
| `reports/tables/test_predictions.csv` | backtest on the Forecast vs actual tab |
| `reports/figures/` | result and EDA figures |

The app does not retrain on page load. It shows precomputed forecasts. Retraining happens only in the optional "Add actual prices" flow.

## Shared functions (`app/helpers.py`)

| Function | Returns |
|---|---|
| `load_clean()` | the cleaned prices (740 rows) |
| `get_forecast(model, market=None)` | forecast for one market or all 10, with the same columns as `forecast_next_month.csv` |
| `typical_error(model, market)` | test MAE in PHP/kg |
| `beats_naive(market)` | yes or no, from the per-market comparison |

**Session state keys:** `model` (default Hybrid), `market`, `data_mode` (`original` or `original + entries`).

---

## Rules the app follows

- Raw data is never edited.
- Every forecast is shown next to the naive last-month price.
- No tuning on new months: Random Forest settings stay fixed from `reports/tables/training_metadata.csv`.
- Real prices entered in the app are only used to move the forecast forward one month.
- Typhoon features are switched off for months after the storm file ends (2026), with a visible note.

---

## Team and file ownership

Each member edits only their own files. Shared files belong to Member 1; others ask for changes.

| Member | Owns |
|---|---|
| Member 1: Kat | `app/app.py`, `app/helpers.py`, `app/pages/1_Forecast.py`, `requirements.txt`, deployment |
| Member 2: Let | `app/pages/4_Forecast_vs_actual.py`, `app/pages/5_Add_actual_prices.py`, `app/accuracy.py`, `app/forecast_log.py`, `reports/tables/test_predictions.csv` |
| Member 3: Cy | `app/pages/2_Market_comparison.py`, `3_Model_performance.py`, `6_Explore.py`, `7_About.py`, `app/assets/`, README screenshots |

**Git workflow**

1. One branch each: `member1-shell`, `member2-accuracy`, `member3-pages`.
2. Pull `main` at the start of each work session; push small commits daily.
3. Open a pull request into `main`; a different member reviews it before merging.
4. Never commit `.venv`, `__pycache__` or large unused files.

---

## Screenshots

_Add one screenshot per tab after integration._

## Limitations

- Results describe 10 markets (10 of 63 with a complete series), not the whole Philippines.
- Data covers May 2020 to Jun 2026 only; the forecast month has already passed, so this is a demonstration, not a live forecast.
- The best models beat the naive baseline by a small margin (11.99 vs 12.40 MAE).
- Typhoon records come from NOAA IBTrACS and end in 2026.

## Data sources

- Tomato prices: World Food Programme, Food Prices for Philippines, via HDX. https://data.humdata.org/dataset/wfp-food-prices-for-philippines
- Typhoons: NOAA IBTrACS. https://www.ncei.noaa.gov/products/international-best-track-archive
