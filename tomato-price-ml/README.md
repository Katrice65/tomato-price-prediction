# Predicting Tomato Retail Prices in the Philippines

Random Forest Regressor vs Linear Regression, compared with a naive last-month baseline.
Data: WFP Food Prices for Philippines (HDX), tomato subset, May 2020 to 2026.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Layout
- `data/raw` untouched source | `data/interim` cleaned | `data/processed` model-ready
- `src/` reusable code | `notebooks/` EDA and results | `models/` saved models
- `reports/` figures, tables, final paper | `skill/` Claude skill for this project

See `skill/tomato-price-ml/SKILL.md` for the workflow and rules.

## Forecast the next month

From the `tomato-price-ml` directory, run:

```bash
python predict_next_month.py
```

The script predicts the month after the latest month in
`data/processed/tomato_features.csv` for every market. It retrains the naive,
Linear Regression, Random Forest, and hybrid models using all available
feature rows, then writes `reports/tables/forecast_next_month.csv`. The
Random Forest settings are selected with chronological cross-validation.
This is a forecast, not an accuracy test; compare it with actual prices once
they become available.
