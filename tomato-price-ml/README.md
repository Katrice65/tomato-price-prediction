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
