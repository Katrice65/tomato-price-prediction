import pandas as pd
from sklearn.metrics import mean_absolute_error

from src import config
from src.models import (
    load_features,
    build_rf_residual,
    make_rf,
    tune,
    RF_GRID,
)
from src.split import validation_folds

print("Typhoon features enabled:", config.USE_TYPHOON)

# Load the same feature data and validation folds
df = load_features()
folds = validation_folds(df)

# Get the selected RF Standard settings from the saved tuning results
cv_file = (
    config.TABLES_DIR
    / f"rf_standard_cv_{'typhoon' if config.USE_TYPHOON else 'baseline'}.csv"
)
cv = pd.read_csv(cv_file)

print("\nRF Standard tuning results:")
print(cv.head())

# Select best parameters from the existing tuning results
best_params = cv.iloc[0]["params"]

import ast
best_params = ast.literal_eval(best_params)

depth = best_params["m__max_depth"]
leaf = best_params["m__min_samples_leaf"]

print(f"\nSelected settings: depth={depth}, leaf={leaf}")

# Evaluate the selected RF Standard settings on both validation folds
results = []

for i, (fit_part, val_part) in enumerate(folds, 1):
    model, features = make_rf()

    model.set_params(
        m__max_depth=depth,
        m__min_samples_leaf=leaf,
    )

    model.fit(
        fit_part[features],
        fit_part[config.TARGET_COLUMN],
    )

    predictions = model.predict(val_part[features])

    mae = mean_absolute_error(
        val_part[config.TARGET_COLUMN],
        predictions,
    )

    results.append({
        "Validation": f"Val {i}",
        "MAE": mae,
    })

results_df = pd.DataFrame(results)

print("\nRF STANDARD VALIDATION RESULTS")
print(results_df.to_string(index=False))
print("\nMean Validation MAE:", round(results_df["MAE"].mean(), 3))