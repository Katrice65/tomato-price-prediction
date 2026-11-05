
import pandas as pd

from src import config
from src.lr_model import make_change_target, fit_and_predict, regression_metrics
from src.models import load_features
from src.split import validation_folds

df = load_features()
folds = validation_folds(df)

model_versions = {
    "Linear Regression": (),
    "Linear Regression (no year/month)": ("year", "month"),
}

results = []

for model_name, exclude in model_versions.items():
    for fold_number, (train_df, valid_df) in enumerate(folds, start=1):
        train_df = make_change_target(train_df)
        valid_df = make_change_target(valid_df)

        model, predictions, features = fit_and_predict(
            train_df,
            valid_df,
            exclude=exclude,
        )

        scores = regression_metrics(
            valid_df[config.TARGET_COLUMN],
            predictions,
        )

        results.append({
            "Model": model_name,
            "Validation": f"Validation {fold_number}",
            "MAE": scores["MAE"],
            "RMSE": scores["RMSE"],
            "R2": scores["R2"],
        })

results_df = pd.DataFrame(results)

print("\nLINEAR REGRESSION VALIDATION RESULTS")
print(results_df.to_string(index=False))

summary = (
    results_df.groupby("Model")["MAE"]
    .mean()
    .reset_index(name="Mean_Validation_MAE")
    .sort_values("Mean_Validation_MAE")
)

print("\nAVERAGE VALIDATION MAE")
print(summary.to_string(index=False))

config.ensure_dirs()
results_df.to_csv(
    config.TABLES_DIR / "lr_validation_metrics.csv",
    index=False,
)
summary.to_csv(
    config.TABLES_DIR / "lr_validation_summary.csv",
    index=False,
)

print("\nSaved LR validation results in reports/tables/")
