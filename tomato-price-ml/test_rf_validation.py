
from src.models import load_features
from src.split import validation_folds
from src.rf_model import tune_rf_standard

df = load_features()
folds = validation_folds(df)

print("Testing RF Standard validation tuning...")

results = tune_rf_standard(folds)

print("\nRF STANDARD VALIDATION RESULTS")
print(results.to_string(index=False))

results.to_csv(
    "reports/tables/rf_standard_validation.csv",
    index=False,
)

print("\nSaved rf_standard_validation.csv")
