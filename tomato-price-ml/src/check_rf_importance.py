import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

from src import config
from src.split import chronological_split
from src.rf_model import rf_importance_table

m = joblib.load(config.MODELS_DIR / "rf_standard.joblib")
df = pd.read_csv(config.FEATURES_DATA_PATH, parse_dates=["date"])
_, test = chronological_split(df)

mae = mean_absolute_error(test["price"], m.predict(test[config.FEATURES]))
print("RF-S test MAE:", round(mae, 3))  # expect 11.995

t = rf_importance_table(m)
t["importance"] = t["importance"].round(4)
t.to_csv(config.TABLES_DIR / "rf_importance.csv", index=False)
print(t.head(8))

top = t.head(15).iloc[::-1]
plt.figure(figsize=(8, 5))
plt.barh(top["feature"], top["importance"])
plt.xlabel("Importance (share of total impurity reduction)")
plt.title("RF standard: top 15 feature importances")
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "rf_importance.png", dpi=150)
print("Saved rf_importance.csv and rf_importance.png")