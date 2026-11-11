
"""Create the RF Residual actual-vs-predicted test plot."""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.models import load_features, chrono_split, numeric_columns


def main():
    config.ensure_dirs()

    model_path = config.MODELS_DIR / "rf_residual.joblib"
    model = joblib.load(model_path)

    df = load_features()
    _, test = chrono_split(df)

    # Match the exact features used by make_rf()
    features = numeric_columns() + config.CATEGORICAL_FEATURES

    actual = test[config.TARGET_COLUMN]
    predicted = model.predict(test[features])

    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.7)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="black",
        label="Perfect prediction",
    )

    plt.xlabel("Actual Tomato Price (PHP/kg)")
    plt.ylabel("Predicted Tomato Price (PHP/kg)")
    plt.title("RF Residual: Actual vs Predicted")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = config.FIGURES_DIR / "rf_residual_actual_vs_pred.png"
    plt.savefig(output_path, dpi=config.DPI)
    plt.close()

    print(f"Plot saved successfully: {output_path}")


if __name__ == "__main__":
    main()
