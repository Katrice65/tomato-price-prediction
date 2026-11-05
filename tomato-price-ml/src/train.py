
"""Integrated Phase 4 training workflow.

Uses validation folds for model selection and trains final models
on the complete chronological training period.
"""

import joblib
import numpy as np
import pandas as pd

from src import config
from src.models import (
    load_features,
    build_rf_residual,
    tune_rf_residual,
    train_final_rf_residual,
)
from src.rf_model import (
    PARAM_GRID,
    build_rf_standard,
    tune_rf_standard,
)
from src.lr_model import (
    make_change_target,
    build_lr_pipeline,
)
from src.split import chronological_split, validation_folds


def main():
    config.ensure_dirs()

    df = load_features()
    train, test = chronological_split(df)
    folds = validation_folds(df)

    target = config.TARGET_COLUMN
    features = config.FEATURES

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")

    # 1. Select Linear Regression variant using validation MAE.
    lr_rows = []

    for name, exclude in [
        ("LR", ()),
        ("LR_no_year_month", ("year", "month")),
    ]:
        fold_maes = []

        for fit_part, val_part in folds:
            fit_part = make_change_target(fit_part)
            val_part = make_change_target(val_part)

            numeric = [
                col for col in config.NUMERIC_FEATURES
                if col not in set(exclude)
            ]
            lr_features = numeric + config.CATEGORICAL_FEATURES

            model, _ = build_lr_pipeline(exclude=exclude)
            model.fit(fit_part[lr_features], fit_part["price_change"])

            predicted = (
                model.predict(val_part[lr_features])
                + val_part["price_lag1"].to_numpy()
            )

            from sklearn.metrics import mean_absolute_error
            fold_maes.append(
                mean_absolute_error(val_part[target], predicted)
            )

        lr_rows.append({
            "model": name,
            "validation_1_MAE": fold_maes[0],
            "validation_2_MAE": fold_maes[1],
            "mean_validation_MAE": np.mean(fold_maes),
        })

    lr_validation = pd.DataFrame(lr_rows).sort_values(
        "mean_validation_MAE"
    )
    lr_validation.to_csv(
        config.TABLES_DIR / "lr_validation_selection.csv",
        index=False,
    )

    best_lr_name = lr_validation.iloc[0]["model"]
    best_lr_exclude = (
        ("year", "month")
        if best_lr_name == "LR_no_year_month"
        else ()
    )

    print("\nLinear Regression validation:")
    print(lr_validation.to_string(index=False))
    print(f"Selected: {best_lr_name}")

    # 2. Tune RF Standard using validation folds.
    rf_validation = tune_rf_standard(folds, PARAM_GRID)
    rf_validation.to_csv(
        config.TABLES_DIR / "rf_standard_validation.csv",
        index=False,
    )

    best_rf = rf_validation.iloc[0]
    print("\nRF Standard validation:")
    print(rf_validation.to_string(index=False))

    # 3. Tune RF Residual using validation folds.
    residual_validation = tune_rf_residual(folds)
    residual_validation.to_csv(
        config.TABLES_DIR / "rf_residual_validation.csv",
        index=False,
    )

    best_residual = residual_validation.iloc[0]
    print("\nRF Residual validation:")
    print(residual_validation.to_string(index=False))

    # 4. Fit final LR models on all training data.
    train_lr = make_change_target(train)
    test_lr = make_change_target(test)

    lr_models = {}

    for name, exclude in [
        ("lr", ()),
        ("lr_no_year_month", ("year", "month")),
    ]:
        numeric = [
            col for col in config.NUMERIC_FEATURES
            if col not in set(exclude)
        ]
        lr_features = numeric + config.CATEGORICAL_FEATURES

        model, _ = build_lr_pipeline(exclude=exclude)
        model.fit(train_lr[lr_features], train_lr["price_change"])

        joblib.dump(model, config.MODELS_DIR / f"{name}.joblib")
        lr_models[name] = (model, lr_features)

    # 5. Fit final RF Standard.
    rf_features = config.FEATURES
    rf_standard = build_rf_standard(
        max_depth=int(best_rf["max_depth"]),
        min_samples_leaf=int(best_rf["min_samples_leaf"]),
    )
    rf_standard.fit(train[rf_features], train[target])

    joblib.dump(
        rf_standard,
        config.MODELS_DIR / "rf_standard.joblib",
    )

    # 6. Fit final RF Residual.
    residual_model, residual_features = train_final_rf_residual(
        train,
        best_residual,
    )

    joblib.dump(
        residual_model,
        config.MODELS_DIR / "rf_residual.joblib",
    )

    # 7. Save final training metadata.
    metadata = {
        "selected_lr": best_lr_name,
        "rf_standard_max_depth": int(best_rf["max_depth"]),
        "rf_standard_min_samples_leaf": int(best_rf["min_samples_leaf"]),
        "rf_residual_max_depth": int(best_residual["max_depth"]),
        "rf_residual_min_samples_leaf": int(best_residual["min_samples_leaf"]),
        "hybrid_weight_naive": 0.5,
        "hybrid_weight_best_lr": 0.5,
        "training_rows": len(train),
        "test_rows": len(test),
    }

    pd.DataFrame([metadata]).to_csv(
        config.TABLES_DIR / "training_metadata.csv",
        index=False,
    )

    print("\nAll final models trained and saved successfully.")
    print("Final test evaluation is handled by src.evaluate.")


if __name__ == "__main__":
    main()
