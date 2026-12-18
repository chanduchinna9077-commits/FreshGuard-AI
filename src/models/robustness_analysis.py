
"""
FreshGuard AI
Phase 4 - Module 4.3
Model Robustness and Shortcut Analysis

Compares:
1. Full-feature Random Forest
2. Time-only Random Forest
3. Environment-focused Random Forest

Uses the existing transformed train/test datasets.
Preprocessing is not refitted.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "regression"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "robustness_analysis"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "robustness"
)

TARGET = "remaining_shelf_life_days"

RANDOM_STATE = 42


# Feature groups are based on the engineered dataset.
TIME_FEATURE_TERMS = [
    "initial_shelf_life_days",
    "total_elapsed_hours",
    "storage_duration_days",
    "total_transport_hours",
    "transport_duration_hours",
    "transport_delay_hours",
]

ENVIRONMENT_FEATURE_TERMS = [
    "temperature",
    "humidity",
    "excursion",
    "stress",
    "storage_condition_score",
]


def load_data():
    """Load already transformed train/test datasets."""

    train_path = DATA_DIR / "train_transformed.csv"
    test_path = DATA_DIR / "test_transformed.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    X_test = X_test.reindex(columns=X_train.columns)

    print("=" * 65)
    print("FRESHGUARD AI - ROBUSTNESS ANALYSIS")
    print("=" * 65)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Total features:", len(X_train.columns))

    return X_train, X_test, y_train, y_test


def identify_feature_groups(columns):
    """Identify time and environment feature groups."""

    time_features = []
    environment_features = []

    for column in columns:

        original_name = column.replace(
            "numerical__",
            "",
        ).replace(
            "categorical__",
            "",
        )

        if any(
            term in original_name
            for term in TIME_FEATURE_TERMS
        ):
            time_features.append(column)

        if any(
            term in original_name
            for term in ENVIRONMENT_FEATURE_TERMS
        ) or original_name.startswith("product_type_"):
            environment_features.append(column)

    return time_features, environment_features


def create_model():
    """Create a consistent Random Forest model."""

    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def evaluate_experiment(
    experiment_name,
    feature_columns,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """Train and evaluate one feature-group experiment."""

    if not feature_columns:
        raise ValueError(
            f"No features identified for {experiment_name}"
        )

    model = create_model()

    model.fit(
        X_train[feature_columns],
        y_train,
    )

    train_predictions = model.predict(
        X_train[feature_columns]
    )

    test_predictions = model.predict(
        X_test[feature_columns]
    )

    train_mae = mean_absolute_error(
        y_train,
        train_predictions,
    )

    test_mae = mean_absolute_error(
        y_test,
        test_predictions,
    )

    train_rmse = np.sqrt(
        mean_squared_error(
            y_train,
            train_predictions,
        )
    )

    test_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            test_predictions,
        )
    )

    train_r2 = r2_score(
        y_train,
        train_predictions,
    )

    test_r2 = r2_score(
        y_test,
        test_predictions,
    )

    results = {
        "experiment": experiment_name,
        "feature_count": len(feature_columns),
        "train_MAE": train_mae,
        "test_MAE": test_mae,
        "train_RMSE": train_rmse,
        "test_RMSE": test_rmse,
        "train_R2": train_r2,
        "test_R2": test_r2,
        "RMSE_gap": test_rmse - train_rmse,
    }

    model_path = (
        MODEL_DIR
        / f"{experiment_name}_random_forest.joblib"
    )

    joblib.dump(model, model_path)

    print(f"\n{experiment_name.upper()}")
    print("-" * 55)
    print("Features:", len(feature_columns))
    print("Training MAE:", round(train_mae, 4))
    print("Testing MAE:", round(test_mae, 4))
    print("Training RMSE:", round(train_rmse, 4))
    print("Testing RMSE:", round(test_rmse, 4))
    print("Training R2:", round(train_r2, 4))
    print("Testing R2:", round(test_r2, 4))
    print("RMSE gap:", round(test_rmse - train_rmse, 4))
    print("Model saved:", model_path)

    return results


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()

    time_features, environment_features = (
        identify_feature_groups(X_train.columns)
    )

    full_features = X_train.columns.tolist()

    print("\nFEATURE GROUP SUMMARY")
    print("-" * 55)
    print("Full features:", len(full_features))
    print("Time features:", len(time_features))
    print("Environment and product features:", len(environment_features))

    print("\nTime features:")
    print(time_features)

    print("\nEnvironment and product features:")
    print(environment_features)

    experiments = [
        ("full_feature", full_features),
        ("time_only", time_features),
        ("environment_focused", environment_features),
    ]

    results = []

    for experiment_name, feature_columns in experiments:

        result = evaluate_experiment(
            experiment_name,
            feature_columns,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="test_RMSE",
        ascending=True,
    )

    report_path = (
        REPORT_DIR / "robustness_comparison.csv"
    )

    results_df.to_csv(
        report_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("ROBUSTNESS COMPARISON")
    print("=" * 65)

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nComparison report saved:", report_path)

    print("\nROBUSTNESS ANALYSIS COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
