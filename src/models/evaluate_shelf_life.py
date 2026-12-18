
"""
FreshGuard AI
Phase 4 - Module 4.2
Shelf-Life Model Evaluation and Explainability

Evaluates the saved Random Forest model using:
1. Regression metrics
2. Actual vs predicted plot
3. Residual analysis
4. Feature importance
5. Product-wise performance
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "best_shelf_life_model.joblib"
)

TRANSFORMED_TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "regression"
    / "test_transformed.csv"
)

ORIGINAL_TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
    / "regression"
    / "test.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "shelf_life_evaluation"
)

PLOT_DIR = REPORT_DIR / "plots"

TARGET = "remaining_shelf_life_days"


def load_artifacts():
    """Load model and test datasets."""

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    if not TRANSFORMED_TEST_FILE.exists():
        raise FileNotFoundError(TRANSFORMED_TEST_FILE)

    if not ORIGINAL_TEST_FILE.exists():
        raise FileNotFoundError(ORIGINAL_TEST_FILE)

    model = joblib.load(MODEL_FILE)

    transformed_test = pd.read_csv(TRANSFORMED_TEST_FILE)
    original_test = pd.read_csv(ORIGINAL_TEST_FILE)

    X_test = transformed_test.drop(columns=[TARGET])
    y_test = transformed_test[TARGET]

    if len(original_test) != len(transformed_test):
        raise ValueError("Original and transformed test rows do not match.")

    if not original_test[TARGET].reset_index(drop=True).equals(
        y_test.reset_index(drop=True)
    ):
        raise ValueError("Target values do not match between test datasets.")

    return model, X_test, y_test, original_test


def calculate_metrics(y_test, predictions):
    """Calculate regression evaluation metrics."""

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    metrics = pd.DataFrame([{
        "MAE_days": mae,
        "RMSE_days": rmse,
        "R2_score": r2,
    }])

    metrics.to_csv(
        REPORT_DIR / "evaluation_metrics.csv",
        index=False,
    )

    print("\nOVERALL EVALUATION")
    print("-" * 45)
    print(f"MAE:  {mae:.4f} days")
    print(f"RMSE: {rmse:.4f} days")
    print(f"R2:   {r2:.4f}")

    return metrics


def create_prediction_report(y_test, predictions):
    """Save actual and predicted values."""

    report = pd.DataFrame({
        "actual_days": y_test.to_numpy(),
        "predicted_days": predictions,
    })

    report["residual_days"] = (
        report["actual_days"] - report["predicted_days"]
    )

    report["absolute_error_days"] = (
        report["residual_days"].abs()
    )

    report.to_csv(
        REPORT_DIR / "prediction_error_report.csv",
        index=False,
    )

    return report


def plot_actual_vs_predicted(report):
    """Plot actual versus predicted shelf life."""

    plt.figure(figsize=(8, 6))

    plt.scatter(
        report["actual_days"],
        report["predicted_days"],
        alpha=0.5,
    )

    minimum = min(
        report["actual_days"].min(),
        report["predicted_days"].min(),
    )

    maximum = max(
        report["actual_days"].max(),
        report["predicted_days"].max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )

    plt.xlabel("Actual Remaining Shelf Life (Days)")
    plt.ylabel("Predicted Remaining Shelf Life (Days)")
    plt.title("Actual vs Predicted Shelf Life")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "actual_vs_predicted.png",
        dpi=300,
    )

    plt.close()


def plot_residual_distribution(report):
    """Plot distribution of prediction errors."""

    plt.figure(figsize=(8, 6))

    plt.hist(
        report["residual_days"],
        bins=40,
        edgecolor="black",
    )

    plt.axvline(0, linestyle="--")

    plt.xlabel("Residual Error (Days)")
    plt.ylabel("Frequency")
    plt.title("Shelf-Life Prediction Residual Distribution")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "residual_distribution.png",
        dpi=300,
    )

    plt.close()


def analyze_feature_importance(model, feature_names):
    """Extract and save Random Forest feature importance."""

    importance = model.feature_importances_

    if len(importance) != len(feature_names):
        raise ValueError("Feature names and importance lengths do not match.")

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False,
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False,
    )

    top_features = importance_df.head(15).sort_values(
        by="importance",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["feature"],
        top_features["importance"],
    )

    plt.xlabel("Feature Importance")
    plt.title("Top 15 Shelf-Life Prediction Features")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "feature_importance.png",
        dpi=300,
    )

    plt.close()

    print("\nTOP 10 IMPORTANT FEATURES")
    print("-" * 45)
    print(importance_df.head(10).to_string(index=False))

    return importance_df


def evaluate_by_product(report, original_test):
    """Calculate evaluation metrics separately for each product."""

    product_results = []

    combined = report.copy()

    combined["product_type"] = (
        original_test["product_type"].reset_index(drop=True)
    )

    for product, group in combined.groupby("product_type"):

        mae = mean_absolute_error(
            group["actual_days"],
            group["predicted_days"],
        )

        rmse = np.sqrt(
            mean_squared_error(
                group["actual_days"],
                group["predicted_days"],
            )
        )

        r2 = r2_score(
            group["actual_days"],
            group["predicted_days"],
        )

        product_results.append({
            "product_type": product,
            "records": len(group),
            "MAE_days": mae,
            "RMSE_days": rmse,
            "R2_score": r2,
        })

    product_df = pd.DataFrame(product_results)

    product_df.to_csv(
        REPORT_DIR / "product_wise_evaluation.csv",
        index=False,
    )

    print("\nPRODUCT-WISE EVALUATION")
    print("-" * 65)
    print(product_df.to_string(index=False))

    return product_df


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FRESHGUARD AI - SHELF-LIFE MODEL EVALUATION")
    print("=" * 60)

    model, X_test, y_test, original_test = load_artifacts()

    print("Testing records:", len(X_test))
    print("Input features:", len(X_test.columns))

    predictions = model.predict(X_test)

    calculate_metrics(y_test, predictions)

    report = create_prediction_report(
        y_test,
        predictions,
    )

    plot_actual_vs_predicted(report)

    plot_residual_distribution(report)

    analyze_feature_importance(
        model,
        X_test.columns.tolist(),
    )

    evaluate_by_product(
        report,
        original_test,
    )

    print("\n" + "=" * 60)
    print("MODEL EVALUATION COMPLETED!")
    print("Reports saved at:", REPORT_DIR)
    print("Plots saved at:", PLOT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
