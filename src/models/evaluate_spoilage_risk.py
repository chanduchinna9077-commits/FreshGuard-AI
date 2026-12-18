
"""
FreshGuard AI
Phase 4 - Module 4.5
Spoilage Classifier Evaluation and Explainability

Evaluates:
1. Confusion matrix
2. Class-wise metrics
3. Product-wise metrics
4. Prediction confidence
5. Misclassified records
6. Logistic Regression feature importance

Feature importance is calculated using absolute model coefficients.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "classification"
    / "best_spoilage_classifier.joblib"
)

TRANSFORMED_TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "classification"
    / "test_transformed.csv"
)

ORIGINAL_TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
    / "classification"
    / "test.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "spoilage_evaluation"
)

PLOT_DIR = REPORT_DIR / "plots"

TARGET = "spoilage_risk"

CLASS_LABELS = ["Low", "Medium", "High"]


def load_artifacts():
    """Load the trained classifier and test datasets."""

    required_files = [
        MODEL_FILE,
        TRANSFORMED_TEST_FILE,
        ORIGINAL_TEST_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(file_path)

    model = joblib.load(MODEL_FILE)

    transformed_test = pd.read_csv(
        TRANSFORMED_TEST_FILE
    )

    original_test = pd.read_csv(
        ORIGINAL_TEST_FILE
    )

    if len(transformed_test) != len(original_test):
        raise ValueError(
            "Original and transformed test row counts do not match."
        )

    X_test = transformed_test.drop(
        columns=[TARGET]
    )

    y_test = transformed_test[TARGET]

    if not original_test[TARGET].reset_index(drop=True).equals(
        y_test.reset_index(drop=True)
    ):
        raise ValueError(
            "Target values do not match between test datasets."
        )

    return model, X_test, y_test, original_test


def generate_predictions(model, X_test):
    """Generate predictions and class probabilities."""

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    probability_df = pd.DataFrame(
        probabilities,
        columns=[
            f"probability_{label}"
            for label in model.classes_
        ],
    )

    confidence = probabilities.max(axis=1)

    return predictions, probability_df, confidence


def evaluate_overall(y_test, predictions):
    """Calculate overall classification metrics."""

    metrics = {
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "precision_macro": precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }

    pd.DataFrame([metrics]).to_csv(
        REPORT_DIR / "overall_metrics.csv",
        index=False,
    )

    print("\nOVERALL METRICS")
    print("-" * 45)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    return metrics


def save_confusion_matrix(y_test, predictions):
    """Save confusion matrix and visualization."""

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_LABELS,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_LABELS,
        columns=CLASS_LABELS,
    )

    matrix_df.to_csv(
        REPORT_DIR / "confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_LABELS,
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title("Spoilage Risk Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    print("\nCONFUSION MATRIX")
    print("-" * 45)
    print(matrix_df)


def save_classification_report(y_test, predictions):
    """Save detailed class-wise evaluation."""

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORT_DIR / "class_wise_metrics.csv"
    )

    print("\nCLASS-WISE METRICS")
    print("-" * 45)

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )


def analyze_feature_importance(model, feature_names):
    """
    Logistic Regression does not expose feature_importances_.

    Use mean absolute coefficient magnitude across classes.
    This measures model coefficient strength, not causality.
    """

    coefficients = model.coef_

    if coefficients.shape[1] != len(feature_names):
        raise ValueError(
            "Coefficient count does not match feature count."
        )

    importance = np.mean(
        np.abs(coefficients),
        axis=0,
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_coefficient": importance,
    })

    importance_df = importance_df.sort_values(
        by="mean_absolute_coefficient",
        ascending=False,
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False,
    )

    top_features = importance_df.head(15).sort_values(
        by="mean_absolute_coefficient",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["feature"],
        top_features["mean_absolute_coefficient"],
    )

    plt.xlabel("Mean Absolute Coefficient")
    plt.title("Top 15 Spoilage Classification Features")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "feature_importance.png",
        dpi=300,
    )

    plt.close()

    print("\nTOP 10 FEATURES")
    print("-" * 45)

    print(
        importance_df.head(10).to_string(index=False)
    )


def evaluate_by_product(
    y_test,
    predictions,
    original_test,
):
    """Calculate classification metrics for each product."""

    combined = pd.DataFrame({
        "actual": y_test.reset_index(drop=True),
        "predicted": predictions,
        "product_type": (
            original_test["product_type"].reset_index(drop=True)
        ),
    })

    results = []

    for product, group in combined.groupby("product_type"):

        results.append({
            "product_type": product,
            "records": len(group),
            "accuracy": accuracy_score(
                group["actual"],
                group["predicted"],
            ),
            "precision_macro": precision_score(
                group["actual"],
                group["predicted"],
                average="macro",
                labels=CLASS_LABELS,
                zero_division=0,
            ),
            "recall_macro": recall_score(
                group["actual"],
                group["predicted"],
                average="macro",
                labels=CLASS_LABELS,
                zero_division=0,
            ),
            "f1_macro": f1_score(
                group["actual"],
                group["predicted"],
                average="macro",
                labels=CLASS_LABELS,
                zero_division=0,
            ),
        })

    product_df = pd.DataFrame(results)

    product_df.to_csv(
        REPORT_DIR / "product_wise_metrics.csv",
        index=False,
    )

    print("\nPRODUCT-WISE PERFORMANCE")
    print("-" * 65)

    print(product_df.round(4).to_string(index=False))


def save_prediction_analysis(
    y_test,
    predictions,
    probability_df,
    confidence,
    original_test,
):
    """Save predictions, confidence and misclassified records."""

    prediction_df = pd.DataFrame({
        "actual_risk": y_test.reset_index(drop=True),
        "predicted_risk": predictions,
        "prediction_confidence": confidence,
        "product_type": (
            original_test["product_type"].reset_index(drop=True)
        ),
    })

    prediction_df = pd.concat(
        [
            prediction_df,
            probability_df.reset_index(drop=True),
        ],
        axis=1,
    )

    prediction_df["is_correct"] = (
        prediction_df["actual_risk"]
        == prediction_df["predicted_risk"]
    )

    prediction_df.to_csv(
        REPORT_DIR / "prediction_analysis.csv",
        index=False,
    )

    mistakes = prediction_df[
        ~prediction_df["is_correct"]
    ]

    mistakes.to_csv(
        REPORT_DIR / "misclassified_records.csv",
        index=False,
    )

    print("\nPREDICTION CONFIDENCE")
    print("-" * 45)
    print(
        "Mean confidence:",
        round(prediction_df["prediction_confidence"].mean(), 4),
    )

    print(
        "Low confidence predictions (< 0.60):",
        int((prediction_df["prediction_confidence"] < 0.60).sum()),
    )

    print(
        "Correct predictions:",
        int(prediction_df["is_correct"].sum()),
    )

    print(
        "Incorrect predictions:",
        len(mistakes),
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FRESHGUARD AI - SPOILAGE CLASSIFIER EVALUATION")
    print("=" * 60)

    model, X_test, y_test, original_test = load_artifacts()

    print("Testing records:", len(X_test))
    print("Input features:", len(X_test.columns))

    predictions, probability_df, confidence = (
        generate_predictions(model, X_test)
    )

    evaluate_overall(y_test, predictions)

    save_confusion_matrix(
        y_test,
        predictions,
    )

    save_classification_report(
        y_test,
        predictions,
    )

    analyze_feature_importance(
        model,
        X_test.columns.tolist(),
    )

    evaluate_by_product(
        y_test,
        predictions,
        original_test,
    )

    save_prediction_analysis(
        y_test,
        predictions,
        probability_df,
        confidence,
        original_test,
    )

    print("\n" + "=" * 60)
    print("SPOILAGE CLASSIFIER EVALUATION COMPLETED!")
    print("Reports saved at:", REPORT_DIR)
    print("Plots saved at:", PLOT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
