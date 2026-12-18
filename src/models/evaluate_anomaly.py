
"""
FreshGuard AI
Phase 4 - Module 4.7
Anomaly Model Evaluation, Feature Importance and Threshold Tuning

Workflow:
1. Load the selected anomaly classifier.
2. Create a validation split from training data.
3. Tune the classification threshold using validation data.
4. Refit the model on all training data.
5. Evaluate once on the held-out test data.
6. Save metrics, predictions, feature importance and plots.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "anomaly"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "anomaly"
    / "best_anomaly_detector.joblib"
)

MODEL_DIR = PROJECT_ROOT / "models" / "anomaly"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "anomaly_evaluation"
)

PLOT_DIR = REPORT_DIR / "plots"

TARGET = "is_anomaly"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


def load_data():
    """Load training and held-out testing datasets."""

    train_path = DATA_DIR / "train_transformed.csv"
    test_path = DATA_DIR / "test_transformed.csv"

    for file_path in [train_path, test_path, MODEL_FILE]:
        if not file_path.exists():
            raise FileNotFoundError(file_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    X_test = X_test.reindex(columns=X_train.columns)

    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training target must contain classes 0 and 1.")

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Testing target must contain classes 0 and 1.")

    selected_model = joblib.load(MODEL_FILE)

    print("=" * 65)
    print("FRESHGUARD AI - ANOMALY MODEL EVALUATION")
    print("=" * 65)

    print("Selected model:", type(selected_model).__name__)
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", len(X_train.columns))

    return selected_model, X_train, X_test, y_train, y_test


def tune_threshold(model, X_train, y_train):
    """
    Tune threshold on a validation subset of training data.

    The held-out test dataset is not used for threshold selection.
    """

    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    validation_model = clone(model)

    validation_model.fit(X_fit, y_fit)

    anomaly_class_index = list(
        validation_model.classes_
    ).index(1)

    validation_probabilities = (
        validation_model.predict_proba(X_validation)[
            :, anomaly_class_index
        ]
    )

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_probabilities,
    )

    # The final precision/recall point has no corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    f1_values = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    if len(thresholds) == 0:
        raise ValueError("No thresholds were generated.")

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    validation_results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1": f1_values,
    })

    validation_results.to_csv(
        REPORT_DIR / "threshold_validation_results.csv",
        index=False,
    )

    print("\nVALIDATION THRESHOLD TUNING")
    print("-" * 50)
    print("Validation records:", len(X_validation))
    print("Best threshold:", round(best_threshold, 4))
    print("Validation precision:", round(precision[best_index], 4))
    print("Validation recall:", round(recall[best_index], 4))
    print("Validation F1:", round(f1_values[best_index], 4))

    return best_threshold


def evaluate_final_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    threshold,
):
    """Refit on full training data and evaluate on test data."""

    final_model = clone(model)

    final_model.fit(X_train, y_train)

    anomaly_class_index = list(
        final_model.classes_
    ).index(1)

    probabilities = final_model.predict_proba(
        X_test
    )[:, anomaly_class_index]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "average_precision": average_precision_score(
            y_test,
            probabilities,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            probabilities,
        ),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
    }

    pd.DataFrame([metrics]).to_csv(
        REPORT_DIR / "final_anomaly_metrics.csv",
        index=False,
    )

    joblib.dump(
        final_model,
        MODEL_DIR / "best_anomaly_detector_tuned.joblib",
    )

    print("\nFINAL TEST PERFORMANCE")
    print("-" * 50)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    return final_model, probabilities, predictions, metrics


def save_confusion_matrix(y_test, predictions):
    """Save the final confusion matrix."""

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Normal", "Actual Anomaly"],
        columns=["Predicted Normal", "Predicted Anomaly"],
    )

    matrix_df.to_csv(
        REPORT_DIR / "final_confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Normal", "Anomaly"],
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title("Final Anomaly Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "final_confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    print("\nFINAL CONFUSION MATRIX")
    print(matrix_df)


def save_classification_report(y_test, predictions):
    """Save detailed classification metrics."""

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "final_classification_report.csv"
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        )
    )


def analyze_feature_importance(model, feature_names):
    """Extract feature importance or coefficient strength."""

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_type = "Random Forest / Extra Trees importance"

    elif hasattr(model, "coef_"):
        importance = np.mean(
            np.abs(model.coef_),
            axis=0,
        )
        importance_type = "Mean absolute Logistic Regression coefficient"

    else:
        print("\nFeature importance is unavailable for this model.")
        return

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

    plt.xlabel(importance_type)
    plt.title("Top 15 Anomaly Detection Features")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "feature_importance.png",
        dpi=300,
    )

    plt.close()

    print("\nTOP 10 IMPORTANT FEATURES")
    print(importance_df.head(10).to_string(index=False))


def save_prediction_report(
    y_test,
    probabilities,
    predictions,
    threshold,
):
    """Save predictions and identify missed anomalies."""

    prediction_df = pd.DataFrame({
        "actual_anomaly": y_test.to_numpy(),
        "predicted_anomaly": predictions,
        "anomaly_probability": probabilities,
        "threshold": threshold,
    })

    prediction_df["is_correct"] = (
        prediction_df["actual_anomaly"]
        == prediction_df["predicted_anomaly"]
    )

    prediction_df.to_csv(
        REPORT_DIR / "final_anomaly_predictions.csv",
        index=False,
    )

    missed_anomalies = prediction_df[
        (prediction_df["actual_anomaly"] == 1)
        & (prediction_df["predicted_anomaly"] == 0)
    ]

    false_alarms = prediction_df[
        (prediction_df["actual_anomaly"] == 0)
        & (prediction_df["predicted_anomaly"] == 1)
    ]

    missed_anomalies.to_csv(
        REPORT_DIR / "missed_anomalies.csv",
        index=False,
    )

    false_alarms.to_csv(
        REPORT_DIR / "false_alarms.csv",
        index=False,
    )

    print("\nERROR ANALYSIS")
    print("-" * 50)
    print("Missed anomalies:", len(missed_anomalies))
    print("False alarms:", len(false_alarms))


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    (
        model,
        X_train,
        X_test,
        y_train,
        y_test,
    ) = load_data()

    threshold = tune_threshold(
        model,
        X_train,
        y_train,
    )

    (
        final_model,
        probabilities,
        predictions,
        metrics,
    ) = evaluate_final_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        threshold,
    )

    save_confusion_matrix(
        y_test,
        predictions,
    )

    save_classification_report(
        y_test,
        predictions,
    )

    analyze_feature_importance(
        final_model,
        X_train.columns.tolist(),
    )

    save_prediction_report(
        y_test,
        probabilities,
        predictions,
        threshold,
    )

    print("\n" + "=" * 65)
    print("MODULE 4.7 COMPLETED!")
    print("Reports saved at:", REPORT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
