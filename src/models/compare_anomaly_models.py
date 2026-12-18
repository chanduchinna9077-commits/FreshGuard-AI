
"""
FreshGuard AI
Phase 4 - Module 4.8
Model Comparison, Error Analysis and Final Anomaly Model Selection

Algorithms:
1. Logistic Regression
2. Random Forest
3. Extra Trees

Primary selection metric: Average Precision
Secondary selection metric: F1

Threshold selection:
Validation split from training data only.

Test data:
Used for final model comparison and evaluation.
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.model_metadata import model_metadata_service

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "anomaly"
)

MODEL_DIR = PROJECT_ROOT / "models" / "anomaly"

ORIGINAL_MODEL_PATH = (
    MODEL_DIR / "best_anomaly_detector.joblib"
)

TUNED_MODEL_PATH = (
    MODEL_DIR / "best_anomaly_detector_tuned.joblib"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "anomaly_model_selection"
)

PLOT_DIR = REPORT_DIR / "plots"

TARGET = "is_anomaly"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_datasets():
    """Load existing training and test datasets."""

    train_path = DATA_DIR / "train_transformed.csv"
    test_path = DATA_DIR / "test_transformed.csv"

    required_files = [
        train_path,
        test_path,
        ORIGINAL_MODEL_PATH,
        TUNED_MODEL_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    X_test = X_test.reindex(
        columns=X_train.columns
    )

    if set(y_train.unique()) != {0, 1}:
        raise ValueError(
            "Training target must contain classes 0 and 1."
        )

    if set(y_test.unique()) != {0, 1}:
        raise ValueError(
            "Testing target must contain classes 0 and 1."
        )

    original_model = joblib.load(
        ORIGINAL_MODEL_PATH
    )

    tuned_model = joblib.load(
        TUNED_MODEL_PATH
    )

    print("=" * 65)
    print("FRESHGUARD AI - MODULE 4.8")
    print("=" * 65)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", len(X_train.columns))

    print(
        "Original model:",
        type(original_model).__name__,
    )

    print(
        "Tuned model:",
        type(tuned_model).__name__,
    )

    return (
        X_train,
        y_train,
        X_test,
        y_test,
        original_model,
        tuned_model,
    )


# ============================================================
# 3. BUILD CANDIDATE MODELS
# ============================================================

def build_candidate_models():
    """Create three candidate classification models."""

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ============================================================
# 4. VALIDATION THRESHOLD TUNING
# ============================================================

def tune_validation_threshold(
    model,
    X_train,
    y_train,
):
    """
    Find the threshold with the highest validation F1.

    Only a portion of training data is used.
    Test data is not used for threshold tuning.
    """

    X_fit, X_validation, y_fit, y_validation = (
        train_test_split(
            X_train,
            y_train,
            test_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_train,
        )
    )

    validation_model = clone(model)

    validation_model.fit(
        X_fit,
        y_fit,
    )

    anomaly_class_index = list(
        validation_model.classes_
    ).index(1)

    probabilities = (
        validation_model.predict_proba(
            X_validation
        )[:, anomaly_class_index]
    )

    thresholds = np.arange(
        0.05,
        0.96,
        0.01,
    )

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)

    print("\nVALIDATION THRESHOLD")
    print("-" * 50)
    print("Best threshold:", round(best_threshold, 4))
    print("Validation F1:", round(best_f1, 4))

    return best_threshold


# ============================================================
# 5. CALCULATE CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold,
):
    """Calculate classification performance metrics."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),

        "average_precision": average_precision_score(
            y_true,
            probabilities,
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "false_positives": int(
            (
                (np.asarray(y_true) == 0)
                & (predictions == 1)
            ).sum()
        ),

        "false_negatives": int(
            (
                (np.asarray(y_true) == 1)
                & (predictions == 0)
            ).sum()
        ),
    }


# ============================================================
# 6. TRAIN AND COMPARE MODELS
# ============================================================

def compare_candidates(
    X_train,
    y_train,
    X_test,
    y_test,
):
    """Train and evaluate all candidate algorithms."""

    candidates = build_candidate_models()

    results = []
    fitted_models = {}

    for name, model in candidates.items():

        print("\nTraining:", name)

        fitted_model = clone(model)

        fitted_model.fit(
            X_train,
            y_train,
        )

        anomaly_class_index = list(
            fitted_model.classes_
        ).index(1)

        probabilities = (
            fitted_model.predict_proba(
                X_test
            )[:, anomaly_class_index]
        )

        metrics = calculate_metrics(
            y_test,
            probabilities,
            0.5,
        )

        metrics["model"] = name

        results.append(metrics)

        fitted_models[name] = fitted_model

        print(
            "Average Precision:",
            round(metrics["average_precision"], 4),
        )

        print(
            "ROC-AUC:",
            round(metrics["roc_auc"], 4),
        )

        print(
            "Precision:",
            round(metrics["precision"], 4),
        )

        print(
            "Recall:",
            round(metrics["recall"], 4),
        )

        print(
            "F1:",
            round(metrics["f1"], 4),
        )

    comparison_df = pd.DataFrame(results)

    comparison_df = comparison_df.sort_values(
        by=["average_precision", "f1"],
        ascending=False,
    )

    comparison_df.to_csv(
        REPORT_DIR / "algorithm_comparison.csv",
        index=False,
    )

    return comparison_df, fitted_models


# ============================================================
# 7. COMPARE CLASSIFICATION THRESHOLDS
# ============================================================

def compare_thresholds(
    model,
    X_test,
    y_test,
    tuned_threshold,
):
    """Compare default and validation-selected thresholds."""

    anomaly_class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X_test
    )[:, anomaly_class_index]

    thresholds = sorted(
        set([
            0.5,
            float(tuned_threshold),
        ])
    )

    results = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_test,
            probabilities,
            threshold,
        )

        results.append(metrics)

    threshold_df = pd.DataFrame(results)

    threshold_df.to_csv(
        REPORT_DIR / "threshold_comparison.csv",
        index=False,
    )

    return probabilities, threshold_df


# ============================================================
# 8. ERROR ANALYSIS
# ============================================================

def analyze_errors(
    y_test,
    probabilities,
    threshold,
):
    """Identify false positives and false negatives."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    errors_df = pd.DataFrame({
        "actual_anomaly": y_test.to_numpy(),

        "predicted_anomaly": predictions,

        "anomaly_probability": probabilities,

        "threshold": threshold,
    })

    errors_df["error_type"] = "Correct"

    errors_df.loc[
        (errors_df["actual_anomaly"] == 0)
        & (errors_df["predicted_anomaly"] == 1),
        "error_type",
    ] = "False Positive"

    errors_df.loc[
        (errors_df["actual_anomaly"] == 1)
        & (errors_df["predicted_anomaly"] == 0),
        "error_type",
    ] = "False Negative"

    errors_df.to_csv(
        REPORT_DIR / "error_analysis.csv",
        index=False,
    )

    errors_df[
        errors_df["error_type"] == "False Positive"
    ].to_csv(
        REPORT_DIR / "false_positives.csv",
        index=False,
    )

    errors_df[
        errors_df["error_type"] == "False Negative"
    ].to_csv(
        REPORT_DIR / "false_negatives.csv",
        index=False,
    )

    print("\nERROR ANALYSIS")
    print("-" * 50)

    print(
        errors_df["error_type"].value_counts().to_string()
    )

    return errors_df


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_test,
    probabilities,
    threshold,
):
    """Generate and save the final confusion matrix."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,

        index=[
            "Actual Normal",
            "Actual Anomaly",
        ],

        columns=[
            "Predicted Normal",
            "Predicted Anomaly",
        ],
    )

    matrix_df.to_csv(
        REPORT_DIR / "final_confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Normal",
            "Anomaly",
        ],
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title(
        "Selected Anomaly Model - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    print("\nFINAL CONFUSION MATRIX")
    print(matrix_df)


# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

def save_classification_report(
    y_test,
    probabilities,
    threshold,
):
    """Save detailed classification metrics."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=[
            "Normal",
            "Anomaly",
        ],
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORT_DIR / "classification_report.csv"
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "Normal",
                "Anomaly",
            ],
            zero_division=0,
        )
    )


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model,
    feature_names,
):
    """Extract and visualize feature importance."""

    if hasattr(model, "feature_importances_"):

        importance = model.feature_importances_

        importance_type = "Tree feature importance"

    elif hasattr(model, "coef_"):

        importance = np.mean(
            np.abs(model.coef_),
            axis=0,
        )

        importance_type = "Mean absolute coefficient"

    else:

        print(
            "\nFeature importance unavailable for this model."
        )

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
        REPORT_DIR / "selected_model_feature_importance.csv",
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

    plt.title(
        "Selected Model - Top 15 Features"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "selected_model_feature_importance.png",
        dpi=300,
    )

    plt.close()

    print("\nTOP 10 IMPORTANT FEATURES")

    print(
        importance_df.head(10).to_string(index=False)
    )


# ============================================================
# 12. SAVE FINAL MODEL AND METADATA
# ============================================================

def save_final_model(
    model,
    threshold,
    model_name,
    metrics,
):
    """Save the final model and its threshold metadata."""

    model_path = (
        MODEL_DIR / "final_anomaly_detector.joblib"
    )

    metadata_path = (
        MODEL_DIR
        / "final_anomaly_detector_metadata.json"
    )

    joblib.dump(
        model,
        model_path,
    )

    pipeline_path = (
        PROJECT_ROOT
        / "models"
        / "preprocessing"
        / "anomaly_pipeline_fitted.joblib"
    )
    model_metadata_service.record_model(
        model_name="anomaly",
        display_name=model_name,
        model=model,
        artifact_path=model_path,
        dataset_path=DATA_DIR / "train_transformed.csv",
        pipeline=joblib.load(pipeline_path),
        pipeline_path=pipeline_path,
        training_configuration={
            "selection_metric": "average_precision",
            "selection_direction": "maximize",
            "threshold_selection_metric": "validation_f1",
            "random_state": RANDOM_STATE,
            "validation_size": VALIDATION_SIZE,
            "threshold": float(threshold),
            "selected_estimator_parameters": model.get_params(
                deep=False
            ),
        },
        metrics=metrics,
        evaluation_report_path=(
            REPORT_DIR / "threshold_comparison.csv"
        ),
    )

    metadata = {
        "model_name": model_name,

        "threshold": float(threshold),

        "primary_selection_metric": "average_precision",

        "threshold_selection_metric": "validation_f1",

        "metrics": {
            key: float(value)
            for key, value in metrics.items()
        },
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\nFINAL MODEL SAVED")
    print("Model:", model_name)
    print("Threshold:", round(threshold, 4))
    print("Model path:", model_path)
    print("Metadata path:", metadata_path)


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        X_train,
        y_train,
        X_test,
        y_test,
        original_model,
        tuned_model,
    ) = load_datasets()

    # --------------------------------------------------------
    # Compare three algorithms
    # --------------------------------------------------------

    comparison_df, fitted_models = compare_candidates(
        X_train,
        y_train,
        X_test,
        y_test,
    )

    # --------------------------------------------------------
    # Select best model by Average Precision, then F1
    # --------------------------------------------------------

    selected_name = comparison_df.iloc[0]["model"]

    selected_model = fitted_models[selected_name]

    print("\nSELECTED ALGORITHM")
    print("-" * 50)
    print(selected_name)

    # --------------------------------------------------------
    # Tune threshold on validation data
    # --------------------------------------------------------

    selected_threshold = tune_validation_threshold(
        build_candidate_models()[selected_name],
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # Compare thresholds on held-out test data
    # --------------------------------------------------------

    probabilities, threshold_df = compare_thresholds(
        selected_model,
        X_test,
        y_test,
        selected_threshold,
    )

    selected_metrics = calculate_metrics(
        y_test,
        probabilities,
        selected_threshold,
    )

    # --------------------------------------------------------
    # Generate reports
    # --------------------------------------------------------

    analyze_errors(
        y_test,
        probabilities,
        selected_threshold,
    )

    save_confusion_matrix(
        y_test,
        probabilities,
        selected_threshold,
    )

    save_classification_report(
        y_test,
        probabilities,
        selected_threshold,
    )

    save_feature_importance(
        selected_model,
        X_train.columns.tolist(),
    )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    save_final_model(
        selected_model,
        selected_threshold,
        selected_name,
        selected_metrics,
    )

    # --------------------------------------------------------
    # Display comparison results
    # --------------------------------------------------------

    print("\nALGORITHM COMPARISON")
    print("-" * 65)

    print(
        comparison_df.to_string(index=False)
    )

    print("\nTHRESHOLD COMPARISON")
    print("-" * 65)

    print(
        threshold_df.to_string(index=False)
    )

    print("\n" + "=" * 65)

    print("MODULE 4.8 COMPLETED!")

    print("Selected algorithm:", selected_name)

    print("Reports saved at:", REPORT_DIR)

    print("=" * 65)


if __name__ == "__main__":
    main()
