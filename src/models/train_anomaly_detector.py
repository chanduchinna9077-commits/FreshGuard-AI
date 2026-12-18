
"""
FreshGuard AI
Phase 4 - Module 4.6
Environmental Anomaly Detection

Models:
1. Logistic Regression
2. Random Forest Classifier
3. Extra Trees Classifier

Evaluation:
- Average Precision (PR-AUC)
- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion Matrix

Target:
is_anomaly: 0 = Normal, 1 = Anomaly
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
)

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "anomaly"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "anomaly"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "anomaly_evaluation"
)

TARGET = "is_anomaly"

RANDOM_STATE = 42


def load_data():
    """Load transformed training and testing datasets."""

    train_path = DATA_DIR / "train_transformed.csv"
    test_path = DATA_DIR / "test_transformed.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    X_test = X_test.reindex(columns=X_train.columns)

    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training data must contain both anomaly classes.")

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Testing data must contain both anomaly classes.")

    print("=" * 60)
    print("FRESHGUARD AI - ANOMALY DETECTION")
    print("=" * 60)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", len(X_train.columns))

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


def create_models():
    """Create anomaly classification models."""

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_model(model, X_test, y_test):
    """Calculate anomaly detection metrics."""

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    average_precision = average_precision_score(
        y_test,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    return {
        "predictions": predictions,
        "probabilities": probabilities,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train_models(X_train, X_test, y_train, y_test):
    """Train and compare all anomaly classifiers."""

    models = create_models()

    results = []
    trained_models = {}
    prediction_outputs = {}

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        model.fit(X_train, y_train)

        evaluation = evaluate_model(
            model,
            X_test,
            y_test,
        )

        trained_models[model_name] = model
        prediction_outputs[model_name] = evaluation

        results.append({
            "model": model_name,
            "average_precision": evaluation["average_precision"],
            "roc_auc": evaluation["roc_auc"],
            "precision": evaluation["precision"],
            "recall": evaluation["recall"],
            "f1": evaluation["f1"],
        })

        print(
            "Average Precision:",
            round(evaluation["average_precision"], 4),
        )
        print("ROC-AUC:", round(evaluation["roc_auc"], 4))
        print("Precision:", round(evaluation["precision"], 4))
        print("Recall:", round(evaluation["recall"], 4))
        print("F1-score:", round(evaluation["f1"], 4))

    return results, trained_models, prediction_outputs


def save_evaluation(
    results,
    trained_models,
    prediction_outputs,
    X_test,
    y_test,
):
    """Save comparison reports and selected anomaly model."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="average_precision",
        ascending=False,
    )

    comparison_path = (
        REPORT_DIR / "anomaly_model_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False,
    )

    best_model_name = results_df.iloc[0]["model"]

    best_model = trained_models[best_model_name]
    best_evaluation = prediction_outputs[best_model_name]

    model_path = (
        MODEL_DIR / "best_anomaly_detector.joblib"
    )

    joblib.dump(best_model, model_path)

    predictions = best_evaluation["predictions"]
    probabilities = best_evaluation["probabilities"]

    # Save detailed predictions.
    prediction_df = pd.DataFrame({
        "actual_anomaly": y_test.to_numpy(),
        "predicted_anomaly": predictions,
        "anomaly_probability": probabilities,
    })

    prediction_df["is_correct"] = (
        prediction_df["actual_anomaly"]
        == prediction_df["predicted_anomaly"]
    )

    prediction_path = (
        REPORT_DIR / "anomaly_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
    )

    # Save confusion matrix.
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
        REPORT_DIR / "confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Normal", "Anomaly"],
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title("Environmental Anomaly Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    # Save classification report.
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "classification_report.csv"
    )

    print("\n" + "=" * 60)
    print("ANOMALY MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best_model_name)
    print("Selection metric: Average Precision (PR-AUC)")
    print("Saved model:", model_path)
    print("Comparison report:", comparison_path)
    print("Prediction report:", prediction_path)

    print("\nBEST MODEL CONFUSION MATRIX")
    print(matrix_df)

    print("\nBEST MODEL CLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        )
    )


def main():
    X_train, X_test, y_train, y_test = load_data()

    results, trained_models, prediction_outputs = train_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_evaluation(
        results,
        trained_models,
        prediction_outputs,
        X_test,
        y_test,
    )

    print("\n" + "=" * 60)
    print("MODULE 4.6 COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
