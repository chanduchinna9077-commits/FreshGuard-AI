
"""
FreshGuard AI
Phase 4 - Module 4.4
Spoilage Risk Classification

Algorithms:
1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

Evaluation:
- Accuracy
- Precision
- Recall
- Macro F1
- Confusion Matrix

Target:
spoilage_risk: Low, Medium, High
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.model_metadata import model_metadata_service

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "classification"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "classification"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "classification_evaluation"
)

TARGET = "spoilage_risk"

RANDOM_STATE = 42

CLASS_LABELS = ["Low", "Medium", "High"]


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
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    X_test = X_test.reindex(columns=X_train.columns)

    if set(y_train.unique()) != set(CLASS_LABELS):
        raise ValueError("Unexpected training target classes.")

    print("=" * 60)
    print("FRESHGUARD AI - SPOILAGE RISK CLASSIFICATION")
    print("=" * 60)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", len(X_train.columns))

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    return X_train, X_test, y_train, y_test


def create_models():
    """Create classification models."""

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

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(model, X_test, y_test):
    """Calculate classification evaluation metrics."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    return predictions, accuracy, precision, recall, f1


def train_models(X_train, X_test, y_train, y_test):
    """Train and compare all classification algorithms."""

    models = create_models()

    results = []
    trained_models = {}

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        model.fit(X_train, y_train)

        predictions, accuracy, precision, recall, f1 = (
            evaluate_model(model, X_test, y_test)
        )

        trained_models[model_name] = model

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        })

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("Macro F1:", round(f1, 4))

    return results, trained_models


def save_evaluation(
    results,
    trained_models,
    X_test,
    y_test,
):
    """Save model comparison, reports and best model."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    # Select based on macro F1, not accuracy alone.
    results_df = results_df.sort_values(
        by="f1_macro",
        ascending=False,
    )

    results_path = (
        REPORT_DIR / "spoilage_model_comparison.csv"
    )

    results_df.to_csv(results_path, index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]

    model_path = (
        MODEL_DIR / "best_spoilage_classifier.joblib"
    )

    joblib.dump(best_model, model_path)

    pipeline_path = (
        PROJECT_ROOT
        / "models"
        / "preprocessing"
        / "classification_pipeline_fitted.joblib"
    )
    best_result = results_df.iloc[0].to_dict()
    model_metadata_service.record_model(
        model_name="classification",
        display_name=best_model_name,
        model=best_model,
        artifact_path=model_path,
        dataset_path=DATA_DIR / "train_transformed.csv",
        pipeline=joblib.load(pipeline_path),
        pipeline_path=pipeline_path,
        training_configuration={
            "selection_metric": "f1_macro",
            "selection_direction": "maximize",
            "candidate_models": list(trained_models),
            "selected_estimator_parameters": best_model.get_params(
                deep=False
            ),
        },
        metrics={
            key: value
            for key, value in best_result.items()
            if key != "model"
        },
        evaluation_report_path=results_path,
    )

    predictions = best_model.predict(X_test)

    prediction_report = pd.DataFrame({
        "actual_risk": y_test.to_numpy(),
        "predicted_risk": predictions,
    })

    prediction_report.to_csv(
        REPORT_DIR / "spoilage_predictions.csv",
        index=False,
    )

    # Detailed classification report.
    report_dict = classification_report(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        REPORT_DIR / "classification_report.csv"
    )

    # Confusion matrix.
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_LABELS,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_LABELS,
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("Spoilage Risk Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best_model_name)
    print("Selection metric: Macro F1-score")
    print("Saved model:", model_path)
    print("Comparison report:", results_path)

    print("\nBEST MODEL CLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )


def main():
    X_train, X_test, y_train, y_test = load_data()

    results, trained_models = train_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_evaluation(
        results,
        trained_models,
        X_test,
        y_test,
    )

    print("\n" + "=" * 60)
    print("MODULE 4.4 COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
