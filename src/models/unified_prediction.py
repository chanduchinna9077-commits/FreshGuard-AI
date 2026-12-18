
"""
FreshGuard AI
Phase 4 - Module 4.11
Unified ML Prediction Engine

Connects:
1. Shelf-life regression model
2. Spoilage risk classification model
3. Environmental anomaly detection model

Input:
Engineered food-storage dataset.

Output:
One unified prediction report containing all three predictions.

IMPORTANT:
Each model uses its own fitted preprocessing pipeline.
Target columns and unavailable features are excluded.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "freshguard_engineered.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

PREPROCESSING_DIR = (
    MODEL_DIR / "preprocessing"
)

REGRESSION_MODEL_PATH = (
    MODEL_DIR
    / "regression"
    / "best_shelf_life_model.joblib"
)

CLASSIFICATION_MODEL_PATH = (
    MODEL_DIR
    / "classification"
    / "best_spoilage_classifier.joblib"
)

ANOMALY_MODEL_PATH = (
    MODEL_DIR
    / "anomaly"
    / "final_anomaly_detector.joblib"
)

REGRESSION_PIPELINE_PATH = (
    PREPROCESSING_DIR
    / "regression_pipeline_fitted.joblib"
)

CLASSIFICATION_PIPELINE_PATH = (
    PREPROCESSING_DIR
    / "classification_pipeline_fitted.joblib"
)

ANOMALY_PIPELINE_PATH = (
    PREPROCESSING_DIR
    / "anomaly_pipeline_fitted.joblib"
)

ANOMALY_METADATA_PATH = (
    MODEL_DIR
    / "anomaly"
    / "final_anomaly_detector_metadata.json"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "unified_predictions"
)

OUTPUT_FILE = (
    REPORT_DIR / "freshguard_unified_predictions.csv"
)

SUMMARY_FILE = (
    REPORT_DIR / "prediction_summary.json"
)

BATCH_SIZE = 1000

RANDOM_STATE = 42


# ============================================================
# 2. LOAD INPUT DATA
# ============================================================

def load_input_data():
    """Load engineered food-storage records."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError(
            "Input dataset is empty."
        )

    print("=" * 70)
    print("FRESHGUARD AI - UNIFIED ML PREDICTION ENGINE")
    print("=" * 70)

    print("Input file:", INPUT_FILE)
    print("Records:", len(df))
    print("Columns:", len(df.columns))

    return df


# ============================================================
# 3. LOAD ALL MODELS
# ============================================================

def load_models():
    """Load all three trained ML models."""

    model_paths = {
        "regression": REGRESSION_MODEL_PATH,
        "classification": CLASSIFICATION_MODEL_PATH,
        "anomaly": ANOMALY_MODEL_PATH,
    }

    models = {}

    for name, path in model_paths.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} model not found: {path}"
            )

        models[name] = joblib.load(path)

        print(
            f"Loaded {name} model:",
            type(models[name]).__name__,
        )

    return models


# ============================================================
# 4. LOAD FITTED PREPROCESSING PIPELINES
# ============================================================

def load_preprocessing_pipelines():
    """Load the three fitted preprocessing pipelines."""

    pipeline_paths = {
        "regression": REGRESSION_PIPELINE_PATH,
        "classification": CLASSIFICATION_PIPELINE_PATH,
        "anomaly": ANOMALY_PIPELINE_PATH,
    }

    pipelines = {}

    for name, path in pipeline_paths.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} preprocessing pipeline not found: {path}"
            )

        pipelines[name] = joblib.load(path)

        print(
            f"Loaded {name} preprocessing pipeline."
        )

    return pipelines


# ============================================================
# 5. LOAD ANOMALY THRESHOLD
# ============================================================

def load_anomaly_threshold():
    """Load the threshold selected during Module 4.8."""

    if not ANOMALY_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly metadata not found: {ANOMALY_METADATA_PATH}"
        )

    with open(
        ANOMALY_METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    threshold = float(metadata["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Anomaly threshold must be between 0 and 1."
        )

    print("Anomaly threshold:", threshold)

    return threshold


# ============================================================
# 6. PREPARE INPUT FEATURES FOR EACH MODEL
# ============================================================

def prepare_model_features(
    input_df,
    pipeline,
    model_name,
):
    """
    Select the exact raw feature columns expected by
    the corresponding fitted preprocessing pipeline.
    """

    if not hasattr(pipeline, "feature_names_in_"):
        raise ValueError(
            f"{model_name} pipeline does not expose "
            "feature_names_in_. Cannot safely align inputs."
        )

    expected_features = list(
        pipeline.feature_names_in_
    )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"{model_name} is missing input features: "
            + ", ".join(missing_features)
        )

    X = input_df[expected_features].copy()

    if X.isnull().any().any():
        raise ValueError(
            f"{model_name} input contains missing values."
        )

    return X


# ============================================================
# 7. TRANSFORM INPUT DATA
# ============================================================

def transform_features(
    input_df,
    pipeline,
    model_name,
):
    """Apply the corresponding fitted preprocessing pipeline."""

    X = prepare_model_features(
        input_df,
        pipeline,
        model_name,
    )

    transformed = pipeline.transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed)

    if not np.isfinite(transformed).all():
        raise ValueError(
            f"{model_name} preprocessing produced invalid values."
        )

    return transformed


# ============================================================
# 8. SHELF-LIFE PREDICTION
# ============================================================

def predict_shelf_life(
    model,
    pipeline,
    input_df,
):
    """Predict remaining shelf life in days."""

    print("\nRunning shelf-life prediction...")

    transformed = transform_features(
        input_df,
        pipeline,
        "regression",
    )

    predictions = []

    for start in range(
        0,
        len(transformed),
        BATCH_SIZE,
    ):

        batch = transformed[
            start:start + BATCH_SIZE
        ]

        batch_predictions = model.predict(batch)

        predictions.extend(
            batch_predictions.tolist()
        )

    predictions = np.asarray(predictions)

    # Shelf life cannot be negative.
    predictions = np.maximum(
        predictions,
        0,
    )

    print("Shelf-life predictions completed.")

    return predictions


# ============================================================
# 9. SPOILAGE RISK PREDICTION
# ============================================================

def predict_spoilage_risk(
    model,
    pipeline,
    input_df,
):
    """Predict spoilage risk category and probabilities."""

    print("\nRunning spoilage risk prediction...")

    transformed = transform_features(
        input_df,
        pipeline,
        "classification",
    )

    predictions = []
    probability_batches = []

    for start in range(
        0,
        len(transformed),
        BATCH_SIZE,
    ):

        batch = transformed[
            start:start + BATCH_SIZE
        ]

        batch_predictions = model.predict(batch)

        batch_probabilities = model.predict_proba(
            batch
        )

        predictions.extend(
            batch_predictions.tolist()
        )

        probability_batches.append(
            batch_probabilities
        )

    probabilities = np.vstack(
        probability_batches
    )

    probability_df = pd.DataFrame(
        probabilities,
        columns=[
            f"spoilage_probability_{label}"
            for label in model.classes_
        ],
    )

    maximum_probability = probabilities.max(axis=1)

    print("Spoilage risk predictions completed.")

    return (
        np.asarray(predictions),
        probability_df,
        maximum_probability,
    )


# ============================================================
# 10. ENVIRONMENTAL ANOMALY PREDICTION
# ============================================================

def predict_environmental_anomaly(
    model,
    pipeline,
    input_df,
    threshold,
):
    """Predict environmental anomalies using Extra Trees."""

    print("\nRunning environmental anomaly detection...")

    transformed = transform_features(
        input_df,
        pipeline,
        "anomaly",
    )

    anomaly_class_index = list(
        model.classes_
    ).index(1)

    probability_batches = []

    for start in range(
        0,
        len(transformed),
        BATCH_SIZE,
    ):

        batch = transformed[
            start:start + BATCH_SIZE
        ]

        probabilities = model.predict_proba(
            batch
        )[:, anomaly_class_index]

        probability_batches.extend(
            probabilities.tolist()
        )

    probabilities = np.asarray(
        probability_batches
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print("Environmental anomaly predictions completed.")

    return predictions, probabilities


# ============================================================
# 11. BUILD UNIFIED PREDICTION REPORT
# ============================================================

def build_unified_report(
    input_df,
    shelf_life_predictions,
    spoilage_predictions,
    spoilage_probabilities,
    spoilage_confidence,
    anomaly_predictions,
    anomaly_probabilities,
    threshold,
):
    """Combine predictions from all three ML models."""

    result_df = input_df.copy()

    result_df["predicted_remaining_shelf_life_days"] = (
        shelf_life_predictions
    )

    result_df["predicted_spoilage_risk"] = (
        spoilage_predictions
    )

    result_df["spoilage_prediction_confidence"] = (
        spoilage_confidence
    )

    result_df = pd.concat(
        [
            result_df.reset_index(drop=True),
            spoilage_probabilities.reset_index(drop=True),
        ],
        axis=1,
    )

    result_df["predicted_environmental_anomaly"] = (
        anomaly_predictions
    )

    result_df["environmental_anomaly_probability"] = (
        anomaly_probabilities
    )

    result_df["anomaly_threshold"] = threshold

    result_df["environmental_status"] = np.where(
        anomaly_predictions == 1,
        "Anomaly Detected",
        "Normal",
    )

    return result_df


# ============================================================
# 12. GENERATE UNIFIED OPERATIONAL SUMMARY
# ============================================================

def generate_summary(result_df):
    """Generate high-level model prediction statistics."""

    total_records = len(result_df)

    anomaly_count = int(
        (
            result_df[
                "predicted_environmental_anomaly"
            ] == 1
        ).sum()
    )

    summary = {
        "total_records": total_records,

        "average_predicted_shelf_life_days": round(
            float(
                result_df[
                    "predicted_remaining_shelf_life_days"
                ].mean()
            ),
            3,
        ),

        "predicted_spoilage_risk_distribution": {
            str(key): int(value)
            for key, value in (
                result_df[
                    "predicted_spoilage_risk"
                ].value_counts().items()
            )
        },

        "environmental_anomaly_records": anomaly_count,

        "environmental_normal_records": (
            total_records - anomaly_count
        ),

        "environmental_anomaly_percentage": round(
            anomaly_count / total_records * 100,
            2,
        ),

        "average_anomaly_probability": round(
            float(
                result_df[
                    "environmental_anomaly_probability"
                ].mean()
            ),
            4,
        ),

        "average_spoilage_confidence": round(
            float(
                result_df[
                    "spoilage_prediction_confidence"
                ].mean()
            ),
            4,
        ),
    }

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nUNIFIED PREDICTION SUMMARY")
    print("-" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

def save_outputs(result_df):
    """Save the complete unified prediction report."""

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nUNIFIED PREDICTION REPORT SAVED")
    print(OUTPUT_FILE)


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load input data
    input_df = load_input_data()

    # Load models
    models = load_models()

    # Load fitted preprocessing pipelines
    pipelines = load_preprocessing_pipelines()

    # Load anomaly threshold
    anomaly_threshold = load_anomaly_threshold()

    # Shelf-life prediction
    shelf_life_predictions = predict_shelf_life(
        models["regression"],
        pipelines["regression"],
        input_df,
    )

    # Spoilage risk prediction
    (
        spoilage_predictions,
        spoilage_probabilities,
        spoilage_confidence,
    ) = predict_spoilage_risk(
        models["classification"],
        pipelines["classification"],
        input_df,
    )

    # Environmental anomaly prediction
    (
        anomaly_predictions,
        anomaly_probabilities,
    ) = predict_environmental_anomaly(
        models["anomaly"],
        pipelines["anomaly"],
        input_df,
        anomaly_threshold,
    )

    # Combine predictions
    result_df = build_unified_report(
        input_df,
        shelf_life_predictions,
        spoilage_predictions,
        spoilage_probabilities,
        spoilage_confidence,
        anomaly_predictions,
        anomaly_probabilities,
        anomaly_threshold,
    )

    # Save results
    save_outputs(result_df)

    # Generate summary
    generate_summary(result_df)

    # Display sample
    print("\nSAMPLE UNIFIED PREDICTIONS")
    print("-" * 70)

    display_columns = [
        "predicted_remaining_shelf_life_days",
        "predicted_spoilage_risk",
        "predicted_environmental_anomaly",
        "environmental_anomaly_probability",
    ]

    if "batch_id" in result_df.columns:
        display_columns.insert(0, "batch_id")

    print(
        result_df[display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("MODULE 4.11 COMPLETED!")
    print("Unified report:", OUTPUT_FILE)
    print("Summary:", SUMMARY_FILE)
    print("=" * 70)


if __name__ == "__main__":
    main()
