
"""
FreshGuard AI
Phase 4 - Module 4.10
Anomaly Prediction Pipeline and Model Inference

Purpose:
1. Load the final trained anomaly detector.
2. Load its operating threshold.
3. Validate incoming transformed features.
4. Generate anomaly probabilities.
5. Classify records as normal or anomalous.
6. Assign operational risk labels.
7. Save predictions to CSV.

Input:
Existing transformed anomaly test dataset.

IMPORTANT:
This module expects transformed model features.
It does not perform raw-data preprocessing.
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

MODEL_DIR = PROJECT_ROOT / "models" / "anomaly"

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "anomaly"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "anomaly_inference"
)

MODEL_PATH = (
    MODEL_DIR / "final_anomaly_detector.joblib"
)

METADATA_PATH = (
    MODEL_DIR / "final_anomaly_detector_metadata.json"
)

INPUT_PATH = (
    DATA_DIR / "test_transformed.csv"
)

OUTPUT_PATH = (
    REPORT_DIR / "anomaly_predictions.csv"
)

SUMMARY_PATH = (
    REPORT_DIR / "prediction_summary.json"
)

TARGET = "is_anomaly"


# ============================================================
# 2. LOAD MODEL AND METADATA
# ============================================================

def load_model():
    """Load the final anomaly model and its metadata."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    threshold = float(metadata["threshold"])

    model_name = metadata["model_name"]

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Model threshold must be between 0 and 1."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Selected model does not support predict_proba."
        )

    if 1 not in model.classes_:
        raise ValueError(
            "Anomaly class 1 is missing from the model."
        )

    print("=" * 65)
    print("FRESHGUARD AI - ANOMALY INFERENCE")
    print("=" * 65)

    print("Model:", model_name)
    print("Threshold:", threshold)

    return model, metadata, threshold


# ============================================================
# 3. LOAD INPUT DATA
# ============================================================

def load_input_data():
    """Load transformed records for batch prediction."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    if df.empty:
        raise ValueError(
            "Input dataset is empty."
        )

    print("\nINPUT DATA")
    print("-" * 50)

    print("Input records:", len(df))
    print("Input columns:", len(df.columns))

    return df


# ============================================================
# 4. VALIDATE AND PREPARE FEATURES
# ============================================================

def prepare_features(model, df):
    """
    Validate incoming features against the model's
    original training feature names.
    """

    X = df.drop(
        columns=[TARGET],
        errors="ignore",
    ).copy()

    if hasattr(model, "feature_names_in_"):

        expected_features = list(
            model.feature_names_in_
        )

        missing_features = [
            feature
            for feature in expected_features
            if feature not in X.columns
        ]

        unexpected_features = [
            feature
            for feature in X.columns
            if feature not in expected_features
        ]

        if missing_features:
            raise ValueError(
                "Missing model features: "
                + ", ".join(missing_features)
            )

        if unexpected_features:
            print(
                "\nIgnoring unexpected columns:",
                unexpected_features,
            )

        X = X[expected_features]

    if X.isnull().any().any():
        raise ValueError(
            "Input contains missing feature values."
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Input contains infinite or invalid numeric values."
        )

    print("\nFEATURE VALIDATION")
    print("-" * 50)
    print("Validated features:", len(X.columns))
    print("Missing values: 0")

    return X


# ============================================================
# 5. GENERATE ANOMALY PROBABILITIES
# ============================================================

def generate_probabilities(model, X):
    """Generate probability scores for anomaly class 1."""

    anomaly_class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X
    )[:, anomaly_class_index]

    return probabilities


# ============================================================
# 6. CLASSIFY ANOMALY RISK
# ============================================================

def classify_predictions(
    probabilities,
    threshold,
):
    """
    Convert probabilities into predictions.

    Risk levels are operational labels, not
    validated food safety classifications.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    risk_levels = []

    for prediction, probability in zip(
        predictions,
        probabilities,
    ):

        if prediction == 0:
            risk = "Normal"

        elif probability >= 0.80:
            risk = "High"

        elif probability >= 0.50:
            risk = "Elevated"

        else:
            risk = "Flagged"

        risk_levels.append(risk)

    return predictions, risk_levels


# ============================================================
# 7. BUILD PREDICTION REPORT
# ============================================================

def build_prediction_report(
    original_df,
    probabilities,
    predictions,
    risk_levels,
    threshold,
):
    """Create a complete prediction output dataframe."""

    result_df = original_df.copy()

    result_df["anomaly_probability"] = probabilities

    result_df["predicted_anomaly"] = predictions

    result_df["risk_level"] = risk_levels

    result_df["decision_threshold"] = threshold

    result_df["prediction_status"] = np.where(
        predictions == 1,
        "Anomaly Detected",
        "Normal",
    )

    return result_df


# ============================================================
# 8. SAVE PREDICTIONS
# ============================================================

def save_predictions(result_df):
    """Save batch predictions to CSV."""

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nPREDICTION FILE SAVED")
    print(OUTPUT_PATH)


# ============================================================
# 9. GENERATE PREDICTION SUMMARY
# ============================================================

def generate_summary(
    result_df,
    metadata,
    threshold,
):
    """Generate summary statistics for inference."""

    total_records = len(result_df)

    normal_count = int(
        (result_df["predicted_anomaly"] == 0).sum()
    )

    anomaly_count = int(
        (result_df["predicted_anomaly"] == 1).sum()
    )

    summary = {
        "model_name": metadata["model_name"],

        "decision_threshold": threshold,

        "total_records": total_records,

        "normal_records": normal_count,

        "anomaly_records": anomaly_count,

        "anomaly_percentage": round(
            anomaly_count / total_records * 100,
            2,
        ),

        "average_anomaly_probability": round(
            float(
                result_df["anomaly_probability"].mean()
            ),
            4,
        ),

        "risk_level_distribution": {
            str(key): int(value)
            for key, value in (
                result_df["risk_level"]
                .value_counts()
                .items()
            )
        },
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nPREDICTION SUMMARY")
    print("-" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load model
    model, metadata, threshold = load_model()

    # Load input records
    original_df = load_input_data()

    # Validate features
    X = prepare_features(
        model,
        original_df,
    )

    # Generate probability scores
    probabilities = generate_probabilities(
        model,
        X,
    )

    # Generate classifications
    predictions, risk_levels = classify_predictions(
        probabilities,
        threshold,
    )

    # Build output report
    result_df = build_prediction_report(
        original_df,
        probabilities,
        predictions,
        risk_levels,
        threshold,
    )

    # Save predictions
    save_predictions(result_df)

    # Save summary
    generate_summary(
        result_df,
        metadata,
        threshold,
    )

    # Display sample predictions
    print("\nSAMPLE PREDICTIONS")
    print("-" * 65)

    print(
        result_df[
            [
                "anomaly_probability",
                "predicted_anomaly",
                "risk_level",
                "prediction_status",
            ]
        ].head(10).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("MODULE 4.10 COMPLETED!")
    print("Predictions saved at:", OUTPUT_PATH)
    print("Summary saved at:", SUMMARY_PATH)
    print("=" * 65)


if __name__ == "__main__":
    main()
