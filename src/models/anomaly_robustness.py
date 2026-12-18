
"""
FreshGuard AI
Phase 4 - Module 4.9
Anomaly Detection Robustness and Generalization Testing

Tests:
1. Temperature stress at multiple intensities.
2. Humidity stress at multiple intensities.
3. Combined temperature and humidity stress.
4. Normal sensor variation.
5. False alarm rate under normal variation.

IMPORTANT:
This module perturbs transformed model features.
It is a controlled feature-space robustness experiment,
not a physical food-storage simulation.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "anomaly"
)

MODEL_DIR = PROJECT_ROOT / "models" / "anomaly"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "anomaly_robustness"
)

PLOT_DIR = REPORT_DIR / "plots"

TEST_FILE = DATA_DIR / "test_transformed.csv"

MODEL_FILE = MODEL_DIR / "final_anomaly_detector.joblib"

METADATA_FILE = (
    MODEL_DIR
    / "final_anomaly_detector_metadata.json"
)

TARGET = "is_anomaly"

RANDOM_STATE = 42

# Stress levels are measured in standardized feature units.
STRESS_LEVELS = [0.5, 1.0, 2.0, 3.0]

# Noise standard deviations for normal-variation experiments.
NOISE_LEVELS = [0.05, 0.10, 0.20]


# ============================================================
# 2. DEFINE FEATURE GROUPS
# ============================================================

TEMPERATURE_FEATURES = [
    "numerical__temperature_std_c",
    "numerical__temperature_range_c",
    "numerical__absolute_temperature_deviation_c",
    "numerical__temperature_stress",
]

HUMIDITY_FEATURES = [
    "numerical__humidity_std_pct",
    "numerical__humidity_range_pct",
    "numerical__absolute_humidity_deviation_pct",
    "numerical__humidity_stress",
]

COMBINED_FEATURES = [
    "numerical__temperature_humidity_stress",
    "numerical__storage_condition_score",
    "numerical__temperature_stress",
    "numerical__humidity_stress",
    "numerical__absolute_temperature_deviation_c",
    "numerical__absolute_humidity_deviation_pct",
]


# ============================================================
# 3. LOAD MODEL AND TEST DATA
# ============================================================

def load_resources():
    """Load the selected model, metadata and test dataset."""

    required_files = [
        TEST_FILE,
        MODEL_FILE,
        METADATA_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    test_df = pd.read_csv(TEST_FILE)

    model = joblib.load(MODEL_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    threshold = float(metadata["threshold"])

    X_test = test_df.drop(columns=[TARGET])

    y_test = test_df[TARGET].astype(int)

    anomaly_class_index = list(
        model.classes_
    ).index(1)

    print("=" * 65)
    print("FRESHGUARD AI - MODULE 4.9")
    print("=" * 65)

    print("Selected model:", metadata["model_name"])
    print("Model threshold:", threshold)
    print("Test records:", len(X_test))
    print("Features:", len(X_test.columns))
    print("Normal records:", int((y_test == 0).sum()))
    print("Anomaly records:", int((y_test == 1).sum()))

    return (
        model,
        X_test,
        y_test,
        threshold,
        anomaly_class_index,
    )


# ============================================================
# 4. VERIFY FEATURE AVAILABILITY
# ============================================================

def verify_features(X):
    """Check that the required model input features exist."""

    all_required = (
        TEMPERATURE_FEATURES
        + HUMIDITY_FEATURES
        + COMBINED_FEATURES
    )

    missing_features = [
        feature
        for feature in all_required
        if feature not in X.columns
    ]

    if missing_features:
        print("\nWARNING: Some optional stress features are missing.")

        for feature in missing_features:
            print("Missing:", feature)

    available_temperature = [
        feature
        for feature in TEMPERATURE_FEATURES
        if feature in X.columns
    ]

    available_humidity = [
        feature
        for feature in HUMIDITY_FEATURES
        if feature in X.columns
    ]

    available_combined = [
        feature
        for feature in COMBINED_FEATURES
        if feature in X.columns
    ]

    if not available_temperature:
        raise ValueError(
            "No temperature stress features were found."
        )

    if not available_humidity:
        raise ValueError(
            "No humidity stress features were found."
        )

    if not available_combined:
        raise ValueError(
            "No combined stress features were found."
        )

    return (
        available_temperature,
        available_humidity,
        available_combined,
    )


# ============================================================
# 5. CALCULATE ANOMALY PROBABILITIES
# ============================================================

def predict_anomaly_probability(
    model,
    X,
    anomaly_class_index,
):
    """Return the probability of the anomaly class."""

    probabilities = model.predict_proba(
        X
    )[:, anomaly_class_index]

    return probabilities


# ============================================================
# 6. RUN BASELINE TEST
# ============================================================

def evaluate_baseline(
    model,
    X_test,
    y_test,
    threshold,
    anomaly_class_index,
):
    """Evaluate the original unmodified test dataset."""

    probabilities = predict_anomaly_probability(
        model,
        X_test,
        anomaly_class_index,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "scenario": "Original test data",
        "stress_level": 0.0,
        "threshold": threshold,
        "average_precision": average_precision_score(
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
        "false_positives": int(
            ((y_test.to_numpy() == 0) & (predictions == 1)).sum()
        ),
        "false_negatives": int(
            ((y_test.to_numpy() == 1) & (predictions == 0)).sum()
        ),
    }

    print("\nBASELINE TEST")
    print("-" * 50)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    return metrics


# ============================================================
# 7. CREATE CONTROLLED FEATURE STRESS SCENARIOS
# ============================================================

def create_stressed_features(
    X_normal,
    feature_names,
    stress_level,
):
    """
    Increase selected standardized feature values.

    This creates artificial model-input stress scenarios.
    It does not modify raw temperature or humidity readings.
    """

    stressed = X_normal.copy()

    for feature in feature_names:
        stressed[feature] = (
            stressed[feature] + stress_level
        )

    return stressed


# ============================================================
# 8. EVALUATE STRESS SCENARIOS
# ============================================================

def evaluate_stress_scenarios(
    model,
    X_test,
    y_test,
    threshold,
    anomaly_class_index,
    temperature_features,
    humidity_features,
    combined_features,
):
    """Evaluate model response to increasing feature stress."""

    X_normal = X_test.loc[
        y_test == 0
    ].copy()

    if X_normal.empty:
        raise ValueError(
            "No normal test records are available."
        )

    scenarios = {
        "Temperature stress": temperature_features,
        "Humidity stress": humidity_features,
        "Combined environmental stress": combined_features,
    }

    results = []
    detailed_predictions = []

    for scenario_name, feature_names in scenarios.items():

        print("\nSCENARIO:", scenario_name)
        print("-" * 50)

        for stress_level in STRESS_LEVELS:

            stressed_X = create_stressed_features(
                X_normal,
                feature_names,
                stress_level,
            )

            probabilities = predict_anomaly_probability(
                model,
                stressed_X,
                anomaly_class_index,
            )

            predictions = (
                probabilities >= threshold
            ).astype(int)

            detection_rate = float(
                predictions.mean()
            )

            average_probability = float(
                probabilities.mean()
            )

            results.append({
                "scenario": scenario_name,
                "stress_level": stress_level,
                "records": len(stressed_X),
                "detection_rate": detection_rate,
                "average_anomaly_probability": average_probability,
                "threshold": threshold,
            })

            scenario_details = pd.DataFrame({
                "scenario": scenario_name,
                "stress_level": stress_level,
                "anomaly_probability": probabilities,
                "predicted_anomaly": predictions,
            })

            detailed_predictions.append(
                scenario_details
            )

            print(
                f"Stress: {stress_level:.2f} | "
                f"Detection rate: {detection_rate:.4f} | "
                f"Average probability: {average_probability:.4f}"
            )

    results_df = pd.DataFrame(results)

    details_df = pd.concat(
        detailed_predictions,
        ignore_index=True,
    )

    results_df.to_csv(
        REPORT_DIR / "stress_scenario_results.csv",
        index=False,
    )

    details_df.to_csv(
        REPORT_DIR / "stress_scenario_predictions.csv",
        index=False,
    )

    return results_df


# ============================================================
# 9. NORMAL SENSOR VARIATION TEST
# ============================================================

def evaluate_normal_variation(
    model,
    X_test,
    y_test,
    threshold,
    anomaly_class_index,
):
    """
    Add small random noise to continuous standardized features.

    Measures how often normal records are incorrectly flagged.
    """

    X_normal = X_test.loc[
        y_test == 0
    ].copy()

    continuous_features = [
        column
        for column in X_normal.columns
        if column.startswith("numerical__")
        and not column.split("__", 1)[1].startswith("is_")
    ]

    if not continuous_features:
        raise ValueError(
            "No continuous numerical features found."
        )

    rng = np.random.default_rng(RANDOM_STATE)

    results = []
    detailed_predictions = []

    print("\nNORMAL SENSOR VARIATION TEST")
    print("-" * 50)

    for noise_level in NOISE_LEVELS:

        noisy_X = X_normal.copy()

        noise = rng.normal(
            loc=0.0,
            scale=noise_level,
            size=(
                len(noisy_X),
                len(continuous_features),
            ),
        )

        noisy_X.loc[:, continuous_features] = (
            noisy_X[continuous_features].to_numpy()
            + noise
        )

        probabilities = predict_anomaly_probability(
            model,
            noisy_X,
            anomaly_class_index,
        )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        false_alarm_rate = float(
            predictions.mean()
        )

        average_probability = float(
            probabilities.mean()
        )

        results.append({
            "noise_level": noise_level,
            "records": len(noisy_X),
            "false_alarm_rate": false_alarm_rate,
            "false_alarm_count": int(predictions.sum()),
            "average_anomaly_probability": average_probability,
            "threshold": threshold,
        })

        details = pd.DataFrame({
            "noise_level": noise_level,
            "anomaly_probability": probabilities,
            "predicted_anomaly": predictions,
        })

        detailed_predictions.append(details)

        print(
            f"Noise: {noise_level:.2f} | "
            f"False alarm rate: {false_alarm_rate:.4f} | "
            f"False alarms: {int(predictions.sum())}"
        )

    results_df = pd.DataFrame(results)

    details_df = pd.concat(
        detailed_predictions,
        ignore_index=True,
    )

    results_df.to_csv(
        REPORT_DIR / "normal_variation_results.csv",
        index=False,
    )

    details_df.to_csv(
        REPORT_DIR / "normal_variation_predictions.csv",
        index=False,
    )

    return results_df


# ============================================================
# 10. GENERATE STRESS TEST VISUALIZATION
# ============================================================

def plot_stress_results(results_df):
    """Plot anomaly detection rates across stress levels."""

    plt.figure(figsize=(10, 6))

    for scenario in results_df["scenario"].unique():

        scenario_df = results_df[
            results_df["scenario"] == scenario
        ]

        plt.plot(
            scenario_df["stress_level"],
            scenario_df["detection_rate"],
            marker="o",
            label=scenario,
        )

    plt.xlabel(
        "Feature stress level (standardized units)"
    )

    plt.ylabel(
        "Predicted anomaly detection rate"
    )

    plt.title(
        "Anomaly Model Response to Environmental Feature Stress"
    )

    plt.ylim(0, 1.05)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "stress_detection_rates.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# 11. GENERATE NORMAL VARIATION VISUALIZATION
# ============================================================

def plot_normal_variation(results_df):
    """Plot false alarm rate under normal feature noise."""

    plt.figure(figsize=(9, 5))

    plt.plot(
        results_df["noise_level"],
        results_df["false_alarm_rate"],
        marker="o",
    )

    plt.xlabel(
        "Normal feature noise level (standardized units)"
    )

    plt.ylabel(
        "False alarm rate"
    )

    plt.title(
        "False Alarm Rate Under Normal Feature Variation"
    )

    plt.ylim(0, 1.05)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "normal_variation_false_alarms.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# 12. SAVE SUMMARY REPORT
# ============================================================

def save_summary(
    baseline,
    stress_results,
    normal_results,
):
    """Save a combined summary of robustness experiments."""

    summary = {
        "baseline": baseline,

        "stress_scenarios": stress_results.to_dict(
            orient="records"
        ),

        "normal_variation": normal_results.to_dict(
            orient="records"
        ),

        "experiment_notes": [
            "Stress experiments modify standardized model input features.",
            "Stress detection rates are response measurements, not true recall.",
            "Normal variation false alarm rates are measured on originally normal records.",
            "These experiments do not establish physical or real-world food freshness accuracy.",
        ],
    }

    with open(
        REPORT_DIR / "robustness_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nROBUSTNESS SUMMARY SAVED")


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
        model,
        X_test,
        y_test,
        threshold,
        anomaly_class_index,
    ) = load_resources()

    (
        temperature_features,
        humidity_features,
        combined_features,
    ) = verify_features(X_test)

    # --------------------------------------------------------
    # Original test baseline
    # --------------------------------------------------------

    baseline = evaluate_baseline(
        model,
        X_test,
        y_test,
        threshold,
        anomaly_class_index,
    )

    # --------------------------------------------------------
    # Environmental stress experiments
    # --------------------------------------------------------

    stress_results = evaluate_stress_scenarios(
        model,
        X_test,
        y_test,
        threshold,
        anomaly_class_index,
        temperature_features,
        humidity_features,
        combined_features,
    )

    # --------------------------------------------------------
    # Normal sensor variation experiments
    # --------------------------------------------------------

    normal_results = evaluate_normal_variation(
        model,
        X_test,
        y_test,
        threshold,
        anomaly_class_index,
    )

    # --------------------------------------------------------
    # Visualizations
    # --------------------------------------------------------

    plot_stress_results(
        stress_results
    )

    plot_normal_variation(
        normal_results
    )

    # --------------------------------------------------------
    # Combined report
    # --------------------------------------------------------

    save_summary(
        baseline,
        stress_results,
        normal_results,
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MODULE 4.9 COMPLETED!")
    print("Reports saved at:", REPORT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
