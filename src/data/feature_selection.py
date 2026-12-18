
"""
FreshGuard AI
Module 3.4 - Feature Selection

Selects features separately for:
1. Remaining shelf-life regression
2. Spoilage-risk classification
3. Anomaly detection

Uses mutual information scores.
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_selection import (
    mutual_info_regression,
    mutual_info_classif,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "freshguard_engineered.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "feature_selection"

RANDOM_STATE = 42
TOP_FEATURES = 15


# ==========================================
# 1. LOAD DATASET
# ==========================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print("=" * 55)
    print("FRESHGUARD AI - FEATURE SELECTION")
    print("=" * 55)

    print("Dataset shape:", df.shape)

    return df


# ==========================================
# 2. PREPARE MODEL FEATURES
# ==========================================

def prepare_features(df):

    excluded_columns = [
        "batch_id",
        "remaining_shelf_life_days",
        "spoilage_risk",
        "is_anomaly",
        "shelf_life_remaining_ratio",
    ]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore",
    )

    # Convert product type into numeric columns.
    X = pd.get_dummies(
        X,
        columns=["product_type"],
        dtype=int,
    )

    return X


# ==========================================
# 3. REGRESSION FEATURE SELECTION
# ==========================================

def select_regression_features(X, y):

    scores = mutual_info_regression(
        X,
        y,
        random_state=RANDOM_STATE,
    )

    result = pd.DataFrame({
        "feature": X.columns,
        "importance_score": scores,
    })

    result = result.sort_values(
        by="importance_score",
        ascending=False,
    )

    return result.head(TOP_FEATURES)


# ==========================================
# 4. CLASSIFICATION FEATURE SELECTION
# ==========================================

def select_classification_features(X, y):

    scores = mutual_info_classif(
        X,
        y,
        random_state=RANDOM_STATE,
    )

    result = pd.DataFrame({
        "feature": X.columns,
        "importance_score": scores,
    })

    result = result.sort_values(
        by="importance_score",
        ascending=False,
    )

    return result.head(TOP_FEATURES)


# ==========================================
# 5. RUN FEATURE SELECTION
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    X = prepare_features(df)

    # --------------------------------------
    # Regression target
    # --------------------------------------

    y_regression = df["remaining_shelf_life_days"]

    regression_features = select_regression_features(
        X,
        y_regression,
    )

    # --------------------------------------
    # Classification target
    # --------------------------------------

    y_classification = (
        df["spoilage_risk"]
        .map({
            "Low": 0,
            "Medium": 1,
            "High": 2,
        })
    )

    classification_features = select_classification_features(
        X,
        y_classification,
    )

    # --------------------------------------
    # Anomaly detection target
    # --------------------------------------

    y_anomaly = df["is_anomaly"]

    anomaly_features = select_classification_features(
        X,
        y_anomaly,
    )

    # --------------------------------------
    # Save results
    # --------------------------------------

    regression_features.to_csv(
        OUTPUT_DIR / "regression_features.csv",
        index=False,
    )

    classification_features.to_csv(
        OUTPUT_DIR / "classification_features.csv",
        index=False,
    )

    anomaly_features.to_csv(
        OUTPUT_DIR / "anomaly_features.csv",
        index=False,
    )

    # --------------------------------------
    # Display reports
    # --------------------------------------

    print("\nREGRESSION FEATURES")
    print(regression_features.to_string(index=False))

    print("\nCLASSIFICATION FEATURES")
    print(classification_features.to_string(index=False))

    print("\nANOMALY DETECTION FEATURES")
    print(anomaly_features.to_string(index=False))

    print("\nReports saved at:", OUTPUT_DIR)

    print("\nFEATURE SELECTION COMPLETED!")

    print("=" * 55)


if __name__ == "__main__":

    main()
