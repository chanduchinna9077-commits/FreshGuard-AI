
"""
FreshGuard AI
Module 3.3 - Feature Engineering

Creates additional ML features from the cleaned
synthetic food-storage dataset.

The original dataset remains unchanged.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "freshguard_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "freshguard_engineered.csv"


# ==========================================
# 2. PRODUCT ENVIRONMENT PROFILES
# ==========================================

PRODUCT_OPTIMAL_CONDITIONS = {
    "strawberry": {
        "temperature": 2.0,
        "humidity": 90.0,
    },
    "banana": {
        "temperature": 14.0,
        "humidity": 90.0,
    },
    "tomato": {
        "temperature": 12.5,
        "humidity": 85.0,
    },
    "spinach": {
        "temperature": 2.0,
        "humidity": 95.0,
    },
    "apple": {
        "temperature": 2.0,
        "humidity": 90.0,
    },
}


# ==========================================
# 3. LOAD DATASET
# ==========================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("=" * 55)
    print("FRESHGUARD AI - FEATURE ENGINEERING")
    print("=" * 55)

    print("\nOriginal dataset shape:", df.shape)

    return df


# ==========================================
# 4. PRODUCT OPTIMAL CONDITIONS
# ==========================================

def add_product_environment_features(df):

    unknown_products = (
        set(df["product_type"].unique())
        - set(PRODUCT_OPTIMAL_CONDITIONS.keys())
    )

    if unknown_products:
        raise ValueError(
            f"Unknown product types: {unknown_products}"
        )

    df["optimal_temperature_c"] = (
        df["product_type"].map(
            lambda product:
            PRODUCT_OPTIMAL_CONDITIONS[product]["temperature"]
        )
    )

    df["optimal_humidity_pct"] = (
        df["product_type"].map(
            lambda product:
            PRODUCT_OPTIMAL_CONDITIONS[product]["humidity"]
        )
    )

    return df


# ==========================================
# 5. TEMPERATURE FEATURES
# ==========================================

def add_temperature_features(df):

    df["temperature_deviation_c"] = (
        df["avg_temperature_c"]
        - df["optimal_temperature_c"]
    )

    df["absolute_temperature_deviation_c"] = (
        df["temperature_deviation_c"].abs()
    )

    df["temperature_range_c"] = (
        df["max_temperature_c"]
        - df["min_temperature_c"]
    )

    df["temperature_variability_ratio"] = (
        df["temperature_std_c"]
        / (df["avg_temperature_c"].abs() + 1)
    )

    return df


# ==========================================
# 6. HUMIDITY FEATURES
# ==========================================

def add_humidity_features(df):

    df["humidity_deviation_pct"] = (
        df["avg_humidity_pct"]
        - df["optimal_humidity_pct"]
    )

    df["absolute_humidity_deviation_pct"] = (
        df["humidity_deviation_pct"].abs()
    )

    df["humidity_range_pct"] = (
        df["max_humidity_pct"]
        - df["min_humidity_pct"]
    )

    df["humidity_variability_ratio"] = (
        df["humidity_std_pct"]
        / (df["avg_humidity_pct"] + 1)
    )

    return df


# ==========================================
# 7. TIME FEATURES
# ==========================================

def add_time_features(df):

    df["total_transport_hours"] = (
        df["transport_duration_hours"]
        + df["transport_delay_hours"]
    )

    df["total_elapsed_hours"] = (
        df["storage_duration_days"] * 24
        + df["total_transport_hours"]
    )

    df["temperature_excursion_ratio"] = (
        df["temperature_excursion_hours"]
        / df["total_elapsed_hours"].clip(lower=1)
    )

    df["shelf_life_consumed_ratio"] = (
        df["storage_duration_days"]
        / df["initial_shelf_life_days"].clip(lower=1)
    )

    df["shelf_life_remaining_ratio"] = (
        df["remaining_shelf_life_days"]
        / df["initial_shelf_life_days"].clip(lower=1)
    )

    return df


# ==========================================
# 8. ENVIRONMENTAL STRESS FEATURES
# ==========================================

def add_environmental_stress_features(df):

    df["temperature_stress"] = (
        df["absolute_temperature_deviation_c"] / 5
    )

    df["humidity_stress"] = (
        df["absolute_humidity_deviation_pct"] / 30
    )

    df["temperature_humidity_stress"] = (
        df["temperature_stress"]
        + df["humidity_stress"]
    )

    df["storage_condition_score"] = (
        100
        / (1 + df["temperature_humidity_stress"])
    )

    return df


# ==========================================
# 9. ANOMALY-RELATED FEATURES
# ==========================================

def add_anomaly_features(df):

    df["is_temperature_excursion"] = (
        df["temperature_excursion_hours"] > 0
    ).astype(int)

    df["is_high_temperature_variability"] = (
        df["temperature_std_c"] > 2.5
    ).astype(int)

    df["is_high_humidity_variability"] = (
        df["humidity_std_pct"] > 6.0
    ).astype(int)

    return df


# ==========================================
# 10. COMPLETE FEATURE ENGINEERING
# ==========================================

def engineer_features(df):

    df = df.copy()

    df = add_product_environment_features(df)

    df = add_temperature_features(df)

    df = add_humidity_features(df)

    df = add_time_features(df)

    df = add_environmental_stress_features(df)

    df = add_anomaly_features(df)

    return df


# ==========================================
# 11. SAVE ENGINEERED DATASET
# ==========================================

def main():

    df = load_dataset()

    engineered_df = engineer_features(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    engineered_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nFEATURE ENGINEERING REPORT")
    print("-" * 40)

    print("Original columns:", len(df.columns))

    print("Engineered columns:", len(engineered_df.columns))

    print(
        "New features created:",
        len(engineered_df.columns) - len(df.columns),
    )

    print("Total records:", len(engineered_df))

    print(
        "Missing values:",
        engineered_df.isnull().sum().sum(),
    )

    print("\nNew feature names:")

    new_features = [
        column
        for column in engineered_df.columns
        if column not in df.columns
    ]

    for feature in new_features:
        print("-", feature)

    print("\nEngineered dataset preview:")

    print(engineered_df.head())

    print("\nSaved at:", OUTPUT_FILE)

    print("\nFEATURE ENGINEERING COMPLETED!")

    print("=" * 55)


# ==========================================
# 12. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
