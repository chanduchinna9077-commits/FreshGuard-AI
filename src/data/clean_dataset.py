
"""
FreshGuard AI
Module 3.1 - Data Cleaning Pipeline

Reads the synthetic dataset, checks data quality,
cleans invalid records and saves a separate output.

The original dataset is never modified.
"""

from pathlib import Path

import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "freshguard_food_storage.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "freshguard_cleaned.csv"


# ==========================================
# 2. REQUIRED DATASET COLUMNS
# ==========================================

REQUIRED_COLUMNS = [
    "batch_id",
    "product_type",
    "initial_shelf_life_days",
    "storage_duration_days",
    "transport_duration_hours",
    "transport_delay_hours",
    "avg_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "temperature_std_c",
    "temperature_excursion_hours",
    "temperature_excursion_count",
    "avg_humidity_pct",
    "min_humidity_pct",
    "max_humidity_pct",
    "humidity_std_pct",
    "remaining_shelf_life_days",
    "spoilage_risk",
    "is_anomaly",
]

NUMERIC_COLUMNS = [
    column
    for column in REQUIRED_COLUMNS
    if column not in [
        "batch_id",
        "product_type",
        "spoilage_risk",
    ]
]


# ==========================================
# 3. DATA CLEANING FUNCTION
# ==========================================

def clean_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    print("=" * 55)
    print("FRESHGUARD AI - DATA CLEANING")
    print("=" * 55)

    df = pd.read_csv(INPUT_FILE)

    original_rows = len(df)

    print("\nOriginal dataset shape:", df.shape)

    # --------------------------------------
    # A. CHECK REQUIRED COLUMNS
    # --------------------------------------

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # --------------------------------------
    # B. REMOVE DUPLICATE BATCH IDs
    # --------------------------------------

    duplicate_count = df["batch_id"].duplicated().sum()

    df = df.drop_duplicates(
        subset=["batch_id"],
        keep="first",
    )

    # --------------------------------------
    # C. CONVERT NUMERIC COLUMNS
    # --------------------------------------

    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # --------------------------------------
    # D. HANDLE MISSING VALUES
    # --------------------------------------

    missing_before = int(df.isnull().sum().sum())

    df = df.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    missing_after = int(df.isnull().sum().sum())

    # --------------------------------------
    # E. REMOVE INVALID NUMERIC VALUES
    # --------------------------------------

    valid_numeric = (
        df[NUMERIC_COLUMNS].apply(
            lambda column: column.map(
                lambda value: pd.notna(value)
                and abs(value) != float("inf")
            )
        ).all(axis=1)
    )

    invalid_numeric_count = int((~valid_numeric).sum())

    df = df.loc[valid_numeric].copy()

    # --------------------------------------
    # F. VALIDATE HUMIDITY
    # --------------------------------------

    valid_humidity = (
        df["avg_humidity_pct"].between(0, 100)
        & df["min_humidity_pct"].between(0, 100)
        & df["max_humidity_pct"].between(0, 100)
    )

    invalid_humidity_count = int((~valid_humidity).sum())

    df = df.loc[valid_humidity].copy()

    # --------------------------------------
    # G. VALIDATE TEMPERATURE ORDERING
    # --------------------------------------

    valid_temperature = (
        (df["min_temperature_c"] <= df["avg_temperature_c"])
        & (df["avg_temperature_c"] <= df["max_temperature_c"])
    )

    invalid_temperature_count = int(
        (~valid_temperature).sum()
    )

    df = df.loc[valid_temperature].copy()

    # --------------------------------------
    # H. VALIDATE LABELS
    # --------------------------------------

    valid_risk = df["spoilage_risk"].isin(
        ["Low", "Medium", "High"]
    )

    valid_anomaly = df["is_anomaly"].isin([0, 1])

    invalid_labels = valid_risk & valid_anomaly

    invalid_label_count = int((~invalid_labels).sum())

    df = df.loc[invalid_labels].copy()

    # --------------------------------------
    # I. VALIDATE NON-NEGATIVE VALUES
    # --------------------------------------

    non_negative_columns = [
        "initial_shelf_life_days",
        "storage_duration_days",
        "transport_duration_hours",
        "transport_delay_hours",
        "temperature_std_c",
        "temperature_excursion_hours",
        "temperature_excursion_count",
        "humidity_std_pct",
        "remaining_shelf_life_days",
    ]

    valid_non_negative = (
        df[non_negative_columns] >= 0
    ).all(axis=1)

    invalid_non_negative_count = int(
        (~valid_non_negative).sum()
    )

    df = df.loc[valid_non_negative].copy()

    # --------------------------------------
    # J. RESET INDEX
    # --------------------------------------

    df = df.reset_index(drop=True)

    # --------------------------------------
    # K. SAVE CLEANED DATASET
    # --------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------
    # L. CLEANING REPORT
    # --------------------------------------

    print("\nCLEANING REPORT")
    print("-" * 40)

    print("Original records:", original_rows)

    print("Final records:", len(df))

    print("Removed records:", original_rows - len(df))

    print("Duplicate IDs found:", duplicate_count)

    print("Missing values before cleaning:", missing_before)

    print("Missing values after cleaning:", missing_after)

    print("Invalid numeric records:", invalid_numeric_count)

    print("Invalid humidity records:", invalid_humidity_count)

    print("Invalid temperature records:", invalid_temperature_count)

    print("Invalid label records:", invalid_label_count)

    print(
        "Invalid non-negative records:",
        invalid_non_negative_count,
    )

    print("\nFinal dataset shape:", df.shape)

    print("Final missing values:", df.isnull().sum().sum())

    print("Saved cleaned dataset:", OUTPUT_FILE)

    print("\nDATA CLEANING COMPLETED")

    print("=" * 55)

    return df


# ==========================================
# 4. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    clean_dataset()
