
"""
FreshGuard AI
Module 3.2 - Exploratory Data Analysis

Analyzes the cleaned synthetic food-storage dataset
and generates visualizations for understanding patterns.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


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

OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("=" * 55)
    print("FRESHGUARD AI - EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    print("\nDataset shape:", df.shape)

    print("\nDataset information:")
    print(df.info())

    print("\nStatistical summary:")
    print(df.describe())

    print("\nMissing values:")
    print(df.isnull().sum())

    return df


# ==========================================
# 3. PRODUCT DISTRIBUTION
# ==========================================

def analyze_product_distribution(df):

    plt.figure(figsize=(9, 5))

    sns.countplot(
        data=df,
        x="product_type",
    )

    plt.title("Food Product Distribution")

    plt.xlabel("Product Type")

    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "product_distribution.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 4. SPOILAGE RISK DISTRIBUTION
# ==========================================

def analyze_spoilage_risk(df):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="spoilage_risk",
        order=["Low", "Medium", "High"],
    )

    plt.title("Spoilage Risk Distribution")

    plt.xlabel("Spoilage Risk")

    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "spoilage_risk_distribution.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 5. TEMPERATURE DISTRIBUTION
# ==========================================

def analyze_temperature(df):

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="avg_temperature_c",
        bins=40,
        kde=True,
    )

    plt.title("Average Storage Temperature Distribution")

    plt.xlabel("Average Temperature (°C)")

    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "temperature_distribution.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 6. HUMIDITY DISTRIBUTION
# ==========================================

def analyze_humidity(df):

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="avg_humidity_pct",
        bins=40,
        kde=True,
    )

    plt.title("Average Humidity Distribution")

    plt.xlabel("Average Humidity (%)")

    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "humidity_distribution.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 7. REMAINING SHELF LIFE
# ==========================================

def analyze_remaining_shelf_life(df):

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="remaining_shelf_life_days",
        bins=40,
        kde=True,
    )

    plt.title("Remaining Shelf Life Distribution")

    plt.xlabel("Remaining Shelf Life (Days)")

    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "remaining_shelf_life.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 8. TEMPERATURE VS SHELF LIFE
# ==========================================

def analyze_temperature_vs_shelf_life(df):

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="avg_temperature_c",
        y="remaining_shelf_life_days",
        hue="product_type",
        alpha=0.5,
    )

    plt.title("Temperature vs Remaining Shelf Life")

    plt.xlabel("Average Temperature (°C)")

    plt.ylabel("Remaining Shelf Life (Days)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "temperature_vs_shelf_life.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 9. ANOMALY DISTRIBUTION
# ==========================================

def analyze_anomalies(df):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="is_anomaly",
    )

    plt.title("Normal vs Anomalous Records")

    plt.xlabel("Anomaly Label (0 = Normal, 1 = Anomaly)")

    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_distribution.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 10. CORRELATION ANALYSIS
# ==========================================

def analyze_correlations(df):

    numerical_df = df.select_dtypes(
        include=["number"]
    )

    correlation_matrix = numerical_df.corr()

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Feature Correlation Matrix")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_matrix.png",
        dpi=300,
    )

    plt.close()

    print("\nCorrelation with remaining shelf life:")

    print(
        correlation_matrix[
            "remaining_shelf_life_days"
        ].sort_values(ascending=False)
    )


# ==========================================
# 11. PRODUCT-WISE ANALYSIS
# ==========================================

def analyze_product_shelf_life(df):

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="product_type",
        y="remaining_shelf_life_days",
    )

    plt.title("Remaining Shelf Life by Product")

    plt.xlabel("Product Type")

    plt.ylabel("Remaining Shelf Life (Days)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "product_shelf_life.png",
        dpi=300,
    )

    plt.close()


# ==========================================
# 12. RUN ALL ANALYSES
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    analyze_product_distribution(df)

    analyze_spoilage_risk(df)

    analyze_temperature(df)

    analyze_humidity(df)

    analyze_remaining_shelf_life(df)

    analyze_temperature_vs_shelf_life(df)

    analyze_anomalies(df)

    analyze_correlations(df)

    analyze_product_shelf_life(df)

    print("\nEDA COMPLETED SUCCESSFULLY!")

    print("Visualizations saved at:", OUTPUT_DIR)

    print("=" * 55)


# ==========================================
# 13. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
