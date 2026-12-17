
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "freshguard_food_storage.csv"
)


def validate_dataset():

    df = pd.read_csv(DATA_FILE)

    print("\nFRESHGUARD AI - DATA VALIDATION")
    print("=" * 45)

    # 1. Dataset dimensions
    print("\n1. Dataset dimensions")
    print(df.shape)

    # 2. Missing values
    print("\n2. Missing values")
    print(df.isnull().sum().sum())

    # 3. Duplicate batch IDs
    print("\n3. Duplicate batch IDs")
    print(df["batch_id"].duplicated().sum())

    # 4. Product categories
    print("\n4. Product categories")
    print(df["product_type"].value_counts())

    # 5. Temperature validation
    print("\n5. Temperature statistics")

    print(
        df[
            [
                "avg_temperature_c",
                "min_temperature_c",
                "max_temperature_c"
            ]
        ].describe()
    )

    # 6. Temperature consistency
    invalid_temperature = (
        (df["min_temperature_c"] > df["avg_temperature_c"])
        |
        (df["avg_temperature_c"] > df["max_temperature_c"])
    )

    print("\n6. Invalid temperature records")
    print(invalid_temperature.sum())

    # 7. Humidity validation
    invalid_humidity = (
        (df["avg_humidity_pct"] < 0)
        |
        (df["avg_humidity_pct"] > 100)
        |
        (df["min_humidity_pct"] < 0)
        |
        (df["max_humidity_pct"] > 100)
        |
        (df["min_humidity_pct"] > df["avg_humidity_pct"])
        |
        (df["avg_humidity_pct"] > df["max_humidity_pct"])
    )

    print("\n7. Invalid humidity records")
    print(invalid_humidity.sum())

    # 8. Negative remaining shelf life
    invalid_shelf_life = (
        df["remaining_shelf_life_days"] < 0
    )

    print("\n8. Negative shelf-life records")
    print(invalid_shelf_life.sum())

    # 9. Anomaly labels
    print("\n9. Anomaly label distribution")
    print(df["is_anomaly"].value_counts())

    # 10. Final validation result
    checks = {
        "No missing values": df.isnull().sum().sum() == 0,
        "Unique batch IDs": not df["batch_id"].duplicated().any(),
        "Valid temperature ordering": not invalid_temperature.any(),
        "Valid humidity ranges": not invalid_humidity.any(),
        "Non-negative shelf life": not invalid_shelf_life.any(),
    }

    print("\nFINAL VALIDATION REPORT")
    print("=" * 45)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print(
        "\nOverall:",
        "PASSED" if all(checks.values()) else "NEEDS ATTENTION"
    )


if __name__ == "__main__":
    validate_dataset()
