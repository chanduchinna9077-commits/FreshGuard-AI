
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_SEED = 42
NUMBER_OF_RECORDS = 10_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_FILE = OUTPUT_DIR / "freshguard_food_storage.csv"


# ==========================================
# 2. PRODUCT CONFIGURATION
# ==========================================

PRODUCT_CONFIG = {
    "strawberry": {
        "shelf_life": 7,
        "optimal_temp": 2.0,
        "optimal_humidity": 90.0,
    },
    "banana": {
        "shelf_life": 10,
        "optimal_temp": 14.0,
        "optimal_humidity": 90.0,
    },
    "tomato": {
        "shelf_life": 12,
        "optimal_temp": 12.5,
        "optimal_humidity": 85.0,
    },
    "spinach": {
        "shelf_life": 5,
        "optimal_temp": 2.0,
        "optimal_humidity": 95.0,
    },
    "apple": {
        "shelf_life": 30,
        "optimal_temp": 2.0,
        "optimal_humidity": 90.0,
    },
}


# ==========================================
# 3. GENERATE DATASET
# ==========================================

def generate_dataset(number_of_records=NUMBER_OF_RECORDS):

    rng = np.random.default_rng(RANDOM_SEED)

    records = []

    products = list(PRODUCT_CONFIG.keys())

    for index in range(number_of_records):

        product = rng.choice(products)
        config = PRODUCT_CONFIG[product]

        # Product information
        initial_shelf_life = max(
            1.0,
            rng.normal(
                config["shelf_life"],
                config["shelf_life"] * 0.12
            )
        )

        storage_days = rng.uniform(
            0.2,
            initial_shelf_life * 1.2
        )

        transport_hours = rng.uniform(2, 48)
        transport_delay = rng.uniform(0, 12)

        total_elapsed_days = (
            storage_days +
            (transport_hours + transport_delay) / 24
        )

        # Environmental information
        avg_temp = rng.normal(
            config["optimal_temp"], 2.5
        )

        avg_humidity = np.clip(
            rng.normal(config["optimal_humidity"], 6),
            0,
            100
        )

        temperature_std = rng.uniform(0.2, 2.5)
        humidity_std = rng.uniform(0.5, 6.0)

        # Anomaly injection
        is_anomaly = int(rng.random() < 0.03)

        if is_anomaly:

            if rng.random() < 0.5:
                avg_temp += rng.choice([-1, 1]) * rng.uniform(7, 12)

            else:
                avg_humidity = np.clip(
                    avg_humidity +
                    rng.choice([-1, 1]) * rng.uniform(20, 35),
                    0,
                    100
                )

            temperature_std += rng.uniform(2, 5)
            humidity_std += rng.uniform(2, 5)

        # Temperature statistics
        min_temp = avg_temp - temperature_std * 1.5
        max_temp = avg_temp + temperature_std * 1.5

        # Humidity statistics
        min_humidity = max(
            0,
            avg_humidity - humidity_std * 1.5
        )

        max_humidity = min(
            100,
            avg_humidity + humidity_std * 1.5
        )

        # Temperature excursions
        total_hours = total_elapsed_days * 24

        excursion_fraction = rng.uniform(0, 0.12)

        if is_anomaly:
            excursion_fraction += rng.uniform(0.05, 0.20)

        excursion_hours = min(
            total_hours,
            total_hours * excursion_fraction
        )

        excursion_count = int(
            rng.integers(1, 5) if is_anomaly
            else rng.integers(0, 3)
        )

        # Shelf-life deterioration
        temperature_penalty = (
            abs(avg_temp - config["optimal_temp"]) / 5
        ) * 0.18

        humidity_penalty = (
            abs(avg_humidity - config["optimal_humidity"]) / 30
        ) * 0.08

        excursion_penalty = (
            excursion_hours / max(total_hours, 1)
        ) * 0.50

        deterioration_rate = (
            1 +
            temperature_penalty +
            humidity_penalty +
            excursion_penalty
        )

        remaining_shelf_life = max(
            0.0,
            initial_shelf_life -
            total_elapsed_days * deterioration_rate
        )

        # Spoilage risk
        if remaining_shelf_life <= 1:
            spoilage_risk = "High"

        elif remaining_shelf_life <= 3:
            spoilage_risk = "Medium"

        else:
            spoilage_risk = "Low"

        # Store record
        record = {
            "batch_id": f"FG{index + 1:06d}",
            "product_type": product,
            "initial_shelf_life_days": round(initial_shelf_life, 2),
            "storage_duration_days": round(storage_days, 2),
            "transport_duration_hours": round(transport_hours, 2),
            "transport_delay_hours": round(transport_delay, 2),
            "avg_temperature_c": round(avg_temp, 2),
            "min_temperature_c": round(min_temp, 2),
            "max_temperature_c": round(max_temp, 2),
            "temperature_std_c": round(temperature_std, 2),
            "temperature_excursion_hours": round(excursion_hours, 2),
            "temperature_excursion_count": excursion_count,
            "avg_humidity_pct": round(avg_humidity, 2),
            "min_humidity_pct": round(min_humidity, 2),
            "max_humidity_pct": round(max_humidity, 2),
            "humidity_std_pct": round(humidity_std, 2),
            "remaining_shelf_life_days": round(remaining_shelf_life, 2),
            "spoilage_risk": spoilage_risk,
            "is_anomaly": is_anomaly,
        }

        records.append(record)

    return pd.DataFrame(records)


# ==========================================
# 4. SAVE DATASET
# ==========================================

def main():

    print("Generating FreshGuard AI dataset...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset generated successfully!")
    print("Records:", len(df))
    print("Columns:", len(df.columns))
    print("Saved at:", OUTPUT_FILE)

    print("\nProduct distribution:")
    print(df["product_type"].value_counts())

    print("\nSpoilage risk distribution:")
    print(df["spoilage_risk"].value_counts())

    print("\nAnomaly distribution:")
    print(df["is_anomaly"].value_counts())

    print("\nDataset preview:")
    print(df.head())


if __name__ == "__main__":
    main()
