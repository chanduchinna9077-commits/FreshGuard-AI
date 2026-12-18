
"""
FreshGuard AI
Product-Specific Synthetic Food Storage Dataset Generator

Generates reproducible simulated food-storage records
for machine learning experimentation.

IMPORTANT:
All generated data and deterioration labels are simulated.
They are not validated food-safety measurements.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. ENVIRONMENT PROFILE IMPORT
# ==================================================

try:
    from .environment_profiles import (
        generate_environment,
        get_environment_profile,
    )

    from .anomaly_simulator import (
        simulate_temperature_spike,
        simulate_prolonged_temperature_excursion,
        simulate_humidity_excursion,
        simulate_cold_chain_interruption,
        simulate_combined_environmental_anomaly,
    )

except ImportError:
    from environment_profiles import (
        generate_environment,
        get_environment_profile,
    )

    from anomaly_simulator import (
        simulate_temperature_spike,
        simulate_prolonged_temperature_excursion,
        simulate_humidity_excursion,
        simulate_cold_chain_interruption,
        simulate_combined_environmental_anomaly,
    )


# ==================================================
# 2. PROJECT CONFIGURATION
# ==================================================

RANDOM_SEED = 42
NUMBER_OF_RECORDS = 10_000

ANOMALY_PROBABILITY = 0.03

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"

OUTPUT_FILE = OUTPUT_DIR / "freshguard_food_storage.csv"


# ==================================================
# 3. PRODUCT CONFIGURATION
# ==================================================

PRODUCT_SHELF_LIFE = {
    "strawberry": 7,
    "banana": 10,
    "tomato": 12,
    "spinach": 5,
    "apple": 30,
}

PRODUCTS = list(PRODUCT_SHELF_LIFE.keys())


# ==================================================
# 4. ANOMALY CONFIGURATION
# ==================================================

ANOMALY_TYPES = [
    "temperature_spike",
    "prolonged_temperature_excursion",
    "humidity_excursion",
    "cold_chain_interruption",
    "combined_environmental_anomaly",
]


# ==================================================
# 5. DATASET GENERATION
# ==================================================

def generate_dataset(number_of_records=NUMBER_OF_RECORDS):

    if number_of_records <= 0:
        raise ValueError(
            "Number of records must be positive."
        )

    rng = np.random.default_rng(RANDOM_SEED)

    records = []

    anomaly_counts = {
        anomaly_type: 0
        for anomaly_type in ANOMALY_TYPES
    }

    # --------------------------------------------------
    # Generate individual records
    # --------------------------------------------------

    for index in range(number_of_records):

        # ------------------------------------------
        # A. PRODUCT SELECTION
        # ------------------------------------------

        product = rng.choice(PRODUCTS)

        product_shelf_life = PRODUCT_SHELF_LIFE[product]

        profile = get_environment_profile(product)

        initial_shelf_life = max(
            1.0,
            rng.normal(
                product_shelf_life,
                product_shelf_life * 0.12,
            ),
        )

        # ------------------------------------------
        # B. STORAGE AND TRANSPORTATION
        # ------------------------------------------

        storage_days = rng.uniform(
            0.2,
            initial_shelf_life * 1.2,
        )

        transport_hours = rng.uniform(2, 48)

        transport_delay = rng.uniform(0, 12)

        total_elapsed_days = (
            storage_days
            + (transport_hours + transport_delay) / 24
        )

        total_hours = total_elapsed_days * 24

        # ------------------------------------------
        # C. PRODUCT-SPECIFIC ENVIRONMENT
        # ------------------------------------------

        environment = generate_environment(
            product,
            rng,
        )

        avg_temp = environment["avg_temperature_c"]

        avg_humidity = environment["avg_humidity_pct"]

        temperature_std = rng.uniform(0.2, 2.5)

        humidity_std = rng.uniform(0.5, 6.0)

        # ------------------------------------------
        # D. ANOMALY SIMULATION
        # ------------------------------------------

        is_anomaly = int(
            rng.random() < ANOMALY_PROBABILITY
        )

        anomaly_type = "none"

        event_duration_hours = 0.0

        if is_anomaly:

            anomaly_type = str(
                rng.choice(ANOMALY_TYPES)
            )

            optimal_temp = profile["optimal_temp"]

            # ----------------------------------
            # D1. Temperature spike
            # ----------------------------------

            if anomaly_type == "temperature_spike":

                result = simulate_temperature_spike(
                    avg_temp,
                    rng,
                )

                avg_temp = result["avg_temperature_c"]

                event_duration_hours = rng.uniform(
                    0.25,
                    2.5,
                )

            # ----------------------------------
            # D2. Prolonged temperature excursion
            # ----------------------------------

            elif anomaly_type == "prolonged_temperature_excursion":

                result = simulate_prolonged_temperature_excursion(
                    avg_temp,
                    optimal_temp,
                    rng,
                )

                avg_temp = result["avg_temperature_c"]

                event_duration_hours = result[
                    "excursion_duration_hours"
                ]

            # ----------------------------------
            # D3. Humidity excursion
            # ----------------------------------

            elif anomaly_type == "humidity_excursion":

                result = simulate_humidity_excursion(
                    avg_humidity,
                    rng,
                )

                avg_humidity = result["avg_humidity_pct"]

                event_duration_hours = result[
                    "excursion_duration_hours"
                ]

            # ----------------------------------
            # D4. Cold-chain interruption
            # ----------------------------------

            elif anomaly_type == "cold_chain_interruption":

                result = simulate_cold_chain_interruption(
                    avg_temp,
                    optimal_temp,
                    rng,
                )

                avg_temp = result["peak_temperature_c"]

                event_duration_hours = result[
                    "interruption_duration_hours"
                ]

            # ----------------------------------
            # D5. Combined environmental anomaly
            # ----------------------------------

            elif anomaly_type == "combined_environmental_anomaly":

                result = simulate_combined_environmental_anomaly(
                    avg_temp,
                    avg_humidity,
                    rng,
                )

                avg_temp = result["modified_temperature_c"]

                avg_humidity = result["modified_humidity_pct"]

                event_duration_hours = result[
                    "event_duration_hours"
                ]

            # Increase variation when an anomaly occurs.
            temperature_std += rng.uniform(2, 5)

            humidity_std += rng.uniform(2, 5)

            anomaly_counts[anomaly_type] += 1

        # ------------------------------------------
        # E. TEMPERATURE STATISTICS
        # ------------------------------------------

        min_temp = (
            avg_temp - temperature_std * 1.5
        )

        max_temp = (
            avg_temp + temperature_std * 1.5
        )

        # ------------------------------------------
        # F. HUMIDITY STATISTICS
        # ------------------------------------------

        min_humidity = max(
            0,
            avg_humidity - humidity_std * 1.5,
        )

        max_humidity = min(
            100,
            avg_humidity + humidity_std * 1.5,
        )

        # ------------------------------------------
        # G. TEMPERATURE EXCURSIONS
        # ------------------------------------------

        excursion_fraction = rng.uniform(
            0,
            0.12,
        )

        if is_anomaly:

            excursion_fraction += (
                event_duration_hours / max(total_hours, 1)
            )

        excursion_fraction = min(
            excursion_fraction,
            1.0,
        )

        excursion_hours = min(
            total_hours,
            total_hours * excursion_fraction,
        )

        if is_anomaly:

            excursion_count = int(
                rng.integers(1, 5)
            )

        else:

            excursion_count = int(
                rng.integers(0, 3)
            )

        # ------------------------------------------
        # H. SHELF-LIFE DETERIORATION
        # ------------------------------------------

        optimal_temp = profile["optimal_temp"]

        optimal_humidity = profile["optimal_humidity"]

        temperature_penalty = (
            abs(avg_temp - optimal_temp) / 5
        ) * 0.18

        humidity_penalty = (
            abs(avg_humidity - optimal_humidity) / 30
        ) * 0.08

        excursion_penalty = (
            excursion_hours / max(total_hours, 1)
        ) * 0.50

        deterioration_rate = (
            1
            + temperature_penalty
            + humidity_penalty
            + excursion_penalty
        )

        remaining_shelf_life = max(
            0.0,
            initial_shelf_life
            - total_elapsed_days * deterioration_rate,
        )

        # ------------------------------------------
        # I. SPOILAGE RISK CLASSIFICATION
        # ------------------------------------------

        if remaining_shelf_life <= 1:

            spoilage_risk = "High"

        elif remaining_shelf_life <= 3:

            spoilage_risk = "Medium"

        else:

            spoilage_risk = "Low"

        # ------------------------------------------
        # J. CREATE DATA RECORD
        # ------------------------------------------

        record = {

            "batch_id": f"FG{index + 1:06d}",

            "product_type": product,

            "initial_shelf_life_days": round(
                initial_shelf_life, 2
            ),

            "storage_duration_days": round(
                storage_days, 2
            ),

            "transport_duration_hours": round(
                transport_hours, 2
            ),

            "transport_delay_hours": round(
                transport_delay, 2
            ),

            "avg_temperature_c": round(
                avg_temp, 2
            ),

            "min_temperature_c": round(
                min_temp, 2
            ),

            "max_temperature_c": round(
                max_temp, 2
            ),

            "temperature_std_c": round(
                temperature_std, 2
            ),

            "temperature_excursion_hours": round(
                excursion_hours, 2
            ),

            "temperature_excursion_count": excursion_count,

            "avg_humidity_pct": round(
                avg_humidity, 2
            ),

            "min_humidity_pct": round(
                min_humidity, 2
            ),

            "max_humidity_pct": round(
                max_humidity, 2
            ),

            "humidity_std_pct": round(
                humidity_std, 2
            ),

            "remaining_shelf_life_days": round(
                remaining_shelf_life, 2
            ),

            "spoilage_risk": spoilage_risk,

            "is_anomaly": is_anomaly,
        }

        records.append(record)

    return pd.DataFrame(records), anomaly_counts


# ==================================================
# 6. SAVE DATASET
# ==================================================

def main():

    print("=" * 55)

    print("FRESHGUARD AI - DATASET GENERATION")

    print("=" * 55)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df, anomaly_counts = generate_dataset()

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nDataset generated successfully!")

    print("Total records:", len(df))

    print("Total columns:", len(df.columns))

    print("Saved at:", OUTPUT_FILE)

    print("\nProduct distribution:")

    print(
        df["product_type"].value_counts()
    )

    print("\nSpoilage risk distribution:")

    print(
        df["spoilage_risk"].value_counts()
    )

    print("\nAnomaly distribution:")

    print(
        df["is_anomaly"].value_counts()
    )

    print("\nAnomaly type distribution:")

    for anomaly_type, count in anomaly_counts.items():

        print(f"{anomaly_type}: {count}")

    print("\nProduct-specific temperature averages:")

    print(
        df.groupby("product_type")[
            "avg_temperature_c"
        ].mean().round(2)
    )

    print("\nProduct-specific humidity averages:")

    print(
        df.groupby("product_type")[
            "avg_humidity_pct"
        ].mean().round(2)
    )

    print("\nDataset preview:")

    print(df.head())

    print("\nFreshGuard AI dataset saved successfully!")

    print("=" * 55)


# ==================================================
# 7. APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
