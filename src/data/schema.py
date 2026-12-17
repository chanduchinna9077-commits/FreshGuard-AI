
"""
FreshGuard AI - Dataset Schema

Defines the columns, data types, and validation
requirements for our synthetic food-storage dataset.
"""

# Supported food products
PRODUCT_TYPES = [
    "strawberry",
    "banana",
    "tomato",
    "spinach",
    "apple"
]


# All dataset columns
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
    "is_anomaly"
]


# Numerical input features
NUMERIC_FEATURES = [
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
    "humidity_std_pct"
]


# Categorical input features
CATEGORICAL_FEATURES = [
    "product_type"
]


# Machine learning targets
TARGET_COLUMNS = [
    "remaining_shelf_life_days",
    "spoilage_risk",
    "is_anomaly"
]


# Allowed numerical ranges
VALIDATION_RANGES = {
    "initial_shelf_life_days": (0, 365),
    "storage_duration_days": (0, 365),
    "transport_duration_hours": (0, 1000),
    "transport_delay_hours": (0, 500),
    "temperature_excursion_hours": (0, 1000),
    "temperature_excursion_count": (0, 10000),
    "avg_humidity_pct": (0, 100),
    "min_humidity_pct": (0, 100),
    "max_humidity_pct": (0, 100),
    "humidity_std_pct": (0, 100),
    "is_anomaly": (0, 1)
}


# Output dataset filename
DATASET_FILENAME = "freshguard_food_storage.csv"
