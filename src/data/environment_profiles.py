
"""
FreshGuard AI - Product Environmental Profiles

Defines product-specific storage conditions
for synthetic food freshness simulation.
"""

PRODUCT_ENVIRONMENT_PROFILES = {

    "strawberry": {
        "optimal_temp": 2.0,
        "min_temp": 0.0,
        "max_temp": 4.0,
        "optimal_humidity": 90.0,
        "min_humidity": 85.0,
        "max_humidity": 95.0,
        "temp_variation": 1.2,
        "humidity_variation": 3.0,
    },

    "banana": {
        "optimal_temp": 14.0,
        "min_temp": 13.0,
        "max_temp": 15.0,
        "optimal_humidity": 90.0,
        "min_humidity": 85.0,
        "max_humidity": 95.0,
        "temp_variation": 1.5,
        "humidity_variation": 4.0,
    },

    "tomato": {
        "optimal_temp": 12.5,
        "min_temp": 10.0,
        "max_temp": 15.0,
        "optimal_humidity": 85.0,
        "min_humidity": 80.0,
        "max_humidity": 90.0,
        "temp_variation": 1.5,
        "humidity_variation": 4.0,
    },

    "spinach": {
        "optimal_temp": 2.0,
        "min_temp": 0.0,
        "max_temp": 4.0,
        "optimal_humidity": 95.0,
        "min_humidity": 90.0,
        "max_humidity": 98.0,
        "temp_variation": 1.0,
        "humidity_variation": 2.5,
    },

    "apple": {
        "optimal_temp": 2.0,
        "min_temp": 0.0,
        "max_temp": 4.0,
        "optimal_humidity": 90.0,
        "min_humidity": 85.0,
        "max_humidity": 95.0,
        "temp_variation": 1.0,
        "humidity_variation": 3.0,
    },
}


def get_environment_profile(product_type):

    if product_type not in PRODUCT_ENVIRONMENT_PROFILES:
        raise ValueError(
            f"Unsupported product: {product_type}"
        )

    return PRODUCT_ENVIRONMENT_PROFILES[product_type]


def generate_environment(product_type, rng):

    profile = get_environment_profile(product_type)

    temperature = rng.normal(
        profile["optimal_temp"],
        profile["temp_variation"]
    )

    humidity = rng.normal(
        profile["optimal_humidity"],
        profile["humidity_variation"]
    )

    humidity = max(0.0, min(100.0, humidity))

    return {
        "avg_temperature_c": round(temperature, 2),
        "avg_humidity_pct": round(humidity, 2),
    }
