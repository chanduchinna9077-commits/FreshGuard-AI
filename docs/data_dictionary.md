
# FreshGuard AI — Data Dictionary

## 1. Project Purpose

This document defines the data requirements for
the FreshGuard AI synthetic food-storage dataset.

## 2. Supported Product Categories

| Product | Category |
|---|---|
| Strawberries | Fruit |
| Bananas | Fruit |
| Tomatoes | Vegetable |
| Spinach | Leafy Vegetable |
| Apples | Fruit |

## 3. Product Information

| Feature | Data Type | Description |
|---|---|---|
| batch_id | String | Unique batch identifier |
| product_type | String | Food product |
| initial_shelf_life_days | Float | Simulated initial shelf life |
| storage_duration_days | Float | Time spent in storage |

## 4. Environmental Features

| Feature | Data Type | Description |
|---|---|---|
| avg_temperature_c | Float | Average storage temperature |
| max_temperature_c | Float | Maximum recorded temperature |
| min_temperature_c | Float | Minimum recorded temperature |
| avg_humidity_pct | Float | Average relative humidity |
| temperature_excursion_hours | Float | Hours outside simulated limits |

## 5. Transportation Features

| Feature | Data Type | Description |
|---|---|---|
| transport_delay_hours | Float | Transportation delay |
| transport_duration_hours | Float | Transportation duration |

## 6. ML Target Variables

| Target | Type | Purpose |
|---|---|---|
| remaining_shelf_life_days | Float | Regression |
| spoilage_risk | String | Classification |
| is_anomaly | Integer | Anomaly evaluation |

## 7. Data Quality Requirements

- Unique batch identifiers.
- No impossible negative durations.
- Humidity values between 0 and 100.
- Valid numerical measurements.
- Product-specific deterioration patterns.
- Reproducible synthetic data generation.

## 8. Important Limitation

All initial data and generated labels are simulated.
Model predictions must not be treated as validated
food-safety assessments.
