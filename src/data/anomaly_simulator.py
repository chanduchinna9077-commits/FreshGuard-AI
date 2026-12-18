
import numpy as np


# ==========================================
# FreshGuard AI - Anomaly Simulator
# Phase 2 | Module 2.5
# ==========================================

MIN_SPIKE_C = 7.0
MAX_SPIKE_C = 12.0

MIN_TEMPERATURE_DEVIATION_C = 4.0
MAX_TEMPERATURE_DEVIATION_C = 10.0


def _validate_rng(rng):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator.")


def _validate_finite(value, name):
    if not np.isscalar(value) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")


# ==========================================
# MODULE 2.5.1 - Temperature Spike
# ==========================================

def simulate_temperature_spike(
    avg_temperature_c,
    rng,
    min_spike=MIN_SPIKE_C,
    max_spike=MAX_SPIKE_C,
):
    _validate_rng(rng)
    _validate_finite(avg_temperature_c, "avg_temperature_c")
    _validate_finite(min_spike, "min_spike")
    _validate_finite(max_spike, "max_spike")

    if min_spike <= 0 or max_spike < min_spike:
        raise ValueError("Invalid temperature spike range.")

    spike_magnitude = rng.uniform(min_spike, max_spike)
    modified_temperature = avg_temperature_c + spike_magnitude

    return {
        "avg_temperature_c": round(modified_temperature, 2),
        "temperature_spike_c": round(spike_magnitude, 2),
        "anomaly_type": "temperature_spike",
        "is_anomaly": 1,
    }


def verify_temperature_spike(original_temperature, simulated_result):
    return (
        simulated_result["is_anomaly"] == 1
        and simulated_result["avg_temperature_c"] > original_temperature
        and simulated_result["temperature_spike_c"] > 0
    )


# ==========================================
# MODULE 2.5.2 - Prolonged Temperature Excursion
# ==========================================

def simulate_prolonged_temperature_excursion(
    original_temperature,
    optimal_temperature,
    rng,
    min_duration_hours=2,
    max_duration_hours=24,
):
    _validate_rng(rng)
    _validate_finite(original_temperature, "original_temperature")
    _validate_finite(optimal_temperature, "optimal_temperature")
    _validate_finite(min_duration_hours, "min_duration_hours")
    _validate_finite(max_duration_hours, "max_duration_hours")

    if min_duration_hours <= 0:
        raise ValueError("Minimum duration must be positive.")

    if max_duration_hours < min_duration_hours:
        raise ValueError("Invalid excursion duration range.")

    duration_hours = rng.uniform(
        min_duration_hours,
        max_duration_hours,
    )

    deviation = rng.uniform(
        MIN_TEMPERATURE_DEVIATION_C,
        MAX_TEMPERATURE_DEVIATION_C,
    )

    modified_temperature = optimal_temperature + deviation

    actual_deviation = modified_temperature - original_temperature

    return {
        "avg_temperature_c": round(modified_temperature, 2),
        "excursion_duration_hours": round(duration_hours, 2),
        "temperature_deviation_c": round(actual_deviation, 2),
        "anomaly_type": "prolonged_temperature_excursion",
        "is_anomaly": 1,
    }


def verify_prolonged_temperature_excursion(simulated_result):
    return (
        simulated_result["is_anomaly"] == 1
        and simulated_result["excursion_duration_hours"] > 0
        and simulated_result["temperature_deviation_c"] > 0
    )


# ==========================================
# MODULE 2.5.3 - Humidity Excursion
# ==========================================

def simulate_humidity_excursion(
    avg_humidity_pct,
    rng,
    min_change_pct=15,
    max_change_pct=30,
    min_duration_hours=1,
    max_duration_hours=24,
):
    _validate_rng(rng)
    _validate_finite(avg_humidity_pct, "avg_humidity_pct")
    _validate_finite(min_change_pct, "min_change_pct")
    _validate_finite(max_change_pct, "max_change_pct")
    _validate_finite(min_duration_hours, "min_duration_hours")
    _validate_finite(max_duration_hours, "max_duration_hours")

    if not 0 <= avg_humidity_pct <= 100:
        raise ValueError("Humidity must be between 0 and 100.")

    if min_change_pct <= 0 or max_change_pct < min_change_pct:
        raise ValueError("Invalid humidity change range.")

    if min_duration_hours <= 0 or max_duration_hours < min_duration_hours:
        raise ValueError("Invalid humidity duration range.")

    available_directions = []

    if avg_humidity_pct < 100:
        available_directions.append(1)

    if avg_humidity_pct > 0:
        available_directions.append(-1)

    direction = rng.choice(available_directions)

    humidity_change = rng.uniform(min_change_pct, max_change_pct)

    modified_humidity = np.clip(
        avg_humidity_pct + direction * humidity_change,
        0,
        100,
    )

    actual_change = modified_humidity - avg_humidity_pct

    duration_hours = rng.uniform(
        min_duration_hours,
        max_duration_hours,
    )

    anomaly_type = (
        "high_humidity_excursion"
        if actual_change > 0
        else "low_humidity_excursion"
    )

    return {
        "avg_humidity_pct": round(float(modified_humidity), 2),
        "humidity_change_pct": round(float(actual_change), 2),
        "excursion_duration_hours": round(float(duration_hours), 2),
        "anomaly_type": anomaly_type,
        "is_anomaly": 1,
    }


def verify_humidity_excursion(simulated_result):
    return (
        simulated_result["is_anomaly"] == 1
        and 0 <= simulated_result["avg_humidity_pct"] <= 100
        and simulated_result["humidity_change_pct"] != 0
        and simulated_result["excursion_duration_hours"] > 0
    )


# ==========================================
# MODULE 2.5.4 - Cold-Chain Interruption
# ==========================================

def simulate_cold_chain_interruption(
    original_temperature,
    optimal_temperature,
    rng,
    min_interruption_hours=1,
    max_interruption_hours=8,
    min_temperature_rise_c=3,
    max_temperature_rise_c=10,
):
    _validate_rng(rng)
    _validate_finite(original_temperature, "original_temperature")
    _validate_finite(optimal_temperature, "optimal_temperature")
    _validate_finite(min_interruption_hours, "min_interruption_hours")
    _validate_finite(max_interruption_hours, "max_interruption_hours")
    _validate_finite(min_temperature_rise_c, "min_temperature_rise_c")
    _validate_finite(max_temperature_rise_c, "max_temperature_rise_c")

    if min_interruption_hours <= 0:
        raise ValueError("Minimum interruption duration must be positive.")

    if max_interruption_hours < min_interruption_hours:
        raise ValueError("Invalid interruption duration range.")

    if min_temperature_rise_c <= 0 or max_temperature_rise_c < min_temperature_rise_c:
        raise ValueError("Invalid temperature rise range.")

    interruption_hours = rng.uniform(
        min_interruption_hours,
        max_interruption_hours,
    )

    temperature_rise = rng.uniform(
        min_temperature_rise_c,
        max_temperature_rise_c,
    )

    peak_temperature = original_temperature + temperature_rise

    recovery_fraction = rng.uniform(0.3, 0.8)

    recovery_temperature = (
        peak_temperature
        - temperature_rise * recovery_fraction
    )

    return {
        "original_temperature_c": round(original_temperature, 2),
        "peak_temperature_c": round(peak_temperature, 2),
        "recovery_temperature_c": round(recovery_temperature, 2),
        "optimal_temperature_c": round(optimal_temperature, 2),
        "interruption_duration_hours": round(interruption_hours, 2),
        "temperature_rise_c": round(temperature_rise, 2),
        "refrigeration_status": "interrupted_then_resumed",
        "anomaly_type": "cold_chain_interruption",
        "is_anomaly": 1,
    }


def verify_cold_chain_interruption(simulated_result):
    original = simulated_result["original_temperature_c"]
    peak = simulated_result["peak_temperature_c"]
    recovery = simulated_result["recovery_temperature_c"]

    return (
        simulated_result["is_anomaly"] == 1
        and peak > original
        and recovery < peak
        and simulated_result["interruption_duration_hours"] > 0
        and simulated_result["temperature_rise_c"] > 0
        and simulated_result["refrigeration_status"]
        == "interrupted_then_resumed"
    )


# ==========================================
# MODULE 2.5.5 - Combined Environmental Anomaly
# ==========================================

def simulate_combined_environmental_anomaly(
    avg_temperature_c,
    avg_humidity_pct,
    rng,
    min_temperature_rise_c=4,
    max_temperature_rise_c=10,
    min_humidity_change_pct=10,
    max_humidity_change_pct=25,
    min_duration_hours=1,
    max_duration_hours=12,
):
    """
    Simulate temperature and humidity anomalies together.

    Both measurements change during the same event.
    """

    _validate_rng(rng)
    _validate_finite(avg_temperature_c, "avg_temperature_c")
    _validate_finite(avg_humidity_pct, "avg_humidity_pct")
    _validate_finite(min_temperature_rise_c, "min_temperature_rise_c")
    _validate_finite(max_temperature_rise_c, "max_temperature_rise_c")
    _validate_finite(min_humidity_change_pct, "min_humidity_change_pct")
    _validate_finite(max_humidity_change_pct, "max_humidity_change_pct")
    _validate_finite(min_duration_hours, "min_duration_hours")
    _validate_finite(max_duration_hours, "max_duration_hours")

    if not 0 <= avg_humidity_pct <= 100:
        raise ValueError("Humidity must be between 0 and 100.")

    if min_temperature_rise_c <= 0 or max_temperature_rise_c < min_temperature_rise_c:
        raise ValueError("Invalid temperature rise range.")

    if min_humidity_change_pct <= 0 or max_humidity_change_pct < min_humidity_change_pct:
        raise ValueError("Invalid humidity change range.")

    if min_duration_hours <= 0 or max_duration_hours < min_duration_hours:
        raise ValueError("Invalid anomaly duration range.")

    # Simulate temperature increase.
    temperature_rise = rng.uniform(
        min_temperature_rise_c,
        max_temperature_rise_c,
    )

    modified_temperature = avg_temperature_c + temperature_rise

    # Simulate humidity increase or decrease.
    available_directions = []

    if avg_humidity_pct < 100:
        available_directions.append(1)

    if avg_humidity_pct > 0:
        available_directions.append(-1)

    humidity_direction = rng.choice(available_directions)

    humidity_change = rng.uniform(
        min_humidity_change_pct,
        max_humidity_change_pct,
    )

    modified_humidity = np.clip(
        avg_humidity_pct + humidity_direction * humidity_change,
        0,
        100,
    )

    actual_humidity_change = modified_humidity - avg_humidity_pct

    duration_hours = rng.uniform(
        min_duration_hours,
        max_duration_hours,
    )

    humidity_event = (
        "high_humidity"
        if actual_humidity_change > 0
        else "low_humidity"
    )

    return {
        "original_temperature_c": round(avg_temperature_c, 2),
        "modified_temperature_c": round(modified_temperature, 2),
        "temperature_rise_c": round(temperature_rise, 2),
        "original_humidity_pct": round(avg_humidity_pct, 2),
        "modified_humidity_pct": round(float(modified_humidity), 2),
        "humidity_change_pct": round(float(actual_humidity_change), 2),
        "humidity_event": humidity_event,
        "event_duration_hours": round(duration_hours, 2),
        "anomaly_type": "combined_environmental_anomaly",
        "is_anomaly": 1,
    }


def verify_combined_environmental_anomaly(simulated_result):
    return (
        simulated_result["is_anomaly"] == 1
        and simulated_result["modified_temperature_c"]
        > simulated_result["original_temperature_c"]
        and simulated_result["modified_humidity_pct"]
        != simulated_result["original_humidity_pct"]
        and 0 <= simulated_result["modified_humidity_pct"] <= 100
        and simulated_result["event_duration_hours"] > 0
    )
