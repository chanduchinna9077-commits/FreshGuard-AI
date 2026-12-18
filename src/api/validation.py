
"""
FreshGuard AI
Production API Input Validation

Validates prediction records before they reach ML pipelines.
"""

import math
from numbers import Real
from typing import Any, Iterable


def validate_record(
    record: dict[str, Any],
    expected_features: Iterable[str]
) -> dict[str, Any]:
    """
    Validate one prediction record.

    Checks:
    1. Input must be a dictionary.
    2. Required features must be present.
    3. Unexpected features are rejected.
    4. Null and empty values are rejected.
    5. Numeric values must be finite.
    6. Nested objects and collections are rejected.

    Returns a validated copy of the record.
    """

    if not isinstance(record, dict):
        raise ValueError("Prediction record must be a dictionary.")

    expected = set(expected_features)
    received = set(record.keys())

    if not expected:
        raise ValueError("Expected feature list cannot be empty.")

    missing = expected - received
    unexpected = received - expected

    if missing:
        raise ValueError(
            f"Missing required features: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected)}"
        )

    validated_record = {}

    for feature, value in record.items():

        if value is None:
            raise ValueError(
                f"Feature '{feature}' cannot be null."
            )

        if isinstance(value, bool):
            raise ValueError(
                f"Feature '{feature}' cannot be a boolean."
            )

        if isinstance(value, Real):

            if not math.isfinite(float(value)):
                raise ValueError(
                    f"Feature '{feature}' must be a finite number."
                )

            validated_record[feature] = value
            continue

        if isinstance(value, str):

            if not value.strip():
                raise ValueError(
                    f"Feature '{feature}' cannot be empty."
                )

            validated_record[feature] = value
            continue

        raise ValueError(
            f"Feature '{feature}' has an unsupported value type."
        )

    return validated_record


def validate_batch(
    records: list[dict[str, Any]],
    expected_features: Iterable[str],
    max_batch_size: int = 100
) -> list[dict[str, Any]]:
    """
    Validate a batch of prediction records.
    """

    if not isinstance(records, list):
        raise ValueError("Batch records must be a list.")

    if not records:
        raise ValueError("Batch cannot be empty.")

    if len(records) > max_batch_size:
        raise ValueError(
            f"Batch cannot contain more than {max_batch_size} records."
        )

    expected = list(expected_features)

    validated_records = []

    for index, record in enumerate(records):

        try:
            validated = validate_record(
                record,
                expected
            )

            validated_records.append(validated)

        except ValueError as exc:

            raise ValueError(
                f"Invalid record at batch index {index}: {exc}"
            ) from exc

    return validated_records
