
import math

import pytest

from src.api.validation import (
    validate_record,
    validate_batch
)


EXPECTED_FEATURES = [
    "avg_temperature_c",
    "avg_humidity_pct",
    "product_type"
]


VALID_RECORD = {
    "avg_temperature_c": 4.5,
    "avg_humidity_pct": 90.0,
    "product_type": "strawberry"
}


def test_valid_record():

    result = validate_record(
        VALID_RECORD,
        EXPECTED_FEATURES
    )

    assert result == VALID_RECORD


def test_missing_feature():

    record = {
        "avg_temperature_c": 4.5,
        "product_type": "strawberry"
    }

    with pytest.raises(ValueError, match="Missing required"):
        validate_record(record, EXPECTED_FEATURES)


def test_unexpected_feature():

    record = {
        **VALID_RECORD,
        "unknown_feature": 10
    }

    with pytest.raises(ValueError, match="Unexpected features"):
        validate_record(record, EXPECTED_FEATURES)


def test_null_value():

    record = {
        **VALID_RECORD,
        "avg_temperature_c": None
    }

    with pytest.raises(ValueError, match="cannot be null"):
        validate_record(record, EXPECTED_FEATURES)


@pytest.mark.parametrize("invalid_value", [
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_non_finite_values(invalid_value):

    record = {
        **VALID_RECORD,
        "avg_temperature_c": invalid_value
    }

    with pytest.raises(ValueError, match="finite number"):
        validate_record(record, EXPECTED_FEATURES)


def test_empty_string():

    record = {
        **VALID_RECORD,
        "product_type": " "
    }

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_record(record, EXPECTED_FEATURES)


def test_boolean_value():

    record = {
        **VALID_RECORD,
        "avg_temperature_c": True
    }

    with pytest.raises(ValueError, match="boolean"):
        validate_record(record, EXPECTED_FEATURES)


def test_nested_value():

    record = {
        **VALID_RECORD,
        "product_type": ["strawberry"]
    }

    with pytest.raises(ValueError, match="unsupported"):
        validate_record(record, EXPECTED_FEATURES)


def test_valid_batch():

    records = [
        VALID_RECORD,
        VALID_RECORD
    ]

    result = validate_batch(
        records,
        EXPECTED_FEATURES
    )

    assert len(result) == 2


def test_empty_batch():

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_batch([], EXPECTED_FEATURES)


def test_batch_limit():

    records = [VALID_RECORD] * 101

    with pytest.raises(ValueError, match="more than 100"):
        validate_batch(
            records,
            EXPECTED_FEATURES
        )


def test_invalid_record_in_batch():

    records = [
        VALID_RECORD,
        {
            **VALID_RECORD,
            "avg_temperature_c": float("nan")
        }
    ]

    with pytest.raises(ValueError, match="batch index 1"):
        validate_batch(records, EXPECTED_FEATURES)
