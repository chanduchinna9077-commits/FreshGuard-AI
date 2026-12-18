
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.config import get_settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_PATHS = [
    PROJECT_ROOT / "models" / "preprocessing" / "regression_pipeline_fitted.joblib",
    PROJECT_ROOT / "models" / "preprocessing" / "classification_pipeline_fitted.joblib",
    PROJECT_ROOT / "models" / "preprocessing" / "anomaly_pipeline_fitted.joblib",
]


@pytest.fixture(scope="module")
def client():
    """Start the application lifespan for the test module."""

    with TestClient(app) as test_client:
        yield test_client


def get_auth_headers():
    """Return valid API authentication headers."""

    return {
        "X-API-Key": get_settings().api_key
    }


@pytest.fixture(scope="module")
def sample_record():
    """Create a deterministic record for all runtime pipeline schemas."""

    required_columns = set()

    for pipeline_path in PIPELINE_PATHS:

        if not pipeline_path.exists():
            pytest.fail(f"Pipeline not found: {pipeline_path}")

        pipeline = joblib.load(pipeline_path)

        required_columns.update(
            pipeline.feature_names_in_
        )

    record = {
        column: (
            "strawberry"
            if column == "product_type"
            else 1.0
        )
        for column in sorted(required_columns)
    }

    return record


def test_health_endpoint(client):
    """Check whether the API health endpoint responds."""

    response = client.get("/health")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_root_endpoint(client):
    """Check the API root endpoint."""

    response = client.get("/")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_single_prediction(client, sample_record):
    """Check whether one food batch can be predicted."""

    response = client.post(
        "/predict",
        json={"record": sample_record},
        headers=get_auth_headers()
    )

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result, dict)
    assert result["success"] is True
    assert "data" in result


def test_batch_prediction(client, sample_record):
    """Check whether multiple food batches can be predicted."""

    response = client.post(
        "/predict/batch",
        json={
            "records": [
                sample_record,
                sample_record
            ]
        },
        headers=get_auth_headers()
    )

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result, dict)
    assert result["success"] is True
    assert "data" in result


def test_missing_features(client):
    """Check whether invalid input is rejected."""

    response = client.post(
        "/predict",
        json={"record": {}},
        headers=get_auth_headers()
    )

    assert response.status_code == 400


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
