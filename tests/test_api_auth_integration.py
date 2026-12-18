
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.config import get_settings


@pytest.fixture(scope="module")
def client():
    """Start the application lifespan for integration tests."""
    with TestClient(app) as test_client:
        yield test_client


def get_valid_headers():
    """Return valid API authentication headers."""
    return {
        "X-API-Key": get_settings().api_key
    }


def get_error_code(response):
    """Extract the error code from the standardized API response."""
    response_data = response.json()

    assert response_data["success"] is False

    return response_data["error"]["code"]


# --------------------------------------------------
# TEST 1: Predict endpoint without API key
# --------------------------------------------------

def test_predict_without_api_key(client):
    response = client.post(
        "/predict",
        json={"record": {}},
    )

    assert response.status_code == 401
    assert get_error_code(response) == "MISSING_API_KEY"


# --------------------------------------------------
# TEST 2: Predict endpoint with invalid API key
# --------------------------------------------------

def test_predict_with_invalid_api_key(client):
    response = client.post(
        "/predict",
        json={"record": {}},
        headers={
            "X-API-Key": "invalid-test-key"
        },
    )

    assert response.status_code == 401
    assert get_error_code(response) == "INVALID_API_KEY"


# --------------------------------------------------
# TEST 3: Batch endpoint without API key
# --------------------------------------------------

def test_batch_without_api_key(client):
    response = client.post(
        "/predict/batch",
        json={"records": []},
    )

    assert response.status_code == 401
    assert get_error_code(response) == "MISSING_API_KEY"


# --------------------------------------------------
# TEST 4: Batch endpoint with invalid API key
# --------------------------------------------------

def test_batch_with_invalid_api_key(client):
    response = client.post(
        "/predict/batch",
        json={"records": []},
        headers={
            "X-API-Key": "invalid-test-key"
        },
    )

    assert response.status_code == 401
    assert get_error_code(response) == "INVALID_API_KEY"


# --------------------------------------------------
# TEST 5: Predict endpoint with valid API key
# --------------------------------------------------

def test_predict_with_valid_api_key_reaches_endpoint(client):
    response = client.post(
        "/predict",
        json={"record": {}},
        headers=get_valid_headers(),
    )

    # Authentication should succeed.
    # Empty input should then fail validation.
    assert response.status_code == 400
