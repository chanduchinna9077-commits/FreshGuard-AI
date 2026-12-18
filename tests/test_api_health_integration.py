
import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.services.model_service import model_service


@pytest.fixture(scope="module")
def client():
    """Start the application and load its resources."""
    with TestClient(api_main.app) as test_client:
        yield test_client


# --------------------------------------------------
# TEST 1: Liveness endpoint
# --------------------------------------------------

def test_liveness_returns_success(client):
    response = client.get("/health/live")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["data"]["status"] == "alive"


# --------------------------------------------------
# TEST 2: Readiness when resources are loaded
# --------------------------------------------------

def test_readiness_when_resources_are_available(client):
    response = client.get("/health/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["data"]["status"] == "ready"

    assert all(data["data"]["models_loaded"].values())
    assert all(data["data"]["pipelines_loaded"].values())


# --------------------------------------------------
# TEST 3: Readiness when resources are unavailable
# --------------------------------------------------

def test_readiness_when_resources_are_unavailable(
    client, monkeypatch
):
    monkeypatch.setattr(model_service, "is_ready", lambda: False)
    monkeypatch.setattr(
        model_service,
        "get_status",
        lambda: {
            "models_loaded": {
                "regression": False,
                "classification": False,
                "anomaly": False,
            },
            "pipelines_loaded": {
                "regression": False,
                "classification": False,
                "anomaly": False,
            },
            "anomaly_threshold": None,
        },
    )

    response = client.get("/health/ready")

    assert response.status_code == 503

    data = response.json()

    assert data["success"] is False
    assert data["data"]["status"] == "not_ready"

    assert not any(data["data"]["models_loaded"].values())


# --------------------------------------------------
# TEST 4: Detailed health when resources are loaded
# --------------------------------------------------

def test_health_when_resources_are_available(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["data"]["status"] == "healthy"

    assert all(data["data"]["models_loaded"].values())
    assert all(data["data"]["pipelines_loaded"].values())

    assert data["data"]["anomaly_threshold"] is not None
    assert "environment" in data["data"]


# --------------------------------------------------
# TEST 5: Detailed health when resources are unavailable
# --------------------------------------------------

def test_health_when_resources_are_unavailable(
    client, monkeypatch
):
    monkeypatch.setattr(model_service, "is_ready", lambda: False)
    monkeypatch.setattr(
        model_service,
        "get_status",
        lambda: {
            "models_loaded": {
                "regression": False,
                "classification": False,
                "anomaly": False,
            },
            "pipelines_loaded": {
                "regression": False,
                "classification": False,
                "anomaly": False,
            },
            "anomaly_threshold": None,
        },
    )

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is False
    assert data["data"]["status"] == "unavailable"

    assert not any(data["data"]["models_loaded"].values())
