
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.main import app as production_app
from src.api.rate_limit import RateLimitMiddleware


def test_rate_limit_middleware_registered():
    registered_middleware = [
        middleware.cls
        for middleware in production_app.user_middleware
    ]
    assert RateLimitMiddleware in registered_middleware


def create_integration_app():
    app = FastAPI()
    app.mount("/", production_app)

    app.add_middleware(
        RateLimitMiddleware,
        max_requests=2,
        window_seconds=60,
    )
    return app


def test_production_api_rate_limit():
    client = TestClient(create_integration_app())

    first = client.get("/health")
    second = client.get("/health")
    third = client.get("/health")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429


def test_production_api_rate_limit_error():
    client = TestClient(create_integration_app())

    client.get("/health")
    client.get("/health")
    response = client.get("/health")

    assert response.status_code == 429
    data = response.json()
    assert data["success"] is False
    assert data["error"]["code"] == "RATE_LIMIT_EXCEEDED"


def test_production_api_rate_limit_headers():
    client = TestClient(create_integration_app())

    client.get("/health")
    client.get("/health")
    response = client.get("/health")

    assert response.status_code == 429
    assert response.headers["x-ratelimit-limit"] == "2"
    assert response.headers["x-ratelimit-remaining"] == "0"
    assert "retry-after" in response.headers
    assert "x-ratelimit-reset" in response.headers
