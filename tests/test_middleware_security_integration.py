
"""
FreshGuard AI
Phase 4 - Module 4.23.4
Middleware Security and Interaction Tests
"""

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from src.api.security import verify_api_key
from src.api.middleware import RequestLoggingMiddleware
from src.api.rate_limit import RateLimitMiddleware
from src.api.error_handlers import register_exception_handlers


def create_test_app():

    app = FastAPI()

    # Register rate limiting first.
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=2,
        window_seconds=60,
    )

    # Register logging last so it wraps rate limiting.
    app.add_middleware(RequestLoggingMiddleware)

    register_exception_handlers(app)

    @app.get("/protected")
    def protected_endpoint(
        authenticated: bool = Depends(verify_api_key),
    ):
        return {
            "success": True,
            "message": "Authentication successful",
        }

    return app


# TEST 1: Missing API key includes request ID.

def test_missing_api_key_has_request_id():

    client = TestClient(create_test_app())

    response = client.get("/protected")

    assert response.status_code == 401
    assert "x-request-id" in response.headers

    data = response.json()

    assert data["success"] is False
    assert data["error"]["code"] == "MISSING_API_KEY"


# TEST 2: Invalid API key includes request ID.

def test_invalid_api_key_has_request_id():

    client = TestClient(create_test_app())

    response = client.get(
        "/protected",
        headers={"X-API-Key": "invalid-test-key"},
    )

    assert response.status_code == 401
    assert "x-request-id" in response.headers

    data = response.json()

    assert data["error"]["code"] == "INVALID_API_KEY"


# TEST 3: Authentication failures count toward rate limit.

def test_authentication_failures_count_toward_rate_limit():

    client = TestClient(create_test_app())

    first = client.get("/protected")

    second = client.get(
        "/protected",
        headers={"X-API-Key": "invalid-test-key"},
    )

    third = client.get(
        "/protected",
        headers={"X-API-Key": "valid-test-key"},
    )

    assert first.status_code == 401
    assert second.status_code == 401
    assert third.status_code == 429

    assert "x-request-id" in third.headers
    assert third.headers["x-ratelimit-remaining"] == "0"
    assert "retry-after" in third.headers


# TEST 4: Custom request ID is preserved on rate-limit response.

def test_custom_request_id_preserved_on_rate_limit():

    client = TestClient(create_test_app())

    client.get("/protected")
    client.get("/protected")

    response = client.get(
        "/protected",
        headers={"X-Request-ID": "freshguard-test-123"},
    )

    assert response.status_code == 429

    assert (
        response.headers["x-request-id"]
        == "freshguard-test-123"
    )
