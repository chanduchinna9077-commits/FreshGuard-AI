
"""
FreshGuard AI
Phase 4 - Module 4.20
Rate Limiting Tests
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.rate_limit import RateLimitMiddleware


def create_test_app(max_requests=2):

    app = FastAPI()

    app.add_middleware(
        RateLimitMiddleware,
        max_requests=max_requests,
        window_seconds=60,
    )

    @app.get("/test")
    def test_endpoint():
        return {
            "success": True,
            "message": "Request accepted",
        }

    return app


# ------------------------------------------------------------
# TEST 1: NORMAL REQUEST IS ACCEPTED
# ------------------------------------------------------------

def test_normal_request_is_accepted():

    app = create_test_app()

    client = TestClient(app)

    response = client.get("/test")

    assert response.status_code == 200
    assert response.json()["success"] is True


# ------------------------------------------------------------
# TEST 2: RATE LIMIT HEADERS ARE PRESENT
# ------------------------------------------------------------

def test_rate_limit_headers():

    app = create_test_app()

    client = TestClient(app)

    response = client.get("/test")

    assert response.status_code == 200

    assert response.headers["x-ratelimit-limit"] == "2"
    assert response.headers["x-ratelimit-remaining"] == "1"
    assert "x-ratelimit-reset" in response.headers


# ------------------------------------------------------------
# TEST 3: REQUESTS ABOVE THE LIMIT ARE BLOCKED
# ------------------------------------------------------------

def test_excessive_requests_are_blocked():

    app = create_test_app(max_requests=2)

    client = TestClient(app)

    first = client.get("/test")
    second = client.get("/test")
    third = client.get("/test")

    assert first.status_code == 200
    assert second.status_code == 200

    assert third.status_code == 429


# ------------------------------------------------------------
# TEST 4: RATE LIMIT ERROR RESPONSE
# ------------------------------------------------------------

def test_rate_limit_error_response():

    app = create_test_app(max_requests=1)

    client = TestClient(app)

    client.get("/test")

    response = client.get("/test")

    assert response.status_code == 429

    data = response.json()

    assert data["success"] is False

    assert (
        data["error"]["code"]
        == "RATE_LIMIT_EXCEEDED"
    )

    assert "Retry-After" in response.headers


# ------------------------------------------------------------
# TEST 5: REQUESTS ARE ACCEPTED AFTER WINDOW RESET
# ------------------------------------------------------------


def test_rate_limit_window_reset():

    import time

    app = FastAPI()

    app.add_middleware(
        RateLimitMiddleware,
        max_requests=1,
        window_seconds=0.05,
    )

    @app.get("/test")
    def test_endpoint():
        return {"success": True}

    client = TestClient(app)

    first = client.get("/test")
    assert first.status_code == 200

    second = client.get("/test")
    assert second.status_code == 429

    time.sleep(0.06)

    third = client.get("/test")
    assert third.status_code == 200
