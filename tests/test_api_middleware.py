
"""
FreshGuard AI
Phase 4 - Module 4.19
API Middleware Tests
"""

import logging
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.middleware import RequestLoggingMiddleware
from src.api.error_handlers import register_exception_handlers


# ------------------------------------------------------------
# TEST APPLICATION
# ------------------------------------------------------------

app = FastAPI()

# Register request logging middleware.
app.add_middleware(RequestLoggingMiddleware)

# Register centralized exception handlers.
register_exception_handlers(app)


@app.get("/test")
def middleware_test_endpoint():
    return {
        "success": True,
        "message": "Middleware test successful",
    }


client = TestClient(app)


# ------------------------------------------------------------
# TEST 1: REQUEST ID IS GENERATED
# ------------------------------------------------------------

def test_request_id_is_generated():

    response = client.get("/test")

    assert response.status_code == 200

    request_id = response.headers.get("x-request-id")

    assert request_id is not None

    # Verify that the ID is a valid UUID.
    uuid.UUID(request_id)


# ------------------------------------------------------------
# TEST 2: EXISTING REQUEST ID IS PRESERVED
# ------------------------------------------------------------

def test_existing_request_id_is_preserved():

    custom_request_id = "freshguard-test-123"

    response = client.get(
        "/test",
        headers={
            "X-Request-ID": custom_request_id,
        },
    )

    assert response.status_code == 200

    assert (
        response.headers["x-request-id"]
        == custom_request_id
    )


# ------------------------------------------------------------
# TEST 3: INVALID REQUEST ID IS REPLACED
# ------------------------------------------------------------

def test_invalid_request_id_is_replaced():

    response = client.get(
        "/test",
        headers={
            "X-Request-ID": "invalid request id!",
        },
    )

    assert response.status_code == 200

    generated_id = response.headers["x-request-id"]

    assert generated_id != "invalid request id!"

    uuid.UUID(generated_id)


# ------------------------------------------------------------
# TEST 4: REQUEST DETAILS ARE LOGGED
# ------------------------------------------------------------

def test_request_logging(caplog):

    with caplog.at_level(
        logging.INFO,
        logger="freshguard.api",
    ):

        response = client.get("/test")

    assert response.status_code == 200

    request_id = response.headers["x-request-id"]

    logs = caplog.text

    assert "request_started" in logs
    assert "request_completed" in logs

    assert request_id in logs
    assert "GET" in logs
    assert "/test" in logs
    assert "status_code=200" in logs
    assert "processing_time=" in logs
