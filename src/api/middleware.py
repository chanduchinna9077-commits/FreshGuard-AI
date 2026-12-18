
"""
FreshGuard AI
Phase 4 - Module 4.19
API Request Tracking Middleware

Features:
- Unique request IDs
- Request and response logging
- HTTP status tracking
- Request processing-time measurement
- Request ID response header
"""

import logging
import time
import uuid

from src.api.monitoring import (
    bind_request_id,
    monitoring_metrics,
    reset_request_id,
)


logger = logging.getLogger("freshguard.api")


class RequestLoggingMiddleware:
    """
    ASGI middleware for tracking HTTP requests.

    Each request receives a unique request ID.
    The ID is returned in the X-Request-ID response header.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):

        # Only process HTTP requests.
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_time = time.perf_counter()

        # Read an incoming request ID if provided.
        request_headers = {
            key.lower(): value
            for key, value in scope.get("headers", [])
        }

        incoming_request_id = request_headers.get(
            b"x-request-id"
        )

        if incoming_request_id:
            try:
                request_id = incoming_request_id.decode("ascii")

                # Prevent excessively long or invalid IDs.
                if (
                    not request_id
                    or len(request_id) > 128
                    or not all(
                        char.isalnum() or char in "-_."
                        for char in request_id
                    )
                ):
                    request_id = str(uuid.uuid4())

            except UnicodeDecodeError:
                request_id = str(uuid.uuid4())

        else:
            request_id = str(uuid.uuid4())

        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "/")
        safe_path = (
            path
            if path in {
                "/",
                "/health",
                "/health/live",
                "/health/ready",
                "/metrics",
                "/predict",
                "/predict/batch",
                "/test",
            }
            else "other"
        )

        status_code = 500
        token = bind_request_id(request_id)
        scope.setdefault("state", {})["request_id"] = request_id

        logger.info(
            "request_started request_id=%s method=%s path=%s",
            request_id,
            method,
            safe_path,
            extra={
                "event": "request_started",
                "request_id": request_id,
                "method": method,
                "path": safe_path,
            },
        )

        async def send_with_tracking(message):

            nonlocal status_code

            if message["type"] == "http.response.start":

                status_code = message["status"]

                headers = list(
                    message.get("headers", [])
                )

                # Attach request ID to the response.
                headers = [
                    (key, value)
                    for key, value in headers
                    if key.lower() != b"x-request-id"
                ]

                headers.append(
                    (
                        b"x-request-id",
                        request_id.encode("ascii"),
                    )
                )

                message = {
                    **message,
                    "headers": headers,
                }

            await send(message)

        try:
            await self.app(
                scope,
                receive,
                send_with_tracking,
            )

        except Exception as exc:
            logger.error(
                "request_failed request_id=%s method=%s path=%s",
                request_id,
                method,
                safe_path,
                extra={
                    "event": "request_failed",
                    "request_id": request_id,
                    "method": method,
                    "path": safe_path,
                    "error_type": type(exc).__name__,
                },
            )
            raise

        finally:
            processing_time = (
                time.perf_counter() - start_time
            )
            route = getattr(scope.get("route"), "path", path)
            safe_route = (
                route
                if route in {
                    "/",
                    "/health",
                    "/health/live",
                    "/health/ready",
                    "/metrics",
                    "/predict",
                    "/predict/batch",
                    "/test",
                }
                else "other"
            )
            monitoring_metrics.record_request(
                method,
                safe_route,
                status_code,
                processing_time,
            )

            logger.info(
                "request_completed request_id=%s "
                "method=%s path=%s status_code=%s "
                "processing_time=%.6fs",
                request_id,
                method,
                safe_route,
                status_code,
                processing_time,
                extra={
                    "event": "request_completed",
                    "request_id": request_id,
                    "method": method,
                    "path": safe_route,
                    "route": safe_route,
                    "status_code": status_code,
                    "duration_seconds": processing_time,
                },
            )
            reset_request_id(token)
