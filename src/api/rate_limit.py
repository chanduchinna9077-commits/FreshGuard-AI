
"""
FreshGuard AI
Phase 4 - Module 4.20
API Rate Limiting Middleware

Features:
- Per-client request limits
- Fixed-window rate limiting
- HTTP 429 responses
- Retry-After header
- Rate-limit response headers

Note:
This implementation stores counters in process memory.
It is intended for a single-process MVP.
"""

import logging
import math
import threading
import time

from fastapi.responses import JSONResponse


logger = logging.getLogger("freshguard.api")


class RateLimitMiddleware:
    """
    Limit the number of requests from each client IP address.

    Default:
    60 requests per 60 seconds.
    """

    def __init__(
        self,
        app,
        max_requests=60,
        window_seconds=60,
    ):
        if max_requests <= 0:
            raise ValueError(
                "max_requests must be greater than zero."
            )

        if window_seconds <= 0:
            raise ValueError(
                "window_seconds must be greater than zero."
            )

        self.app = app
        self.max_requests = max_requests
        self.window_seconds = window_seconds

        # client_ip -> (window_start, request_count)
        self.clients = {}

        self.lock = threading.Lock()

    def get_client_ip(self, scope):
        """Get the client IP address from the ASGI connection."""

        client = scope.get("client")

        if client:
            return client[0]

        return "unknown"

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        client_ip = self.get_client_ip(scope)

        current_time = time.monotonic()

        with self.lock:

            window_start, request_count = self.clients.get(
                client_ip,
                (current_time, 0),
            )

            elapsed = current_time - window_start

            # Start a new fixed window.
            if elapsed >= self.window_seconds:

                window_start = current_time
                request_count = 0

            if request_count >= self.max_requests:

                retry_after = max(
                    1,
                    math.ceil(
                        self.window_seconds - elapsed
                    ),
                )

                remaining = 0

                logger.warning(
                    "rate_limit_exceeded limit=%s window_seconds=%s",
                    self.max_requests,
                    self.window_seconds,
                    extra={
                        "event": "rate_limit_exceeded",
                        "status_code": 429,
                    },
                )

                response = JSONResponse(
                    status_code=429,
                    content={
                        "success": False,
                        "error": {
                            "code": "RATE_LIMIT_EXCEEDED",
                            "message": (
                                "Too many requests. "
                                "Please try again later."
                            ),
                            "details": [],
                        },
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(
                            self.max_requests
                        ),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset": str(retry_after),
                    },
                )

                await response(scope, receive, send)
                return

            # Count the accepted request.
            request_count += 1

            self.clients[client_ip] = (
                window_start,
                request_count,
            )

            remaining = max(
                0,
                self.max_requests - request_count,
            )

            reset_after = max(
                1,
                math.ceil(
                    self.window_seconds
                    - (current_time - window_start)
                ),
            )

        async def send_with_rate_limit_headers(message):

            if message["type"] == "http.response.start":

                headers = list(
                    message.get("headers", [])
                )

                headers.extend([
                    (
                        b"x-ratelimit-limit",
                        str(self.max_requests).encode("ascii"),
                    ),
                    (
                        b"x-ratelimit-remaining",
                        str(remaining).encode("ascii"),
                    ),
                    (
                        b"x-ratelimit-reset",
                        str(reset_after).encode("ascii"),
                    ),
                ])

                message = {
                    **message,
                    "headers": headers,
                }

            await send(message)

        await self.app(
            scope,
            receive,
            send_with_rate_limit_headers,
        )
