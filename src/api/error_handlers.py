
import logging

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.monitoring import get_request_id


logger = logging.getLogger("freshguard.api")


def _log_api_error(request, status_code, error_code, error_type=None):
    """Log error classifications only; never include submitted values."""

    logger.warning(
        "api_error request_id=%s status_code=%s error_code=%s",
        getattr(request.state, "request_id", None) or get_request_id(),
        status_code,
        error_code,
        extra={
            "event": "api_error",
            "request_id": (
                getattr(request.state, "request_id", None)
                or get_request_id()
            ),
            "status_code": status_code,
            "error_code": error_code,
            "error_type": error_type,
        },
    )


def register_exception_handlers(app):

    # --------------------------------------------------
    # REQUEST VALIDATION ERRORS
    # --------------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ):
        _log_api_error(
            request,
            422,
            "VALIDATION_ERROR",
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed.",
                    "details": exc.errors(),
                },
            },
        )

    # --------------------------------------------------
    # VALUE ERRORS
    # --------------------------------------------------

    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request,
        exc: ValueError,
    ):
        _log_api_error(
            request,
            400,
            "BAD_REQUEST",
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": {
                    "code": "BAD_REQUEST",
                    "message": str(exc),
                },
            },
        )

    # --------------------------------------------------
    # HTTP EXCEPTIONS
    # --------------------------------------------------

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ):

        # IMPORTANT:
        # Preserve custom error responses from security.py.
        if (
            isinstance(exc.detail, dict)
            and "error" in exc.detail
        ):
            response_content = exc.detail

        else:
            error_codes = {
                400: "BAD_REQUEST",
                401: "UNAUTHORIZED",
                403: "FORBIDDEN",
                404: "NOT_FOUND",
                405: "METHOD_NOT_ALLOWED",
                429: "RATE_LIMIT_EXCEEDED",
            }

            response_content = {
                "success": False,
                "error": {
                    "code": error_codes.get(
                        exc.status_code,
                        "HTTP_ERROR",
                    ),
                    "message": (
                        exc.detail
                        if isinstance(exc.detail, str)
                        else "An HTTP error occurred."
                    ),
                },
            }

        error_code = response_content.get(
            "error", {}
        ).get("code", "HTTP_ERROR")
        _log_api_error(
            request,
            exc.status_code,
            error_code,
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=exc.status_code,
            content=response_content,
            headers=exc.headers,
        )

    # --------------------------------------------------
    # UNEXPECTED SERVER ERRORS
    # --------------------------------------------------

    @app.exception_handler(Exception)
    async def general_exception_handler(
        request: Request,
        exc: Exception,
    ):
        _log_api_error(
            request,
            500,
            "INTERNAL_SERVER_ERROR",
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected server error occurred.",
                },
            },
        )
