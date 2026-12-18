
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone

from dotenv import load_dotenv

from src.api.monitoring import get_request_id


# Load environment variables from .env
load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    environment: str
    log_level: str
    rate_limit_max_requests: int
    rate_limit_window_seconds: int
    api_key: str

    @classmethod
    def from_env(cls):

        # Read application configuration
        app_name = os.getenv(
            "APP_NAME", "FreshGuard AI API"
        ).strip()

        app_version = os.getenv(
            "APP_VERSION", "1.4.0"
        ).strip()

        environment = os.getenv(
            "APP_ENV", "development"
        ).strip().lower()

        log_level = os.getenv(
            "LOG_LEVEL", "INFO"
        ).strip().upper()

        # Read rate limit configuration
        try:
            max_requests = int(
                os.getenv("RATE_LIMIT_MAX_REQUESTS", "60")
            )

            window_seconds = int(
                os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")
            )

        except ValueError:
            raise ValueError(
                "Rate limit values must be valid integers"
            )

        # Read API key
        api_key = os.getenv("API_KEY", "").strip()

        # Validate application configuration
        if not app_name:
            raise ValueError("APP_NAME cannot be empty")

        if not app_version:
            raise ValueError("APP_VERSION cannot be empty")

        if environment not in {
            "development",
            "testing",
            "production",
        }:
            raise ValueError("Invalid APP_ENV")

        if log_level not in {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }:
            raise ValueError("Invalid LOG_LEVEL")

        # Validate rate limits
        if max_requests <= 0:
            raise ValueError(
                "RATE_LIMIT_MAX_REQUESTS must be positive"
            )

        if window_seconds <= 0:
            raise ValueError(
                "RATE_LIMIT_WINDOW_SECONDS must be positive"
            )

        # Validate API key
        if not api_key:
            raise ValueError(
                "API_KEY must be configured"
            )

        # Return application settings
        return cls(
            app_name=app_name,
            app_version=app_version,
            environment=environment,
            log_level=log_level,
            rate_limit_max_requests=max_requests,
            rate_limit_window_seconds=window_seconds,
            api_key=api_key,
        )


def get_settings():
    return Settings.from_env()


class JsonLogFormatter(logging.Formatter):
    """Format logs as JSON while including only approved structured fields."""

    STRUCTURED_FIELDS = (
        "event",
        "request_id",
        "method",
        "path",
        "route",
        "status_code",
        "duration_seconds",
        "operation",
        "batch_size",
        "success",
        "error_code",
        "error_type",
        "model_name",
    )

    def format(self, record):
        request_id = getattr(record, "request_id", None) or get_request_id()
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if request_id:
            payload["request_id"] = request_id

        for field in self.STRUCTURED_FIELDS:
            if field == "request_id":
                continue
            value = getattr(record, field, None)
            if value is not None and isinstance(
                value,
                (str, int, float, bool),
            ):
                payload[field] = value

        return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def configure_logging(settings):
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        handlers=[handler],
        force=True,
    )
