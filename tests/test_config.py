
import pytest

from src.api.config import Settings


def test_default_configuration(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")

    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("APP_VERSION", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("RATE_LIMIT_MAX_REQUESTS", raising=False)
    monkeypatch.delenv("RATE_LIMIT_WINDOW_SECONDS", raising=False)

    settings = Settings.from_env()

    assert settings.app_name == "FreshGuard AI API"
    assert settings.app_version == "1.4.0"
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.rate_limit_max_requests == 60
    assert settings.rate_limit_window_seconds == 60
    assert settings.api_key == "test-secret-key"


def test_custom_configuration(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("APP_NAME", "Test API")
    monkeypatch.setenv("APP_VERSION", "2.0.0")
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", "100")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "30")

    settings = Settings.from_env()

    assert settings.app_name == "Test API"
    assert settings.app_version == "2.0.0"
    assert settings.environment == "testing"
    assert settings.log_level == "DEBUG"
    assert settings.rate_limit_max_requests == 100
    assert settings.rate_limit_window_seconds == 30


def test_invalid_environment(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("APP_ENV", "invalid")

    with pytest.raises(ValueError):
        Settings.from_env()


def test_invalid_rate_limit(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", "0")

    with pytest.raises(ValueError):
        Settings.from_env()


def test_invalid_log_level(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("LOG_LEVEL", "INVALID")

    with pytest.raises(ValueError):
        Settings.from_env()


def test_non_integer_rate_limit(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", "abc")

    with pytest.raises(ValueError):
        Settings.from_env()
