"""Production safety checks: unsafe prod settings are rejected, a bad model config fails at
startup, prod refuses to start untraced, and prod logs are JSON."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from sentinel.api.app import create_app
from sentinel.config import Settings, get_settings
from sentinel.models import ModelConfigError, check_model_config
from sentinel.observability import JsonFormatter

SAFE_PROD = {
    "env": "prod",
    "fast_model": "openai:gpt-6-luna",
    "strong_model": "openai:gpt-6.1-sol",
    "embedding_model": "openai:text-embedding-3-small",
    "tracing_enabled": True,
    "allow_request_overrides": False,
}


def test_safe_prod_settings_are_accepted() -> None:
    Settings(_env_file=None, **SAFE_PROD)  # type: ignore[arg-type]


def test_prod_lists_every_unsafe_setting_at_once() -> None:
    with pytest.raises(ValidationError) as err:
        Settings(
            _env_file=None,
            env="prod",
            fast_model="fake:fast",
            strong_model="fake:strong",
            tracing_enabled=False,
            allow_request_overrides=True,
        )
    message = str(err.value)
    for problem in (
        "SENTINEL_FAST_MODEL is the fake test model",
        "SENTINEL_STRONG_MODEL is the fake test model",
        "SENTINEL_TRACING_ENABLED must be true",
        "SENTINEL_ALLOW_REQUEST_OVERRIDES must be false",
    ):
        assert problem in message


def test_dev_and_test_allow_the_fake_model_and_overrides() -> None:
    for env in ("dev", "test"):
        s = Settings(_env_file=None, env=env, fast_model="fake:fast", allow_request_overrides=True)
        assert s.fast_model == "fake:fast"


def test_log_level_is_normalised_and_checked() -> None:
    assert Settings(_env_file=None, log_level="debug").log_level == "DEBUG"
    with pytest.raises(ValidationError, match="log_level"):
        Settings(_env_file=None, log_level="verbose")


def test_check_model_config_rejects_an_unsupported_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # never used: nothing is sent
    bad = Settings(_env_file=None, fast_model="openai:gpt-6-luna", fast_reasoning_effort="minimal")
    with pytest.raises(ModelConfigError, match="supports reasoning effort"):
        check_model_config(bad)


@pytest.fixture
def prod_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Environment for a prod app start with real (never called) OpenAI models."""
    monkeypatch.setenv("SENTINEL_ENV", "prod")
    monkeypatch.setenv("SENTINEL_FAST_MODEL", "openai:gpt-6-luna")
    monkeypatch.setenv("SENTINEL_STRONG_MODEL", "openai:gpt-6.1-sol")
    monkeypatch.setenv("SENTINEL_EMBEDDING_MODEL", "openai:text-embedding-3-small")
    monkeypatch.setenv("SENTINEL_TRACING_ENABLED", "true")
    monkeypatch.setenv("SENTINEL_ALLOW_REQUEST_OVERRIDES", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    get_settings.cache_clear()
    return monkeypatch


def test_prod_app_refuses_to_start_without_tracing_keys(prod_env: pytest.MonkeyPatch) -> None:
    prod_env.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    prod_env.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="needs tracing"), TestClient(create_app()):
        pass


def test_prod_app_refuses_to_start_with_unsafe_settings(prod_env: pytest.MonkeyPatch) -> None:
    prod_env.setenv("SENTINEL_FAST_MODEL", "fake:fast")
    get_settings.cache_clear()
    with pytest.raises(ValidationError, match="fake test model"), TestClient(create_app()):
        pass


def test_prod_app_starts_when_everything_is_set(prod_env: pytest.MonkeyPatch) -> None:
    prod_env.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    prod_env.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    prod_env.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # nothing is sent at startup
    with TestClient(create_app()) as c:
        assert c.get("/health").status_code == 200


def test_json_log_lines() -> None:
    record = logging.LogRecord("sentinel", logging.ERROR, __file__, 1, "ask %s", ("failed",), None)
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record.exc_info = sys.exc_info()
    line = json.loads(JsonFormatter().format(record))
    assert line["level"] == "ERROR"
    assert line["logger"] == "sentinel"
    assert line["message"] == "ask failed"
    assert "ValueError: boom" in line["exc"]
    assert line["ts"].endswith("+00:00")
