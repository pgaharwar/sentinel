from __future__ import annotations

import os

import langfuse.langchain
import pytest

from sentinel.config import Settings
from sentinel.observability import new_trace_handler

ENV_VAR = "LANGFUSE_TRACING_ENVIRONMENT"


@pytest.fixture
def tracing_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing keys present, no real Langfuse client, and no environment set yet."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv(ENV_VAR, "placeholder")  # recorded, so it's restored after the test
    monkeypatch.delenv(ENV_VAR)
    monkeypatch.setattr(langfuse.langchain, "CallbackHandler", lambda: object())


def test_trace_environment_follows_sentinel_env(tracing_on: None) -> None:
    assert new_trace_handler(Settings(_env_file=None, env="prod", tracing_enabled=True))
    assert os.environ[ENV_VAR] == "prod"


def test_explicit_langfuse_environment_wins(
    tracing_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, "staging")
    new_trace_handler(Settings(_env_file=None, env="prod", tracing_enabled=True))
    assert os.environ[ENV_VAR] == "staging"


def test_no_handler_and_no_environment_when_tracing_is_off(tracing_on: None) -> None:
    assert new_trace_handler(Settings(_env_file=None, tracing_enabled=False)) is None
    assert ENV_VAR not in os.environ
