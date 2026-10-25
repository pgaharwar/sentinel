"""Shared fixtures. Every test runs on the fake model: no API keys, no network, no cost."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from sentinel.config import get_settings
from sentinel.models import build_chat_model

TEST_ENV = {
    "SENTINEL_ENV": "test",
    "SENTINEL_FAST_MODEL": "fake:fast",
    "SENTINEL_FAST_REASONING_EFFORT": "",
    "SENTINEL_STRONG_MODEL": "fake:strong",
    "SENTINEL_STRONG_REASONING_EFFORT": "",
    "SENTINEL_TRACING_ENABLED": "false",
    "SENTINEL_ALLOW_REQUEST_OVERRIDES": "true",
}


def _clear_caches() -> None:
    get_settings.cache_clear()
    build_chat_model.cache_clear()


@pytest.fixture(autouse=True)
def fake_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key, value in TEST_ENV.items():
        monkeypatch.setenv(key, value)
    _clear_caches()
    yield
    _clear_caches()
