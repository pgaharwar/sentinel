"""Shared fixtures. Every test runs on the fake model: no API keys, no network, no cost."""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest

from sentinel import tools
from sentinel.config import get_settings
from sentinel.data import edgar, finnhub, http
from sentinel.models import build_chat_model

TEST_ENV = {
    "SENTINEL_ENV": "test",
    "SENTINEL_FAST_MODEL": "fake:fast",
    "SENTINEL_FAST_REASONING_EFFORT": "",
    "SENTINEL_STRONG_MODEL": "fake:strong",
    "SENTINEL_STRONG_REASONING_EFFORT": "",
    "SENTINEL_EMBEDDING_MODEL": "fake:hash",
    "SENTINEL_TRACING_ENABLED": "false",
    "SENTINEL_ALLOW_REQUEST_OVERRIDES": "true",
    "SENTINEL_SEC_USER_AGENT": "Sentinel tests tests@example.com",
    "FINNHUB_API_KEY": "test-finnhub-key",
}


def _clear_caches() -> None:
    get_settings.cache_clear()
    build_chat_model.cache_clear()
    edgar.cache.clear()
    finnhub.cache.clear()
    tools.search_cache.clear()


def _no_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected network call in a test: {request.url}")


@pytest.fixture(autouse=True)
def fake_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key, value in TEST_ENV.items():
        monkeypatch.setenv(key, value)
    # Data sources answer from tests' mock transports; anything else fails loudly.
    monkeypatch.setattr(http, "transport", httpx.MockTransport(_no_network))
    monkeypatch.setattr(http, "BACKOFF_S", 0.0)
    monkeypatch.setattr(edgar.rate_limit, "seconds", 0.0)
    _clear_caches()
    yield
    _clear_caches()
