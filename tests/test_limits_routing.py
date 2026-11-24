"""Phase 10: per-user rate limits, routing questions to a tier, and the filings-search cache."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient

from sentinel import tools
from sentinel.api.app import create_app
from sentinel.config import Tier, get_settings
from sentinel.ratelimit import check_rate
from sentinel.routing import choose_tier


async def test_a_user_gets_n_requests_per_window() -> None:
    redis = FakeAsyncRedis()
    assert [await check_rate(redis, "pawan", limit=2) for _ in range(2)] == [None, None]
    retry_after = await check_rate(redis, "pawan", limit=2)
    assert retry_after is not None and 0 < retry_after <= 60
    assert await check_rate(redis, "eve", limit=2) is None  # per user


async def test_no_limit_or_no_redis_lets_everything_through() -> None:
    assert await check_rate(FakeAsyncRedis(), "u", limit=0) is None
    assert await check_rate(None, "u", limit=1) is None  # fail open


def test_the_api_answers_429_with_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_RATE_LIMIT_PER_MINUTE", "1")
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        client.app.state.redis = FakeAsyncRedis()  # type: ignore[attr-defined]
        assert client.post("/v1/ask", json={"question": "hello"}).status_code == 200
        limited = client.post("/v1/ask", json={"question": "hello"})
        assert limited.status_code == 429 and int(limited.headers["retry-after"]) > 0
        other = client.post("/v1/ask", json={"question": "hello"}, headers={"x-user-id": "eve"})
        assert other.status_code == 200


@pytest.mark.parametrize(
    ("question", "tier"),
    [
        ("What is NVIDIA's stock price?", Tier.FAST),
        ("Compare NVIDIA's and AMD's gross margins", Tier.STRONG),
        ("NVDA vs AMD revenue", Tier.STRONG),
        ("Revenue of NVDA, AMD and MU last year?", Tier.STRONG),
        ("x" * 400, Tier.STRONG),
    ],
)
def test_hard_looking_questions_go_to_the_strong_tier(question: str, tier: Tier) -> None:
    assert choose_tier(question) == tier


def test_routing_is_off_unless_configured_and_the_request_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hard = {"question": "Compare NVDA and AMD"}
    with TestClient(create_app()) as client:
        assert client.post("/v1/ask", json=hard).json()["tier"] == "fast"  # off by default
    monkeypatch.setenv("SENTINEL_ROUTING", "heuristic")
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        assert client.post("/v1/ask", json=hard).json()["tier"] == "strong"
        chosen = client.post("/v1/ask", json={**hard, "tier": "fast"}).json()
        assert chosen["tier"] == "fast"  # an explicit tier always wins


async def test_the_same_search_within_the_hour_is_served_from_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class Conn:
        async def __aenter__(self) -> Conn:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    async def fake_connect(url: str) -> Conn:
        return Conn()

    async def fake_retrieve(conn: Any, question: str, *args: Any) -> list[Any]:
        calls.append(question)
        return (
            []
            if "nothing" in question
            else [type("Hit", (), {"url": "u", "score": 9.0, "text": "t"})()]
        )

    monkeypatch.setattr(tools.store, "connect", fake_connect)
    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    monkeypatch.setattr(tools, "source_label", lambda hit: "NVDA 10-K")
    for question in ("H20 revenue?", "  h20   REVENUE? "):  # same question, other spacing and case
        result = json.loads(
            await tools.search_filings.ainvoke({"question": question, "ticker": "nvda"})
        )
        assert result[0]["source"] == "NVDA 10-K"
    assert calls == ["H20 revenue?"]  # the second came from the cache

    for _ in range(2):  # nothing found isn't cached: a newly indexed filing shows up at once
        await tools.search_filings.ainvoke({"question": "nothing here", "ticker": "NVDA"})
    assert calls.count("nothing here") == 2
