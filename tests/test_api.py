from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from sentinel.api import routes
from sentinel.api.app import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as c:
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.headers["x-request-id"]


def test_ready_reports_database_down(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def down(url: str, timeout_s: float = 2.0) -> None:
        raise ConnectionRefusedError

    monkeypatch.setattr(routes, "check_database", down)
    r = client.get("/health/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["database"] == "error: ConnectionRefusedError"
    assert r.json()["checks"]["model_keys"] == "ok"


def test_ready_ok(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def up(url: str, timeout_s: float = 2.0) -> None:
        return None

    monkeypatch.setattr(routes, "check_database", up)
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "checks": {"database": "ok", "model_keys": "ok", "tracing": "off"},
    }


def test_ask_returns_answer_model_and_usage(client: TestClient) -> None:
    r = client.post(
        "/v1/ask", json={"question": "What does Micron make?"}, headers={"x-user-id": "pawan"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "[fake:fast] What does Micron make?"
    assert body["model"] == "fake:fast"
    assert body["tier"] == "fast"
    assert body["usage"]["total_tokens"] > 0


def test_ask_tier_and_effort_override(client: TestClient) -> None:
    r = client.post(
        "/v1/ask", json={"question": "hello there", "tier": "strong", "reasoning_effort": "high"}
    )
    assert r.status_code == 200
    assert r.json()["model"] == "fake:strong"
    assert r.json()["reasoning_effort"] == "high"


def test_overrides_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_ALLOW_REQUEST_OVERRIDES", "false")
    from sentinel.config import get_settings

    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        r = c.post("/v1/ask", json={"question": "hello there", "tier": "strong"})
    assert r.status_code == 403


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "hi"},
        {"question": "hello there", "reasoning_effort": "turbo"},
        {"question": "hello", "tier": "huge"},
    ],
)
def test_ask_validation(client: TestClient, payload: dict[str, object]) -> None:
    assert client.post("/v1/ask", json=payload).status_code == 422


def test_ask_stream_sends_tokens_then_done(client: TestClient) -> None:
    with client.stream("POST", "/v1/ask/stream", json={"question": "stream this please"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = [block for block in raw.strip().split("\n\n") if block]
    names = [e.split("\n")[0].removeprefix("event: ") for e in events]
    assert names[-1] == "done" and set(names[:-1]) == {"token"}
    text = "".join(json.loads(e.split("\n")[1].removeprefix("data: "))["text"] for e in events[:-1])
    assert text == "[fake:fast] stream this please"
    done = json.loads(events[-1].split("\n")[1].removeprefix("data: "))
    assert done["model"] == "fake:fast"
