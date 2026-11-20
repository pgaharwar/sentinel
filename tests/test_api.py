from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from types import SimpleNamespace

import anyio
import fastapi.routing
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk

from sentinel.api import routes
from sentinel.api.app import create_app
from sentinel.config import Tier, get_settings
from sentinel.graphs import ask as ask_graph
from sentinel.graphs.state import RunContext
from sentinel.models import EchoChatModel, spec_for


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
        "checks": {
            "database": "ok",
            "model_keys": "ok",
            "tracing": "off",
            "data_sources": "ok",
        },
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


# --- streaming edge cases ---------------------------------------------------


class SlowFirstToken(EchoChatModel):
    """Thinks before the first token, like a model on a high reasoning effort."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
        time.sleep(0.3)
        yield from super()._stream(messages, stop, run_manager, **kwargs)


class Broken(EchoChatModel):
    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
        raise ConnectionError("provider down")


def test_stream_rejects_disabled_overrides_with_real_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SENTINEL_ALLOW_REQUEST_OVERRIDES", "false")
    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        r = c.post("/v1/ask/stream", json={"question": "hello there", "tier": "strong"})
    assert r.status_code == 403  # not a 200 stream carrying an error event


def test_unsupported_effort_is_a_400_before_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # never used: no request reaches OpenAI
    monkeypatch.setenv("SENTINEL_FAST_MODEL", "openai:gpt-6-luna")
    monkeypatch.setenv("SENTINEL_FAST_REASONING_EFFORT", "low")
    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        for path in ("/v1/ask", "/v1/ask/stream"):
            r = c.post(path, json={"question": "hello there", "reasoning_effort": "minimal"})
            assert r.status_code == 400, path
            assert "supports reasoning effort" in r.json()["detail"]


def test_stream_sends_keepalive_pings_while_model_is_quiet(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fastapi.routing, "_PING_INTERVAL", 0.05)  # 15 s in production
    monkeypatch.setattr(ask_graph, "get_chat_model", lambda *a, **k: SlowFirstToken(label="slow"))
    with client.stream("POST", "/v1/ask/stream", json={"question": "think hard"}) as r:
        raw = "".join(r.iter_text())
    assert ": ping" in raw
    assert raw.index(": ping") < raw.index("event: token")
    assert "event: done" in raw


def test_model_failure_mid_stream_sends_error_event(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ask_graph, "get_chat_model", lambda *a, **k: Broken(label="broken"))
    with client.stream("POST", "/v1/ask/stream", json={"question": "hello there"}) as r:
        raw = "".join(r.iter_text())
    assert "event: error" in raw
    assert "provider down" not in raw  # internal details stay in the logs
    assert "event: done" not in raw


async def test_client_disconnect_cancels_the_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: on disconnect Starlette cancels the response with a sticky anyio
    cancellation. The model call must stop, not keep generating (and billing) unseen."""
    log: list[str] = []

    class SlowAsync(EchoChatModel):
        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            try:
                for i in range(50):
                    await asyncio.sleep(0.05)
                    log.append(f"token {i}")
                    chunk = ChatGenerationChunk(message=AIMessageChunk(content=f" t{i}"))
                    if run_manager:
                        await run_manager.on_llm_new_token(f" t{i}", chunk=chunk)
                    yield chunk
            except asyncio.CancelledError:
                log.append("cancelled")
                raise

    monkeypatch.setattr(ask_graph, "get_chat_model", lambda *a, **k: SlowAsync(label="slow"))
    graph = ask_graph.build_ask_graph()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(ask_graph=graph)))
    run = routes.Run(
        ctx=RunContext(),
        session_id="s1",
        spec=spec_for(Tier.FAST),
        config={},
        graph_input={"messages": [HumanMessage("q")]},
    )

    async def consume() -> None:
        async for _ in routes.ask_stream(run, request, get_settings()):  # type: ignore[arg-type]
            pass

    with anyio.move_on_after(0.3):  # sticky cancellation, as Starlette does on disconnect
        await consume()
    tokens_at_disconnect = sum(e.startswith("token") for e in log)
    await asyncio.sleep(0.5)

    assert "cancelled" in log
    assert sum(e.startswith("token") for e in log) == tokens_at_disconnect  # nothing after
