"""Online evals: the free checks, the sampled grounding judge, recording, and the routes."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from sentinel.api.app import create_app
from sentinel.config import Settings, get_settings
from sentinel.graphs import online_eval
from sentinel.graphs.online_eval import OnlineScores, record, score_run, should_judge
from test_agent_evaluate import use_judges


def run_messages(tool_text: str = '{"revenue": 100}') -> list[AnyMessage]:
    call = {"name": "get_financials", "args": {"ticker": "NVDA"}, "id": "c1", "type": "tool_call"}
    return [
        HumanMessage("What was NVIDIA's revenue?"),
        AIMessage("", tool_calls=[call]),
        ToolMessage(tool_text, tool_call_id="c1", name="get_financials"),
        AIMessage("Revenue was 100. It grew fast."),
    ]


def test_the_sample_follows_the_rate() -> None:
    settings = Settings(_env_file=None, online_eval_rate=0.25)  # type: ignore[call-arg]
    assert should_judge(settings, draw=lambda: 0.1)
    assert not should_judge(settings, draw=lambda: 0.3)
    off = Settings(_env_file=None)  # type: ignore[call-arg]
    assert off.online_eval_rate == 0
    assert not should_judge(off, draw=lambda: 0.0)  # 0 means never


async def test_free_checks_always_judges_only_when_sampled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rules = use_judges(monkeypatch, "grew fast")
    messages = run_messages("Error: no data for NVDA")
    free = await score_run(messages, get_settings(), judge=False)
    assert free == OnlineScores(tool_errors=1)
    assert rules.calls == []  # not sampled: no judge call

    judged = await score_run(run_messages(), get_settings(), judge=True)
    assert (judged.tool_errors, judged.grounded) == (0, 0.5)
    assert judged.ungrounded == ["It grew fast."]


class FakeLangfuse:
    def __init__(self) -> None:
        self.scores: list[dict[str, Any]] = []

    def create_score(self, **score: Any) -> None:
        self.scores.append(score)


@pytest.fixture
def langfuse(monkeypatch: pytest.MonkeyPatch) -> FakeLangfuse:
    fake = FakeLangfuse()
    monkeypatch.setattr("langfuse.get_client", lambda: fake)
    return fake


def test_scores_go_on_the_trace(langfuse: FakeLangfuse) -> None:
    record("t1", OnlineScores(tool_errors=0, grounded=0.5, ungrounded=["It grew fast."]))
    assert langfuse.scores == [
        {"name": "tool_errors", "value": 0, "trace_id": "t1", "data_type": "NUMERIC"},
        {
            "name": "grounded",
            "value": 0.5,
            "trace_id": "t1",
            "data_type": "NUMERIC",
            "comment": "not in any tool result: It grew fast.",
        },
    ]
    langfuse.scores.clear()
    record("t2", OnlineScores(tool_errors=2))  # not judged: no grounded score at all
    assert [s["name"] for s in langfuse.scores] == ["tool_errors"]


async def test_a_failing_eval_is_logged_never_raised(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(trace_id: str, scores: OnlineScores) -> None:
        raise RuntimeError("Langfuse is down")

    monkeypatch.setattr(online_eval, "record", broken)
    await online_eval.evaluate(run_messages(), "t1", get_settings())  # no exception
    assert "online eval failed for trace t1" in caplog.text


async def test_schedule_runs_in_the_background_only_with_a_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def fake_evaluate(messages: list[AnyMessage], trace_id: str, settings: Any) -> None:
        seen.append(trace_id)

    monkeypatch.setattr(online_eval, "evaluate", fake_evaluate)
    online_eval.schedule(run_messages(), None, get_settings())  # tracing off: nowhere to record
    online_eval.schedule(run_messages(), "t1", get_settings())
    assert seen == []  # scheduled, not awaited: the caller returns at once
    await asyncio.gather(*online_eval._running)
    assert seen == ["t1"]
    assert not online_eval._running  # finished tasks are let go


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[AnyMessage], str | None]]:
    calls: list[tuple[list[AnyMessage], str | None]] = []
    monkeypatch.setattr(
        online_eval,
        "schedule",
        lambda messages, trace_id, settings: calls.append((messages, trace_id)),
    )
    return calls


def test_ask_schedules_an_online_eval_of_the_whole_run(
    scheduled: list[tuple[list[AnyMessage], str | None]],
) -> None:
    with TestClient(create_app()) as client:
        assert client.post("/v1/ask", json={"question": "hello"}).status_code == 200
    ((messages, trace_id),) = scheduled
    assert isinstance(messages[0], HumanMessage) and messages[0].text == "hello"
    assert isinstance(messages[-1], AIMessage)
    assert trace_id is None  # tracing is off in tests


def test_the_stream_schedules_one_with_the_final_state(
    scheduled: list[tuple[list[AnyMessage], str | None]],
) -> None:
    with TestClient(create_app()) as client:
        body = client.post("/v1/ask/stream", json={"question": "hello"}).text
    assert "event: token" in body and "event: done" in body  # the stream itself is unchanged
    ((messages, _),) = scheduled
    assert messages[0].text == "hello" and isinstance(messages[-1], AIMessage)
