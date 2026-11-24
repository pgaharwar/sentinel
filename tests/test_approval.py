"""Human in the loop: schedule_brief pauses for approval (interrupt) and resumes with a decision."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from fakes import ScriptedChatModel, tool_call
from sentinel import jobs
from sentinel.api.app import create_app
from sentinel.graphs import ask
from sentinel.graphs.ask import build_ask_graph


@pytest.fixture
def schedules(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Schedules the tool creates, without a database."""
    created: list[tuple[str, int]] = []

    class FakeConn:
        async def __aenter__(self) -> FakeConn:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    async def fake_connect(settings: Any) -> FakeConn:
        return FakeConn()

    async def fake_add(conn: Any, user_id: str, every_hours: int) -> dict[str, Any]:
        created.append((user_id, every_hours))
        return {"id": "sch1", "user_id": user_id, "every_hours": every_hours}

    monkeypatch.setattr(jobs, "connect", fake_connect)
    monkeypatch.setattr(jobs, "add_schedule", fake_add)
    return created


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The app with in-memory conversation memory, and an agent that asks for a daily brief."""
    model = ScriptedChatModel(
        replies=[
            AIMessage("", tool_calls=[tool_call("schedule_brief", every_hours=24)]),
            AIMessage("Done."),
        ]
    )
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)
    with TestClient(create_app()) as test_client:
        test_client.app.state.ask_graph = build_ask_graph(InMemorySaver())  # type: ignore[attr-defined]
        yield test_client


def ask_for_briefs(client: TestClient) -> dict[str, Any]:
    body: dict[str, Any] = client.post(
        "/v1/ask", json={"question": "Brief my watchlist daily"}, headers={"x-user-id": "pawan"}
    ).json()
    return body


def test_the_run_pauses_until_the_user_approves(
    client: TestClient, schedules: list[tuple[str, int]]
) -> None:
    paused = ask_for_briefs(client)
    assert paused["pending_approval"]["action"] == "schedule_brief"
    assert paused["answer"] == "Create a brief of your watchlist every 24 hours?"
    assert schedules == []  # nothing happens before the decision

    resumed = client.post(
        "/v1/ask/resume",
        json={"session_id": paused["session_id"], "approved": True},
        headers={"x-user-id": "pawan"},
    ).json()
    assert resumed["pending_approval"] is None and resumed["answer"] == "Done."
    assert schedules == [("pawan", 24)]


def test_a_declined_action_does_nothing(
    client: TestClient, schedules: list[tuple[str, int]]
) -> None:
    paused = ask_for_briefs(client)
    client.post(
        "/v1/ask/resume",
        json={"session_id": paused["session_id"], "approved": False},
        headers={"x-user-id": "pawan"},
    )
    assert schedules == []


def test_only_a_waiting_session_can_resume(client: TestClient) -> None:
    resume = client.post("/v1/ask/resume", json={"session_id": "nothing", "approved": True})
    assert resume.status_code == 409
    paused = ask_for_briefs(client)  # someone else can't approve pawan's action
    other = client.post(
        "/v1/ask/resume",
        json={"session_id": paused["session_id"], "approved": True},
        headers={"x-user-id": "eve"},
    )
    assert other.status_code == 409


def test_resume_needs_memory() -> None:
    with TestClient(create_app()) as client:  # no database in tests: no checkpointer
        response = client.post("/v1/ask/resume", json={"session_id": "s", "approved": True})
        assert response.status_code == 503
