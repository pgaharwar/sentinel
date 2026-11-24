"""Conversation memory: threads, the graph remembering, the API's sessions and Postgres."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from sentinel.api.app import create_app
from sentinel.config import Settings, get_settings
from sentinel.graphs.ask import build_ask_graph
from sentinel.graphs.state import RunContext
from sentinel.memory import new_session_id, open_memory, thread_id
from sentinel.observability import run_config
from test_rag_store import database_url, needs_db


def test_a_thread_belongs_to_one_user() -> None:
    assert thread_id("pawan", "s1") == "pawan:s1"
    assert thread_id("pawan", "s1") != thread_id("someone", "s1")
    assert len(new_session_id()) == 16 and new_session_id() != new_session_id()


def config_for(thread: str) -> Any:
    return run_config(get_settings(), run_name="t", user_id="u", thread_id=thread)


async def test_the_graph_continues_a_thread_and_keeps_threads_apart() -> None:
    graph = build_ask_graph(InMemorySaver())
    for question in ("first", "second"):  # only the new question is sent each time
        await graph.ainvoke(
            {"messages": [HumanMessage(question)]}, config=config_for("u:a"), context=RunContext()
        )
    state = await graph.aget_state(config_for("u:a"))
    texts = [m.text for m in state.values["messages"]]
    assert texts == ["first", "[fake:fast] first", "second", "[fake:fast] second"]

    other = await graph.aget_state(config_for("u:b"))
    assert other.values == {}  # another thread starts empty


def test_run_config_names_the_thread_only_when_given() -> None:
    assert config_for("u:a")["configurable"] == {"thread_id": "u:a"}
    assert "configurable" not in run_config(get_settings(), run_name="t", user_id="u")


@pytest.fixture
def client_with_memory() -> Any:
    """The app, with an in-memory checkpointer in place of Postgres."""
    with TestClient(create_app()) as client:
        client.app.state.ask_graph = build_ask_graph(InMemorySaver())  # type: ignore[attr-defined]
        yield client


async def messages_in(client: TestClient, thread: str) -> list[Any]:
    state = await client.app.state.ask_graph.aget_state(config_for(thread))  # type: ignore[attr-defined]
    return list(state.values.get("messages", []))


async def test_the_api_returns_a_session_and_continues_it(client_with_memory: TestClient) -> None:
    first = client_with_memory.post("/v1/ask", json={"question": "first"}).json()
    session = first["session_id"]
    assert len(session) == 16  # made for us, to pass back

    again = client_with_memory.post("/v1/ask", json={"question": "second", "session_id": session})
    assert again.json()["session_id"] == session
    messages = await messages_in(client_with_memory, f"anonymous:{session}")
    assert [type(m) for m in messages] == [HumanMessage, AIMessage, HumanMessage, AIMessage]

    # The same session id from another user is another conversation.
    client_with_memory.post(
        "/v1/ask", json={"question": "mine", "session_id": session}, headers={"x-user-id": "eve"}
    )
    assert len(await messages_in(client_with_memory, f"eve:{session}")) == 2
    assert len(await messages_in(client_with_memory, f"anonymous:{session}")) == 4


def test_the_stream_reports_its_session(client_with_memory: TestClient) -> None:
    body = client_with_memory.post(
        "/v1/ask/stream", json={"question": "hello", "session_id": "abc"}
    ).text
    assert '"session_id":"abc"' in body.replace(" ", "")


async def test_no_database_means_no_memory(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings(_env_file=None, database_url="postgresql://x@127.0.0.1:1/none")  # type: ignore[call-arg]
    async with open_memory(settings) as memory:
        assert memory.checkpointer is None and memory.store is None
    assert "memory off" in caplog.text


@needs_db
async def test_postgres_keeps_a_conversation_across_restarts() -> None:
    settings = Settings(_env_file=None, database_url=database_url())  # type: ignore[call-arg]
    thread = f"test:{new_session_id()}"
    for question in ("first", "second"):  # a new checkpointer each time, like an app restart
        async with open_memory(settings) as memory:
            assert memory.checkpointer is not None
            graph = build_ask_graph(memory.checkpointer)
            await graph.ainvoke(
                {"messages": [HumanMessage(question)]},
                config=config_for(thread),
                context=RunContext(),
            )
    async with open_memory(settings) as memory:
        assert memory.checkpointer is not None
        state = await build_ask_graph(memory.checkpointer).aget_state(config_for(thread))
        assert [m.text for m in state.values["messages"]][::2] == ["first", "second"]
        await memory.checkpointer.adelete_thread(thread)


@needs_db
async def test_postgres_keeps_the_profile_store() -> None:
    from sentinel.profile import Profile, delete_profile, load_profile, save_profile

    settings = Settings(_env_file=None, database_url=database_url())  # type: ignore[call-arg]
    user = f"test-{new_session_id()}"
    async with open_memory(settings) as memory:
        assert memory.store is not None
        await save_profile(memory.store, user, Profile(["NVDA"], ["in billions"]))
    async with open_memory(settings) as memory:  # a restart
        assert memory.store is not None
        assert await load_profile(memory.store, user) == Profile(["NVDA"], ["in billions"])
        await delete_profile(memory.store, user)
