"""Long-term memory: the profile's rules, the update_profile tool, the prompt and the API."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.store.memory import InMemoryStore

from fakes import ScriptedChatModel, tool_call
from sentinel.api.app import create_app
from sentinel.config import get_settings
from sentinel.graphs import ask
from sentinel.graphs.ask import build_ask_graph
from sentinel.graphs.state import RunContext
from sentinel.observability import run_config
from sentinel.profile import (
    MAX_PREFERENCES,
    Profile,
    apply_update,
    format_for_prompt,
    load_profile,
    save_profile,
)


def test_updates_normalise_tickers_dedupe_and_remove() -> None:
    profile = apply_update(
        Profile(["NVDA"], ["figures in billions"]),
        watchlist_add=[" amd ", "NVDA", "mu"],
        watchlist_remove=["nvda"],
        preferences_add=["Figures in billions", "focus on data-center revenue"],
        preferences_remove=["FIGURES IN BILLIONS"],
    )
    assert profile == Profile(["AMD", "MU"], ["focus on data-center revenue"])


def test_the_profile_stays_small() -> None:
    many = [f"preference {n}" for n in range(MAX_PREFERENCES + 5)]
    kept = apply_update(Profile(), preferences_add=many).preferences
    assert len(kept) == MAX_PREFERENCES and kept[-1] == many[-1]  # the newest are kept


def test_the_prompt_section_lists_the_profile_or_nothing() -> None:
    assert format_for_prompt(Profile()) == ""
    section = format_for_prompt(Profile(["NVDA", "AMD"], ["figures in billions"]))
    assert "- Watchlist: NVDA, AMD" in section and "- Preference: figures in billions" in section


async def test_profiles_are_per_user_and_empty_without_a_store() -> None:
    store = InMemoryStore()
    await save_profile(store, "pawan", Profile(["NVDA"]))
    assert (await load_profile(store, "pawan")).watchlist == ["NVDA"]
    assert await load_profile(store, "eve") == Profile()
    assert await load_profile(None, "pawan") == Profile()


def scripted(monkeypatch: pytest.MonkeyPatch, *replies: AIMessage) -> list[list[Any]]:
    """The agent's model replies with these, in order; returns what it was sent."""
    model = ScriptedChatModel(replies=list(replies))
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)
    return model.calls


async def test_the_agent_remembers_across_conversations(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryStore()
    sent = scripted(
        monkeypatch,
        AIMessage("", tool_calls=[tool_call("update_profile", watchlist_add=["nvda"])]),
        AIMessage("Done: NVDA is on your watchlist."),
        AIMessage("You follow NVDA."),
    )
    graph = build_ask_graph(store=store)  # no checkpointer: two separate conversations
    config = run_config(get_settings(), run_name="t", user_id="pawan")
    context = RunContext(user_id="pawan")
    await graph.ainvoke(
        {"messages": [HumanMessage("Follow NVIDIA for me")]}, config, context=context
    )
    assert (await load_profile(store, "pawan")).watchlist == ["NVDA"]

    await graph.ainvoke({"messages": [HumanMessage("What do I follow?")]}, config, context=context)
    assert "- Watchlist: NVDA" in sent[-1][0].text  # the new conversation's system prompt


async def test_without_a_store_the_tool_says_memory_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted(
        monkeypatch,
        AIMessage("", tool_calls=[tool_call("update_profile", watchlist_add=["NVDA"])]),
        AIMessage("I couldn't save that."),
    )
    result = await build_ask_graph().ainvoke(
        {"messages": [HumanMessage("Follow NVDA")]},
        run_config(get_settings(), run_name="t", user_id="u"),
        context=RunContext(),
    )
    assert "Error: long-term memory isn't available" in result["messages"][2].text


def test_the_api_shows_and_forgets_the_profile() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/v1/profile").status_code == 503  # no database in tests
        store = InMemoryStore()
        client.app.state.store = store  # type: ignore[attr-defined]
        client.app.state.store.put(
            ("profile", "pawan"), "profile", {"watchlist": ["NVDA"], "preferences": []}
        )
        me = {"x-user-id": "pawan"}
        assert client.get("/v1/profile", headers=me).json() == {
            "watchlist": ["NVDA"],
            "preferences": [],
        }
        assert client.get("/v1/profile").json() == {
            "watchlist": [],
            "preferences": [],
        }  # someone else
        assert client.delete("/v1/profile", headers=me).status_code == 204
        assert client.get("/v1/profile", headers=me).json()["watchlist"] == []
