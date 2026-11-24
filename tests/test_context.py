"""Trimming the history the model sees: whole turns, newest first, within a token budget."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import InMemorySaver

from sentinel.config import get_settings
from sentinel.graphs import ask
from sentinel.graphs.ask import build_ask_graph
from sentinel.graphs.context import split_turns, trim_history
from sentinel.graphs.state import RunContext
from sentinel.observability import run_config


def turn(question: str, answer: str, tool_text: str | None = None) -> list[AnyMessage]:
    """One turn: a question, an optional tool call and result, the answer."""
    messages: list[AnyMessage] = [HumanMessage(question)]
    if tool_text is not None:
        call = {"name": "search_filings", "args": {}, "id": f"id-{question}", "type": "tool_call"}
        messages += [
            AIMessage("", tool_calls=[call]),
            ToolMessage(tool_text, tool_call_id=f"id-{question}", name="search_filings"),
        ]
    return [*messages, AIMessage(answer)]


def questions(messages: list[AnyMessage]) -> list[str]:
    return [m.text for m in messages if isinstance(m, HumanMessage)]


def test_split_turns_starts_each_turn_at_a_question() -> None:
    history = turn("q1", "a1", tool_text="passages") + turn("q2", "a2")
    assert [len(t) for t in split_turns(history)] == [4, 2]
    assert split_turns([]) == []


def test_everything_fits_so_nothing_is_trimmed() -> None:
    history = turn("q1", "a1") + turn("q2", "a2") + [HumanMessage("q3")]
    assert trim_history(history, budget=10_000) == history


def test_older_turns_go_first_and_the_current_turn_always_stays() -> None:
    big = "x" * 4_000  # about 1,000 tokens of tool output
    history = turn("q1", "a1", big) + turn("q2", "a2", big) + turn("q3", "a3")
    current = [
        HumanMessage("q4"),
        *turn("", "", big)[1:3],
    ]  # a run in progress, with its tool result
    view = trim_history(history + current, budget=1_200)
    assert questions(view) == ["q2", "q3", "q4"]  # q1 didn't fit; q2 + q3 do
    assert view[-2:] == current[-2:]  # this run's tool call and result are all there
    assert questions(trim_history(history + current, budget=0)) == ["q4"]


def test_the_view_never_starts_mid_turn_or_splits_a_tool_call() -> None:
    history = turn("q1", "a1", "y" * 4_000) + turn("q2", "a2") + [HumanMessage("q3")]
    view = trim_history(history, budget=count_tokens_approximately(turn("q2", "a2")))
    assert isinstance(view[0], HumanMessage)
    assert not any(isinstance(m, ToolMessage) for m in view)  # q1's call and result left together
    assert questions(view) == ["q2", "q3"]


def test_a_turn_that_does_not_fit_stops_the_walk_back() -> None:
    # q2 is too big, q1 would fit: q1 still stays out, so the view has no gap in the middle.
    history = turn("q1", "a1") + turn("q2", "a2", "z" * 40_000) + turn("q3", "a3")
    view = trim_history([*history, HumanMessage("q4")], budget=200)
    assert questions(view) == ["q3", "q4"]


async def test_the_agent_sends_the_trimmed_view_and_the_thread_keeps_everything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[list[Any]] = []
    real = ask.get_chat_model

    def recording_model(*args: Any, **kwargs: Any) -> Any:
        model = real(*args, **kwargs)

        class Recorder:
            def bind_tools(self, *a: Any, **k: Any) -> Recorder:
                return self

            async def ainvoke(self, messages: list[Any], **kwargs: Any) -> Any:
                sent.append(messages)
                return await model.ainvoke(messages)

        return Recorder()

    monkeypatch.setattr(ask, "get_chat_model", recording_model)
    monkeypatch.setenv("SENTINEL_HISTORY_TOKEN_BUDGET", "0")  # earlier turns never fit
    get_settings.cache_clear()
    graph = build_ask_graph(InMemorySaver())
    config = run_config(get_settings(), run_name="t", user_id="u", thread_id="u:s")
    for question in ("first", "second"):
        await graph.ainvoke({"messages": [HumanMessage(question)]}, config, context=RunContext())

    assert questions(sent[-1][1:]) == ["second"]  # after the system prompt: the current turn only
    saved = (await graph.aget_state(config)).values["messages"]
    assert questions(saved) == ["first", "second"]  # the thread itself isn't trimmed
