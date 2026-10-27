"""The `search_filings` tool: RAG retrieval as an agent tool (agentic RAG)."""

from __future__ import annotations

import json
from typing import Any

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fakes import ScriptedChatModel, tool_call
from sentinel.config import get_settings
from sentinel.graphs import ask
from sentinel.graphs.ask import build_ask_graph
from sentinel.rag import rerank as rerank_module
from sentinel.tools import TOOLS, search_filings
from test_rag_rerank import JudgeModel
from test_rag_search import corpus  # noqa: F401  (a fixture)
from test_rag_store import conn, database_url, needs_db  # noqa: F401  (conn is a fixture)


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/nothing")
    get_settings.cache_clear()


@pytest.fixture
def stored(
    corpus: psycopg.AsyncConnection[Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> JudgeModel:
    """The test corpus in Postgres, the app pointed at it, and a fake reranker."""
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    judge = JudgeModel(grades={"H20 chip": "9", "Export controls on advanced": "7"})
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: judge)
    return judge


def test_the_agent_has_the_tool_and_its_arguments_are_described() -> None:
    assert search_filings in TOOLS
    schema = search_filings.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"question", "ticker", "form"}
    assert schema["required"] == ["question"]
    assert "full question" in schema["properties"]["question"]["description"]


async def test_a_bad_ticker_is_an_error_before_any_database_work(no_database: None) -> None:
    result = await search_filings.ainvoke({"question": "risks?", "ticker": "Apple Inc"})
    assert result == "Error: 'Apple Inc' doesn't look like a stock ticker"


async def test_an_unreachable_database_is_an_error_message(no_database: None) -> None:
    result = await search_filings.ainvoke({"question": "What are the risks?"})
    assert result == "Error: the filings database is unreachable"


@needs_db
async def test_returns_the_best_passages_with_their_sources(stored: JudgeModel) -> None:
    result = json.loads(
        await search_filings.ainvoke({"question": "export license for H20", "ticker": "nvda"})
    )
    assert [p["relevance"] for p in result[:2]] == [9.0, 7.0]
    first = result[0]
    assert first["source"] == "NVDA 10-K filed 2025-02-26, Item 1A (Risk Factors)"
    assert first["text"] == "Sales of the H20 chip require an export license."
    assert first["url"] == "https://www.sec.gov/NVDA"
    assert {p["source"].split()[0] for p in result} == {"NVDA"}


@needs_db
async def test_nothing_indexed_for_a_company_says_so(stored: JudgeModel) -> None:
    result = await search_filings.ainvoke({"question": "What are the risks?", "ticker": "TSLA"})
    assert result == "Error: no passages found: TSLA's filings may not be indexed yet"
    assert stored.prompts == []  # nothing to rerank, so no model calls


@needs_db
async def test_the_agent_searches_then_answers_from_the_passages(
    stored: JudgeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(
        replies=[
            AIMessage(
                "",
                tool_calls=[tool_call("search_filings", "c1", question="Does H20 need a license?")],
            ),
            AIMessage("Yes: H20 sales need an export license (NVDA 10-K, Item 1A)."),
        ]
    )
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)
    result = await build_ask_graph().ainvoke(
        {"messages": [HumanMessage("Does NVIDIA need a license to sell the H20?")]},
        {"recursion_limit": 25},
    )
    tool_result = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "Sales of the H20 chip require an export license." in tool_result.text
    # The model's second call saw the passages, and its prompt says how to use them.
    system, *_ = model.calls[1]
    assert "use search_filings and answer from the passages" in system.text
    assert result["messages"][-1].text.startswith("Yes: H20 sales need an export license")
