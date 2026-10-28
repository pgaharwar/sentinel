"""The research agent: tools, the tool-calling loop, its limits, and the API around it."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from fakes import ScriptedChatModel, mock_transport, tool_call
from sentinel.api.app import create_app
from sentinel.data import http
from sentinel.graphs import ask
from sentinel.graphs.ask import build_ask_graph, no_tool_choice, tool_rounds
from sentinel.tools import get_financials, get_stock_quote, list_sec_filings

QUOTE = {
    "c": 190.5,
    "d": 2.1,
    "dp": 1.11,
    "h": 191.0,
    "l": 187.2,
    "o": 188.0,
    "pc": 188.4,
    "t": 1761336000,
}
PROFILE = {
    "name": "Advanced Micro Devices Inc",
    "exchange": "NASDAQ",
    "marketCapitalization": 410000.0,
}


@pytest.fixture
def finnhub_up(monkeypatch: pytest.MonkeyPatch) -> None:
    routes = {"/api/v1/quote": QUOTE, "/api/v1/stock/profile2": PROFILE}
    monkeypatch.setattr(http, "transport", mock_transport(routes))


def use_model(monkeypatch: pytest.MonkeyPatch, *replies: AIMessage) -> ScriptedChatModel:
    model = ScriptedChatModel(replies=list(replies))
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)
    return model


# --- tools -----------------------------------------------------------------------------------


async def test_tool_returns_json(finnhub_up: None) -> None:
    result = json.loads(await get_stock_quote.ainvoke({"ticker": "nvda"}))
    assert result["ticker"] == "NVDA" and result["price"] == 190.5


async def test_tool_errors_come_back_as_text_not_exceptions() -> None:
    result = await get_stock_quote.ainvoke({"ticker": "Apple Inc"})
    assert result == "Error: 'Apple Inc' doesn't look like a stock ticker"


async def test_sec_tools_work_for_any_listed_company(monkeypatch: pytest.MonkeyPatch) -> None:
    tickers = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
    subs = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": ["0000320193-25-000079"],
                "filingDate": ["2025-10-31"],
                "reportDate": ["2025-09-27"],
                "primaryDocument": ["aapl-20250927.htm"],
            }
        }
    }
    routes = {"/files/company_tickers.json": tickers, "/submissions/CIK0000320193.json": subs}
    monkeypatch.setattr(http, "transport", mock_transport(routes))
    filings = json.loads(await list_sec_filings.ainvoke({"ticker": "aapl"}))
    assert filings[0]["url"].endswith("/320193/000032019325000079/aapl-20250927.htm")
    missing = await list_sec_filings.ainvoke({"ticker": "ZZZZ"})
    assert missing.startswith("Error: ZZZZ is not in the SEC's list")


async def test_unexpected_tool_failure_is_logged_and_hidden(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(request: object) -> None:
        raise RuntimeError("secret internal detail")

    import httpx

    monkeypatch.setattr(http, "transport", httpx.MockTransport(boom))  # type: ignore[arg-type]
    result = await list_sec_filings.ainvoke({"ticker": "NVDA"})
    assert result == "Error: the data source failed unexpectedly"
    assert "secret internal detail" in caplog.text  # in the logs, not shown to the model


def test_tool_schemas_describe_their_arguments() -> None:
    schema = get_financials.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"ticker", "period", "periods"}
    assert schema["properties"]["period"]["enum"] == ["annual", "quarterly"]
    assert "fiscal years" in schema["properties"]["period"]["description"]


# --- the loop ----------------------------------------------------------------------------------


async def test_agent_calls_tools_then_answers(
    monkeypatch: pytest.MonkeyPatch, finnhub_up: None
) -> None:
    model = use_model(
        monkeypatch,
        AIMessage(
            "",
            tool_calls=[
                tool_call("get_stock_quote", "c1", ticker="NVDA"),
                tool_call("get_company_profile", "c2", ticker="AMD"),
            ],
        ),
        AIMessage("NVDA trades at $190.50 (Finnhub)."),
    )
    result = await build_ask_graph().ainvoke(
        {"messages": [HumanMessage("NVDA price and AMD profile?")]}, {"recursion_limit": 25}
    )
    messages = result["messages"]
    assert [type(m).__name__ for m in messages] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "ToolMessage",
        "AIMessage",
    ]
    assert messages[-1].text == "NVDA trades at $190.50 (Finnhub)."
    # The model saw both tool results, and its system prompt lists the coverage.
    second_call = model.calls[1]
    assert isinstance(second_call[0], SystemMessage)
    assert "(coverage): META, GOOGL, NVDA, TSLA, SPCX, MU, AMD, AMAT." in second_call[0].text
    assert sum(isinstance(m, ToolMessage) for m in second_call) == 2


async def test_tool_round_cap_forces_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_MAX_TOOL_ROUNDS", "2")
    from sentinel.config import get_settings

    get_settings.cache_clear()
    keeps_asking = [
        AIMessage("", tool_calls=[tool_call("get_stock_quote", f"c{i}", ticker="not a ticker")])
        for i in range(2)
    ]
    model = use_model(monkeypatch, *keeps_asking, AIMessage("Here is what I could find."))
    result = await build_ask_graph().ainvoke(
        {"messages": [HumanMessage("keep looking")]}, {"recursion_limit": 25}
    )
    assert result["messages"][-1].text == "Here is what I could find."
    assert model.tool_choices == [None, None, "none"]  # the last turn may not call tools
    assert "used all your tool calls" in model.calls[-1][0].text


def test_tool_rounds_count_only_the_latest_question() -> None:
    history = [
        HumanMessage("first"),
        AIMessage("", tool_calls=[tool_call("get_stock_quote", ticker="NVDA")]),
        ToolMessage("{}", tool_call_id="call_1"),
        AIMessage("answer"),
        HumanMessage("second"),
        AIMessage("", tool_calls=[tool_call("get_stock_quote", ticker="MU")]),
        ToolMessage("{}", tool_call_id="call_1"),
    ]
    assert tool_rounds(history) == 1


def test_no_tool_choice_per_provider() -> None:
    assert no_tool_choice("openai:gpt-6-luna") == "none"
    assert no_tool_choice("anthropic:claude-haiku-5-5") == {"type": "none"}


def test_recursion_limit_must_fit_the_tool_rounds() -> None:
    from pydantic import ValidationError

    from sentinel.config import Settings

    with pytest.raises(ValidationError, match="needs at least 21"):
        Settings(_env_file=None, max_tool_rounds=10, recursion_limit=20)


# --- API -------------------------------------------------------------------------------------


def test_ask_reports_tools_used(monkeypatch: pytest.MonkeyPatch, finnhub_up: None) -> None:
    use_model(
        monkeypatch,
        AIMessage("", tool_calls=[tool_call("get_stock_quote", ticker="NVDA")]),
        AIMessage("NVDA is at $190.50."),
    )
    with TestClient(create_app()) as client:
        r = client.post("/v1/ask", json={"question": "NVDA price?"})
    assert r.status_code == 200
    assert r.json()["answer"] == "NVDA is at $190.50."
    assert r.json()["tools_used"] == ["get_stock_quote"]


def test_stream_sends_tool_events(monkeypatch: pytest.MonkeyPatch, finnhub_up: None) -> None:
    use_model(
        monkeypatch,
        AIMessage(
            "",
            tool_calls=[
                tool_call("get_stock_quote", "c1", ticker="NVDA"),
                tool_call("get_stock_quote", "c2", ticker="Apple Inc"),
            ],
        ),
        AIMessage("NVDA is at $190.50; AAPL is not covered."),
    )
    with (
        TestClient(create_app()) as client,
        client.stream("POST", "/v1/ask/stream", json={"question": "NVDA and AAPL prices?"}) as r,
    ):
        raw = "".join(r.iter_text())
    events = [block.split("\n") for block in raw.strip().split("\n\n")]
    tool_events = [json.loads(e[1][6:]) for e in events if e[0] == "event: tool"]
    assert sorted(tool_events, key=lambda e: e["ok"]) == [
        {"name": "get_stock_quote", "ok": False},  # "Apple Inc" is not a ticker
        {"name": "get_stock_quote", "ok": True},
    ]
    assert "event: token" in raw
    done = json.loads(events[-1][1][6:])
    assert events[-1][0] == "event: done"
    assert done["tools_used"] == ["get_stock_quote", "get_stock_quote"]


def counted(text: str, tokens_in: int, tokens_out: int, **kwargs: object) -> AIMessage:
    """A scripted reply that reports its token usage, as a real provider does."""
    usage = {
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
    }
    return AIMessage(text, usage_metadata=usage, response_metadata={"model_name": "m"}, **kwargs)


def test_usage_counts_every_model_call_in_the_run(
    monkeypatch: pytest.MonkeyPatch, finnhub_up: None
) -> None:
    replies = (
        counted("", 1000, 20, tool_calls=[tool_call("get_stock_quote", ticker="NVDA")]),
        counted("NVDA is at $190.50.", 1300, 15),
    )
    expected = {"input_tokens": 2300, "output_tokens": 35, "total_tokens": 2335}

    use_model(monkeypatch, *replies)
    with TestClient(create_app()) as client:
        body = client.post("/v1/ask", json={"question": "NVDA price?"}).json()
    assert body["usage"] == expected  # both calls, not only the last reply's 1,315

    use_model(monkeypatch, *replies)
    with (
        TestClient(create_app()) as client,
        client.stream("POST", "/v1/ask/stream", json={"question": "NVDA price?"}) as r,
    ):
        raw = "".join(r.iter_text())
    done = json.loads(raw.strip().split("\n\n")[-1].split("\n")[1][6:])
    assert done["usage"] == expected
