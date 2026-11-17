"""Agent evaluation: scoring a run's tools, rounds and errors, and the `agent eval` command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from fakes import ScriptedChatModel, mock_transport, tool_call
from sentinel.cli import main
from sentinel.config import get_settings
from sentinel.data import http
from sentinel.graphs import ask
from sentinel.graphs import evaluate as evaluate_module
from sentinel.graphs.evaluate import (
    GOLDEN_DIR,
    Case,
    args_rate,
    error_ok,
    evaluate_case,
    load_cases,
    no_extra_rate,
    score_run,
)
from sentinel.tools import TOOLS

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


def run(*steps: list[tuple[str, str]]) -> list[AnyMessage]:
    """A finished run's messages: each step is one round of (tool name, tool result) pairs."""
    messages: list[AnyMessage] = [HumanMessage("question")]
    for round_number, step in enumerate(steps):
        calls = [tool_call(name, f"c{round_number}{i}") for i, (name, _) in enumerate(step)]
        messages.append(AIMessage("", tool_calls=calls))
        for call, (name, result) in zip(calls, step, strict=True):
            messages.append(ToolMessage(result, tool_call_id=call["id"], name=name))
    messages.append(AIMessage("the answer"))
    return messages


def test_a_run_with_the_expected_tools_scores_clean() -> None:
    case = Case("q", ["get_financials", "search_filings"])
    result = score_run(case, run([("get_financials", "{}"), ("search_filings", "[]")]))
    assert result.called == ["get_financials", "search_filings"]
    assert (result.rounds, result.errors, result.missing, result.extra) == (1, 0, [], [])


def test_missing_and_extra_tools_are_reported_separately() -> None:
    case = Case("q", ["get_stock_quote", "get_financials"])
    messages = run([("get_stock_quote", "{}")], [("get_company_profile", "{}")])
    result = score_run(case, messages)
    assert result.rounds == 2
    assert result.missing == ["get_financials"]
    assert result.extra == ["get_company_profile"]


def test_calling_an_expected_tool_twice_is_fine() -> None:
    # Superset match: two companies' figures in one round or two are both good runs.
    result = score_run(Case("q", ["get_financials"]), run([("get_financials", "{}")] * 2))
    assert result.missing == [] and result.extra == []


def test_only_error_results_count_as_tool_errors() -> None:
    messages = run([("get_stock_quote", "Error: ZZZZ is not a ticker"), ("get_financials", "{}")])
    assert score_run(Case("q", []), messages).errors == 1


def test_an_error_is_only_wrong_when_the_case_does_not_expect_one() -> None:
    failed = run([("get_financials", "Error: ZZZZ is not in the SEC's list")])
    assert error_ok(score_run(Case("q", ["get_financials"], expects_error=True), failed))
    assert not error_ok(score_run(Case("q", ["get_financials"]), failed))
    worked = run([("get_financials", "{}")])
    assert not error_ok(score_run(Case("q", ["get_financials"], expects_error=True), worked))


def test_no_tools_expected_and_none_called() -> None:
    result = score_run(Case("What is a P/E ratio?", []), run())
    assert result.rounds == 0 and result.missing == [] and result.extra == []
    assert no_extra_rate([result]) == 1.0


def test_allowed_tools_are_not_extra() -> None:
    case = Case("q", ["search_filings"], allowed_tools=["get_financials"])
    result = score_run(case, run([("get_financials", "{}"), ("search_filings", "[]")]))
    assert result.extra == []


def args_run(*calls: dict[str, Any]) -> list[AnyMessage]:
    """A run whose one round makes these tool calls (results don't matter for arguments)."""
    tool_calls = [tool_call("get_financials", f"c{i}", **args) for i, args in enumerate(calls)]
    messages: list[AnyMessage] = [HumanMessage("question"), AIMessage("", tool_calls=tool_calls)]
    messages += [ToolMessage("{}", tool_call_id=c["id"], name=c["name"]) for c in tool_calls]
    return [*messages, AIMessage("the answer")]


def test_expected_arguments_must_each_be_used() -> None:
    case = Case("q", ["get_financials"], expected_args={"ticker": ["AMD", "NVDA"]})
    both = score_run(case, args_run({"ticker": "amd"}, {"ticker": "NVDA", "periods": 4}))
    assert both.args == {"ticker": ["amd", "NVDA"]}  # text values only; case ignored when matched
    assert both.wrong_args == []
    one = score_run(case, args_run({"ticker": "AMD"}, {"ticker": "Nvidia"}))
    assert one.wrong_args == ["ticker=NVDA"]  # a company name isn't the ticker


def test_an_argument_can_have_several_acceptable_spellings() -> None:
    case = Case("q", ["get_company_profile"], expected_args={"ticker": ["GOOGL | GOOG"]})
    assert score_run(case, args_run({"ticker": "GOOG"})).wrong_args == []
    assert score_run(case, args_run({"ticker": "ABC"})).wrong_args == ["ticker=GOOGL | GOOG"]
    assert args_rate([score_run(case, args_run({"ticker": "GOOG"}))]) == (1, 1)


def test_load_cases_reads_the_optional_fields(tmp_path: Path) -> None:
    rows = [
        {"question": "q1", "expected_tools": ["get_financials"]},
        {
            "question": "q2",
            "expected_tools": ["search_filings"],
            "allowed_tools": ["get_financials"],
            "expected_args": {"ticker": "NVDA", "period": ["quarterly"]},
        },
    ]
    path = tmp_path / "set.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    first, second = load_cases(path)
    assert (first.allowed_tools, first.expected_args) == ([], {})
    assert second.allowed_tools == ["get_financials"]
    assert second.expected_args == {"ticker": ["NVDA"], "period": ["quarterly"]}


def test_the_golden_set_only_names_real_tools_and_arguments() -> None:
    tools = {t.name: t for t in TOOLS}
    cases = load_cases(GOLDEN_DIR / "agent.json")
    assert cases
    for case in cases:
        assert set(case.expected_tools) | set(case.allowed_tools) <= set(tools), case.question
        params = {p for name in case.expected_tools for p in tools[name].args}
        assert set(case.expected_args) <= params, case.question


async def test_evaluate_case_runs_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http, "transport", mock_transport({"/api/v1/quote": QUOTE}))
    model = ScriptedChatModel(
        replies=[
            AIMessage("", tool_calls=[tool_call("get_stock_quote", ticker="NVDA")]),
            AIMessage("NVDA is at $190.50."),
        ]
    )
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)
    case = Case("What is NVIDIA's stock price?", ["get_stock_quote"])
    result = await evaluate_case(case, get_settings(), "agent-eval-test")
    assert result.called == ["get_stock_quote"]
    assert (result.rounds, result.errors, result.missing) == (1, 0, [])


def test_agent_eval_command_prints_rows_and_a_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = [
        {
            "question": "What is Apple's stock price?",
            "expected_tools": ["get_stock_quote"],
            "expected_args": {"ticker": "AAPL"},
        },
        {"question": "What is a P/E ratio?", "expected_tools": []},
    ]
    (tmp_path / "tiny.json").write_text(json.dumps(golden), encoding="utf-8")
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)
    monkeypatch.setattr(http, "transport", mock_transport({"/api/v1/quote": QUOTE}))
    model = ScriptedChatModel(
        replies=[
            # Question 1: the right tool, but a wrong ticker and a company name instead of AAPL.
            AIMessage(
                "",
                tool_calls=[
                    tool_call("get_stock_quote", "a", ticker="NVDA"),
                    tool_call("get_stock_quote", "b", ticker="Apple Inc"),
                ],
            ),
            AIMessage("NVDA is at $190.50."),
            # Question 2: answered without tools.
            AIMessage("Price divided by earnings per share."),
        ]
    )
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)

    assert main(["agent", "eval", "tiny"]) == 0
    out = capsys.readouterr().out
    assert "golden set: tiny (2 questions)" in out
    assert "ok    miss      1     1!" in out  # an unexpected error: the bad ticker
    assert "called: get_stock_quote, get_stock_quote" in out
    assert "args not used: ticker=AAPL (tickers: NVDA, Apple Inc)" in out
    assert "ok    -         0      0" in out
    assert "called: (none)" in out
    assert "tool selection:  100% called every expected tool" in out
    assert "right arguments: 0/1 questions" in out
    assert "tool errors:     1 question(s) not as expected (marked !)" in out
    assert "traces:          (tracing off)" in out


def test_agent_eval_names_the_available_sets(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["agent", "eval", "nope"]) == 1
    assert "Available: agent" in capsys.readouterr().err
