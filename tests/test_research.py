"""Research mode: the supervisor's plan, parallel subagents, the report, the API and the CLI."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel, tool_call
from sentinel.api.app import create_app
from sentinel.cli import main
from sentinel.graphs import research
from sentinel.graphs.research import MAX_SUBTASKS, build_research_graph
from sentinel.graphs.state import RunContext


def plan_reply(*questions: str) -> AIMessage:
    """The supervisor's structured plan, as a model returns it (a tool call named Plan)."""
    subtasks = [{"ticker": q.split()[0], "question": q} for q in questions]
    return AIMessage("", tool_calls=[tool_call("Plan", subtasks=subtasks)])


def supervisor(monkeypatch: pytest.MonkeyPatch, *questions: str) -> ScriptedChatModel:
    """The supervisor plans these subtasks, then writes "the report". Subagents use the echo
    fake model (tests/conftest.py), so each finding is "[fake:fast] <its question>"."""
    model = ScriptedChatModel(replies=[plan_reply(*questions), AIMessage("the report")])
    monkeypatch.setattr(research, "get_chat_model", lambda *a, **k: model)
    return model


async def test_one_subagent_per_subtask_then_one_report(monkeypatch: pytest.MonkeyPatch) -> None:
    model = supervisor(monkeypatch, "NVDA China risks?", "AMD China risks?")
    result = await build_research_graph().ainvoke(
        {"question": "Compare NVIDIA's and AMD's China risks"}, context=RunContext()
    )
    assert [s["ticker"] for s in result["subtasks"]] == ["NVDA", "AMD"]
    answers = sorted(f["answer"] for f in result["findings"])  # parallel: any order
    assert answers == ["[fake:fast] AMD China risks?", "[fake:fast] NVDA China risks?"]
    assert result["report"] == "the report"

    report_prompt = model.calls[-1][-1].text  # the supervisor reads the findings, not raw data
    assert "## NVDA China risks?\n[fake:fast] NVDA China risks?" in report_prompt
    assert "Question: Compare NVIDIA's and AMD's China risks" in report_prompt


async def test_the_plan_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    supervisor(monkeypatch, *[f"T{n} revenue?" for n in range(MAX_SUBTASKS + 3)])
    result = await build_research_graph().ainvoke({"question": "many"}, context=RunContext())
    assert len(result["findings"]) == MAX_SUBTASKS


async def test_an_empty_plan_researches_the_question_as_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor(monkeypatch)  # no subtasks at all
    result = await build_research_graph().ainvoke(
        {"question": "What is a P/E ratio?"}, context=RunContext()
    )
    assert [f["question"] for f in result["findings"]] == ["What is a P/E ratio?"]


def test_the_api_returns_the_report_and_findings(monkeypatch: pytest.MonkeyPatch) -> None:
    supervisor(monkeypatch, "NVDA revenue?")
    with TestClient(create_app()) as client:
        body: dict[str, Any] = client.post("/v1/research", json={"question": "NVDA?"}).json()
    assert body["report"] == "the report"
    assert body["findings"] == [
        {
            "ticker": "NVDA",
            "question": "NVDA revenue?",
            "answer": "[fake:fast] NVDA revenue?",
            "tools": [],
        }
    ]
    assert "latency_ms" in body and "usage" in body


def test_the_cli_prints_findings_and_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    supervisor(monkeypatch, "NVDA revenue?")
    assert main(["research", "How", "is", "NVIDIA", "doing?"]) == 0
    out = capsys.readouterr().out
    assert "plan:      1 subtask(s)" in out
    assert "## NVDA revenue?" in out and "=== report ===\nthe report" in out
