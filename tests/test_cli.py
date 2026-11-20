from __future__ import annotations

import pytest

from sentinel import cli
from sentinel.cli import main
from sentinel.config import get_settings


def test_smoke_runs_the_graph_and_prints_the_answer(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["smoke", "--question", "What does AMD sell?"]) == 0
    out = capsys.readouterr().out
    assert "model:     fake:fast" in out
    assert "answer:    [fake:fast] What does AMD sell?" in out
    assert "trace:     (tracing off)" in out


def test_smoke_rejects_an_unsupported_effort_before_calling_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # never used: the check fails first
    monkeypatch.setenv("SENTINEL_FAST_MODEL", "openai:gpt-6-luna")
    get_settings.cache_clear()
    assert main(["smoke", "--effort", "minimal"]) == 2
    assert "Config error" in capsys.readouterr().err


def test_smoke_reports_a_missing_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SENTINEL_FAST_MODEL", "openai:gpt-6-luna")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    assert main(["smoke"]) == 2
    assert "Missing API key(s): OPENAI_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize("step", ["search", "rerank"])
def test_a_question_can_be_several_words(step: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # PyCharm's prompt macro splits the question at spaces; quotes in a shell are optional too.
    seen: list[tuple[object, ...]] = []

    async def record(*args: object) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, f"_rag_{step}", record)
    argv = ["rag", step, "How", "much", "H20", "revenue?", "--ticker", "NVDA"]
    assert main(argv) == 0
    assert seen == [("How much H20 revenue?", "NVDA", None, 5)]


def test_config_shows_the_online_eval_rate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SENTINEL_ONLINE_EVAL_RATE", "0.25")
    get_settings.cache_clear()
    assert main(["config"]) == 0
    assert (
        "online evals:   25% of answers judged (inactive: tracing off)" in capsys.readouterr().out
    )
