"""The DeepEval cross-check: our judges vs a second judge, on the same saved answers."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import crosscheck
from sentinel.rag.crosscheck import Comparison, Scores, SentinelJudge
from sentinel.rag.evaluate_answers import latest_run

SETTINGS = Settings(_env_file=None)


class Verdict(BaseModel):
    verdict: str


class FakeChat:
    """A chat model double: plain replies, or a schema instance for structured output."""

    def invoke(self, prompt: Any) -> AIMessage:
        return AIMessage("plain reply")

    async def ainvoke(self, prompt: Any) -> AIMessage:
        return AIMessage("plain reply")

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda[Any, Any]:
        return RunnableLambda(lambda _: schema(verdict="yes"))


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> SentinelJudge:
    tiers: list[object] = []
    monkeypatch.setattr(
        crosscheck, "get_chat_model", lambda tier, **k: tiers.append(tier) or FakeChat()
    )
    built = SentinelJudge(SETTINGS)
    assert tiers == ["strong"]  # the same tier as our own judges
    return built


async def test_deepeval_calls_go_through_our_model_factory(judge: SentinelJudge) -> None:
    assert judge.generate("hi") == "plain reply"
    assert await judge.a_generate("hi") == "plain reply"
    assert await judge.a_generate("hi", schema=Verdict) == Verdict(verdict="yes")
    assert judge.get_model_name() == SETTINGS.strong_model


def comparison(
    ours_faith: float | None,
    theirs_faith: float,
    ours_complete: float = 1.0,
    theirs_relevancy: float = 1.0,
    has_answer: bool = True,
) -> Comparison:
    return Comparison(
        "Q?",
        ours_faith,
        ours_complete,
        Scores(theirs_faith, "why", theirs_relevancy, "why"),
        has_answer,
    )


def test_agreement_rules() -> None:
    assert comparison(1.0, 1.0).faithfulness_agrees() is True
    assert comparison(0.5, 1.0).faithfulness_agrees() is False  # ours found an unsupported claim
    assert comparison(None, 1.0).faithfulness_agrees() is None  # a refusal makes no claims
    assert comparison(1.0, 1.0, ours_complete=0.5, theirs_relevancy=0.2).relevance_agrees() is False
    assert comparison(1.0, 1.0, has_answer=False).relevance_agrees() is None
    assert comparison(0.5, 1.0).disagrees() and not comparison(1.0, 1.0).disagrees()


async def test_deepeval_metrics_are_set_up_as_strictly_as_ours(
    judge: SentinelJudge, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: dict[str, Any] = {}

    class FakeMetric:
        def __init__(self, name: str, **kwargs: Any) -> None:
            built[name] = kwargs
            self.score, self.reason = 0.75, f"{name} reason"

        async def a_measure(self, case: Any, _show_indicator: bool = True) -> float:
            built["case"] = case
            return 0.75

    monkeypatch.setattr(crosscheck, "FaithfulnessMetric", lambda **k: FakeMetric("faith", **k))
    monkeypatch.setattr(crosscheck, "AnswerRelevancyMetric", lambda **k: FakeMetric("rel", **k))
    row = {"question": "Q?", "answer": "A [1].", "passages": [{"source": "s", "text": "P one."}]}
    scores = await crosscheck.deepeval_scores(row, judge)

    assert built["faith"] == {"model": judge, "penalize_ambiguous_claims": True}
    assert built["case"].retrieval_context == ["P one."]
    assert scores == Scores(0.75, "faith reason", 0.75, "rel reason")


async def test_the_two_metrics_run_at_the_same_time(
    judge: SentinelJudge, monkeypatch: pytest.MonkeyPatch
) -> None:
    running, overlap = 0, 0

    class SlowMetric:
        def __init__(self, **kwargs: Any) -> None:
            self.score, self.reason = 1.0, ""

        async def a_measure(self, case: Any, _show_indicator: bool = True) -> float:
            nonlocal running, overlap
            running += 1
            overlap = max(overlap, running)
            await asyncio.sleep(0.01)
            running -= 1
            return 1.0

    monkeypatch.setattr(crosscheck, "FaithfulnessMetric", SlowMetric)
    monkeypatch.setattr(crosscheck, "AnswerRelevancyMetric", SlowMetric)
    await crosscheck.deepeval_scores({"question": "Q?", "answer": "A", "passages": []}, judge)
    assert overlap == 2


async def test_compare_all_keeps_order_and_caps_concurrency(
    judge: SentinelJudge, monkeypatch: pytest.MonkeyPatch
) -> None:
    running, peak = 0, 0

    async def scores(row: dict[str, Any], judge: Any) -> Scores:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01 * (3 - int(row["question"][1])))  # later rows finish first
        running -= 1
        return Scores(1.0, "", 1.0, "")

    monkeypatch.setattr(crosscheck, "deepeval_scores", scores)
    rows = [
        {"question": f"Q{n}", "faithfulness": 1.0, "completeness": 1.0, "has_answer": True}
        for n in range(3)
    ]
    progress: list[int] = []
    results = await crosscheck.compare_all(rows, judge, concurrency=2, on_done=progress.append)
    assert [r.question for r in results] == ["Q0", "Q1", "Q2"]  # input order, not finish order
    assert peak == 2
    assert progress == [1, 2, 3]


def test_latest_run_is_the_newest_file(tmp_path: Any) -> None:
    assert latest_run(tmp_path) is None
    for stamp in ("20261101-090000", "20261102-180000", "20261102-090000"):
        (tmp_path / f"answers-nvda_10k-{stamp}.json").write_text("{}")
    assert latest_run(tmp_path).name == "answers-nvda_10k-20261102-180000.json"  # type: ignore[union-attr]


def test_crosscheck_command(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = {
        "golden": "nvda_10k",
        "judge_model": "fake:strong",
        "results": [
            {
                "question": "Agreed?",
                "answer": "a",
                "passages": [],
                "has_answer": True,
                "faithfulness": 1.0,
                "completeness": 1.0,
            },
            {
                "question": "Disputed?",
                "answer": "b",
                "passages": [],
                "has_answer": True,
                "faithfulness": 0.5,
                "completeness": 1.0,
            },
            {
                "question": "Refused?",
                "answer": "c",
                "passages": [],
                "has_answer": False,
                "faithfulness": None,
                "completeness": 0.0,
            },
        ],
    }
    folder = tmp_path / "evals"
    folder.mkdir()
    (folder / "answers-nvda_10k-20261102-180000.json").write_text(json.dumps(run))
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    monkeypatch.setattr(crosscheck, "get_chat_model", lambda *a, **k: FakeChat())

    async def scores(row: dict[str, Any], judge: Any) -> Scores:
        return Scores(1.0, "every claim is supported", 0.9, "on topic")

    monkeypatch.setattr(crosscheck, "deepeval_scores", scores)
    assert main(["rag", "crosscheck"]) == 0
    out = capsys.readouterr().out
    disputed = next(line for line in out.splitlines() if "Disputed?" in line)
    assert "0.50 / 1.00  DIFFER" in disputed
    assert "deepeval faithfulness: every claim is supported" in out
    assert "faithfulness agreement   1/2  50%" in out  # the refusal isn't compared
    assert "relevance agreement      2/2  100%" in out
    assert "label these first (the judges disagree):\n  - Disputed?" in out
    assert "3 answers in" in out and "(4 at a time)" in out


def test_crosscheck_needs_a_saved_run(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    assert main(["rag", "crosscheck"]) == 1
    assert "run `make rag-eval-answers` first" in capsys.readouterr().err


def test_deepeval_telemetry_is_off() -> None:
    import os

    assert os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] == "1"
