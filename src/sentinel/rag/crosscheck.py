"""Cross-check our answer judges with a second, independent judge: DeepEval.

`rag eval-answers` scores answers with our own judges (`judges.py`) and saves the run. This
module re-scores the **same saved answers** with DeepEval's metrics and shows where the two
judges disagree. Agreement doesn't prove both are right, but **disagreement marks exactly the
answers worth labelling by hand first**: that's how the judges get calibrated (GAPS G19).

- Our **faithfulness** (supported claims / claims) vs DeepEval's `FaithfulnessMetric`
  (claims checked against the retrieval context), compared as "fully faithful or not".
- Our **completeness** (share of the question's parts covered) vs DeepEval's
  `AnswerRelevancyMetric` (share of the answer's statements relevant to the question),
  compared as "at least 0.5 or not".

The second pair measures related but different things (coverage vs relevance), so a
disagreement there is a prompt to look, not proof that one judge is wrong.

Two settings keep the comparison fair:

- **Same model.** DeepEval accepts a custom model; `SentinelJudge` routes its calls through
  `get_chat_model(Tier.STRONG)`, like our judges, so they're traced and configured the same.
- **Same strictness.** By default DeepEval counts claims the passages don't mention
  ("borderline") as faithful. Ours counts them as unsupported, so we set
  `penalize_ambiguous_claims=True`.

DeepEval is a **dev dependency**: eval tooling isn't installed in the app's Docker image, so
this runs on your machine (`make rag-crosscheck`), reading the run saved under `.data/evals/`.
Its anonymous telemetry is switched off before it's imported.

Why DeepEval and not RAGAS: see docs/EVALS.md, section 12 ("Sentinel's choice").
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from sentinel.config import Settings, Tier
from sentinel.models import get_chat_model

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # before deepeval is imported

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

RELEVANT = 0.5  # completeness / relevancy at or above this counts as "addresses the question"
# Answers checked at the same time. Each answer runs two metrics of 3 to 4 sequential calls on
# the strong model, so serial runs are slow; a small cap avoids provider rate limits (429).
CONCURRENCY = 4


class SentinelJudge(DeepEvalBaseLLM):  # type: ignore[no-untyped-call]  # untyped base hook
    """DeepEval's model interface, backed by our strong-tier chat model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chat: BaseChatModel = get_chat_model(Tier.STRONG, settings=settings)
        super().__init__(model=settings.strong_model)

    def load_model(self) -> Any:  # DeepEval stores this as `self.model`; we use `self.chat`
        return self.chat

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        if schema is not None:
            return self.chat.with_structured_output(schema).invoke(prompt)
        return self.chat.invoke(prompt).text

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        if schema is not None:
            return await self.chat.with_structured_output(schema).ainvoke(prompt)
        return (await self.chat.ainvoke(prompt)).text

    def get_model_name(self) -> str:
        return self.settings.strong_model


@dataclass
class Scores:
    faithfulness: float
    faithfulness_reason: str
    relevancy: float
    relevancy_reason: str


@dataclass
class Comparison:
    question: str
    ours_faithfulness: float | None  # None: the answer made no claims (a refusal)
    ours_completeness: float
    theirs: Scores
    has_answer: bool

    def faithfulness_agrees(self) -> bool | None:
        """Do both judges call the answer fully faithful (or both not)? None for refusals."""
        if self.ours_faithfulness is None:
            return None
        return (self.ours_faithfulness >= 0.999) == (self.theirs.faithfulness >= 0.999)

    def relevance_agrees(self) -> bool | None:
        """Do both say the answer addresses the question (or both not)? Answerable only."""
        if not self.has_answer:
            return None
        return (self.ours_completeness >= RELEVANT) == (self.theirs.relevancy >= RELEVANT)

    def disagrees(self) -> bool:
        return False in (self.faithfulness_agrees(), self.relevance_agrees())


def latest_run(folder: Path) -> Path | None:
    """The newest saved `rag eval-answers` run, or None."""
    runs = sorted(folder.glob("answers-*.json"))
    return runs[-1] if runs else None


def load_run(path: Path) -> dict[str, Any]:
    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return run


async def deepeval_scores(row: dict[str, Any], judge: SentinelJudge) -> Scores:
    """Score one saved answer with DeepEval's faithfulness and answer relevancy."""
    case = LLMTestCase(
        input=row["question"],
        actual_output=row["answer"],
        retrieval_context=[p["text"] for p in row["passages"]] or ["(no passages)"],
    )
    faithfulness = FaithfulnessMetric(model=judge, penalize_ambiguous_claims=True)
    relevancy = AnswerRelevancyMetric(model=judge)
    # Independent metrics: run them at the same time (each is still several calls in a row:
    # extract claims, extract truths, verdicts, reason; statements, verdicts, reason).
    await asyncio.gather(
        faithfulness.a_measure(case, _show_indicator=False),
        relevancy.a_measure(case, _show_indicator=False),
    )
    return Scores(
        faithfulness=faithfulness.score or 0.0,
        faithfulness_reason=faithfulness.reason or "",
        relevancy=relevancy.score or 0.0,
        relevancy_reason=relevancy.reason or "",
    )


async def compare(row: dict[str, Any], judge: SentinelJudge) -> Comparison:
    theirs = await deepeval_scores(row, judge)
    return Comparison(
        question=row["question"],
        ours_faithfulness=row["faithfulness"],
        ours_completeness=row["completeness"],
        theirs=theirs,
        has_answer=row["has_answer"],
    )


async def compare_all(
    rows: list[dict[str, Any]],
    judge: SentinelJudge,
    concurrency: int = CONCURRENCY,
    on_done: Callable[[int], None] | None = None,
) -> list[Comparison]:
    """Compare every saved answer, `concurrency` at a time, in the same order as `rows`."""
    limit = asyncio.Semaphore(concurrency)
    done = 0

    async def one(row: dict[str, Any]) -> Comparison:
        nonlocal done
        async with limit:
            result = await compare(row, judge)
        done += 1
        if on_done:
            on_done(done)
        return result

    return list(await asyncio.gather(*(one(row) for row in rows)))
