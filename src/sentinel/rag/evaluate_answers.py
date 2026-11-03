"""RAG step 8, part 2: evaluate the answers, not only the retrieval.

`make rag-eval` checks that the right passages come back. This checks what the model does with
them: for every golden question it runs the whole pipeline (`retrieve()`, then `generate()`)
and scores the answer.

- **correct** (code): the case's key `facts` appear in the answer. Catches wrong or missing
  figures.
- **faithful** (judges): the share of the answer's claims a passage supports. Catches
  hallucinated or overstated claims.
- **complete** (judges): the share of the question's parts the answer covers. Catches
  dodging, and answering only half of a two-part question.
- **citations** (code): every [n] is a real passage, and one of them holds the evidence.
  Catches invented or useless citations.
- **refusal** (judges): did it say the filings don't contain the answer, for every part
  ("yes"), some parts ("partly") or none ("no")? A full refusal is right for questions with no
  evidence and wrong for the rest.

Code does what code can (facts, citations); the specialized LLM judges (`judges.py`) do what
needs reading. See docs/EVALS.md, sections 6 and 9.

Key facts are short strings that a correct answer contains, with " | " between acceptable
spellings: "75.0% | 75%". They're written for figures and other exact facts; questions about
explanations have none and are judged by faithfulness and completeness only.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from sentinel.config import Settings
from sentinel.rag.evaluate import Case, is_relevant
from sentinel.rag.generate import generate, source_label
from sentinel.rag.judges import AnswerJudgment, judge_answer
from sentinel.rag.retrieve import retrieve
from sentinel.rag.search import Hit


@dataclass
class AnswerResult:
    case: Case
    answer: str
    sources: list[Hit]  # the passages the answer was written from, [1] first
    cited: list[int]  # the passage numbers it cites
    judgment: AnswerJudgment
    seconds: float

    def facts_found(self) -> list[bool]:
        return [has_fact(self.answer, fact) for fact in self.case.facts]

    def correct(self) -> bool | None:
        """All key facts present; None when the case has no key facts."""
        return all(self.facts_found()) if self.case.facts else None

    def citations_valid(self) -> bool:
        return all(1 <= n <= len(self.sources) for n in self.cited)

    def cites_relevant(self) -> bool | None:
        """Does a cited passage contain the evidence? None for questions with no evidence."""
        if not self.case.evidence:
            return None
        cited = [self.sources[n - 1] for n in self.cited if 1 <= n <= len(self.sources)]
        return any(is_relevant(hit.text, self.case) for hit in cited)

    def refusal_ok(self) -> bool:
        """A full refusal exactly when the filing can't answer (the case has no evidence). A
        partial refusal on an answerable question is fine: part of it may not be in the filing."""
        refused = self.judgment.refusal() == "yes"
        return refused == (not self.case.evidence)


def has_fact(answer: str, fact: str) -> bool:
    """Is one of the fact's spellings ("75.0% | 75%") in the answer, ignoring case and spacing?"""
    text = " ".join(answer.lower().split())
    return any(" ".join(v.lower().split()) in text for v in fact.split(" | "))


async def evaluate_answer(
    conn: psycopg.AsyncConnection[Any], case: Case, settings: Settings
) -> AnswerResult:
    """Run the whole pipeline for one golden question, then judge the answer."""
    started = time.perf_counter()
    passages = await retrieve(conn, case.question, settings, case.ticker)
    answer = await generate(case.question, passages, settings)
    # The golden set pins the parts (drafted by `golden-parts`, reviewed by a person), so the
    # same question is always judged against the same parts and runs stay comparable.
    if not case.parts:
        raise ValueError(f"no parts for {case.question!r}: run `sentinel rag golden-parts`")
    judgment = await judge_answer(case.question, passages, answer.text, settings, case.parts)
    return AnswerResult(
        case=case,
        answer=answer.text,
        sources=answer.sources,
        cited=answer.cited,
        judgment=judgment,
        seconds=time.perf_counter() - started,
    )


# --- summary -----------------------------------------------------------------------------------


def share(values: list[bool | None]) -> tuple[int, int]:
    """(how many are True, how many are not None)."""
    known = [v for v in values if v is not None]
    return sum(known), len(known)


def mean_faithfulness(results: list[AnswerResult]) -> float | None:
    """Average faithfulness over answers that make claims (refusals make none)."""
    scores = [s for r in results if (s := r.judgment.faithfulness()) is not None]
    return sum(scores) / len(scores) if scores else None


def mean_completeness(results: list[AnswerResult]) -> float | None:
    """Average share of the question's parts covered, over questions the filing can answer."""
    scores = [r.judgment.completeness() for r in results if r.case.evidence]
    return sum(scores) / len(scores) if scores else None


# --- saving a run ------------------------------------------------------------------------------
#
# Each run is saved as JSON under .data/evals/, so runs can be compared over time and a second
# judge (`crosscheck.py`) can score the very same answers without re-running the pipeline.


def save_results(results: list[AnswerResult], golden: str, settings: Settings) -> Path:
    """Write the run to .data/evals/answers-<golden>-<UTC time>.json and return the path."""
    folder = settings.data_dir / "evals"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = folder / f"answers-{golden}-{stamp}.json"
    run = {
        "golden": golden,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "answer_model": settings.fast_model,
        "judge_model": settings.strong_model,
        "results": [_result_row(r) for r in results],
    }
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _result_row(r: AnswerResult) -> dict[str, Any]:
    judgment = r.judgment
    return {
        "question": r.case.question,
        "has_answer": bool(r.case.evidence),  # False: the filing can't answer it
        "answer": r.answer,
        "passages": [{"source": source_label(h), "text": h.text} for h in r.sources],
        "faithfulness": judgment.faithfulness(),
        "unsupported": judgment.unsupported(),
        # Every claim with its verdict, so `rag label` can ask a person about each one.
        "claims": [
            {"claim": c.text, "supported": c.supported, "passage": c.passage}
            for c in judgment.claims
        ],
        "completeness": judgment.completeness(),
        "parts": [
            {"part": part, "status": str(status)}
            for part, status in zip(judgment.parts, judgment.statuses, strict=True)
        ],
        "refusal": judgment.refusal(),
        "correct": r.correct(),
        "citations_valid": r.citations_valid(),
    }


def latest_run(folder: Path) -> Path | None:
    """The newest saved run, or None. File names sort by time: answers-<set>-<UTC time>.json."""
    runs = sorted(folder.glob("answers-*.json"))
    return runs[-1] if runs else None


def load_run(path: Path) -> dict[str, Any]:
    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return run
