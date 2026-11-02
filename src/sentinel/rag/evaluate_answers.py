"""RAG step 8, part 2: evaluate the answers, not only the retrieval.

`make rag-eval` checks that the right passages come back. This checks what the model does with
them: for every golden question it runs the whole pipeline (`retrieve()`, then `generate()`)
and scores the answer.

- **correct** (code): the case's key `facts` appear in the answer. Catches wrong or missing
  figures.
- **faithful** (judge): the share of the answer's claims a passage supports. Catches
  hallucinated or overstated claims.
- **relevant** (judge): 2 answers the question, 1 partly, 0 doesn't. Catches dodging.
- **citations** (code): every [n] is a real passage, and one of them holds the evidence.
  Catches invented or useless citations.
- **refusal** (judge): did it say the filings don't answer it? Right for questions with no
  evidence, wrong for the rest. Catches made-up answers and over-cautious ones.

Code does what code can (facts, citations); the LLM judge (`judge.py`, strong tier) does what
needs reading (claims, relevance, refusals). See docs/EVALS.md, sections 6 and 9.

Key facts are short strings that a correct answer contains, with " | " between acceptable
spellings: "75.0% | 75%". They're written for figures and other exact facts; questions about
explanations have none and are judged by faithfulness and relevance only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import psycopg

from sentinel.config import Settings
from sentinel.rag.evaluate import Case, is_relevant
from sentinel.rag.generate import generate
from sentinel.rag.judge import Judgment, judge_answer
from sentinel.rag.retrieve import retrieve
from sentinel.rag.search import Hit


@dataclass
class AnswerResult:
    case: Case
    answer: str
    sources: list[Hit]  # the passages the answer was written from, [1] first
    cited: list[int]  # the passage numbers it cites
    judgment: Judgment
    skipped: list[int]  # sentence numbers the judge left out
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
        """Refused exactly when the filing can't answer (the case has no evidence)."""
        return self.judgment.refusal == (not self.case.evidence)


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
    judgment, skipped = await judge_answer(case.question, passages, answer.text, settings)
    return AnswerResult(
        case=case,
        answer=answer.text,
        sources=answer.sources,
        cited=answer.cited,
        judgment=judgment,
        skipped=skipped,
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


def mean_relevance(results: list[AnswerResult]) -> float | None:
    """Average judge relevance (0 to 2) over questions the filing can answer."""
    scores = [r.judgment.relevance for r in results if r.case.evidence]
    return sum(scores) / len(scores) if scores else None
