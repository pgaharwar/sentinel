"""RAG step 8, evaluate: measure retrieval on a golden set, instead of judging results by eye.

A **golden set** is a list of questions with the answer each one needs. Every pipeline choice
(chunk size, embedding model, how many candidates, whether to rerank) can then be compared by
numbers on the same questions, not by one impressive example.

How we mark the right answer: not by chunk id (ids change whenever the filing is re-split) but
by **evidence**, a short phrase the answering passage must contain, such as
"$60 million in H20 revenue". A passage is relevant if its text contains any of the question's
evidence phrases. That survives re-chunking, and it handles a fact the filing repeats in several
sections (any of them counts).

For each question we run the pipeline and record the **rank of the first relevant passage** at
each stage: vector search, keyword search, the fused list (20 candidates), and the reranked list.
From those ranks:

- **hit@5**: the share of questions with a relevant passage in the top 5, what the answer
  model actually reads.
- **MRR** (mean reciprocal rank): the average of 1/rank (1 for first, 0.5 for second, 0 if
  not found); rewards putting the answer *first*, not just somewhere.
- **found in 20**: whether search put a relevant passage among the candidates at all. The
  reranker can only reorder what it's given, so this is its ceiling.

Questions with no evidence are ones the filing *can't* answer ("revenue in 2030?"). For those we
report the best reranker grade: a low best grade is the pipeline correctly finding nothing.

Not covered here: whether the generated answer is faithful to its passages. That needs a model
as judge and is the next part of this step.

Alternatives: RAGAS, DeepEval and TruLens compute these and LLM-judged metrics (context
precision, faithfulness, answer relevance); Langfuse can store datasets and scores per run.
Doing it by hand first shows what those numbers mean.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

from sentinel.config import Settings
from sentinel.rag.rerank import CANDIDATES, rerank
from sentinel.rag.search import Hit, search

GOLDEN_DIR = Path(__file__).parent / "golden"
STAGES = ("vector", "keyword", "fused", "reranked")
TOP = 5  # what the answer model reads: hit@5


@dataclass
class Case:
    question: str
    ticker: str
    evidence: list[str]  # phrases an answering passage contains; empty = no answer in the filing


@dataclass
class CaseResult:
    case: Case
    ranks: dict[str, int | None]  # stage -> rank of the first relevant passage (1-based), or None
    best_grade: float  # the reranker's highest grade for this question


def load_cases(path: Path) -> list[Case]:
    """Read a golden set: a JSON list of {"question", "ticker", "evidence": [...]}."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [Case(row["question"], row["ticker"], row["evidence"]) for row in rows]


def is_relevant(hit: Hit, case: Case) -> bool:
    """Does the passage contain one of the case's evidence phrases (ignoring case and spacing)?"""
    text = _normal(hit.text)
    return any(_normal(phrase) in text for phrase in case.evidence)


def first_relevant_rank(hits: list[Hit], case: Case) -> int | None:
    """1-based rank of the first relevant passage, or None if there isn't one."""
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, case):
            return rank
    return None


async def evaluate_case(
    conn: psycopg.AsyncConnection[Any], case: Case, settings: Settings
) -> CaseResult:
    """Run search and rerank for one question and find the answer's rank at every stage."""
    found = await search(conn, case.question, settings, case.ticker, top=CANDIDATES)
    # Rerank all candidates (not just the top 5), so we see where the answer lands even when
    # it misses the top 5.
    reranked = await rerank(case.question, found.fused, settings, top=CANDIDATES)
    lists = {
        "vector": found.vector,
        "keyword": found.keyword,
        "fused": found.fused,
        "reranked": reranked,
    }
    ranks = {stage: first_relevant_rank(hits, case) for stage, hits in lists.items()}
    best_grade = reranked[0].score if reranked else 0.0
    return CaseResult(case, ranks, best_grade)


async def missing_tickers(
    conn: psycopg.AsyncConnection[Any], cases: list[Case], model: str
) -> list[str]:
    """Golden-set tickers with no chunks embedded by `model`. Evaluating them would only give
    empty results, which look like retrieval failing rather than a missing `rag store`."""
    wanted = sorted({case.ticker for case in cases})
    try:
        cur = await conn.execute("SELECT DISTINCT ticker FROM chunks WHERE model = %s", (model,))
    except psycopg.errors.UndefinedTable:  # nothing has ever been stored
        await conn.rollback()
        return wanted
    stored = {row[0] for row in await cur.fetchall()}
    return [ticker for ticker in wanted if ticker not in stored]


def hit_rate(results: list[CaseResult], stage: str, k: int = TOP) -> float:
    """Share of answerable questions with a relevant passage in the top k at this stage."""
    answerable = [r for r in results if r.case.evidence]
    if not answerable:
        return 0.0
    hits = [r for r in answerable if (rank := r.ranks[stage]) is not None and rank <= k]
    return len(hits) / len(answerable)


def mean_reciprocal_rank(results: list[CaseResult], stage: str) -> float:
    """Average of 1/rank of the first relevant passage (0 when not found) at this stage."""
    answerable = [r for r in results if r.case.evidence]
    if not answerable:
        return 0.0
    total = sum(1 / rank for r in answerable if (rank := r.ranks[stage]) is not None)
    return total / len(answerable)


def _normal(text: str) -> str:
    return " ".join(text.lower().split())
