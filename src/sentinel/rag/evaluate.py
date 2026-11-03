"""RAG step 8, evaluate: measure retrieval on a golden set, instead of judging results by eye.

A **golden set** is a list of questions with the answer each one needs. Every pipeline choice
(chunk size, embedding model, how many candidates, whether to rerank) can then be compared by
numbers on the same questions, not by one impressive example.

How we mark the right answer: not by chunk id (ids change whenever the filing is re-split) but
by **evidence**, a short phrase the answering passage must contain, such as
"$60 million in H20 revenue". A passage is relevant if its text contains any of the question's
evidence phrases. That survives re-chunking, and it handles a fact the filing repeats in several
sections (any of them counts).

For each question we run the pipeline and mark **which passages are relevant** in each ranked
list: vector search, keyword search, the fused list (20 candidates), and the reranked list. We
also count how many stored chunks contain the evidence at all (`total_relevant`), because a
fact can be repeated in several sections. From those:

- **hit@5**: the share of questions with a relevant passage in the top 5, what the answer
  model actually reads.
- **MRR** (mean reciprocal rank): the average of 1/rank of the first relevant passage (1 for
  first, 0.5 for second, 0 if not found); rewards putting the answer *first*.
- **recall@5**: the share of *all* relevant passages that made the top 5.
- **precision@5**: the share of the top 5 that is relevant (noise in what the model reads).
- **nDCG@5**: every relevant passage counts, discounted by its rank, divided by the best
  possible ordering.
- **found in 20**: whether search put a relevant passage among the candidates at all. The
  reranker can only reorder what it's given, so this is its ceiling.

A question whose evidence is in *no* stored chunk is reported separately and not scored: no
search could find it, so it's a wrong phrase (or a changed filing), not a retrieval miss.
`docs/EVALS.md` has the formulas and worked examples.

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
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from sentinel.config import Settings
from sentinel.rag.rerank import CANDIDATES, rerank
from sentinel.rag.search import search

# GAP G14: evals run by hand (`make rag-eval`); no eval gate in CI or on a schedule.
GOLDEN_DIR = Path(__file__).parent / "golden"
STAGES = ("vector", "keyword", "fused", "reranked")
TOP = 5  # what the answer model reads: hit@5


@dataclass
class Case:
    question: str
    ticker: str
    evidence: list[str]  # phrases an answering passage contains; empty = no answer in the filing
    facts: list[str] = field(default_factory=list)  # key facts a correct answer states (part 2)
    parts: list[str] = field(default_factory=list)  # parts a full answer covers (part 2)


@dataclass
class CaseResult:
    case: Case
    relevant: dict[str, list[bool]]  # stage -> is each passage of that ranked list relevant?
    total_relevant: int  # stored chunks that contain the evidence, ranked or not
    best_grade: float  # the reranker's highest grade for this question

    def rank(self, stage: str) -> int | None:
        """1-based rank of the first relevant passage at this stage, or None."""
        flags = self.relevant[stage]
        return flags.index(True) + 1 if True in flags else None


def load_cases(path: Path) -> list[Case]:
    """Read a golden set: a JSON list of {"question", "ticker", "evidence", "facts"?, "parts"}.
    `parts` is required by the answer eval, not here: `golden-parts` loads sets without it."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        Case(
            row["question"],
            row["ticker"],
            row["evidence"],
            row.get("facts", []),
            row.get("parts", []),
        )
        for row in rows
    ]


def save_cases(path: Path, cases: list[Case]) -> None:
    """Write a golden set back, one case per few lines, so diffs stay easy to review."""
    blocks = []
    for case in cases:
        lines = [
            f'  {{"question": {json.dumps(case.question)},',
            f'   "ticker": {json.dumps(case.ticker)}, "evidence": {json.dumps(case.evidence)}',
        ]
        if case.facts:
            lines[-1] += ","
            lines.append(f'   "facts": {json.dumps(case.facts)}')
        if case.parts:
            lines[-1] += ","
            lines.append(f'   "parts": {json.dumps(case.parts)}')
        blocks.append("\n".join(lines) + "}")
    path.write_text("[\n" + ",\n".join(blocks) + "\n]\n", encoding="utf-8")


def is_relevant(text: str, case: Case) -> bool:
    """Does the text contain one of the case's evidence phrases (ignoring case and spacing)?"""
    text = _normal(text)
    return any(_normal(phrase) in text for phrase in case.evidence)


async def relevant_chunk_ids(
    conn: psycopg.AsyncConnection[Any], case: Case, model: str
) -> set[str]:
    """Every stored chunk (of this ticker, embedded with this model) containing the evidence.
    Recall and nDCG need this: how many relevant passages exist, not only which were found."""
    if not case.evidence:
        return set()
    cur = await conn.execute(
        "SELECT id, text FROM chunks WHERE ticker = %s AND model = %s", (case.ticker, model)
    )
    return {chunk_id for chunk_id, text in await cur.fetchall() if is_relevant(text, case)}


async def evaluate_case(
    conn: psycopg.AsyncConnection[Any], case: Case, settings: Settings
) -> CaseResult:
    """Run search and rerank for one question and mark the relevant passages at every stage."""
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
    relevant_ids = await relevant_chunk_ids(conn, case, settings.embedding_model)
    relevant = {stage: [hit.id in relevant_ids for hit in hits] for stage, hits in lists.items()}
    best_grade = reranked[0].score if reranked else 0.0
    return CaseResult(case, relevant, len(relevant_ids), best_grade)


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


# --- metrics -----------------------------------------------------------------------------------
#
# All averages are over the questions that can be scored: they have evidence, and at least one
# stored chunk contains it. A question whose evidence is in no stored chunk can't be found by
# any search (the phrase is wrong, or the filing changed), so it's reported, not scored.


def scored(results: list[CaseResult]) -> list[CaseResult]:
    """The results the metrics average over (see above)."""
    return [r for r in results if r.case.evidence and r.total_relevant > 0]


def hit_rate(results: list[CaseResult], stage: str, k: int = TOP) -> float:
    """hit@k: share of questions with at least one relevant passage in the top k."""
    return _mean([1.0 if any(r.relevant[stage][:k]) else 0.0 for r in scored(results)])


def mean_reciprocal_rank(results: list[CaseResult], stage: str) -> float:
    """MRR: average of 1 / rank of the first relevant passage (0 when there is none)."""
    return _mean([1 / rank if (rank := r.rank(stage)) else 0.0 for r in scored(results)])


def recall_at(results: list[CaseResult], stage: str, k: int = TOP) -> float:
    """recall@k: share of all relevant passages that are in the top k, averaged."""
    return _mean([sum(r.relevant[stage][:k]) / r.total_relevant for r in scored(results)])


def precision_at(results: list[CaseResult], stage: str, k: int = TOP) -> float:
    """precision@k: share of the top k that is relevant, averaged. With one relevant passage,
    the best possible precision@5 is 1/5."""
    return _mean([sum(r.relevant[stage][:k]) / k for r in scored(results)])


def ndcg_at(results: list[CaseResult], stage: str, k: int = TOP) -> float:
    """nDCG@k with yes/no relevance: each relevant passage is worth 1 / log2(rank + 1), and the
    total is divided by the best possible (all relevant passages ranked first)."""
    values = []
    for r in scored(results):
        dcg = sum(1 / math.log2(i + 2) for i, rel in enumerate(r.relevant[stage][:k]) if rel)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(r.total_relevant, k)))
        values.append(dcg / ideal)
    return _mean(values)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _normal(text: str) -> str:
    return " ".join(text.lower().split())
