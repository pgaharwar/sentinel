"""RAG step 6, rerank: read each candidate with the question, and reorder by real relevance.

Search (step 5) never reads a passage. Vector search compares two vectors made separately (one
for the question, one for the chunk), and keyword search counts shared words. Both are fast
enough to scan every chunk, but they can't tell "answers the question" from "is about the same
topic". A **reranker** looks at the question and one passage *together* and judges how well the
passage answers it. That's too slow to run on every chunk, so it runs only on search's top
candidates: search finds the 20, the reranker picks the best 5.

Our reranker is the fast-tier chat model acting as a judge: one call per passage, all 20 at once
(`asyncio.gather`), each replying with a grade from 0 to 10. Reading every passage costs
tokens: about 20 x 500 = 10,000 input tokens per question.

The usual reranker is a **cross-encoder**: a small model trained for exactly this job (question
and passage in, one relevance score out). Examples: Cohere Rerank and Voyage rerank (APIs), and
open models such as bge-reranker or ms-marco-MiniLM (run locally). They are faster and cheaper
per passage than a chat model but need another API key or a local model download. A chat model
is the same idea, already configured, and you can read its prompt.

Alternatives: a cross-encoder (above), "listwise" reranking (one call that orders all 20 at
once: cheaper, but long prompts and position bias), or no reranker (fine when search is good).
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import replace

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from sentinel.config import Settings, Tier
from sentinel.models import get_chat_model
from sentinel.rag.search import Hit

log = logging.getLogger(__name__)

CANDIDATES = 20  # how many of search's fused results the reranker reads
MAX_GRADE = 10

PROMPT = """You are grading search results for a question about a company's SEC filings.

Question: {question}

Passage from {ticker}'s {form}, {title}:
\"\"\"
{text}
\"\"\"

How well does this passage answer the question?
10 = answers it directly; 5 = on the topic, but doesn't answer it; 0 = unrelated.
Reply with a single whole number from 0 to 10 and nothing else."""


async def rerank(question: str, hits: list[Hit], settings: Settings, top: int = 5) -> list[Hit]:
    """Grade every hit against the question and return the best `top`, each scored 0 to 10."""
    if not hits:
        return []
    model = get_chat_model(Tier.FAST, settings=settings)
    # GAP G3: all candidates at once, with no shared limit on concurrent model calls.
    grades = await asyncio.gather(*(grade_passage(model, question, hit) for hit in hits))

    # sorted() is stable: hits with the same grade keep their search order, the best tie-breaker
    # we have (grades are whole numbers, so ties are common).
    ranked = sorted(zip(hits, grades, strict=True), key=lambda pair: pair[1], reverse=True)
    return [replace(hit, score=float(grade)) for hit, grade in ranked[:top]]


async def grade_passage(model: BaseChatModel, question: str, hit: Hit) -> int:
    """One model call: how well does this passage answer the question (0 to 10)?"""
    prompt = PROMPT.format(
        question=question, ticker=hit.ticker, form=hit.form, title=hit.title, text=hit.text
    )
    reply = await model.ainvoke([HumanMessage(prompt)])
    return parse_grade(reply.text, hit.id)


def parse_grade(reply: str, chunk_id: str = "") -> int:
    """The first whole number in the reply, at most 10. A reply without one grades 0, so a
    confused answer pushes the passage down instead of failing the whole search."""
    # GAP G16: free-text parsing; structured output would remove this failure mode.
    match = re.search(r"\d+", reply)
    if match is None:
        log.warning("reranker gave no grade for %s: %r", chunk_id, reply[:80])
        return 0
    return min(int(match.group()), MAX_GRADE)
