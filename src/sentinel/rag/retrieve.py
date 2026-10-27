"""The query side of the pipeline in one call: search (step 5), then rerank (step 6).

    question --search--> 20 candidates --rerank--> best `top` passages

Search is fast and rough, so it fetches more candidates than we need (`CANDIDATES`); the
reranker reads them all and keeps the best few. Anything search ranks below the cut is never
graded, so `CANDIDATES` is a trade between cost (one model call per candidate) and the chance
that the right passage is just below the cut. Step 8 (evaluate) measures that chance.

Both `sentinel rag answer` and the agent's `search_filings` tool start here.
"""

from __future__ import annotations

from typing import Any

import psycopg

from sentinel.config import Settings
from sentinel.rag.rerank import CANDIDATES, rerank
from sentinel.rag.search import Hit, search


async def retrieve(
    conn: psycopg.AsyncConnection[Any],
    question: str,
    settings: Settings,
    ticker: str | None = None,
    form: str | None = None,
    top: int = 5,
) -> list[Hit]:
    """The best `top` passages for the question: search for candidates, then rerank them."""
    found = await search(conn, question, settings, ticker, form, top=CANDIDATES)
    return await rerank(question, found.fused, settings, top)
