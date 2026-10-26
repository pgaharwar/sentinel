"""RAG step 5, search: find the chunks that answer a question, by meaning and by words.

Two searches, each good at something the other misses:
- **Vector search** compares the question's embedding with every chunk's (`<=>`, cosine
  distance, using the HNSW index). It finds passages that *mean* the same thing in other words.
- **Keyword search** matches the question's words against each chunk's `words_index`
  (`@@`, using the GIN index) and ranks with `ts_rank`. It finds exact terms vectors are fuzzy
  about: product names ("H20"), legal references, tickers.

The keyword query ORs the question's words. Postgres's `plainto_tsquery` would AND them, and a
natural question ("what does NVIDIA *say* about export controls?") almost never has every word
in one chunk. With OR, chunks containing more of the words simply rank higher.

**Reciprocal Rank Fusion (RRF)** merges the two rankings. A chunk scores `1 / (k + rank)` in
each list it appears in, summed; k = 60 is the usual constant. RRF uses only *positions*, never
the raw scores, which matters because a cosine similarity and a ts_rank are on different scales
and can't be added. A chunk found by both searches beats one found by either alone.

Each search returns its top `CANDIDATES` (20); fusion keeps the best `top`. Step 6 (rerank)
will look at the fused candidates more carefully.

Alternatives: a weighted sum of normalised scores instead of RRF (needs tuning), BM25 instead
of ts_rank (ParadeDB's pg_search, Elasticsearch), learned sparse retrieval (SPLADE), or vector
search alone (simpler, but misses exact terms).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import psycopg

from sentinel.config import Settings
from sentinel.rag.embed import embed_question
from sentinel.rag.store import vector_literal

CANDIDATES = 20  # how many each search returns before fusion
RRF_K = 60  # the standard RRF constant: larger values flatten the gap between ranks


@dataclass
class Hit:
    """One chunk in a ranking, with what's needed to show and cite it."""

    id: str
    score: float  # cosine similarity, ts_rank or RRF score, depending on the list
    ticker: str
    form: str
    filed: str
    item: str
    title: str
    url: str
    text: str


@dataclass
class SearchResults:
    vector: list[Hit]  # by meaning
    keyword: list[Hit]  # by words
    fused: list[Hit]  # both, merged with RRF: the answer to use

    def ranks(self, chunk_id: str) -> tuple[int | None, int | None]:
        """Where a chunk ranked in the vector and keyword lists (1-based), if at all."""
        vector = [h.id for h in self.vector]
        keyword = [h.id for h in self.keyword]
        return (
            vector.index(chunk_id) + 1 if chunk_id in vector else None,
            keyword.index(chunk_id) + 1 if chunk_id in keyword else None,
        )


async def search(
    conn: psycopg.AsyncConnection[Any],
    question: str,
    settings: Settings,
    ticker: str | None = None,
    form: str | None = None,
    top: int = 5,
) -> SearchResults:
    """Vector search and keyword search for the question, fused with RRF."""
    question_vector = await embed_question(question, settings)
    vector = await vector_search(conn, question_vector, settings.embedding_model, ticker, form)
    keyword = await keyword_search(conn, question, ticker, form)

    fused_ids = reciprocal_rank_fusion([[h.id for h in vector], [h.id for h in keyword]])
    by_id = {h.id: h for h in vector + keyword}
    fused = [_with_score(by_id[chunk_id], score) for chunk_id, score in fused_ids[:top]]
    return SearchResults(vector=vector, keyword=keyword, fused=fused)


async def vector_search(
    conn: psycopg.AsyncConnection[Any],
    question_vector: list[float],
    model: str,
    ticker: str | None,
    form: str | None,
    limit: int = CANDIDATES,
) -> list[Hit]:
    """Nearest chunks by cosine distance. Only chunks embedded with the same model compare."""
    # HNSW search looks at `ef_search` candidates (default 40) and then applies the WHERE
    # filters, so a narrow filter ("only AMD" in a table of many companies) could leave fewer
    # than `limit` results. A wider search keeps filtered searches complete.
    await conn.execute("SET hnsw.ef_search = 100")
    query = vector_literal(question_vector)
    filters, params = _filters(ticker, form)
    cur = await conn.execute(
        f"""
        SELECT {HIT_COLUMNS}, 1 - (embedding <=> %(q)s::vector) AS score
        FROM chunks
        WHERE model = %(model)s {filters}
        ORDER BY embedding <=> %(q)s::vector
        LIMIT %(limit)s
        """,  # noqa: S608  (filters are fixed SQL fragments; values are parameters)
        {"q": query, "model": model, "limit": limit, **params},
    )
    return [_hit(row) for row in await cur.fetchall()]


async def keyword_search(
    conn: psycopg.AsyncConnection[Any],
    question: str,
    ticker: str | None,
    form: str | None,
    limit: int = CANDIDATES,
) -> list[Hit]:
    """Chunks containing any of the question's words, most matching first (ts_rank)."""
    filters, params = _filters(ticker, form)
    cur = await conn.execute(
        f"""
        WITH q AS (
            -- the question's words, normalised like words_index, then ORed together
            SELECT replace(plainto_tsquery('english', %(question)s)::text, ' & ', ' | ')::tsquery
                   AS query
        )
        SELECT {HIT_COLUMNS}, ts_rank(words_index, q.query) AS score
        FROM chunks, q
        WHERE words_index @@ q.query {filters}
        ORDER BY score DESC, id
        LIMIT %(limit)s
        """,  # noqa: S608  (filters are fixed SQL fragments; values are parameters)
        {"question": question, "limit": limit, **params},
    )
    return [_hit(row) for row in await cur.fetchall()]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge rankings of ids: each id scores sum(1 / (k + rank)) over the lists it's in."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


# --- small helpers -----------------------------------------------------------------------------

HIT_COLUMNS = "id, ticker, form, filed, item, title, url, text"


def _filters(ticker: str | None, form: str | None) -> tuple[str, dict[str, str]]:
    sql, params = "", {}
    if ticker:
        sql += " AND ticker = %(ticker)s"
        params["ticker"] = ticker.upper()
    if form:
        sql += " AND form = %(form)s"
        params["form"] = form
    return sql, params


def _hit(row: tuple[Any, ...]) -> Hit:
    chunk_id, ticker, form, filed, item, title, url, text, score = row
    return Hit(chunk_id, float(score), ticker, form, str(filed), item, title, url, text)


def _with_score(hit: Hit, score: float) -> Hit:
    return Hit(
        hit.id, score, hit.ticker, hit.form, hit.filed, hit.item, hit.title, hit.url, hit.text
    )
