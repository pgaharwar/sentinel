"""RAG step 5 (search): Reciprocal Rank Fusion, and vector + keyword search in Postgres."""

from __future__ import annotations

import asyncio
from typing import Any

import psycopg
import pytest

from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import store
from sentinel.rag.embed import HashEmbeddings
from sentinel.rag.search import (
    RRF_K,
    keyword_search,
    reciprocal_rank_fusion,
    search,
    vector_search,
)
from sentinel.rag.split import Chunk
from test_rag_store import conn, database_url, needs_db  # noqa: F401  (conn is a fixture)

# --- Reciprocal Rank Fusion (no database needed) -----------------------------------------------


def test_found_by_both_beats_found_by_one() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])
    assert [chunk_id for chunk_id, _ in fused] == ["b", "a", "d", "c"]
    scores = dict(fused)
    assert scores["b"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))  # 2nd + 1st
    assert scores["a"] == pytest.approx(1 / (RRF_K + 1))  # 1st in one list only


def test_rrf_uses_positions_not_scores() -> None:
    # The same order gives the same fusion, whatever scale the original scores were on.
    assert reciprocal_rank_fusion([["x", "y"]]) == reciprocal_rank_fusion([["x", "y"], []])
    assert reciprocal_rank_fusion([]) == []


# --- against a real Postgres --------------------------------------------------------------

CORPUS = {
    ("NVDA", "1A_001"): "Export controls on advanced chips may limit our sales to China.",
    ("NVDA", "1A_002"): "Sales of the H20 chip require an export license.",
    ("NVDA", "1_001"): "We rely on third-party foundries to manufacture our products.",
    ("NVDA", "7_001"): "Gaming revenue rose on demand for new graphics cards.",
    ("AMD", "1A_001"): "Export controls could restrict shipments of our accelerators.",
}


def make_chunk(ticker: str, suffix: str, text: str) -> Chunk:
    item = suffix.split("_")[0]
    return Chunk(
        id=f"{ticker}_10-K_2025-02-26_I-{suffix}",
        ticker=ticker,
        form="10-K",
        filed="2025-02-26",
        period="2025-01-26",
        part="I",
        item=item,
        title={"1A": "Risk Factors", "1": "Business", "7": "MD&A"}[item],
        url=f"https://www.sec.gov/{ticker}",
        header=f"{ticker} 10-K · Item {item}",
        text=text,
        words=len(text.split()),
    )


async def store_corpus(connection: psycopg.AsyncConnection[Any]) -> None:
    embedder = HashEmbeddings()
    for ticker in ("NVDA", "AMD"):
        chunks = [make_chunk(t, s, text) for (t, s), text in CORPUS.items() if t == ticker]
        vectors = embedder.embed_documents([c.embedding_text() for c in chunks])
        await store.replace_filing(connection, chunks, vectors, "fake:hash")


@pytest.fixture
async def corpus(conn: psycopg.AsyncConnection[Any]) -> psycopg.AsyncConnection[Any]:  # noqa: F811
    await store_corpus(conn)
    return conn


def question_vector(text: str) -> list[float]:
    return HashEmbeddings().embed_query(text)


@needs_db
async def test_vector_search_ranks_by_meaning_and_filters_by_ticker(
    corpus: psycopg.AsyncConnection[Any],
) -> None:
    hits = await vector_search(
        corpus, question_vector("export controls"), "fake:hash", "NVDA", None
    )
    assert hits[0].id == "NVDA_10-K_2025-02-26_I-1A_001"
    assert {h.ticker for h in hits} == {"NVDA"}  # the AMD chunk is filtered out
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


@needs_db
async def test_vector_search_only_compares_the_same_model(
    corpus: psycopg.AsyncConnection[Any],
) -> None:
    assert await vector_search(corpus, question_vector("export"), "fake:other", None, None) == []


@needs_db
async def test_keyword_search_answers_natural_questions(
    corpus: psycopg.AsyncConnection[Any],
) -> None:
    # "say" appears in no chunk: with AND nothing would match; with OR, the best chunks rank first.
    hits = await keyword_search(corpus, "What does NVIDIA say about export controls?", "NVDA", None)
    assert hits[0].id == "NVDA_10-K_2025-02-26_I-1A_001"  # has both "export" and "controls"
    assert "NVDA_10-K_2025-02-26_I-1A_002" in [h.id for h in hits]  # has "export" only


@needs_db
async def test_keyword_search_finds_exact_product_names(
    corpus: psycopg.AsyncConnection[Any],
) -> None:
    hits = await keyword_search(corpus, "H20", None, None)
    assert [h.id for h in hits] == ["NVDA_10-K_2025-02-26_I-1A_002"]


@needs_db
async def test_a_question_of_only_stop_words_finds_nothing_quietly(
    corpus: psycopg.AsyncConnection[Any],
) -> None:
    assert await keyword_search(corpus, "what is it?", None, None) == []


@needs_db
async def test_search_fuses_both_rankings(corpus: psycopg.AsyncConnection[Any]) -> None:
    settings = Settings(_env_file=None, embedding_model="fake:hash")
    results = await search(corpus, "export controls on chips", settings, ticker="NVDA", top=3)
    best = results.fused[0]
    assert best.id == "NVDA_10-K_2025-02-26_I-1A_001"
    assert results.ranks(best.id) == (1, 1)  # first in both lists
    assert best.score == pytest.approx(2 / (RRF_K + 1))
    assert len(results.fused) == 3
    assert [h.score for h in results.fused] == sorted(
        (h.score for h in results.fused), reverse=True
    )


@needs_db
def test_search_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())  # a plain (not async) test, because the command runs its own loop
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    assert main(["rag", "search", "export controls", "--ticker", "nvda", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "filters: ticker=NVDA" in out
    assert "vector search (meaning" in out and "keyword search (words" in out
    fused = out.split("the result to use\n")[1].splitlines()
    assert "#1     #1  NVDA_10-K_2025-02-26_I-1A_001" in fused[1]
