"""RAG step 4 (store): checks before writing, and the real Postgres + pgvector behaviour.

The database tests need a Postgres with pgvector and run only when SENTINEL_TEST_DATABASE_URL
points to one (CI provides it). Each test starts from an empty `chunks` table.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import psycopg
import pytest

from sentinel.cli import main
from sentinel.config import get_settings
from sentinel.rag import store
from sentinel.rag.embed import HashEmbeddings, most_similar
from sentinel.rag.split import Chunk
from test_rag_embed import chunk, indexed_sample  # noqa: F401  (indexed_sample is a fixture)

TEST_DB = os.environ.get("SENTINEL_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not TEST_DB, reason="set SENTINEL_TEST_DATABASE_URL to run")


def database_url() -> str:
    """The test database URL. These tests drop the chunks table, so they refuse to run against
    a database whose name doesn't end in "_test" (your real data stays safe)."""
    assert TEST_DB
    if not TEST_DB.rsplit("/", 1)[-1].split("?")[0].endswith("_test"):
        pytest.fail("SENTINEL_TEST_DATABASE_URL must name a database ending in _test")
    return TEST_DB


SAMPLE_TEXTS = [
    "Data center revenue grew strongly as customers expanded AI capacity.",
    "Export controls on advanced chips may limit sales to some countries.",
    "Gaming revenue rose on demand for new graphics cards.",
    "We rely on third-party foundries to manufacture our chips.",
]


def chunks_and_vectors(texts: list[str] = SAMPLE_TEXTS) -> tuple[list[Chunk], list[list[float]]]:
    chunks = [chunk(n, text) for n, text in enumerate(texts, start=1)]
    vectors = HashEmbeddings().embed_documents([c.embedding_text() for c in chunks])
    return chunks, vectors


def test_vector_literal_is_pgvector_text_format() -> None:
    assert store.vector_literal([0.1, -0.25, 1.0]) == "[0.100000,-0.250000,1.000000]"


async def test_wrong_vector_size_is_refused_before_writing() -> None:
    chunks, _ = chunks_and_vectors()
    small = [[0.0] * 3 for _ in chunks]
    with pytest.raises(store.StoreError, match="holds 1536-number vectors, but these have 3"):
        await store.replace_filing(None, chunks, small, "fake:hash")  # type: ignore[arg-type]
    with pytest.raises(store.StoreError, match="4 chunks but 1 vectors"):
        await store.replace_filing(None, chunks, small[:1], "fake:hash")  # type: ignore[arg-type]


def test_store_reports_an_unreachable_database_without_the_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SENTINEL_DATABASE_URL", "postgresql://sentinel:s3cret@127.0.0.1:1/nowhere")
    get_settings.cache_clear()
    assert main(["rag", "db"]) == 1
    err = capsys.readouterr().err
    assert "Can't reach Postgres at 127.0.0.1:1/nowhere" in err
    assert "s3cret" not in err


# --- against a real Postgres -------------------------------------------------------------------


@pytest.fixture
async def conn() -> AsyncIterator[psycopg.AsyncConnection[Any]]:
    connection = await store.connect(database_url())
    await connection.execute("DROP TABLE IF EXISTS chunks")
    await store.create_schema(connection)
    yield connection
    await connection.close()


@needs_db
async def test_schema_creation_is_repeatable(conn: psycopg.AsyncConnection[Any]) -> None:
    await store.create_schema(conn)  # a second time: no error
    cur = await conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")
    names = {row[0] for row in await cur.fetchall()}
    assert {"chunks_embedding_hnsw", "chunks_words_gin", "chunks_filing"} <= names


@needs_db
async def test_storing_a_filing_replaces_its_old_chunks(conn: psycopg.AsyncConnection[Any]) -> None:
    chunks, vectors = chunks_and_vectors()
    assert await store.replace_filing(conn, chunks, vectors, "fake:hash") == (0, 4)

    # Re-split into fewer chunks: the extra old rows must go, not linger as stale results.
    fewer, fewer_vectors = chunks_and_vectors(SAMPLE_TEXTS[:2])
    assert await store.replace_filing(conn, fewer, fewer_vectors, "fake:hash") == (4, 2)
    cur = await conn.execute("SELECT id FROM chunks ORDER BY id")
    assert [row[0] for row in await cur.fetchall()] == [c.id for c in fewer]

    rows = await store.inventory(conn)
    assert [(r[0], r[1], str(r[2]), r[3], r[4]) for r in rows] == [
        ("NVDA", "10-K", "2025-02-26", "fake:hash", 2)
    ]


@needs_db
async def test_postgres_ranks_like_the_brute_force_search(
    conn: psycopg.AsyncConnection[Any],
) -> None:
    """`ORDER BY embedding <=> question` gives the same order as step 3's most_similar."""
    chunks, vectors = chunks_and_vectors()
    await store.replace_filing(conn, chunks, vectors, "fake:hash")
    question = HashEmbeddings().embed_query("export controls on chips")

    cur = await conn.execute(
        "SELECT id, 1 - (embedding <=> %s::vector) FROM chunks ORDER BY embedding <=> %s::vector",
        (store.vector_literal(question), store.vector_literal(question)),
    )
    in_postgres = await cur.fetchall()
    by_hand = most_similar(question, vectors, top=len(vectors))

    assert [row[0] for row in in_postgres] == [chunks[i].id for i, _ in by_hand]
    for (_, pg_score), (_, our_score) in zip(in_postgres, by_hand, strict=True):
        assert pg_score == pytest.approx(our_score, abs=1e-4)  # pgvector stores 32-bit floats


@needs_db
async def test_keyword_index_matches_word_forms(conn: psycopg.AsyncConnection[Any]) -> None:
    chunks, vectors = chunks_and_vectors()
    await store.replace_filing(conn, chunks, vectors, "fake:hash")
    cur = await conn.execute(
        "SELECT text FROM chunks WHERE words_index @@ plainto_tsquery('english', %s)",
        ("export control",),  # singular: "controls" in the text is stemmed to "control"
    )
    assert [row[0] for row in await cur.fetchall()] == [SAMPLE_TEXTS[1]]


@needs_db
def test_store_and_db_commands(
    indexed_sample: Path,  # noqa: F811  (the fixture imported above)
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = database_url()
    monkeypatch.setenv("SENTINEL_DATABASE_URL", url)
    get_settings.cache_clear()
    with psycopg.connect(url, autocommit=True) as sync_conn:
        sync_conn.execute("DROP TABLE IF EXISTS chunks")
    capsys.readouterr()

    assert main(["rag", "store", "NVDA"]) == 0
    out = capsys.readouterr().out
    assert "stored:   6 chunks of NVDA 10-K filed 2025-02-26" in out
    assert "replaced: 0 rows" in out

    assert main(["rag", "store", "NVDA"]) == 0  # again: same chunks replace themselves
    assert "replaced: 6 rows" in capsys.readouterr().out

    assert main(["rag", "db"]) == 0
    out = capsys.readouterr().out
    assert "NVDA    10-K  2025-02-26       6" in out and "fake:hash" in out
    assert "table size with indexes:" in out
