"""RAG step 4, store: save chunks, their vectors and a keyword index in Postgres (pgvector).

Why a database: step 3 compared a question against every vector in a file. That works for one
filing; for thousands of chunks across companies and years we need (1) an index that finds the
nearest vectors without scanning everything, (2) filters ("only NVDA", "only 10-Ks"), (3)
keyword search next to vector search, and (4) one place every process can read. Postgres with
the pgvector extension does all four, and it's already in our stack.

The schema is plain SQL in `schema.sql` (read it: it's the whole data model). Vectors are
passed as text ('[0.1,0.2,...]') and Postgres casts them to its `vector` type, so there's no
extra adapter library to learn.

Writing is "replace the filing": in one transaction, delete every chunk of that filing, then
insert the new ones. Re-running after a re-split (with bigger chunks, say, so fewer of them)
never leaves stale chunks behind, and a reader never sees half a filing.

Alternatives: dedicated vector databases (Qdrant, Weaviate, Milvus, Pinecone), Elasticsearch
or OpenSearch (keyword search plus vectors), or LangChain's `PGVector` store, which manages a
schema like this one for you.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg

from sentinel.rag.split import Chunk

DIMENSIONS = 1536  # must match `vector(1536)` in schema.sql and the embedding model's output
SCHEMA_SQL = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")

INSERT_CHUNK = """
    INSERT INTO chunks (id, ticker, form, filed, period, part, item, title, url,
                        header, text, words, model, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


class StoreError(Exception):
    """A problem with what's being stored; the message says how to fix it."""


async def connect(database_url: str) -> psycopg.AsyncConnection[Any]:
    # GAP G2: no statement_timeout, so a slow query can hang its request (docs/GAPS.md).
    return await psycopg.AsyncConnection.connect(database_url, connect_timeout=5)


async def create_schema(conn: psycopg.AsyncConnection[Any]) -> None:
    """Create the extension, table and indexes if they don't exist yet."""
    await conn.execute(SCHEMA_SQL)
    await conn.commit()


async def replace_filing(
    conn: psycopg.AsyncConnection[Any],
    chunks: list[Chunk],
    vectors: list[list[float]],
    model: str,
) -> tuple[int, int]:
    """Store one filing's chunks, replacing whatever was stored for it before.
    Returns (rows deleted, rows inserted)."""
    if not chunks:
        raise StoreError("There are no chunks to store")
    if len(vectors) != len(chunks):
        raise StoreError(f"{len(chunks)} chunks but {len(vectors)} vectors: embed them again")
    if len(vectors[0]) != DIMENSIONS:
        raise StoreError(
            f"The table holds {DIMENSIONS}-number vectors, but these have {len(vectors[0])}. "
            "Use a model with that size, or change DIMENSIONS and schema.sql and drop the table."
        )

    filing = chunks[0]
    rows = [
        (
            c.id, c.ticker, c.form, c.filed, c.period, c.part, c.item, c.title, c.url,
            c.header, c.text, c.words, model, vector_literal(v),
        )
        for c, v in zip(chunks, vectors, strict=True)
    ]  # fmt: skip
    async with conn.transaction():
        deleted = await conn.execute(
            "DELETE FROM chunks WHERE ticker = %s AND form = %s AND filed = %s",
            (filing.ticker, filing.form, filing.filed),
        )
        async with conn.cursor() as cur:
            await cur.executemany(INSERT_CHUNK, rows)
    return deleted.rowcount, len(rows)


def vector_literal(vector: list[float]) -> str:
    """pgvector's text format: '[0.123456,-0.5,...]'."""
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


async def inventory(conn: psycopg.AsyncConnection[Any]) -> list[tuple[Any, ...]]:
    """One row per stored filing: ticker, form, filed, model, chunks, words."""
    cur = await conn.execute(
        """
        SELECT ticker, form, filed, model, count(*) AS chunks, sum(words) AS words
        FROM chunks
        GROUP BY ticker, form, filed, model
        ORDER BY ticker, form, filed DESC
        """
    )
    return await cur.fetchall()


async def table_size(conn: psycopg.AsyncConnection[Any]) -> str:
    cur = await conn.execute("SELECT pg_size_pretty(pg_total_relation_size('chunks'))")
    row = await cur.fetchone()
    return str(row[0]) if row else "0 bytes"
