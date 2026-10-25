"""Database access. Phase 1 only needs a readiness check; later phases add the LangGraph
checkpointer, the long-term memory store and pgvector."""

from __future__ import annotations

import psycopg


async def check_database(url: str, timeout_s: float = 2.0) -> None:
    """Raise if Postgres is unreachable. Used by ``/health/ready``."""
    async with await psycopg.AsyncConnection.connect(url, connect_timeout=int(timeout_s)) as conn:
        await conn.execute("SELECT 1")
