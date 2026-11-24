"""Memory in Postgres: a checkpointer for conversations, a store for the long-term profile.

LangGraph can save the graph's state after every step (a **checkpoint**) under a **thread id**.
The next run on the same thread starts from the saved state, so the agent sees the earlier
questions, answers and tool results, and only the new question is sent in. That's
short-term memory: one conversation. (Long-term memory, facts kept across conversations, is a
separate store, opened here too and used by `profile.py`.)

- **Thread id = user + session.** `/v1/ask` takes a `session_id`, or makes one and returns it,
  so the caller passes it back to continue. The user id is part of the thread id, so one user
  can't load another's conversation by guessing a session id (until authentication, the user
  id is only a header: gap G6).
- **Saved in Postgres** (`langgraph-checkpoint-postgres`, tables created by `setup()` at
  startup), the database we already run, so a restart or a second app process sees the same
  conversations. A checkpoint after every step also means a run that crashed halfway can be
  inspected, or resumed.
- **Optional at runtime.** If the database is unreachable at startup, the app runs without
  memory (each question stands alone) and logs a warning, instead of refusing to start.

Alternatives: `InMemorySaver` (tests and notebooks: lost on restart, one process only);
SQLite or Redis savers; keeping history in the client and sending it with every request
(stateless server, but the client carries and can edit the history).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from sentinel.config import Settings
from sentinel.db import check_database
from sentinel.observability import log


def new_session_id() -> str:
    return uuid.uuid4().hex[:16]


def thread_id(user_id: str, session_id: str) -> str:
    """The checkpointer's key for one conversation: the user's own, never shared."""
    return f"{user_id}:{session_id}"


@dataclass
class Memory:
    """Both are None when the database was unreachable at startup."""

    checkpointer: AsyncPostgresSaver | None = None  # conversations (short-term)
    store: AsyncPostgresStore | None = None  # the profile (long-term)


# GAP G21: checkpoints are kept forever; no retention job or per-user delete yet.
@asynccontextmanager
async def open_memory(settings: Settings) -> AsyncIterator[Memory]:
    """A checkpointer and a store on one connection pool, for the app's lifetime."""
    try:
        await check_database(settings.database_url)  # fails fast, unlike a pool that retries
    except Exception as exc:
        log.warning("memory off: database unreachable (%s)", type(exc).__name__)
        yield Memory()
        return
    # A pool, not one connection: requests run concurrently, and each checkpoint write needs a
    # connection. These connection settings are the ones the checkpointer requires.
    pool: AsyncConnectionPool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )
    await pool.open()
    try:
        saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]  # pool rows are dicts
        store = AsyncPostgresStore(pool)  # type: ignore[arg-type]
        await saver.setup()  # creates or migrates the checkpoint tables; safe to repeat
        await store.setup()  # the same for the store's tables
        yield Memory(saver, store)
    finally:
        await pool.close()
