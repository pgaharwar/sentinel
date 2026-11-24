"""Autonomous mode: research that runs without anyone waiting for it.

    API (POST /v1/jobs) ─┐
    scheduler (worker) ──┼─LPUSH─▶ Redis list "sentinel:jobs" ─BRPOP─▶ worker ─▶ research graph
    trigger (webhook) ───┘                                                 │
                                                                           ▼
                                                        Postgres "reports" (queued → done/failed)

- **Jobs** are small JSON messages on a Redis list. Producers push (`LPUSH`), the worker blocks
  until one arrives (`BRPOP`). A list is the simplest queue Redis has; it shows the mechanism
  that libraries (arq, RQ, Celery) wrap.
- **The worker** (`sentinel worker`, its own container) runs each job through the research
  graph (`graphs/research.py`) and stores the report. The API only enqueues, so a long research
  run never ties up a request.
- **Schedules** live in Postgres. The worker checks for due ones once a minute, enqueues a brief
  of the user's watchlist (from the profile) and moves the schedule to its next run.
- **Triggers**: an external event (a webhook: "NVDA filed a 10-Q") enqueues a brief for every
  user whose watchlist holds that ticker.
- **Reports** are rows the user can list: queued, then done (with the report) or failed (with
  the error).

Alternatives: arq / RQ / Celery / Dramatiq (retries, results, priorities built in); Redis
Streams (consumer groups, acknowledgements: a crashed worker's job isn't lost); a cloud queue
(SQS, Pub/Sub); Postgres itself as the queue (`SELECT ... FOR UPDATE SKIP LOCKED`); a workflow
engine (Temporal) for long, multi-step jobs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from psycopg.rows import dict_row
from redis.asyncio import Redis

from sentinel.config import Settings
from sentinel.graphs.research import build_research_graph
from sentinel.graphs.state import RunContext
from sentinel.guardrails import check_answer
from sentinel.observability import new_trace_handler, run_config, trace_id_of

log = logging.getLogger("sentinel.jobs")

QUEUE = "sentinel:jobs"
SCHEDULER_INTERVAL_S = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          text PRIMARY KEY,
    user_id     text NOT NULL,
    kind        text NOT NULL,             -- research | brief
    question    text NOT NULL,
    status      text NOT NULL,             -- queued | running | done | failed
    report      text,
    error       text,
    trace_id    text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);
CREATE INDEX IF NOT EXISTS reports_user ON reports (user_id, created_at DESC);
CREATE TABLE IF NOT EXISTS schedules (
    id          text PRIMARY KEY,
    user_id     text NOT NULL,
    every_hours integer NOT NULL CHECK (every_hours >= 1),
    next_run_at timestamptz NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
"""


@dataclass
class Job:
    user_id: str
    kind: str  # "research": a question asked by the user; "brief": the watchlist, unattended
    question: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


def brief_question(watchlist: list[str]) -> str:
    tickers = ", ".join(watchlist)
    return (
        f"Give a short research brief on {tickers}: for each company, the latest price, the "
        "latest reported revenue and net income with their periods, and the main risks its "
        "latest filing describes. Cite the sources."
    )


async def connect(settings: Settings) -> psycopg.AsyncConnection[dict[str, Any]]:
    # GAP G27: a new connection per call; no pool for the jobs tables yet.
    return await psycopg.AsyncConnection.connect(
        settings.database_url, autocommit=True, row_factory=dict_row
    )


async def create_schema(conn: psycopg.AsyncConnection[Any]) -> None:
    await conn.execute(SCHEMA)


async def open_queue(settings: Settings) -> Redis | None:
    """A Redis client for the job queue, or None (with a warning) when Redis is unreachable."""
    redis = Redis.from_url(settings.redis_url, socket_connect_timeout=2)
    try:
        await redis.ping()
    except Exception as exc:
        log.warning("job queue off: Redis unreachable (%s)", type(exc).__name__)
        await redis.aclose()
        return None
    return redis


async def ensure_schema(settings: Settings) -> None:
    """Create the jobs tables if the database is up; the worker does the same at its start."""
    try:
        conn = await connect(settings)
    except psycopg.OperationalError:
        return
    async with conn:
        await create_schema(conn)


# --- the queue -----------------------------------------------------------------------------------


async def enqueue(redis: Redis, conn: psycopg.AsyncConnection[Any], job: Job) -> Job:
    """Record the job as a queued report, then push it for the worker."""
    await conn.execute(
        "INSERT INTO reports (id, user_id, kind, question, status) "
        "VALUES (%s, %s, %s, %s, 'queued')",
        (job.id, job.user_id, job.kind, job.question),
    )
    await redis.lpush(QUEUE, json.dumps(asdict(job)))
    return job


# GAP G28: BRPOP removes the job before it runs; a worker crash mid-job loses it (stays "running").
async def next_job(redis: Redis, timeout_s: int = 5) -> Job | None:
    """Wait up to `timeout_s` for a job; None when none came."""
    item = await redis.brpop([QUEUE], timeout=timeout_s)
    return Job(**json.loads(item[1])) if item else None


async def run_job(job: Job, conn: psycopg.AsyncConnection[Any], settings: Settings) -> None:
    """Research the job's question and store the report (or the error)."""
    await conn.execute("UPDATE reports SET status = 'running' WHERE id = %s", (job.id,))
    handler = new_trace_handler(settings)
    config = run_config(
        settings,
        run_name=f"job_{job.kind}",
        user_id=job.user_id,
        tags=["job", job.kind],
        handler=handler,
    )
    try:
        result = await build_research_graph().ainvoke(
            {"question": job.question}, config=config, context=RunContext(user_id=job.user_id)
        )
        report, _ = check_answer(result["report"])  # the same advice guardrail as the API
        await conn.execute(
            "UPDATE reports SET status = 'done', report = %s, trace_id = %s, finished_at = now() "
            "WHERE id = %s",
            (report, trace_id_of(handler), job.id),
        )
        log.info("job %s done (%s)", job.id, job.kind)
    except Exception as exc:
        log.exception("job %s failed", job.id)
        await conn.execute(
            "UPDATE reports SET status = 'failed', error = %s, finished_at = now() WHERE id = %s",
            (f"{type(exc).__name__}: {exc}"[:500], job.id),
        )


# --- schedules ---------------------------------------------------------------------------------


async def add_schedule(
    conn: psycopg.AsyncConnection[Any], user_id: str, every_hours: int
) -> dict[str, Any]:
    row = {
        "id": uuid.uuid4().hex[:12],
        "user_id": user_id,
        "every_hours": every_hours,
        "next_run_at": datetime.now(UTC),  # the first brief comes at the next scheduler tick
    }
    await conn.execute(
        "INSERT INTO schedules (id, user_id, every_hours, next_run_at) VALUES "
        "(%(id)s, %(user_id)s, %(every_hours)s, %(next_run_at)s)",
        row,
    )
    return row


async def claim_due_schedules(
    conn: psycopg.AsyncConnection[dict[str, Any]], now: datetime
) -> list[dict[str, Any]]:
    """Schedules due at `now`, each moved to its next run in the same statement."""
    cursor = await conn.execute(
        "UPDATE schedules SET next_run_at = %s + make_interval(hours => every_hours) "
        "WHERE next_run_at <= %s RETURNING id, user_id, every_hours",
        (now, now),
    )
    return await cursor.fetchall()


async def enqueue_due_briefs(
    redis: Redis, conn: psycopg.AsyncConnection[dict[str, Any]], store: Any, now: datetime
) -> list[Job]:
    """One brief per due schedule, for the user's current watchlist (skipped when it's empty)."""
    from sentinel.profile import load_profile  # profile imports nothing from here; keeps it light

    jobs = []
    for schedule in await claim_due_schedules(conn, now):
        watchlist = (await load_profile(store, schedule["user_id"])).watchlist
        if not watchlist:
            continue
        jobs.append(
            await enqueue(redis, conn, Job(schedule["user_id"], "brief", brief_question(watchlist)))
        )
    return jobs


async def enqueue_trigger_briefs(
    redis: Redis, conn: psycopg.AsyncConnection[Any], store: Any, ticker: str
) -> list[Job]:
    """An event about `ticker` (a new filing): a brief for every user who follows it."""
    ticker = ticker.strip().upper()
    # GAP G30: scans every profile; fine for a few users, not for thousands.
    profiles = await store.asearch(("profile",), limit=10_000)
    jobs = []
    for item in profiles:
        if ticker in item.value.get("watchlist", []):
            user_id = item.namespace[1]
            jobs.append(await enqueue(redis, conn, Job(user_id, "brief", brief_question([ticker]))))
    return jobs


# --- the worker ----------------------------------------------------------------------------------


async def work(settings: Settings, redis: Redis, store: Any, stop: asyncio.Event) -> None:
    """Run jobs as they arrive and enqueue scheduled briefs, until `stop` is set."""
    conn = await connect(settings)
    await create_schema(conn)
    next_tick = datetime.now(UTC)
    log.info("worker started: queue %s", QUEUE)
    try:
        while not stop.is_set():
            now = datetime.now(UTC)
            if now >= next_tick:
                due = await enqueue_due_briefs(redis, conn, store, now)
                if due:
                    log.info("scheduler: %d brief(s) enqueued", len(due))
                next_tick = now + timedelta(seconds=SCHEDULER_INTERVAL_S)
            # GAP G29: one job at a time; a slow research run delays every other job.
            job = await next_job(redis)
            if job:
                await run_job(job, conn, settings)
    finally:
        await conn.close()
