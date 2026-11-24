"""Autonomous mode: the queue, the worker's job run, schedules, triggers and their routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

from sentinel import jobs
from sentinel.api.app import create_app
from sentinel.config import Settings, get_settings
from sentinel.jobs import Job
from test_rag_store import database_url, needs_db


def test_a_brief_names_every_ticker() -> None:
    question = jobs.brief_question(["NVDA", "AMD"])
    assert "NVDA, AMD" in question and "Cite the sources" in question


async def test_jobs_come_off_the_queue_in_order() -> None:
    redis = FakeAsyncRedis()
    for n in (1, 2):
        await redis.lpush(
            jobs.QUEUE,
            json.dumps({"user_id": "u", "kind": "research", "question": f"q{n}", "id": f"j{n}"}),
        )
    assert [(await jobs.next_job(redis, timeout_s=1)).id for _ in range(2)] == ["j1", "j2"]  # type: ignore[union-attr]
    assert await jobs.next_job(redis, timeout_s=1) is None  # nothing left: None after the wait


async def test_no_redis_means_no_queue(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings(_env_file=None, redis_url="redis://127.0.0.1:1/0")  # type: ignore[call-arg]
    assert await jobs.open_queue(settings) is None
    assert "job queue off" in caplog.text


def test_routes_say_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        assert client.post("/v1/jobs", json={"question": "q"}).status_code == 503  # no database
        assert client.post("/v1/triggers/filing", json={"ticker": "NVDA"}).status_code == 404
    monkeypatch.setenv("SENTINEL_WEBHOOK_SECRET", "s3cret")
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        bad = client.post(
            "/v1/triggers/filing", json={"ticker": "NVDA"}, headers={"x-webhook-secret": "nope"}
        )
        assert bad.status_code == 401  # checked before any database work


# --- with Postgres -------------------------------------------------------------------------------


class FakeResearch:
    """Stands in for the research graph: records the question, returns a report."""

    def __init__(self, report: str = "the brief") -> None:
        self.report = report
        self.questions: list[str] = []

    async def ainvoke(self, state: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.questions.append(state["question"])
        if self.report == "boom":
            raise RuntimeError("model down")
        return {"report": self.report}


@pytest.fixture
async def db() -> Any:
    settings = Settings(_env_file=None, database_url=database_url())  # type: ignore[call-arg]
    conn = await jobs.connect(settings)
    await jobs.create_schema(conn)
    await conn.execute("DELETE FROM reports WHERE user_id LIKE 'test-%'")
    await conn.execute("DELETE FROM schedules WHERE user_id LIKE 'test-%'")
    yield settings, conn
    await conn.close()


async def report_row(conn: Any, job_id: str) -> dict[str, Any]:
    return await (await conn.execute("SELECT * FROM reports WHERE id = %s", (job_id,))).fetchone()  # type: ignore[no-any-return]


@needs_db
async def test_a_job_is_queued_run_and_reported(db: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    settings, conn = db
    research = FakeResearch("You should buy NVDA.")
    monkeypatch.setattr(jobs, "build_research_graph", lambda: research)
    redis = FakeAsyncRedis()

    job = await jobs.enqueue(redis, conn, Job("test-pawan", "research", "NVDA risks?"))
    assert (await report_row(conn, job.id))["status"] == "queued"

    taken = await jobs.next_job(redis, timeout_s=1)
    assert taken is not None and taken.id == job.id
    await jobs.run_job(taken, conn, settings)
    row = await report_row(conn, job.id)
    assert row["status"] == "done" and row["finished_at"] is not None
    assert row["report"].startswith("You should buy NVDA.") and "not personalised" in row["report"]


@needs_db
async def test_a_failed_job_keeps_its_error(db: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    settings, conn = db
    monkeypatch.setattr(jobs, "build_research_graph", lambda: FakeResearch("boom"))
    job = await jobs.enqueue(FakeAsyncRedis(), conn, Job("test-pawan", "research", "q"))
    await jobs.run_job(job, conn, settings)
    row = await report_row(conn, job.id)
    assert row["status"] == "failed" and row["error"] == "RuntimeError: model down"


@needs_db
async def test_due_schedules_brief_the_watchlist_once(db: Any) -> None:
    _, conn = db
    store = InMemoryStore()
    await store.aput(
        ("profile", "test-pawan"), "profile", {"watchlist": ["NVDA"], "preferences": []}
    )
    await jobs.add_schedule(conn, "test-pawan", every_hours=24)
    await jobs.add_schedule(conn, "test-empty", every_hours=24)  # no watchlist: nothing to brief
    redis = FakeAsyncRedis()

    now = datetime.now(UTC) + timedelta(seconds=1)
    queued = await jobs.enqueue_due_briefs(redis, conn, store, now)
    assert [(j.user_id, j.kind) for j in queued] == [("test-pawan", "brief")]
    assert "NVDA" in queued[0].question
    # Claimed and moved a day ahead: the next tick enqueues nothing.
    assert await jobs.enqueue_due_briefs(redis, conn, store, now) == []
    assert await redis.llen(jobs.QUEUE) == 1


@needs_db
async def test_a_trigger_briefs_everyone_following_the_ticker(db: Any) -> None:
    _, conn = db
    store = InMemoryStore()
    for user, watchlist in [("test-a", ["NVDA", "AMD"]), ("test-b", ["MU"]), ("test-c", ["NVDA"])]:
        await store.aput(("profile", user), "profile", {"watchlist": watchlist, "preferences": []})
    queued = await jobs.enqueue_trigger_briefs(FakeAsyncRedis(), conn, store, "nvda")
    assert sorted(j.user_id for j in queued) == ["test-a", "test-c"]


@needs_db
async def test_the_routes_queue_list_and_schedule(db: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    me = {"x-user-id": "test-route"}
    with TestClient(create_app()) as client:
        client.app.state.redis = FakeAsyncRedis()  # type: ignore[attr-defined]
        submitted = client.post("/v1/jobs", json={"question": "mail me at a@b.co"}, headers=me)
        assert submitted.status_code == 202
        reports = client.get("/v1/reports", headers=me).json()
        assert reports[0]["id"] == submitted.json()["id"] and reports[0]["status"] == "queued"
        assert reports[0]["question"] == "mail me at [EMAIL]"  # PII masked before it's stored
        assert client.get(f"/v1/reports/{reports[0]['id']}").status_code == 404  # not yours

        schedule = client.post("/v1/schedules", json={"every_hours": 24}, headers=me).json()
        assert [s["id"] for s in client.get("/v1/schedules", headers=me).json()] == [schedule["id"]]
        assert client.delete(f"/v1/schedules/{schedule['id']}", headers=me).status_code == 204
        assert client.get("/v1/schedules", headers=me).json() == []
