"""Routes for autonomous mode: background jobs, reports, schedules and event triggers (jobs.py)."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from redis.asyncio import Redis

from sentinel import jobs
from sentinel.api.routes import enforce_rate_limit
from sentinel.api.schemas import (
    JobRequest,
    JobResponse,
    Report,
    Schedule,
    ScheduleRequest,
    TriggerRequest,
    TriggerResponse,
)
from sentinel.auth import authenticate
from sentinel.config import Settings, get_settings
from sentinel.guardrails import mask_pii

router = APIRouter(tags=["autonomous"])
SettingsDep = Annotated[Settings, Depends(get_settings)]


def current_user(request: Request, settings: SettingsDep) -> str:
    return authenticate(request, settings)


UserDep = Annotated[str, Depends(current_user)]


async def database(settings: SettingsDep) -> AsyncIterator[psycopg.AsyncConnection[Any]]:
    try:
        conn = await jobs.connect(settings)
    except psycopg.OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "the database is down") from exc
    try:
        yield conn
    finally:
        await conn.close()


DbDep = Annotated[psycopg.AsyncConnection[Any], Depends(database)]


def queue(request: Request) -> Redis:
    redis: Redis | None = request.app.state.redis
    if redis is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "the job queue isn't available")
    return redis


QueueDep = Annotated[Redis, Depends(queue)]


@router.post("/v1/jobs", response_model=JobResponse, status_code=202)
async def submit_job(
    body: JobRequest,
    request: Request,
    settings: SettingsDep,
    user: UserDep,
    conn: DbDep,
    redis: QueueDep,
) -> JobResponse:
    """Research a question in the background; the report appears under /v1/reports."""
    await enforce_rate_limit(request, settings, user)
    question, _ = mask_pii(body.question)
    job = await jobs.enqueue(redis, conn, jobs.Job(user, "research", question))
    return JobResponse(id=job.id, status="queued")


@router.get("/v1/reports", response_model=list[Report])
async def list_reports(user: UserDep, conn: DbDep) -> list[Report]:
    """Your latest 20 reports, newest first."""
    cursor = await conn.execute(
        "SELECT * FROM reports WHERE user_id = %s ORDER BY created_at DESC LIMIT 20", (user,)
    )
    return [Report(**row) for row in await cursor.fetchall()]


@router.get("/v1/reports/{report_id}", response_model=Report)
async def get_report(report_id: str, user: UserDep, conn: DbDep) -> Report:
    cursor = await conn.execute(
        "SELECT * FROM reports WHERE id = %s AND user_id = %s", (report_id, user)
    )
    row = await cursor.fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such report")
    return Report(**row)


@router.post("/v1/schedules", response_model=Schedule, status_code=201)
async def create_schedule(body: ScheduleRequest, user: UserDep, conn: DbDep) -> Schedule:
    """A brief of your watchlist every `every_hours` hours, the first at the next minute."""
    return Schedule(**await jobs.add_schedule(conn, user, body.every_hours))


@router.get("/v1/schedules", response_model=list[Schedule])
async def list_schedules(user: UserDep, conn: DbDep) -> list[Schedule]:
    cursor = await conn.execute(
        "SELECT id, user_id, every_hours, next_run_at FROM schedules WHERE user_id = %s", (user,)
    )
    return [Schedule(**row) for row in await cursor.fetchall()]


@router.delete("/v1/schedules/{schedule_id}", status_code=204)
async def delete_schedule(schedule_id: str, user: UserDep, conn: DbDep) -> None:
    await conn.execute("DELETE FROM schedules WHERE id = %s AND user_id = %s", (schedule_id, user))


def check_webhook(
    settings: SettingsDep, x_webhook_secret: Annotated[str | None, Header()] = None
) -> None:
    """Triggers are called by other systems, not users: a shared secret instead of an API key."""
    secret = settings.webhook_secret
    if not secret:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "triggers are disabled")
    if not x_webhook_secret or not hmac.compare_digest(x_webhook_secret, secret):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "bad webhook secret")


@router.post("/v1/triggers/filing", response_model=TriggerResponse)
async def filing_trigger(
    body: TriggerRequest,
    request: Request,
    _: Annotated[None, Depends(check_webhook)],  # first: no database work for a bad secret
    conn: DbDep,
    redis: QueueDep,
) -> TriggerResponse:
    """An event from outside ("NVDA filed"): a brief for everyone who follows the ticker."""
    store = request.app.state.store
    if store is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "profiles aren't available")
    enqueued = await jobs.enqueue_trigger_briefs(redis, conn, store, body.ticker)
    return TriggerResponse(ticker=body.ticker.upper(), enqueued=len(enqueued))
