"""Request and response models for the public API (versioned under ``/v1``)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from sentinel.config import ReasoningEffort, Tier


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Continue this conversation; omit to start one (the response returns its id)",
    )
    tier: Tier | None = Field(default=None, description="Override the model tier (if allowed)")
    reasoning_effort: ReasoningEffort | None = Field(
        default=None, description="Override the tier's reasoning effort (if allowed)"
    )


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class AskResponse(BaseModel):
    answer: str
    model: str
    tier: Tier
    reasoning_effort: ReasoningEffort | None
    usage: Usage
    tools_used: list[str] = Field(default_factory=list, description="Tools called, in order")
    latency_ms: float
    session_id: str = Field(description="Pass it back to continue this conversation")
    guardrails: list[str] = Field(
        default_factory=list, description='Checks that fired: "pii:EMAIL" (masked), "advice"'
    )
    pending_approval: dict[str, Any] | None = Field(
        default=None,
        description="Set when the agent is waiting for your OK; answer with POST /v1/ask/resume",
    )
    trace_id: str | None = None


class Health(BaseModel):
    status: str
    version: str


class Readiness(BaseModel):
    status: str
    checks: dict[str, str]


class ProfileResponse(BaseModel):
    watchlist: list[str] = Field(description="Tickers you asked Sentinel to follow")
    preferences: list[str] = Field(description="Standing preferences you asked it to remember")


class Finding(BaseModel):
    ticker: str | None = Field(description="The company a subagent researched, if one")
    question: str = Field(description="The subtask the supervisor gave it")
    answer: str
    tools: list[str] = Field(description="Tools the subagent called")


class ResearchResponse(BaseModel):
    report: str = Field(description="The supervisor's answer, written from the findings")
    findings: list[Finding]
    usage: Usage
    latency_ms: float
    guardrails: list[str] = Field(default_factory=list)
    trace_id: str | None = None


# --- autonomous mode (jobs.py) -------------------------------------------------------------------


class JobRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class JobResponse(BaseModel):
    id: str
    status: str


class Report(BaseModel):
    id: str
    kind: str = Field(description='"research" (you asked) or "brief" (scheduled or triggered)')
    question: str
    status: str = Field(description="queued, running, done or failed")
    report: str | None = None
    error: str | None = None
    trace_id: str | None = None
    created_at: datetime
    finished_at: datetime | None = None


class ScheduleRequest(BaseModel):
    every_hours: int = Field(ge=1, le=24 * 7, description="How often to brief your watchlist")


class Schedule(BaseModel):
    id: str
    every_hours: int
    next_run_at: datetime


class TriggerRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)


class TriggerResponse(BaseModel):
    ticker: str
    enqueued: int = Field(description="Briefs queued: one per user following the ticker")


class ResumeRequest(BaseModel):
    session_id: str = Field(max_length=128, description="The session that's waiting")
    approved: bool = Field(description="Your decision on the pending action")
