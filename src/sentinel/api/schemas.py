"""Request and response models for the public API (versioned under ``/v1``)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sentinel.config import ReasoningEffort, Tier


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128, description="Groups traces")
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
    trace_id: str | None = None


class Health(BaseModel):
    status: str
    version: str


class Readiness(BaseModel):
    status: str
    checks: dict[str, str]
