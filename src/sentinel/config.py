"""Application settings, loaded from environment variables (prefix ``SENTINEL_``) and ``.env``.

Models are configured per *tier*:

- ``fast``   the cheap model used by default for every step
- ``strong`` the more capable model, used only where evaluations show ``fast`` falls short

Each tier has its own model id (``<provider>:<model>``, as accepted by LangChain's
``init_chat_model``) and its own reasoning effort. Switching provider or effort is a config
change, never a code change.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
"""Every effort level any supported provider accepts. Which ones a given model supports is
checked against its LangChain model profile when the model is built (see ``models.py``)."""

# Provider prefix -> environment variable holding its API key ("" = no key needed).
PROVIDER_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "azure_openai": "AZURE_OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "ollama": "",
    "fake": "",
}


class Tier(StrEnum):
    FAST = "fast"
    STRONG = "strong"


class Settings(BaseSettings):
    """All runtime configuration. Secrets (API keys) are read by the provider SDKs directly
    from their standard environment variables and never stored here."""

    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # "prod" turns on the production checks below and JSON logs.
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # Models, one block per tier.
    fast_model: str = "openai:gpt-6-luna"
    fast_reasoning_effort: ReasoningEffort | None = "low"
    strong_model: str = "openai:gpt-6.1-sol"
    strong_reasoning_effort: ReasoningEffort | None = "medium"

    # RAG: the model that turns text into vectors (<provider>:<model>, as for chat models).
    # Chunks and questions must be embedded with the same model to be comparable.
    embedding_model: str = "openai:text-embedding-3-small"

    model_timeout_s: float = Field(default=60.0, gt=0)
    model_max_retries: int = Field(default=2, ge=0, le=10)

    # Hard cap on graph supersteps per run. LangGraph 1.x defaults to 10,007, which is no cap.
    recursion_limit: int = Field(default=25, ge=1, le=500)

    # Agent loop: at most this many rounds of tool calls per question, then it must answer.
    max_tool_rounds: int = Field(default=6, ge=1, le=20)
    # Tokens of earlier conversation turns the model sees (the current turn is always whole).
    # About two filings questions, or many short ones; the saved history isn't trimmed.
    history_token_budget: int = Field(default=8000, ge=0)

    # Companies followed closely: named in the agent's prompt, and (Phase 3) the ones whose
    # filings are indexed for search. Any other SEC-registered ticker still works with the tools.
    # Comma-separated in the environment: SENTINEL_COVERAGE=NVDA,AMD
    coverage: Annotated[list[str], NoDecode] = [
        "META",
        "GOOGL",
        "NVDA",
        "TSLA",
        "SPCX",
        "MU",
        "AMD",
        "AMAT",
    ]

    # Data sources. SEC EDGAR requires a User-Agent naming you and a contact email
    # ("Sentinel research you@example.com"); requests without one are blocked.
    sec_user_agent: str | None = None
    data_timeout_s: float = Field(default=15.0, gt=0)
    # Where pipeline steps write their output (filings, chunks), so you can open it.
    data_dir: Path = Path(".data")

    database_url: str = "postgresql://sentinel:sentinel@localhost:5433/sentinel"

    tracing_enabled: bool = True
    # Where *you* open Langfuse. Inside Docker the SDK talks to http://langfuse-web:3000, so
    # printed trace links are rewritten to this address.
    langfuse_ui_url: str | None = None
    # The job queue (autonomous mode, jobs.py).
    redis_url: str = "redis://localhost:6379/0"
    # Shared secret for event triggers (POST /v1/triggers/...); unset = triggers disabled.
    webhook_secret: str | None = None
    # Requests per user per minute (0 = no limit), counted in Redis (ratelimit.py).
    rate_limit_per_minute: int = Field(default=30, ge=0)
    # "heuristic": hard-looking questions go to the strong tier (routing.py); "off": fast tier.
    routing: Literal["off", "heuristic"] = "off"
    # MCP servers whose tools the agent gets, as JSON: name -> connection (mcp.py).
    mcp_servers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # API key -> user id, as JSON: {"sk-...": "pawan"}. Empty: authentication off (auth.py).
    api_keys: dict[str, str] = Field(default_factory=dict)
    # Lets API callers pick the tier / reasoning effort per request (handy while tuning).
    allow_request_overrides: bool = True
    # Share of /v1/ask answers the grounding judges score after the response (0 = off; it costs
    # two judge calls per judged answer). The free checks run on every traced request.
    online_eval_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("fast_reasoning_effort", "strong_reasoning_effort", mode="before")
    @classmethod
    def _blank_effort_means_model_default(cls, value: object) -> object:
        return None if value in ("", None) else value

    @field_validator("coverage", mode="before")
    @classmethod
    def _split_coverage(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.split(",")
        if isinstance(value, list):
            tickers = [str(t).strip().upper() for t in value if str(t).strip()]
            return list(dict.fromkeys(tickers))  # drop duplicates, keep order
        return value

    @field_validator("sec_user_agent", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("log_level")
    @classmethod
    def _known_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in logging.getLevelNamesMapping():
            raise ValueError("log_level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL")
        return level

    @field_validator("fast_model", "strong_model", "embedding_model")
    @classmethod
    def _model_has_provider_prefix(cls, value: str) -> str:
        provider, sep, name = value.partition(":")
        if not sep or not provider or not name:
            raise ValueError("model must look like '<provider>:<model>', e.g. 'openai:gpt-6-luna'")
        return value

    @model_validator(mode="after")
    def _tool_rounds_fit_the_step_limit(self) -> Settings:
        # Each tool round is two graph steps (model, tools), plus the final answer.
        needed = 2 * self.max_tool_rounds + 1
        if self.recursion_limit < needed:
            raise ValueError(
                f"SENTINEL_RECURSION_LIMIT ({self.recursion_limit}) is too low for "
                f"SENTINEL_MAX_TOOL_ROUNDS ({self.max_tool_rounds}); it needs at least {needed}"
            )
        return self

    @model_validator(mode="after")
    def _production_is_safe(self) -> Settings:
        """In prod, refuse settings that are fine for development but unsafe in production.
        Every problem is listed at once, so one restart fixes them all."""
        if self.env != "prod":
            return self
        problems = [
            f"SENTINEL_{tier.upper()}_MODEL is the fake test model ({self.model_for(tier)})"
            for tier in Tier
            if self.model_for(tier).startswith("fake:")
        ]
        if self.embedding_model.startswith("fake:"):
            problems.append(
                f"SENTINEL_EMBEDDING_MODEL is the fake test model ({self.embedding_model})"
            )
        if not self.tracing_enabled:
            problems.append("SENTINEL_TRACING_ENABLED must be true")
        if self.allow_request_overrides:
            problems.append("SENTINEL_ALLOW_REQUEST_OVERRIDES must be false")
        if problems:
            raise ValueError("unsafe settings for SENTINEL_ENV=prod: " + "; ".join(problems))
        return self

    def model_for(self, tier: Tier) -> str:
        return self.fast_model if tier is Tier.FAST else self.strong_model

    def effort_for(self, tier: Tier) -> ReasoningEffort | None:
        return self.fast_reasoning_effort if tier is Tier.FAST else self.strong_reasoning_effort

    def providers(self) -> set[str]:
        """Providers whose API keys are needed: both chat tiers and the embedding model."""
        models = [self.fast_model, self.strong_model, self.embedding_model]
        return {model.split(":", 1)[0] for model in models}


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings. Tests call ``get_settings.cache_clear()`` after changing env."""
    return Settings()
