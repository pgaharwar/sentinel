"""Tracing with Langfuse (SDK 5) and logging.

Tracing is on when ``SENTINEL_TRACING_ENABLED`` is true and ``LANGFUSE_PUBLIC_KEY`` /
``LANGFUSE_SECRET_KEY`` are set (plus ``LANGFUSE_BASE_URL`` for a self-hosted server). Without
them the app runs normally, untraced.

Each graph run gets its own ``CallbackHandler``; user, session and tags travel in the run's
metadata (``langfuse_user_id`` / ``langfuse_session_id`` / ``langfuse_tags``), which the handler
turns into trace attributes.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import RunnableConfig

from sentinel.config import Settings

log = logging.getLogger("sentinel")


class JsonFormatter(logging.Formatter):
    """One JSON object per line, which log collectors (Loki, CloudWatch, Datadog) parse."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str, *, json_logs: bool = False) -> None:
    """Plain text for development, JSON lines in production."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logging.basicConfig(level=level.upper(), handlers=[handler])
    if json_logs:
        # uvicorn installs its own text handlers before the app starts. Send its server and
        # access logs through the root handler instead, so every line is JSON.
        for name in ("uvicorn", "uvicorn.access"):
            uv_log = logging.getLogger(name)
            uv_log.handlers.clear()
            uv_log.propagate = True


def tracing_configured(settings: Settings) -> bool:
    return bool(
        settings.tracing_enabled
        and os.environ.get("LANGFUSE_PUBLIC_KEY")
        and os.environ.get("LANGFUSE_SECRET_KEY")
    )


def new_trace_handler(settings: Settings) -> Any | None:
    """A fresh Langfuse callback handler for one run, or None when tracing is off."""
    if not tracing_configured(settings):
        return None
    # Langfuse reads this once, when its client is first created (by the first handler), and
    # stamps it on every trace so dev, test and prod can be filtered apart. An explicit
    # LANGFUSE_TRACING_ENVIRONMENT still wins.
    os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", settings.env)
    from langfuse.langchain import CallbackHandler  # imported lazily: optional at runtime

    return CallbackHandler()


# GAP G15: traces only; no online eval scores, metrics or alerts yet (docs/GAPS.md).
def run_config(
    settings: Settings,
    *,
    run_name: str,
    user_id: str,
    session_id: str | None = None,
    thread_id: str | None = None,
    request_id: str | None = None,
    tags: list[str] | None = None,
    handler: Any | None = None,
    usage: UsageMetadataCallbackHandler | None = None,
) -> RunnableConfig:
    """The RunnableConfig every graph run uses: recursion cap, callbacks and trace metadata.

    `handler` sends the trace to Langfuse; `usage` counts the tokens of every model call in the
    run. Callbacks reach model calls made *inside* tools too (the reranker in search_filings),
    because LangChain passes the run's config down to everything the run calls. `thread_id`
    names the conversation for the checkpointer (memory.py)."""
    all_tags = ["sentinel", settings.env, *(tags or [])]
    metadata: dict[str, Any] = {
        "langfuse_user_id": user_id,
        "langfuse_tags": all_tags,
    }
    # Only values that exist: Langfuse warns about every None it is asked to propagate, and
    # runs outside the API (CLI, evals) have no request id.
    if request_id:
        metadata["request_id"] = request_id
    if session_id:
        metadata["langfuse_session_id"] = session_id
    config: RunnableConfig = {
        "run_name": run_name,
        "recursion_limit": settings.recursion_limit,
        "tags": all_tags,
        "metadata": metadata,
    }
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}
    callbacks = [c for c in (handler, usage) if c is not None]
    if callbacks:
        config["callbacks"] = callbacks
    return config


def total_usage(usage: UsageMetadataCallbackHandler) -> dict[str, int]:
    """Tokens of every model call the counter saw, summed over all models."""
    total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for per_model in usage.usage_metadata.values():
        total["input_tokens"] += per_model["input_tokens"]
        total["output_tokens"] += per_model["output_tokens"]
        total["total_tokens"] += per_model["total_tokens"]
    return total


def trace_id_of(handler: Any | None) -> str | None:
    trace_id = getattr(handler, "last_trace_id", None) if handler is not None else None
    return str(trace_id) if trace_id else None


def trace_url(settings: Settings, trace_id: str | None) -> str | None:
    """A browser link to a trace, rewritten to ``langfuse_ui_url`` when that is set."""
    if not trace_id:
        return None
    try:
        from langfuse import get_client

        url = get_client().get_trace_url(trace_id=trace_id)
    except Exception:  # tracing must never break a request
        log.debug("could not build trace url", exc_info=True)
        return None
    if not url:
        return None
    url = str(url)
    base = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
    if settings.langfuse_ui_url and base and url.startswith(base.rstrip("/")):
        url = settings.langfuse_ui_url.rstrip("/") + url[len(base.rstrip("/")) :]
    return url


def flush_traces(settings: Settings) -> None:
    """Send buffered spans. Called on shutdown and at the end of CLI runs."""
    if not tracing_configured(settings):
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        log.warning("failed to flush Langfuse traces", exc_info=True)
