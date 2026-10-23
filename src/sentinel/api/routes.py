"""API routes: health checks and ``/v1/ask`` (JSON and Server-Sent Events)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage

from sentinel import __version__
from sentinel.api.schemas import AskRequest, AskResponse, Health, Readiness, Usage
from sentinel.config import Settings, Tier, get_settings
from sentinel.db import check_database
from sentinel.graphs.state import RunContext
from sentinel.models import ModelConfigError, missing_provider_keys, spec_for
from sentinel.observability import new_trace_handler, run_config, trace_id_of, tracing_configured

log = logging.getLogger("sentinel.api")
router = APIRouter()
SettingsDep = Annotated[Settings, Depends(get_settings)]


def _run_context(body: AskRequest, request: Request, settings: Settings) -> RunContext:
    if (body.tier or body.reasoning_effort) and not settings.allow_request_overrides:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "per-request model overrides are disabled")
    # Phase 6 replaces this header with real authentication.
    user_id = request.headers.get("x-user-id", "anonymous")[:128]
    return RunContext(
        user_id=user_id, tier=body.tier or Tier.FAST, reasoning_effort=body.reasoning_effort
    )


@router.get("/health", response_model=Health, tags=["health"])
async def health() -> Health:
    """Liveness: the process is up. No external calls."""
    return Health(status="ok", version=__version__)


@router.get("/health/ready", response_model=Readiness, tags=["health"])
async def ready(response: Response, settings: SettingsDep) -> Readiness:
    """Readiness: dependencies reachable and configuration complete."""
    checks: dict[str, str] = {}
    try:
        await check_database(settings.database_url)
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    missing = missing_provider_keys(settings)
    checks["model_keys"] = "ok" if not missing else f"missing: {', '.join(missing)}"
    checks["tracing"] = "on" if tracing_configured(settings) else "off"
    ok = checks["database"] == "ok" and not missing
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Readiness(status="ok" if ok else "degraded", checks=checks)


@router.post("/v1/ask", response_model=AskResponse, tags=["ask"])
async def ask(body: AskRequest, request: Request, settings: SettingsDep) -> AskResponse:
    """Ask a question and get the whole answer at once."""
    ctx = _run_context(body, request, settings)
    spec = spec_for(ctx.tier, settings, reasoning_effort=ctx.reasoning_effort)
    handler = new_trace_handler(settings)
    config = run_config(
        settings,
        run_name="ask",
        user_id=ctx.user_id,
        session_id=body.session_id,
        request_id=getattr(request.state, "request_id", None),
        tags=[ctx.tier.value],
        handler=handler,
    )
    started = time.perf_counter()
    try:
        result = await request.app.state.ask_graph.ainvoke(
            {"messages": [HumanMessage(body.question)]}, config=config, context=ctx
        )
    except ModelConfigError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        log.exception("ask failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the model call failed") from exc

    reply = result["messages"][-1]
    usage: dict[str, Any] = dict(getattr(reply, "usage_metadata", None) or {})
    return AskResponse(
        answer=reply.text,
        model=spec.model,
        tier=ctx.tier,
        reasoning_effort=spec.reasoning_effort,
        usage=Usage(
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        ),
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
        trace_id=trace_id_of(handler),
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/v1/ask/stream", tags=["ask"])
async def ask_stream(
    body: AskRequest, request: Request, settings: SettingsDep
) -> StreamingResponse:
    """Ask a question and stream the answer as Server-Sent Events.

    Events: ``token`` ({"text"}) repeatedly, then ``done`` ({"model", "tier", "trace_id", ...})
    or ``error`` ({"message"}).
    """
    ctx = _run_context(body, request, settings)
    spec = spec_for(ctx.tier, settings, reasoning_effort=ctx.reasoning_effort)
    handler = new_trace_handler(settings)
    config = run_config(
        settings,
        run_name="ask_stream",
        user_id=ctx.user_id,
        session_id=body.session_id,
        request_id=getattr(request.state, "request_id", None),
        tags=[ctx.tier.value, "stream"],
        handler=handler,
    )
    graph = request.app.state.ask_graph

    async def events() -> AsyncIterator[str]:
        started = time.perf_counter()
        try:
            async for chunk, meta in graph.astream(
                {"messages": [HumanMessage(body.question)]},
                config=config,
                context=ctx,
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk) and meta.get("langgraph_node") == "respond":
                    text = chunk.text
                    if text:
                        yield _sse("token", {"text": text})
        except ModelConfigError as exc:
            yield _sse("error", {"message": str(exc)})
            return
        except Exception:
            log.exception("ask_stream failed")
            yield _sse("error", {"message": "the model call failed"})
            return
        yield _sse(
            "done",
            {
                "model": spec.model,
                "tier": ctx.tier.value,
                "reasoning_effort": spec.reasoning_effort,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "trace_id": trace_id_of(handler),
            },
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
