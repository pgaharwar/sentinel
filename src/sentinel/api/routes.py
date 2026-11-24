"""API routes: health checks and ``/v1/ask`` (JSON and Server-Sent Events)."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Annotated, Any

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Command

from sentinel import __version__
from sentinel.api.schemas import (
    AskRequest,
    AskResponse,
    Finding,
    Health,
    ProfileResponse,
    Readiness,
    ResearchResponse,
    ResumeRequest,
    Usage,
)
from sentinel.auth import authenticate
from sentinel.config import ReasoningEffort, Settings, Tier, get_settings
from sentinel.db import check_database
from sentinel.graphs import online_eval
from sentinel.graphs.ask import tools_used
from sentinel.graphs.state import RunContext
from sentinel.guardrails import ADVICE_NOTE, check_answer, mask_pii
from sentinel.memory import new_session_id, thread_id
from sentinel.models import (
    ModelConfigError,
    ModelSpec,
    build_chat_model,
    missing_provider_keys,
    spec_for,
)
from sentinel.observability import (
    new_trace_handler,
    run_config,
    total_usage,
    trace_id_of,
    tracing_configured,
)
from sentinel.profile import delete_profile, load_profile
from sentinel.ratelimit import check_rate
from sentinel.routing import choose_tier

log = logging.getLogger("sentinel.api")
router = APIRouter()
SettingsDep = Annotated[Settings, Depends(get_settings)]


@dataclass
class Run:
    """Everything one /v1/ask call needs, prepared before the response starts."""

    ctx: RunContext
    session_id: str
    spec: ModelSpec
    config: RunnableConfig
    graph_input: Any  # a state update, or a Command(resume=...) for a paused run
    handler: Any = None
    guardrails: list[str] = field(default_factory=list)  # checks that fired, e.g. "pii:EMAIL"
    # Counts the tokens of every model call in the run: the agent's and the reranker's inside
    # search_filings. The last reply's own usage_metadata covers only that one call.
    usage: UsageMetadataCallbackHandler = field(default_factory=UsageMetadataCallbackHandler)
    started: float = field(default_factory=time.perf_counter)

    def latency_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 1)

    def trace_id(self) -> str | None:
        return trace_id_of(self.handler)

    def tokens(self) -> Usage:
        return Usage(**total_usage(self.usage))


async def prepare_run(body: AskRequest, request: Request, settings: SettingsDep) -> Run:
    """Dependency shared by the ask and research routes. It runs *before* any response is sent,
    so a bad request gets a real 4xx status, even on the streaming route."""
    if (body.tier or body.reasoning_effort) and not settings.allow_request_overrides:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "per-request model overrides are disabled")
    # Personal data never reaches the model, traces or memory (guardrails.py).
    question, pii = mask_pii(body.question)
    researching = request.url.path.endswith("/research")
    # The caller's tier wins; otherwise routing may pick one from the question (routing.py).
    tier = body.tier or (choose_tier(question) if settings.routing == "heuristic" else None)
    run = await start_run(
        request,
        settings,
        session_id=body.session_id or new_session_id(),
        graph_input=(
            {"question": question} if researching else {"messages": [HumanMessage(question)]}
        ),
        tier=tier,
        reasoning_effort=body.reasoning_effort,
    )
    run.guardrails = [f"pii:{kind}" for kind in pii]
    return run


async def prepare_resume(body: ResumeRequest, request: Request, settings: SettingsDep) -> Run:
    """A paused conversation continues with the user's decision instead of a new question."""
    return await start_run(
        request,
        settings,
        session_id=body.session_id,
        graph_input=Command(resume={"approved": body.approved}),
    )


async def start_run(
    request: Request,
    settings: Settings,
    *,
    session_id: str,
    graph_input: Any,
    tier: Tier | None = None,
    reasoning_effort: ReasoningEffort | None = None,
) -> Run:
    """Who's asking, which model, and the run's config (tracing, token count, thread)."""
    user_id = authenticate(request, settings)
    await enforce_rate_limit(request, settings, user_id)
    ctx = RunContext(user_id=user_id, tier=tier or Tier.FAST, reasoning_effort=reasoning_effort)
    spec = spec_for(ctx.tier, settings, reasoning_effort=ctx.reasoning_effort)
    try:
        build_chat_model(spec)  # cached; rejects an effort this model doesn't support -> 400
    except ModelConfigError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    path = request.url.path
    run_name = path.removeprefix("/v1/").replace("/", "_")  # ask, ask_stream, ask_resume, research
    handler = new_trace_handler(settings)
    usage = UsageMetadataCallbackHandler()
    config = run_config(
        settings,
        run_name=run_name,
        user_id=ctx.user_id,
        session_id=session_id,
        thread_id=thread_id(ctx.user_id, session_id),
        request_id=getattr(request.state, "request_id", None),
        tags=[ctx.tier.value, *(["stream"] if path.endswith("/stream") else [])],
        handler=handler,
        usage=usage,
    )
    return Run(
        ctx=ctx,
        session_id=session_id,
        spec=spec,
        config=config,
        graph_input=graph_input,
        handler=handler,
        usage=usage,
    )


async def enforce_rate_limit(request: Request, settings: Settings, user_id: str) -> None:
    """429 with Retry-After when the user is over their requests per minute (ratelimit.py)."""
    retry_after = await check_rate(request.app.state.redis, user_id, settings.rate_limit_per_minute)
    if retry_after is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"over {settings.rate_limit_per_minute} requests per minute",
            headers={"Retry-After": str(retry_after)},
        )


RunDep = Annotated[Run, Depends(prepare_run)]
ResumeDep = Annotated[Run, Depends(prepare_resume)]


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
    # Reported only: without these the agent still answers, but says the data is unavailable.
    data_missing = [
        name
        for name, value in [
            ("FINNHUB_API_KEY", os.environ.get("FINNHUB_API_KEY")),
            ("SENTINEL_SEC_USER_AGENT", settings.sec_user_agent),
        ]
        if not value
    ]
    checks["data_sources"] = "ok" if not data_missing else f"missing: {', '.join(data_missing)}"
    ok = checks["database"] == "ok" and not missing
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Readiness(status="ok" if ok else "degraded", checks=checks)


@router.post("/v1/ask", response_model=AskResponse, tags=["ask"])
async def ask(run: RunDep, request: Request, settings: SettingsDep) -> AskResponse:
    """Ask a question and get the whole answer at once."""
    return await run_ask(run, request, settings)


@router.post("/v1/ask/resume", response_model=AskResponse, tags=["ask"])
async def ask_resume(run: ResumeDep, request: Request, settings: SettingsDep) -> AskResponse:
    """Answer a pending approval (`pending_approval` in the last response) and continue."""
    if request.app.state.ask_graph.checkpointer is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "memory is off: nothing to resume")
    state = await request.app.state.ask_graph.aget_state(run.config)
    if not state.interrupts:
        raise HTTPException(status.HTTP_409_CONFLICT, "nothing in this session is waiting")
    return await run_ask(run, request, settings)


async def run_ask(run: Run, request: Request, settings: Settings) -> AskResponse:
    try:
        result = await request.app.state.ask_graph.ainvoke(
            run.graph_input, config=run.config, context=run.ctx
        )
    except Exception as exc:
        log.exception("ask failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the model call failed") from exc

    # A tool asked for approval (interrupt): the run is paused and saved, not finished.
    pending = [i.value for i in result.get("__interrupt__", [])]
    flags: list[str] = []
    if pending:
        answer = pending[0].get("question", "Approve?")
    else:
        answer, flags = check_answer(result["messages"][-1].text)
        online_eval.schedule(result["messages"], run.trace_id(), settings)  # after the response
    return AskResponse(
        answer=answer,
        model=run.spec.model,
        tier=run.ctx.tier,
        reasoning_effort=run.spec.reasoning_effort,
        usage=run.tokens(),
        tools_used=tools_used(result["messages"]),
        latency_ms=run.latency_ms(),
        session_id=run.session_id,
        guardrails=run.guardrails + flags,
        pending_approval=pending[0] if pending else None,
        trace_id=run.trace_id(),
    )


@router.post("/v1/research", response_model=ResearchResponse, tags=["research"])
async def research(run: RunDep, request: Request) -> ResearchResponse:
    """Research a question with a supervisor and parallel subagents (graphs/research.py)."""
    try:
        result = await request.app.state.research_graph.ainvoke(
            run.graph_input, config=run.config, context=run.ctx
        )
    except Exception as exc:
        log.exception("research failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the research run failed") from exc
    report, flags = check_answer(result["report"])
    return ResearchResponse(
        report=report,
        findings=[Finding(**f) for f in result.get("findings", [])],
        usage=run.tokens(),
        latency_ms=run.latency_ms(),
        guardrails=run.guardrails + flags,
        trace_id=run.trace_id(),
    )


async def _detached(stream: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Iterate ``stream`` in its own asyncio task and relay its items through a queue.

    Why: when a client disconnects, Starlette cancels the response with an anyio cancellation,
    which is sticky: every later ``await`` in that scope is cancelled too. If the graph ran in the
    response's scope, LangGraph's own cleanup would be cancelled halfway and the model call would
    keep running (and billing) with nobody listening. Running it in a separate task and
    cancelling that task with a plain asyncio cancel lets LangGraph stop the model call properly.
    """
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for item in stream:
                await queue.put(("item", item))
            await queue.put(("end", None))
        except Exception as exc:
            await queue.put(("error", exc))

    task = asyncio.create_task(pump())
    try:
        while True:
            kind, value = await queue.get()
            if kind == "end":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        task.cancel()  # no-op if the graph already finished
        with anyio.CancelScope(shield=True):  # wait for LangGraph's cleanup, even when cancelled
            await asyncio.gather(task, return_exceptions=True)


@router.post("/v1/ask/stream", response_class=EventSourceResponse, tags=["ask"])
async def ask_stream(
    run: RunDep, request: Request, settings: SettingsDep
) -> AsyncIterator[ServerSentEvent]:
    """Stream the answer as Server-Sent Events: ``token`` events (answer text), a ``tool`` event
    each time a tool finishes, then ``done`` or ``error``.

    FastAPI handles the SSE format and a keep-alive ping every 15 s while the model is quiet
    (long reasoning before the first token).

    The graph runs in its own task (``_detached``) so a client disconnect stops the model call;
    see that function for why.
    """
    # GAP G31: the stream doesn't report a pending approval; use /v1/ask for those.
    # "messages" streams the tokens; "values" gives the full state after each step, so the last
    # one holds every message of the run, which the online eval needs.
    stream = request.app.state.ask_graph.astream(
        run.graph_input, config=run.config, context=run.ctx, stream_mode=["messages", "values"]
    )
    used: list[str] = []
    final: dict[str, Any] = {}
    try:
        async for mode, payload in _detached(stream):
            if mode == "values":
                final = payload
                continue
            chunk, meta = payload
            node = meta.get("langgraph_node")
            if node == "agent" and (text := chunk.text):
                yield ServerSentEvent(event="token", data={"text": text})
            elif node == "tools" and isinstance(chunk, ToolMessage):
                used.append(chunk.name or "unknown")
                ok = not chunk.text.startswith("Error:")
                yield ServerSentEvent(event="tool", data={"name": chunk.name, "ok": ok})
    except Exception:
        log.exception("ask_stream failed")
        yield ServerSentEvent(event="error", data={"message": "the model call failed"})
        return
    messages = final.get("messages", [])
    online_eval.schedule(messages, run.trace_id(), settings)
    # GAP G25: the tokens are already sent; the advice note can only follow in the done event.
    _, flags = check_answer(messages[-1].text if messages else "")
    yield ServerSentEvent(
        event="done",
        data={
            "model": run.spec.model,
            "tier": run.ctx.tier.value,
            "reasoning_effort": run.spec.reasoning_effort,
            "tools_used": used,
            "usage": run.tokens().model_dump(),
            "latency_ms": run.latency_ms(),
            "session_id": run.session_id,
            "guardrails": run.guardrails + flags,
            "note": ADVICE_NOTE.strip() if "advice" in flags else None,
            "trace_id": run.trace_id(),
        },
    )


# --- the long-term profile: what the agent remembers about a user (profile.py) ---------------


def store_of(request: Request) -> BaseStore:
    store: BaseStore | None = request.app.state.store
    if store is None:
        raise HTTPException(status_code=503, detail="long-term memory isn't available")
    return store


@router.get("/v1/profile", response_model=ProfileResponse, tags=["profile"])
async def get_profile(request: Request, settings: SettingsDep) -> ProfileResponse:
    """What the agent remembers about you across conversations."""
    user_id = authenticate(request, settings)  # before anything else: 401 beats 503
    profile = await load_profile(store_of(request), user_id)
    return ProfileResponse(watchlist=profile.watchlist, preferences=profile.preferences)


@router.delete("/v1/profile", status_code=204, tags=["profile"])
async def forget_profile(request: Request, settings: SettingsDep) -> None:
    """Forget everything the agent remembers about you."""
    user_id = authenticate(request, settings)
    await delete_profile(store_of(request), user_id)
