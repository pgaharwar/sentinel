"""FastAPI application factory.

Run locally:  uv run uvicorn sentinel.api.app:app --reload
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response

from sentinel import __version__, jobs
from sentinel.api.jobs import router as jobs_router
from sentinel.api.routes import router
from sentinel.config import get_settings
from sentinel.graphs.ask import build_ask_graph
from sentinel.graphs.research import build_research_graph
from sentinel.mcp import load_external_tools
from sentinel.memory import open_memory
from sentinel.models import check_model_config
from sentinel.observability import configure_logging, flush_traces, log, tracing_configured


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()  # in prod, also fails on unsafe settings (see config.py)
    configure_logging(settings.log_level, json_logs=settings.env == "prod")
    check_model_config(settings)  # a bad model id or effort fails here, not on a request
    if settings.env == "prod" and not tracing_configured(settings):
        raise RuntimeError("SENTINEL_ENV=prod needs tracing: set LANGFUSE_PUBLIC_KEY/SECRET_KEY")
    async with open_memory(settings) as memory:
        app.state.store = memory.store  # the profile routes read and delete through it
        external = await load_external_tools(settings)  # tools from MCP servers, if configured
        app.state.ask_graph = build_ask_graph(memory.checkpointer, memory.store, external)
        app.state.research_graph = build_research_graph()
        if memory.checkpointer is not None:  # the database is up
            await jobs.ensure_schema(settings)
        app.state.redis = await jobs.open_queue(settings)
        log.info(
            "sentinel %s started: fast=%s(%s) strong=%s(%s) memory=%s",
            __version__,
            settings.fast_model,
            settings.fast_reasoning_effort,
            settings.strong_model,
            settings.strong_reasoning_effort,
            "on" if memory.checkpointer else "off",
        )
        if not settings.api_keys:
            log.warning("authentication off: set SENTINEL_API_KEYS; x-user-id is trusted")
        yield
        if app.state.redis is not None:
            await app.state.redis.aclose()
    flush_traces(settings)


def create_app() -> FastAPI:
    load_dotenv(override=False)  # provider SDKs read their keys from os.environ
    app = FastAPI(title="Sentinel", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response

    app.include_router(router)
    app.include_router(jobs_router)
    return app


app = create_app()
