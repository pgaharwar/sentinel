"""FastAPI application factory.

Run locally:  uv run uvicorn sentinel.api.app:app --reload
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response

from sentinel import __version__
from sentinel.api.routes import router
from sentinel.config import Tier, get_settings
from sentinel.graphs.ask import build_ask_graph
from sentinel.models import get_chat_model
from sentinel.observability import configure_logging, flush_traces, log


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    # Build both tiers once at startup: a bad model id or effort fails fast, not on a request.
    for tier in Tier:
        get_chat_model(tier, settings=settings)
    app.state.ask_graph = build_ask_graph()
    log.info(
        "sentinel %s started: fast=%s(%s) strong=%s(%s)",
        __version__,
        settings.fast_model,
        settings.fast_reasoning_effort,
        settings.strong_model,
        settings.strong_reasoning_effort,
    )
    yield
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
    return app


app = create_app()
