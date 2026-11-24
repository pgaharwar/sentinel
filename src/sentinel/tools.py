"""Tools the research agent can call.

Each tool returns compact JSON text. A failure comes back as an "Error: ..." string instead of
an exception, so the model can tell the user what is missing (or try another tool) and the run
doesn't crash. Unexpected errors are logged with a traceback.

The first four return exact figures from data APIs. `search_filings` is different: it returns
*text*, the passages of stored filings that best answer a question (RAG steps 5 and 6), and the
agent writes the answer from them. Giving retrieval to the agent as a tool is "agentic RAG": the
model decides when to search, what to search for, and whether to search again.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import psycopg
from langchain_core.tools import BaseTool, tool
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import get_runtime
from langgraph.types import interrupt

from sentinel.config import get_settings
from sentinel.data import edgar, finnhub
from sentinel.data.companies import Company, normalize_ticker
from sentinel.data.http import DataSourceError, TTLCache
from sentinel.profile import apply_update, load_profile, save_profile
from sentinel.rag import store
from sentinel.rag.generate import source_label
from sentinel.rag.retrieve import retrieve

log = logging.getLogger("sentinel.tools")

SEARCH_TTL_S = 3600
search_cache = TTLCache()  # search_filings results, per process (gap G12)


async def _sec_company(ticker: str) -> Company:
    return await edgar.lookup_company(normalize_ticker(ticker), get_settings())


async def _run(name: str, fetch: Callable[[], Awaitable[Any]]) -> str:
    try:
        return json.dumps(await fetch(), ensure_ascii=False)
    except GraphBubbleUp:
        raise  # an interrupt (human approval) pauses the run: it isn't a tool failure
    except DataSourceError as exc:
        return f"Error: {exc}"
    except Exception:
        log.exception("tool %s failed", name)
        return "Error: the data source failed unexpectedly"


@tool(parse_docstring=True)
async def get_stock_quote(ticker: str) -> str:
    """Latest stock price and today's change (Finnhub), with `last_trade_at`: its time.

    Args:
        ticker: Stock ticker, for example "NVDA".
    """
    return await _run(
        "get_stock_quote", lambda: finnhub.quote(normalize_ticker(ticker), get_settings())
    )


@tool(parse_docstring=True)
async def get_company_profile(ticker: str) -> str:
    """Company profile: name, exchange, industry, market capitalisation, shares outstanding.

    Args:
        ticker: Stock ticker, for example "AMD".
    """
    return await _run(
        "get_company_profile", lambda: finnhub.profile(normalize_ticker(ticker), get_settings())
    )


@tool(parse_docstring=True)
async def get_financials(
    ticker: str, period: Literal["annual", "quarterly"] = "annual", periods: int = 4
) -> str:
    """Reported financial results from SEC filings (XBRL): revenue, gross profit, operating
    income, net income, diluted EPS, R&D, operating cash flow and capex. Newest first;
    each period includes its dates and a link to the source filing. Quarterly data comes from
    10-Qs, so a fiscal year's fourth quarter is only in the annual figures.

    Args:
        ticker: Stock ticker, for example "MU".
        period: "annual" (fiscal years, from 10-Ks) or "quarterly" (from 10-Qs).
        periods: How many periods to return, 1 to 8.
    """
    count = max(1, min(periods, 8))

    async def fetch() -> Any:
        return await edgar.financials(await _sec_company(ticker), period, count, get_settings())

    return await _run("get_financials", fetch)


@tool(parse_docstring=True)
async def list_sec_filings(
    ticker: str, form_types: list[str] | None = None, limit: int = 10
) -> str:
    """Recent SEC filings with dates and links, newest first.

    Args:
        ticker: Stock ticker, for example "TSLA".
        form_types: Form types to include, for example ["10-K", "10-Q", "8-K"] (the default).
        limit: How many filings to return, 1 to 20.
    """
    count = max(1, min(limit, 20))

    async def fetch() -> Any:
        company = await _sec_company(ticker)
        return await edgar.recent_filings(company, form_types, count, get_settings())

    return await _run("list_sec_filings", fetch)


@tool(parse_docstring=True)
async def search_filings(
    question: str, ticker: str | None = None, form: Literal["10-K", "10-Q"] | None = None
) -> str:
    """Search the text of indexed SEC filings (10-K, 10-Q) for the passages that best answer a
    question: risks, strategy, products, customers, competition, legal matters, and
    management's explanations of results. Returns up to 5 passages, each with its source
    (company, form, filing date, item) and link. Use get_financials for reported figures.

    Args:
        question: What to find, as a full question, for example "How much revenue came from
            H20 under the export licenses?".
        ticker: Only this company's filings, for example "NVDA". Omit to search all of them.
        form: Only "10-K" (annual) or "10-Q" (quarterly) filings.
    """

    async def search(symbol: str | None) -> Any:
        settings = get_settings()
        try:
            # GAP G1: one short-lived connection per search, no pool (docs/GAPS.md).
            async with await store.connect(settings.database_url) as conn:
                passages = await retrieve(conn, question, settings, symbol, form)
        except psycopg.OperationalError as exc:
            raise DataSourceError("the filings database is unreachable") from exc
        if not passages:
            where = f"{symbol}'s " if symbol else ""
            raise DataSourceError(f"no passages found: {where}filings may not be indexed yet")
        # GAP G5: passages go to the model as plain text, not marked as untrusted data.
        return [
            {"source": source_label(p), "url": p.url, "relevance": p.score, "text": p.text}
            for p in passages
        ]

    async def fetch() -> Any:
        # The same question within the hour reuses the passages: a search costs ~20 reranker
        # calls. Errors and "nothing found" aren't cached, so a newly indexed filing shows up.
        symbol = normalize_ticker(ticker) if ticker else None
        key = f"{symbol}|{form}|{' '.join(question.lower().split())}"
        return await search_cache.get_or_fetch(key, SEARCH_TTL_S, lambda: search(symbol))

    return await _run("search_filings", fetch)


@tool(parse_docstring=True)
async def update_profile(
    watchlist_add: list[str] | None = None,
    watchlist_remove: list[str] | None = None,
    preferences_add: list[str] | None = None,
    preferences_remove: list[str] | None = None,
) -> str:
    """Remember or forget, across conversations, what the user explicitly asks you to.

    Args:
        watchlist_add: Tickers the user wants to follow, e.g. ["NVDA"].
        watchlist_remove: Tickers to stop following.
        preferences_add: Standing preferences in the user's words, e.g. ["figures in billions"].
        preferences_remove: Preferences to forget, as stored.
    """

    async def fetch() -> Any:
        runtime = get_runtime()
        if runtime.store is None:
            raise DataSourceError("long-term memory isn't available right now")
        user_id = runtime.context.user_id if runtime.context else "anonymous"
        profile = apply_update(
            await load_profile(runtime.store, user_id),
            watchlist_add,
            watchlist_remove,
            preferences_add,
            preferences_remove,
        )
        await save_profile(runtime.store, user_id, profile)
        return {"saved": True, "watchlist": profile.watchlist, "preferences": profile.preferences}

    return await _run("update_profile", fetch)


@tool(parse_docstring=True)
async def schedule_brief(every_hours: int) -> str:
    """Set up a recurring research brief of the user's watchlist. Asks the user to approve first.

    Args:
        every_hours: How often, in hours (24 = daily, 168 = weekly).
    """

    async def fetch() -> Any:
        if not 1 <= every_hours <= 168:
            raise DataSourceError("every_hours must be between 1 and 168")
        runtime = get_runtime()
        user_id = runtime.context.user_id if runtime.context else "anonymous"
        # Human in the loop: the run pauses here and is saved by the checkpointer. The API
        # returns this question; POST /v1/ask/resume continues with {"approved": true|false}.
        decision = interrupt(
            {
                "action": "schedule_brief",
                "every_hours": every_hours,
                "question": f"Create a brief of your watchlist every {every_hours} hours?",
            }
        )
        if not decision.get("approved"):
            return {"scheduled": False, "reason": "the user declined"}
        from sentinel import jobs  # jobs imports the research graph, which imports these tools

        conn = await jobs.connect(get_settings())
        async with conn:
            schedule = await jobs.add_schedule(conn, user_id, every_hours)
        return {"scheduled": True, "id": schedule["id"], "every_hours": every_hours}

    return await _run("schedule_brief", fetch)


TOOLS: list[BaseTool] = [
    get_stock_quote,
    get_company_profile,
    get_financials,
    list_sec_filings,
    search_filings,
    update_profile,
    schedule_brief,
]
