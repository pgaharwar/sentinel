"""Tools the research agent can call.

Each tool returns compact JSON text. A failure comes back as an "Error: ..." string instead of
an exception, so the model can tell the user what is missing (or try another tool) and the run
doesn't crash. Unexpected errors are logged with a traceback.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool

from sentinel.config import get_settings
from sentinel.data import edgar, finnhub
from sentinel.data.http import DataSourceError
from sentinel.data.watchlist import resolve

log = logging.getLogger("sentinel.tools")


async def _run(name: str, fetch: Callable[[], Awaitable[Any]]) -> str:
    try:
        return json.dumps(await fetch(), ensure_ascii=False)
    except DataSourceError as exc:
        return f"Error: {exc}"
    except Exception:
        log.exception("tool %s failed", name)
        return "Error: the data source failed unexpectedly"


@tool(parse_docstring=True)
async def get_stock_quote(ticker: str) -> str:
    """Latest stock price and today's change for a watchlist company (Finnhub; may be delayed).

    Args:
        ticker: Stock ticker, for example "NVDA".
    """
    return await _run("get_stock_quote", lambda: finnhub.quote(resolve(ticker), get_settings()))


@tool(parse_docstring=True)
async def get_company_profile(ticker: str) -> str:
    """Company profile: name, exchange, industry, market capitalisation, shares outstanding.

    Args:
        ticker: Stock ticker, for example "AMD".
    """
    return await _run(
        "get_company_profile", lambda: finnhub.profile(resolve(ticker), get_settings())
    )


@tool(parse_docstring=True)
async def get_financials(
    ticker: str, period: Literal["annual", "quarterly"] = "annual", periods: int = 4
) -> str:
    """Reported financial results from SEC filings (XBRL): revenue, gross profit, operating
    income, net income, diluted EPS, R&D, operating cash flow, capex and cash. Newest first;
    each period includes its dates and a link to the source filing. Quarterly data comes from
    10-Qs, so a fiscal year's fourth quarter is only in the annual figures.

    Args:
        ticker: Stock ticker, for example "MU".
        period: "annual" (fiscal years, from 10-Ks) or "quarterly" (from 10-Qs).
        periods: How many periods to return, 1 to 8.
    """
    count = max(1, min(periods, 8))
    return await _run(
        "get_financials",
        lambda: edgar.financials(resolve(ticker), period, count, get_settings()),
    )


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
    return await _run(
        "list_sec_filings",
        lambda: edgar.recent_filings(resolve(ticker), form_types, count, get_settings()),
    )


TOOLS: list[BaseTool] = [get_stock_quote, get_company_profile, get_financials, list_sec_filings]
