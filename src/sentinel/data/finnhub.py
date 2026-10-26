"""Finnhub: latest stock quote and company profile (free tier: 60 calls a minute).

API docs: https://finnhub.io/docs/api. The key comes from `FINNHUB_API_KEY`.
Finnhub answers an unknown symbol with zeros (quote) or `{}` (profile), not an error, so both
are treated as "no data".
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from sentinel.config import Settings
from sentinel.data.http import DataSourceError, TTLCache, get_json
from sentinel.data.numbers import usd
from sentinel.data.watchlist import Company

API = "https://finnhub.io/api/v1"

cache = TTLCache()
QUOTE_TTL_S = 30
PROFILE_TTL_S = 24 * 3600


async def quote(company: Company, settings: Settings) -> dict[str, Any]:
    async def fetch() -> dict[str, Any]:
        q = await _get("/quote", company.ticker, settings)
        if not isinstance(q, dict) or not q.get("c") or not q.get("t"):
            raise DataSourceError(f"Finnhub has no quote for {company.ticker}")
        return {
            "ticker": company.ticker,
            "price": q["c"],
            "change": q.get("d"),
            "change_percent": q.get("dp"),
            "open": q.get("o"),
            "day_high": q.get("h"),
            "day_low": q.get("l"),
            "previous_close": q.get("pc"),
            "as_of": datetime.fromtimestamp(q["t"], UTC).isoformat(timespec="minutes"),
            "source": "Finnhub",
        }

    result: dict[str, Any] = await cache.get_or_fetch(f"quote:{company.ticker}", QUOTE_TTL_S, fetch)
    return result


async def profile(company: Company, settings: Settings) -> dict[str, Any]:
    async def fetch() -> dict[str, Any]:
        p = await _get("/stock/profile2", company.ticker, settings)
        if not isinstance(p, dict) or not p.get("name"):
            raise DataSourceError(f"Finnhub has no profile for {company.ticker}")
        market_cap = p.get("marketCapitalization")  # in millions of USD
        shares = p.get("shareOutstanding")  # in millions
        return {
            "ticker": company.ticker,
            "name": p["name"],
            "exchange": p.get("exchange"),
            "industry": p.get("finnhubIndustry"),
            "market_cap": usd(market_cap * 1e6) if market_cap else None,
            "shares_outstanding_millions": round(shares, 1) if shares else None,
            "ipo_date": p.get("ipo"),
            "website": p.get("weburl"),
            "source": "Finnhub",
        }

    result: dict[str, Any] = await cache.get_or_fetch(
        f"profile:{company.ticker}", PROFILE_TTL_S, fetch
    )
    return result


async def _get(path: str, symbol: str, settings: Settings) -> Any:
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key:
        raise DataSourceError("Finnhub is not configured: set FINNHUB_API_KEY")
    return await get_json(
        API + path,
        source="Finnhub",
        params={"symbol": symbol},
        headers={"X-Finnhub-Token": key},  # a header, so the key never appears in URLs or logs
        timeout_s=settings.data_timeout_s,
    )
