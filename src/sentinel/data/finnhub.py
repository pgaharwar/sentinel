"""Finnhub: latest stock quote and company profile (free tier: 60 calls a minute).

API docs: https://finnhub.io/docs/api. The key comes from `FINNHUB_API_KEY`.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from sentinel.config import Settings
from sentinel.data.http import DataSourceError, TTLCache, get_json
from sentinel.data.numbers import usd

API = "https://finnhub.io/api/v1"

cache = TTLCache()
QUOTE_TTL_S = 30
PROFILE_TTL_S = 24 * 3600


# Finnhub's short field names -> ours.
QUOTE_FIELDS = {
    "c": "price",
    "d": "change",
    "dp": "change_percent",
    "o": "open",
    "h": "day_high",
    "l": "day_low",
    "pc": "previous_close",
}


async def quote(ticker: str, settings: Settings) -> dict[str, Any]:
    async def fetch() -> dict[str, Any]:
        q = await _get("/quote", ticker, settings)
        if not q.get("t"):  # an unknown ticker comes back as all zeros, not as an error
            raise DataSourceError(f"Finnhub has no quote for {ticker}")
        fields = {ours: q.get(theirs) for theirs, ours in QUOTE_FIELDS.items()}
        # Named and worded the way the answer should say it, so the answer can quote it as is.
        last_trade = datetime.fromtimestamp(q["t"], UTC).strftime("%Y-%m-%d %H:%M UTC")
        return {"ticker": ticker, **fields, "last_trade_at": last_trade, "source": "Finnhub"}

    result: dict[str, Any] = await cache.get_or_fetch(f"quote:{ticker}", QUOTE_TTL_S, fetch)
    return result


async def profile(ticker: str, settings: Settings) -> dict[str, Any]:
    async def fetch() -> dict[str, Any]:
        p = await _get("/stock/profile2", ticker, settings)
        if not p.get("name"):  # an unknown ticker comes back as {}
            raise DataSourceError(f"Finnhub has no profile for {ticker}")
        market_cap = p.get("marketCapitalization")  # Finnhub reports it in millions of USD
        return {
            "ticker": ticker,
            "name": p["name"],
            "exchange": p.get("exchange"),
            "industry": p.get("finnhubIndustry"),
            "market_cap": usd(market_cap * 1e6) if market_cap else None,
            "ipo_date": p.get("ipo"),
            "source": "Finnhub",
        }

    result: dict[str, Any] = await cache.get_or_fetch(f"profile:{ticker}", PROFILE_TTL_S, fetch)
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
