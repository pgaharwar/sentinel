"""A small, careful HTTP helper shared by the data sources.

- One clear error type (`DataSourceError`) whose message is safe to show the model.
- Timeouts on every request; retries with backoff on network errors, 429 and 5xx.
- A tiny in-memory cache with a time-to-live, so repeated questions don't re-download data.
- A minimum gap between requests, for sources with a rate limit (SEC: 10 requests a second).

A new `httpx.AsyncClient` is opened per request. That costs a TLS handshake, but a question
makes only a few calls, and it avoids sharing a client across event loops (tests, CLI, server).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

log = logging.getLogger("sentinel.data")

# Tests replace this with httpx.MockTransport so no request leaves the machine.
transport: httpx.AsyncBaseTransport | None = None

RETRY_STATUSES = {429, 500, 502, 503, 504}
BACKOFF_S = 0.5  # first retry waits 1 s, then 2 s (capped at 4 s); tests set it to 0


class DataSourceError(Exception):
    """A data source failed or had no data. The message is shown to the model as-is."""


async def get_json(url: str, *, source: str, **options: Any) -> Any:
    """GET a JSON document (retrying transient failures). Raises DataSourceError."""
    response = await _get(url, source=source, **options)
    try:
        return response.json()
    except ValueError as exc:
        raise DataSourceError(f"{source} returned something that isn't JSON") from exc


async def get_text(url: str, *, source: str, **options: Any) -> str:
    """GET a text document such as an HTML filing (retrying transient failures)."""
    response = await _get(url, source=source, **options)
    return response.text


async def _get(
    url: str,
    *,
    source: str,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    timeout_s: float = 15.0,
    retries: int = 2,
) -> httpx.Response:
    problem = "no response"
    for attempt in range(retries + 1):
        if attempt:
            await asyncio.sleep(min(BACKOFF_S * 2**attempt, 4.0))
        try:
            async with httpx.AsyncClient(
                timeout=timeout_s, transport=transport, follow_redirects=True
            ) as client:
                response = await client.get(url, headers=headers, params=params)
        except httpx.TimeoutException:
            problem = "timed out"
            continue
        except httpx.TransportError as exc:
            problem = f"network error ({type(exc).__name__})"
            continue

        if response.status_code in RETRY_STATUSES:
            problem = f"HTTP {response.status_code}"
            continue
        if response.status_code in (401, 403):
            raise DataSourceError(f"{source} refused the request (check its API key or settings)")
        if response.status_code == 404:
            raise DataSourceError(f"{source} has no data for this request")
        if response.is_error:
            raise DataSourceError(f"{source} returned HTTP {response.status_code}")
        return response

    log.warning("%s failed after %d attempts: %s (%s)", source, retries + 1, problem, url)
    raise DataSourceError(f"{source} is unavailable right now ({problem})")


# GAP G12: each process has its own in-memory cache; nothing is shared (docs/GAPS.md).
class TTLCache:
    """In-memory cache: key -> value, each entry expiring after `ttl_s` seconds."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max_entries
        self.entries: dict[str, tuple[float, Any]] = {}

    async def get_or_fetch(
        self, key: str, ttl_s: float, fetch: Callable[[], Awaitable[Any]]
    ) -> Any:
        hit = self.entries.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        value = await fetch()  # errors are not cached: the next call tries again
        if len(self.entries) >= self.max_entries:
            self.entries.pop(next(iter(self.entries)))  # drop the oldest entry
        self.entries[key] = (time.monotonic() + ttl_s, value)
        return value

    def clear(self) -> None:
        self.entries.clear()


class MinInterval:
    """Spaces calls at least `seconds` apart, across concurrent callers.

    No lock is needed: reading and updating `next_slot` happens without an `await` in between,
    so on one event loop no two callers can take the same slot.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.next_slot = 0.0

    async def wait(self) -> None:
        now = time.monotonic()
        slot = max(now, self.next_slot)
        self.next_slot = slot + self.seconds
        if slot > now:
            await asyncio.sleep(slot - now)
