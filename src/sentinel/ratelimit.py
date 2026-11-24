"""Rate limits: at most N requests per user per minute, counted in Redis.

Every request can spend money (model calls), so each user gets a budget of requests per minute
(`SENTINEL_RATE_LIMIT_PER_MINUTE`, 0 = off). Over it, the API answers 429 with `Retry-After`.

**Fixed window**: one Redis counter per user per minute (`ratelimit:<user>:<minute>`). The
first request of the minute creates it with a 60-second expiry; each request increments it
(`INCR` is atomic, so concurrent requests and several app processes count correctly). Simple
and cheap; its known flaw is a burst at a window edge (up to 2N in a few seconds around the
minute change).

If Redis is down, requests are let through (fail open) and a warning is logged: availability
over strictness, for a research assistant.

Alternatives: sliding window (a sorted set of timestamps: exact, more memory); token bucket
(smooth bursts; what API gateways use); limits by cost (tokens or dollars) instead of request
count; limiting at a gateway (nginx, Envoy, a cloud API gateway) instead of in the app.
"""

from __future__ import annotations

import logging
import time

from redis.asyncio import Redis

log = logging.getLogger("sentinel.ratelimit")

WINDOW_S = 60


async def check_rate(redis: Redis | None, user_id: str, limit: int) -> int | None:
    """None when the request may go ahead; else the seconds until the window resets."""
    if limit <= 0 or redis is None:
        return None
    window = int(time.time()) // WINDOW_S
    key = f"ratelimit:{user_id}:{window}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, WINDOW_S)
    except Exception as exc:  # fail open: a Redis problem shouldn't stop every request
        log.warning("rate limit not checked: %s", type(exc).__name__)
        return None
    if count <= limit:
        return None
    return WINDOW_S - int(time.time()) % WINDOW_S
