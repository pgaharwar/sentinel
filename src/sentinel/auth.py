"""Authentication: an API key identifies the user.

Every per-user feature (conversation threads, the profile, rate limits later) keys off the user
id, so it must come from something the caller can't simply type. With `SENTINEL_API_KEYS` set
(a JSON object of key -> user id, e.g. `{"sk-abc": "pawan"}`), every `/v1` request needs
`Authorization: Bearer <key>`; the user is whoever the key belongs to, and `x-user-id` is
ignored. Without keys (the default, for local development) authentication is off and
`x-user-id` is trusted as before, which the startup log and `make config` say.

Keys are compared in constant time (`hmac.compare_digest`), so response timing doesn't leak how
much of a guessed key was right.

Alternatives: OAuth2 / OpenID Connect with an identity provider (users sign in; the API checks a
signed token, JWT); keys stored hashed in the database with scopes, expiry and rotation; mutual
TLS between services.
"""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, status

from sentinel.config import Settings


def presented_key(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, key = header.partition(" ")
    return key.strip() if scheme.lower() == "bearer" and key.strip() else None


# GAP G26: keys live in an environment variable, in plain text, with no expiry or rotation.
def authenticate(request: Request, settings: Settings) -> str:
    """The user id for this request, or 401 when keys are configured and none matches."""
    if not settings.api_keys:  # authentication off (local development)
        return request.headers.get("x-user-id", "anonymous")[:128]
    key = presented_key(request)
    if key is not None:
        for known, user_id in settings.api_keys.items():
            if hmac.compare_digest(key.encode(), known.encode()):
                return user_id
    raise HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "a valid API key is required (Authorization: Bearer <key>)",
        headers={"WWW-Authenticate": "Bearer"},
    )
