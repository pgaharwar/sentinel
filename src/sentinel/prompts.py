"""Prompt versioning: prompts managed in Langfuse, with the code's copy as the fallback.

A prompt change can move every eval score, so a score needs to say which prompt produced it.
With tracing on, a prompt is fetched from Langfuse's prompt management by name (the version
labelled `production`, cached for five minutes) and its **version** goes into the run's trace
metadata. Editing the prompt in Langfuse, or promoting another version to `production`, changes
it without a deploy, and every trace records which version answered.

The text in the code stays the source of truth for a fresh setup and the fallback whenever
Langfuse is off or unreachable: the agent never fails because the prompt store is down.
`sentinel prompts push` uploads the code's prompts as new versions.

Only the agent's system prompt is managed this way for now; the judges', reranker's and
supervisor's prompts stay in code (gap G32).

Alternatives: prompts as versioned files in git only (reviewable, but a change needs a deploy);
a prompt registry in your own database; LangSmith's prompt hub.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from sentinel.config import Settings
from sentinel.observability import tracing_configured

log = logging.getLogger("sentinel.prompts")

CACHE_TTL_S = 300


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    version: int | None  # None: the code's copy (Langfuse off or unreachable)
    managed: Any = None  # Langfuse's prompt object: passed with a model call, it links the two

    def call_metadata(self) -> dict[str, Any]:
        """Metadata for the model call: the prompt's name and version (and Langfuse's link)."""
        metadata: dict[str, Any] = {"prompt_name": self.name, "prompt_version": self.version}
        if self.managed is not None:
            metadata["langfuse_prompt"] = self.managed
        return metadata


# GAP G32: only the agent's system prompt is versioned; the other prompts live in code only.
def get_prompt(name: str, fallback: str, settings: Settings) -> Prompt:
    """The `production` version from Langfuse, or the code's text when that isn't possible.
    Blocking (the SDK's fetch is synchronous): call it with `asyncio.to_thread` from async code."""
    if not tracing_configured(settings):
        return Prompt(name, fallback, None)
    try:
        from langfuse import get_client

        managed = get_client().get_prompt(name, cache_ttl_seconds=CACHE_TTL_S, fallback=fallback)
    except Exception as exc:  # a prompt store problem must never stop an answer
        log.warning("prompt %s: using the code's copy (%s)", name, type(exc).__name__)
        return Prompt(name, fallback, None)
    if managed.is_fallback:
        return Prompt(name, fallback, None)
    return Prompt(name, str(managed.prompt), managed.version, managed)


def push_prompt(name: str, text: str) -> int:
    """Upload `text` as a new version of `name`, labelled production. Returns the version."""
    from langfuse import get_client

    created = get_client().create_prompt(name=name, prompt=text, labels=["production"], type="text")
    return int(created.version)
