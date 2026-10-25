"""Graph state and per-run context.

*State* changes during a run and is checkpointed. *Context* is fixed for a run and never
stored in state: who is asking and which model settings to use.
"""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.graph import MessagesState

from sentinel.config import ReasoningEffort, Tier


class AskState(MessagesState):
    """Phase 1 state: just the conversation. Later phases add tickers, findings, drafts."""


@dataclass(frozen=True)
class RunContext:
    user_id: str = "anonymous"
    tier: Tier = Tier.FAST
    reasoning_effort: ReasoningEffort | None = None  # None = the tier's configured effort
