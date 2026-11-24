"""What the model sees: the conversation history, trimmed to a token budget.

With conversation memory (`memory.py`) a thread's history only grows, and every model call
would resend all of it: cost and latency climb with each turn, and old, irrelevant turns crowd
the prompt. So before each call the agent builds a trimmed **view**:

- **The current turn is always kept whole**: the latest question and everything after it
  (tool calls and results of this run). The model needs all of it to answer.
- **Earlier turns are kept newest first, as whole turns, while they fit in
  `history_token_budget`** (`SENTINEL_HISTORY_TOKEN_BUDGET`). A turn is a question and
  everything up to the next question, so a trimmed view always starts on a user message and
  never separates a tool call from its result: providers reject both.
- **Only the view is trimmed.** The saved history (the checkpointer) stays complete, for
  audit, evals, and a different budget later.

Tokens are estimated (`count_tokens_approximately`, from characters): fast, works for every
provider, and a budget leaves enough headroom that the estimate's error doesn't matter.

Alternatives (docs/MEMORY.md, sections 6 and 11): LangChain's `trim_messages` (the same idea
at message granularity); summarizing old turns; clearing old tool results but keeping the
conversation (context editing); retrieving old turns by relevance.
"""

from __future__ import annotations

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately


def split_turns(messages: list[AnyMessage]) -> list[list[AnyMessage]]:
    """Group messages into turns, each starting at a user message."""
    turns: list[list[AnyMessage]] = []
    for message in messages:
        if isinstance(message, HumanMessage) or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


# GAP G22: whole turns drop early user instructions along with old tool results.
def trim_history(messages: list[AnyMessage], budget: int) -> list[AnyMessage]:
    """The current turn, plus as many earlier whole turns as fit in `budget` tokens."""
    *earlier, current = split_turns(messages) or [[]]
    kept: list[list[AnyMessage]] = []
    used = 0
    for turn in reversed(earlier):  # newest first
        size = count_tokens_approximately(turn)
        if used + size > budget:
            break  # older turns stay out too: the view never skips a turn in the middle
        kept.insert(0, turn)
        used += size
    return [message for turn in [*kept, current] for message in turn]
