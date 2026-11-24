"""Model routing: pick the model tier from the question, when the caller doesn't.

The fast tier answers most questions well and costs a fraction of the strong one. Routing sends
only the questions that look hard to the strong tier. With `SENTINEL_ROUTING=heuristic`, a
question goes to the strong tier when it:

- compares or ranks ("compare", "versus", "vs", "rank", "which is better");
- names several companies or periods (three or more tickers or years);
- or is long (over `LONG_QUESTION` characters: usually several asks in one).

Off by default (every question uses the fast tier unless the request says otherwise), so cost
never rises without a decision. A request's own `tier` always wins.

The response's `tier` shows the choice, and traces are tagged with it, so the eval sets can
check whether routed questions do better (and cost more) on the strong tier.

Alternatives: a small classifier model trained on past questions and their eval scores; asking
the fast model to rate the difficulty first (a call per question); a cascade (answer with the
fast tier, escalate when a judge scores the answer low); provider routers.
"""

from __future__ import annotations

import re

from sentinel.config import Tier

LONG_QUESTION = 300
COMPARISON = re.compile(r"\b(compare|comparison|versus|vs\.?|rank|ranking|which is better)\b", re.I)
TICKER_OR_YEAR = re.compile(r"\b(?:[A-Z]{2,5}|(?:19|20)\d{2})\b")


def choose_tier(question: str) -> Tier:
    """STRONG for questions that look hard, FAST for the rest."""
    if COMPARISON.search(question) or len(question) > LONG_QUESTION:
        return Tier.STRONG
    if len(set(TICKER_OR_YEAR.findall(question))) >= 3:
        return Tier.STRONG
    return Tier.FAST
