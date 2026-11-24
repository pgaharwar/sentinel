"""Guardrails: checks around the model, in code, that don't rely on the model obeying its prompt.

The system prompt already says "no personalised investment advice" and the agent answers from
tools. Guardrails are the layer that holds when the model doesn't:

- **Input: PII masking.** Email addresses, phone numbers, US Social Security numbers and card
  numbers in a question are replaced with placeholders (`[EMAIL]`, `[PHONE]`, ...) *before* the
  graph runs. So the model provider never receives them, and neither do traces, conversation
  memory or logs, because they all see the masked question. Sentinel needs none of these to
  answer a research question.
- **Output: advice check.** If an answer reads like a buy/sell recommendation ("you should
  buy", "I recommend selling", "strong buy"), a compliance note is appended and the response
  says which check fired. The answer is kept, since it usually has useful facts; the note
  frames it.

Both are deliberately simple pattern checks: fast, free, deterministic and testable. They miss
things a model would catch (a recommendation phrased unusually, a name and address), and can
fire on a quotation ("analysts rate it a strong buy"); the response's `guardrails` field makes
every firing visible.

Alternatives: a classifier model or an LLM judge per answer (catches more, costs a call); a
PII detector such as Microsoft Presidio (named entities, many locales); provider-side
moderation; guardrail frameworks (NeMo Guardrails, Guardrails AI) that run checks as a
pipeline with retries.
"""

from __future__ import annotations

import re

# Order matters: card numbers before phone numbers, since both are runs of digits.
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,15}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")),
]

ADVICE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\byou should (?:definitely )?(?:buy|sell|short|invest in|hold)\b",
        r"\bI (?:would )?(?:recommend|suggest|advise) (?:you )?"
        r"(?:buying|selling|shorting|holding)\b",
        r"\b(?:strong )?(?:buy|sell) (?:rating|recommendation) from me\b",
        r"\bmy (?:recommendation|advice) is to (?:buy|sell|hold)\b",
        r"\bit'?s a (?:strong )?(?:buy|sell)\b",
    )
]

ADVICE_NOTE = (
    "\n\n_Note: Sentinel provides information, not personalised investment advice. Consider "
    "your own situation or a licensed adviser before making investment decisions._"
)


def mask_pii(text: str) -> tuple[str, list[str]]:
    """The text with personal data replaced by placeholders, and which kinds were found."""
    found: list[str] = []
    for kind, pattern in PII_PATTERNS:
        text, count = pattern.subn(f"[{kind}]", text)
        if count:
            found.append(kind)
    return text, found


def check_answer(answer: str) -> tuple[str, list[str]]:
    """The answer (with the compliance note if it reads like advice) and the checks that fired."""
    if any(pattern.search(answer) for pattern in ADVICE_PATTERNS):
        return answer + ADVICE_NOTE, ["advice"]
    return answer, []
