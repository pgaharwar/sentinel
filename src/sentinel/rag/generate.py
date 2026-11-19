"""RAG step 7, generate: answer the question from the retrieved passages, citing each one.

This is the "augmented generation" in RAG. The model gets the question plus the passages
retrieved in steps 5 and 6, numbered [1], [2], ..., and three rules:

1. **Use only these passages.** The model's own memory of a company is stale and can't be
   checked; the passages are the filing itself.
2. **Cite every statement** with the passage number, like [2]. Each number maps back to a
   filing, item and link, so a reader can check any sentence.
3. **Say so when the passages don't answer the question**, instead of filling the gap.

`cited_numbers()` reads the citations back out of the answer, so you can see which passages
were used and catch a citation to a passage that doesn't exist. Checking that each cited
passage really *supports* its sentence ("faithfulness") is step 8's job.

Alternatives: let the agent decide when to retrieve and generate the answer itself, with
retrieval as one of its tools ("agentic RAG", our next PR); ask for structured output (each
claim with its source ids) instead of inline [n] markers; or quote-then-answer prompts, where
the model first copies the exact sentences it relies on.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from sentinel.config import Settings, Tier
from sentinel.models import get_chat_model
from sentinel.rag.search import Hit

SYSTEM_PROMPT = """You answer questions about public companies using only the numbered \
passages from their SEC filings that you are given.

- Cite every statement with the number of the passage it comes from, in square brackets, \
like [2]. When several passages say the same thing, cite them all, like [1][3].
- Keep figures exactly as the passage states them, with their period.
- Keep the passage's hedges ("likely", "may", "could") and its scope: don't state a risk as \
certain, and don't add parties or effects the passage doesn't name.
- If the passages don't answer the question, or answer only part of it, say so plainly. Don't \
fill gaps from your own knowledge.
- Be concise: a few sentences, or a short list."""

NOTHING_FOUND = (
    "I found no passages in the stored filings for this question, so I can't answer it from "
    "them. Store the company's filing first (`sentinel rag store TICKER`), or rephrase."
)


@dataclass
class Answer:
    text: str
    sources: list[Hit]  # the passages, in the order they were numbered: [1] is sources[0]
    cited: list[int]  # passage numbers the answer cites, e.g. [1, 3]
    input_tokens: int
    output_tokens: int


async def generate(question: str, hits: list[Hit], settings: Settings) -> Answer:
    """Answer the question from the passages (fast tier), citing them as [1], [2], ..."""
    if not hits:  # nothing to ground an answer in: don't pay for a model call
        return Answer(NOTHING_FOUND, [], [], 0, 0)

    model = get_chat_model(Tier.FAST, settings=settings)
    prompt = f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}"
    reply = await model.ainvoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)])

    usage = reply.usage_metadata  # token counts, when the provider reports them
    return Answer(
        text=reply.text,
        sources=hits,
        cited=cited_numbers(reply.text),
        input_tokens=usage["input_tokens"] if usage else 0,
        output_tokens=usage["output_tokens"] if usage else 0,
    )


# GAP G5: passages are plain text in the prompt, not marked as untrusted data.
def format_passages(hits: list[Hit]) -> str:
    """Number the passages and label each with its source, as the model will see them."""
    return number_passages([(source_label(hit), hit.text) for hit in hits])


def number_passages(passages: list[tuple[str, str]]) -> str:
    """'[n] source' then the text, for (source, text) pairs: also used for saved passages."""
    return "\n\n".join(f"[{n}] {source}\n{text}" for n, (source, text) in enumerate(passages, 1))


def source_label(hit: Hit) -> str:
    """'NVDA 10-K filed 2026-02-25, Item 1A (Risk Factors)': enough to find the passage."""
    return f"{hit.ticker} {hit.form} filed {hit.filed}, Item {hit.item} ({hit.title})"


def cited_numbers(text: str) -> list[int]:
    """The passage numbers an answer cites: '[2]', '[1][3]' and '[1, 3]' all count."""
    numbers: set[int] = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        numbers.update(int(n) for n in group.split(","))
    return sorted(numbers)
