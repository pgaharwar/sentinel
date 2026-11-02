"""An LLM judge for answers: which claims are supported, does it answer the question, did it refuse.

The judge gets the question, the numbered passages the answer was written from, and the answer
**split into numbered sentences by code**. In one call, with structured output, it returns for
every sentence the factual claims it makes and whether a passage supports each one, plus a
relevance score and whether the answer is a refusal ("the filings don't say").

Why numbered sentences: a judge that splits the answer into claims itself, while reading the
passages, can quietly skip or merge an unsupported detail. Here the sentences are fixed by code,
the judge must account for every one, and `missing_sentences()` catches any it left out.

Why the strong tier: a judge has to be at least as capable as the model it grades, or it misses
the subtle errors (an "expected 15%" reported as "takes 15%"). Answers come from the fast tier.

Faithfulness = supported claims / all claims (EVALS.md, section 6). The judge is a model and can
be wrong: its verdicts are checked against human labels before they're trusted (section 9).

Alternatives: separate calls to extract and verify claims (RAGAS, DeepEval); a cheaper judge
model; natural-language-inference models that score "does passage entail claim".
"""

from __future__ import annotations

import re
from typing import cast

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from sentinel.config import Settings, Tier
from sentinel.models import get_chat_model
from sentinel.rag.generate import format_passages
from sentinel.rag.search import Hit

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")

SYSTEM_PROMPT = """You are a strict fact-checker for answers about companies' SEC filings.

You get a question, numbered passages from the filings, and an answer split into numbered \
sentences. Check the answer against the passages only, never against your own knowledge.

1. For every numbered sentence, list the factual claims it makes, one fact per claim. A \
sentence with no factual claim (a transition, or "the passages don't say") gets an empty list. \
Account for every sentence.
2. A claim is supported only if a passage states it or it follows directly from a passage. \
Wrong figures, wrong periods, overstated certainty ("will" for "may", "takes" for "is \
expected to take") and facts that are in no passage are not supported. For a supported claim, \
give the number of the passage that supports it.
3. relevance: 2 if the answer directly answers the question, 1 if it answers part of it, 0 if \
it doesn't answer it.
4. refusal: true if the answer says the passages or filings don't contain the answer to the \
question's main point."""


class Claim(BaseModel):
    text: str = Field(description="One factual claim, in a few words.")
    supported: bool = Field(description="Does a passage state it or directly imply it?")
    passage: int | None = Field(default=None, description="The supporting passage number.")


class SentenceCheck(BaseModel):
    sentence: int = Field(description="The sentence number, as given.")
    claims: list[Claim] = Field(description="Its factual claims; empty if it makes none.")


class Judgment(BaseModel):
    sentences: list[SentenceCheck] = Field(description="One entry for every numbered sentence.")
    relevance: int = Field(ge=0, le=2, description="2 answers it, 1 partly, 0 doesn't.")
    refusal: bool = Field(description="Does the answer say the passages don't answer it?")

    def claims(self) -> list[Claim]:
        return [claim for check in self.sentences for claim in check.claims]

    def faithfulness(self) -> float | None:
        """Supported claims / all claims; None when the answer makes no claims (a refusal)."""
        claims = self.claims()
        if not claims:
            return None
        return sum(claim.supported for claim in claims) / len(claims)

    def unsupported(self) -> list[str]:
        return [claim.text for claim in self.claims() if not claim.supported]


def split_sentences(answer: str) -> list[str]:
    """The answer's sentences, one per line or sentence end; list markers removed."""
    sentences: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*•").strip()
        if line:
            sentences.extend(part for part in SENTENCE_END.split(line) if part.strip())
    return sentences


def judge_prompt(question: str, passages: list[Hit], sentences: list[str]) -> str:
    numbered = "\n".join(f"[{n}] {sentence}" for n, sentence in enumerate(sentences, 1))
    return (
        f"Question: {question}\n\n"
        f"Passages:\n\n{format_passages(passages)}\n\n"
        f"Answer, sentence by sentence:\n{numbered}"
    )


# GAP G19: the judge's verdicts haven't been checked against human labels yet (calibration).
async def judge_answer(
    question: str, passages: list[Hit], answer: str, settings: Settings
) -> tuple[Judgment, list[int]]:
    """One strong-tier call. Returns the judgment and the sentence numbers it left out."""
    sentences = split_sentences(answer)
    model = get_chat_model(Tier.STRONG, settings=settings)
    judge = model.with_structured_output(Judgment)
    prompt = judge_prompt(question, passages, sentences)
    result = await judge.ainvoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)])
    judgment = cast(Judgment, result)
    return judgment, missing_sentences(judgment, len(sentences))


def missing_sentences(judgment: Judgment, count: int) -> list[int]:
    """Sentence numbers the judge didn't account for: its faithfulness score skips them."""
    checked = {check.sentence for check in judgment.sentences}
    return [n for n in range(1, count + 1) if n not in checked]
