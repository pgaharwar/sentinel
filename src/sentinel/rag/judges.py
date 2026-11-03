"""LLM judges for answers: specialized, one criterion each, with independent preparation steps.

Each judge checks one thing, with its own prompt and output schema, so it can be calibrated and
reused on its own (EVALS.md, section 9). Two pipelines, each in two rounds:

**Faithfulness: are the answer's claims supported by the passages?**

1. `extract_claims()` (fast tier) lists the factual claims in each sentence of the answer,
   **without seeing the passages**. Code numbers the sentences, so none can be skipped silently.
2. `verify_claims()` (strong tier) checks each claim against the passages.

Splitting matters: a judge that picks the claims while reading the passages can draw claim
boundaries around a problem, merging an unsupported detail into a supported claim.

**Completeness: does the answer handle every part of the question?**

1. `split_question()` (fast tier) breaks the question into the parts a full answer must cover,
   **without seeing the answer**. "What did the restrictions cost, and how much did the
   licenses bring in?" has two parts; a simple question has one. A model can split the same
   question differently on different runs (2 parts, then 3), so a golden set **pins** the
   parts instead, written by hand; the splitter is for questions without one (live traffic).
2. `check_parts()` (strong tier) says, for each part, whether the answer answers it, answers it
   partly, ignores it, or says the filings don't contain it. That gives **completeness** and
   **refusal** (all parts "not in the filings"), and shows a *partial* refusal for questions
   the filing can only half answer.

Splitting matters here too: parts fixed before reading the answer can't be bent to match it.

Round 1 (claims, parts) and round 2 (verify, check) each run their two calls in parallel. The
strong tier is used where judgment is needed (verification, part checks); the fast tier for the
mechanical preparation steps.

The judges are models and can be wrong: their verdicts are checked against human labels before
they're trusted (EVALS.md, section 9; GAPS G19).

Alternatives: one combined judge call (cheaper, but criteria contaminate each other); a jury of
several judge models voting on the same criterion; natural-language-inference models for claim
verification; frameworks (RAGAS, DeepEval) that implement similar pipelines.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from sentinel.config import Settings, Tier
from sentinel.models import get_chat_model
from sentinel.rag.generate import format_passages
from sentinel.rag.search import Hit

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


# --- faithfulness, round 1: claims, without the passages --------------------------------------

CLAIMS_PROMPT = """Split an answer into its factual claims.

You get an answer split into numbered sentences. For every sentence, list the factual claims it \
makes about the company or the world: one fact per claim, in a few words, keeping figures, \
periods and qualifiers ("about", "expected", "may") exactly as written. Account for every \
sentence. Don't judge whether the claims are true.

These are not factual claims, so a sentence made only of them gets an empty list:
- statements about the sources: what the filings or passages contain or don't ("the provided \
passages do not include a transcript", "the filings don't give a forecast");
- statements about the answer itself ("I can't determine what the CEO said");
- transitions and framing ("Here is what the filing says:")."""


class SentenceClaims(BaseModel):
    sentence: int = Field(description="The sentence number, as given.")
    claims: list[str] = Field(description="Its factual claims; empty if it makes none.")


class Claims(BaseModel):
    sentences: list[SentenceClaims] = Field(description="One entry for every numbered sentence.")


# --- faithfulness, round 2: verify each claim against the passages ----------------------------

VERIFY_PROMPT = """You are a strict fact-checker for claims about companies' SEC filings.

You get numbered passages from the filings and numbered claims. For each claim, decide whether \
a passage supports it: it states the claim, or the claim follows directly from it. Use the \
passages only, never your own knowledge.

Judge meaning, not wording: a claim that says the same thing in other words is supported, even \
when its words come from the user's question rather than the passage ("constantly change" for \
"repeated changes"). What changes the meaning is not supported: wrong figures, wrong periods, \
overstated certainty ("will" for "may", "creates" for "is likely to impose"), wider or narrower \
scope, and facts in no passage.

For a supported claim, give the number of the passage that supports it."""


class ClaimVerdict(BaseModel):
    claim: int = Field(description="The claim number, as given.")
    supported: bool = Field(description="Does a passage state it or directly imply it?")
    passage: int | None = Field(default=None, description="The supporting passage number.")


class Verification(BaseModel):
    verdicts: list[ClaimVerdict] = Field(description="One verdict for every numbered claim.")


# --- completeness, round 1: the question's parts, without the answer --------------------------

PARTS_PROMPT = """Split a question about a company into the parts a complete answer must cover.

A part is a separate piece of information the user asks for. A simple question is one part, \
even if it is long. "What did X cost, and how much did Y bring in?" is two. Don't split one \
request into details (a figure and its period are one part), and don't add parts the question \
doesn't ask for. Keep each part short and specific."""


class Parts(BaseModel):
    parts: list[str] = Field(description="The parts of the question, in order; at least one.")


# --- completeness, round 2: how the answer handles each part ----------------------------------


class PartStatus(StrEnum):
    ANSWERED = "answered"  # answers this part directly
    PARTLY = "partly"  # some of it, or only vaguely
    IGNORED = "ignored"  # doesn't address it
    NOT_IN_FILINGS = "not_in_filings"  # says the filings or passages don't contain it


PARTS_CHECK_PROMPT = """You check whether an answer covers every part of a question.

You get the question, its numbered parts and the answer. For each part, give its status: \
"answered" if the answer addresses it directly, "partly" if only in part or vaguely, "ignored" \
if it doesn't address it, "not_in_filings" if the answer says the filings or passages don't \
contain this information. Judge coverage only, not whether the answer is true."""


class PartCheck(BaseModel):
    part: int = Field(description="The part number, as given.")
    status: PartStatus


class PartsCheck(BaseModel):
    checks: list[PartCheck] = Field(description="One status for every numbered part.")


# --- the combined result ------------------------------------------------------------------------


@dataclass
class CheckedClaim:
    sentence: int
    text: str
    supported: bool  # False also when the verifier skipped it: unverified isn't supported
    passage: int | None


@dataclass
class AnswerJudgment:
    claims: list[CheckedClaim]
    parts: list[str]
    statuses: list[PartStatus]  # one per part; IGNORED when the checker skipped one
    skipped: list[str]  # what a judge left out ("sentence 3", "claim 2", "part 1")

    def faithfulness(self) -> float | None:
        """Supported claims / all claims; None when the answer makes no claims (a refusal)."""
        if not self.claims:
            return None
        return sum(claim.supported for claim in self.claims) / len(self.claims)

    def unsupported(self) -> list[str]:
        return [claim.text for claim in self.claims if not claim.supported]

    def completeness(self) -> float:
        """Share of the question's parts the answer covers (a part answered partly counts half)."""
        score = {PartStatus.ANSWERED: 1.0, PartStatus.PARTLY: 0.5}
        return sum(score.get(status, 0.0) for status in self.statuses) / len(self.statuses)

    def refusal(self) -> str:
        """'yes' if it says the filings don't cover any part, 'partly' if some, else 'no'."""
        refused = [status == PartStatus.NOT_IN_FILINGS for status in self.statuses]
        return "yes" if all(refused) else "partly" if any(refused) else "no"


# --- the judges -------------------------------------------------------------------------------


async def judge_answer(
    question: str,
    passages: list[Hit],
    answer: str,
    settings: Settings,
    parts: list[str] | None = None,
) -> AnswerJudgment:
    """Both pipelines, two rounds of parallel calls; see the module docstring.

    `parts` pins the question's parts (a golden set does, so runs stay comparable); without it,
    `split_question()` decides them, as it must for live questions."""
    sentences = split_sentences(answer)
    claims_by_sentence, question_parts = await asyncio.gather(
        extract_claims(sentences, settings), _given_or_split(parts, question, settings)
    )
    claims = [(n, text) for n, texts in claims_by_sentence.items() for text in texts]
    verdicts, statuses = await asyncio.gather(
        verify_claims([text for _, text in claims], format_passages(passages), settings),
        check_parts(question, question_parts, answer, settings),
    )

    skipped = [f"sentence {n}" for n in range(1, len(sentences) + 1) if n not in claims_by_sentence]
    skipped += [f"claim {n}" for n in range(1, len(claims) + 1) if n not in verdicts]
    skipped += [f"part {n}" for n in range(1, len(question_parts) + 1) if n not in statuses]
    checked = [
        CheckedClaim(sentence, text, *verdicts.get(n, (False, None)))
        for n, (sentence, text) in enumerate(claims, start=1)
    ]
    statuses_in_order = [
        statuses.get(n, PartStatus.IGNORED) for n in range(1, len(question_parts) + 1)
    ]
    return AnswerJudgment(checked, question_parts, statuses_in_order, skipped)


async def extract_claims(sentences: list[str], settings: Settings) -> dict[int, list[str]]:
    """Sentence number -> its claims. Fast tier; the passages are deliberately not shown."""
    if not sentences:
        return {}
    numbered = "\n".join(f"[{n}] {sentence}" for n, sentence in enumerate(sentences, 1))
    result = await _ask(
        Tier.FAST, Claims, CLAIMS_PROMPT, f"Answer, sentence by sentence:\n{numbered}", settings
    )
    return {s.sentence: s.claims for s in result.sentences}


# GAP G19: the judges' verdicts haven't been checked against human labels yet (calibration).
async def verify_claims(
    claims: list[str], passages: str, settings: Settings
) -> dict[int, tuple[bool, int | None]]:
    """Claim number -> (supported, passage). Strong tier. No claims, no call.

    `passages` are numbered as `format_passages()` writes them; taking text rather than search
    hits lets `labels.py` re-judge the passages saved with a hand label."""
    if not claims:
        return {}
    numbered = "\n".join(f"[{n}] {claim}" for n, claim in enumerate(claims, 1))
    prompt = f"Passages:\n\n{passages or '(none)'}\n\nClaims:\n{numbered}"
    result = await _ask(Tier.STRONG, Verification, VERIFY_PROMPT, prompt, settings)
    return {v.claim: (v.supported, v.passage) for v in result.verdicts}


async def _given_or_split(parts: list[str] | None, question: str, settings: Settings) -> list[str]:
    return parts if parts else await split_question(question, settings)


async def split_question(question: str, settings: Settings) -> list[str]:
    """The parts of the question. Fast tier; the answer is deliberately not shown."""
    result = await _ask(Tier.FAST, Parts, PARTS_PROMPT, f"Question: {question}", settings)
    return result.parts or [question]


async def check_parts(
    question: str, parts: list[str], answer: str, settings: Settings
) -> dict[int, PartStatus]:
    """Part number -> how the answer handles it. Strong tier; no passages needed."""
    numbered = "\n".join(f"[{n}] {part}" for n, part in enumerate(parts, 1))
    prompt = f"Question: {question}\n\nParts:\n{numbered}\n\nAnswer:\n{answer}"
    result = await _ask(Tier.STRONG, PartsCheck, PARTS_CHECK_PROMPT, prompt, settings)
    return {check.part: check.status for check in result.checks}


def split_sentences(answer: str) -> list[str]:
    """The answer's sentences, one per line or sentence end; list markers removed."""
    sentences: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*•").strip()
        if line:
            sentences.extend(part for part in SENTENCE_END.split(line) if part.strip())
    return sentences


async def _ask[Schema: BaseModel](
    tier: Tier, schema: type[Schema], system: str, prompt: str, settings: Settings
) -> Schema:
    """One structured-output call: the reply is parsed and validated into `schema`."""
    model = get_chat_model(tier, settings=settings).with_structured_output(schema)
    result = await model.ainvoke([SystemMessage(system), HumanMessage(prompt)])
    return cast(Schema, result)
