"""Hand labels for the faithfulness judge: the ground truth that calibrates it (GAPS G19).

A judge is a model and can be wrong, so its verdicts are only as trustworthy as their agreement
with a person. This module keeps that person's verdicts and measures the judge against them:

1. **Label** (`rag label`): a person reads a saved answer, its passages and each claim our
   judge extracted, and says whether a passage supports the claim. Answers with a claim our
   judge called unsupported come first: that's where judges and people disagree most.
2. **Calibrate** (`rag calibrate`): the *current* verifier (prompt and model) re-judges every
   labelled claim, and the verdicts are compared with the person's: agreement, Cohen's kappa
   and the two kinds of mistake.

The two kinds of mistake cost different things:

- **missed**: the judge says supported, the person says not. A hallucination slips through:
  the dangerous one.
- **too strict**: the judge says unsupported, the person says it's fine. A false alarm.

A label is stored with the answer and the passages it was judged against, not as a pointer to
a run: answers change on every run, and saved runs live in the git-ignored `.data/`. Kept like
this, the labels are a small committed dataset: change the verifier's prompt, run `rag
calibrate`, and see whether agreement went up, without regenerating any answers.

Labels are per claim, so they calibrate *our* verifier. DeepEval extracts its own claims, which
don't line up one to one with ours, so it can only be compared per answer (`rag crosscheck`).

Alternatives: label in a tool (Langfuse annotation queues, Argilla, a spreadsheet) instead of
the terminal; label whole answers (cheaper, less precise); several labellers per claim, with
their own agreement measured first (the human ceiling a judge can reach).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sentinel.config import Settings
from sentinel.rag.evaluate import GOLDEN_DIR
from sentinel.rag.generate import number_passages
from sentinel.rag.judges import verify_claims

LABELS_DIR = GOLDEN_DIR / "labels"


@dataclass
class LabelledClaim:
    claim: str
    supported: bool  # the person's verdict: does a passage state it or directly imply it?
    note: str = ""  # why, in a few words, when it's a judgment call


@dataclass
class LabelledAnswer:
    question: str
    answer: str
    passages: list[dict[str, str]]  # [{"source", "text"}], numbered [1], [2], ... in order
    run: str  # the saved run it came from, for reference
    claims: list[LabelledClaim] = field(default_factory=list)


def labels_path(golden: str) -> Path:
    return LABELS_DIR / f"{golden}.json"


def load_labels(path: Path) -> list[LabelledAnswer]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        LabelledAnswer(
            row["question"],
            row["answer"],
            row["passages"],
            row["run"],
            [LabelledClaim(**claim) for claim in row["claims"]],
        )
        for row in rows
    ]


def save_labels(path: Path, answers: list[LabelledAnswer]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(answer) for answer in answers if answer.claims]
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --- labelling ----------------------------------------------------------------------------------


@dataclass
class ToLabel:
    """One claim of a saved answer, still without a person's verdict."""

    row: dict[str, Any]  # the answer's row in the saved run
    claim: str
    judge_supported: bool  # our judge's verdict in that run (shown, so the person can disagree)


def to_label(run: dict[str, Any], labels: list[LabelledAnswer]) -> list[ToLabel]:
    """The run's claims without a label yet, answer by answer. Answers where our judge found
    an unsupported claim come first: that's where judge and person disagree most."""
    done = {(a.answer, c.claim) for a in labels for c in a.claims}

    def all_supported(row: dict[str, Any]) -> bool:
        return all(claim["supported"] for claim in row.get("claims", []))

    rows = sorted(run["results"], key=all_supported)  # a stable sort: run order otherwise
    return [
        ToLabel(row, claim["claim"], claim["supported"])
        for row in rows
        for claim in row.get("claims", [])
        if (row["answer"], claim["claim"]) not in done
    ]


def add_label(
    labels: list[LabelledAnswer], item: ToLabel, run_name: str, supported: bool, note: str = ""
) -> None:
    """Record a person's verdict, under its answer (added the first time one of its claims is)."""
    row = item.row
    answer = next((a for a in labels if a.answer == row["answer"]), None)
    if answer is None:
        answer = LabelledAnswer(row["question"], row["answer"], row["passages"], run_name)
        labels.append(answer)
    answer.claims.append(LabelledClaim(item.claim, supported, note))


# --- calibrating ----------------------------------------------------------------------------------


@dataclass
class Rejudged:
    question: str
    claim: LabelledClaim
    judge_supported: bool


async def rejudge(labels: list[LabelledAnswer], settings: Settings) -> list[Rejudged]:
    """The current verifier's verdict on every labelled claim: one call per answer, in parallel."""

    async def one(answer: LabelledAnswer) -> list[Rejudged]:
        passages = number_passages([(p["source"], p["text"]) for p in answer.passages])
        verdicts = await verify_claims([c.claim for c in answer.claims], passages, settings)
        return [
            # A claim the verifier skipped counts as unsupported, as in `judge_answer()`.
            Rejudged(answer.question, claim, verdicts.get(n, (False, None))[0])
            for n, claim in enumerate(answer.claims, start=1)
        ]

    # GAP G3: no limit on concurrent model calls (fine for a few dozen labelled answers).
    per_answer = await asyncio.gather(*(one(answer) for answer in labels))
    return [verdict for answer in per_answer for verdict in answer]


@dataclass
class Agreement:
    """Judge vs person on a yes/no question ("is this claim supported?"), counted four ways."""

    both_yes: int = 0
    both_no: int = 0
    missed: int = 0  # judge: supported; person: not. A hallucination the judge lets through.
    too_strict: int = 0  # judge: unsupported; person: supported. A false alarm.

    @classmethod
    def count(cls, verdicts: list[Rejudged]) -> Agreement:
        counts = cls()
        for v in verdicts:
            if v.judge_supported and v.claim.supported:
                counts.both_yes += 1
            elif not v.judge_supported and not v.claim.supported:
                counts.both_no += 1
            elif v.judge_supported:
                counts.missed += 1
            else:
                counts.too_strict += 1
        return counts

    def total(self) -> int:
        return self.both_yes + self.both_no + self.missed + self.too_strict

    def rate(self) -> float | None:
        """Share of claims where judge and person agree."""
        n = self.total()
        return (self.both_yes + self.both_no) / n if n else None

    def kappa(self) -> float | None:
        """Cohen's kappa: agreement corrected for the agreement chance alone would give.

        p_o is the observed agreement. p_e is what two raters would agree by luck, given how
        often each says "supported": both say yes, or both say no. kappa = (p_o - p_e) / (1 -
        p_e). None when it's undefined: no labels, or both always give the same verdict."""
        n = self.total()
        if not n:
            return None
        p_o = (self.both_yes + self.both_no) / n
        judge_yes = (self.both_yes + self.missed) / n
        person_yes = (self.both_yes + self.too_strict) / n
        p_e = judge_yes * person_yes + (1 - judge_yes) * (1 - person_yes)
        if p_e == 1:
            return None
        return (p_o - p_e) / (1 - p_e)
