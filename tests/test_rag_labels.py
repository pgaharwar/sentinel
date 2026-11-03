"""Hand labels for the faithfulness judge: labelling, saving, and calibrating against them."""

from __future__ import annotations

import json
from typing import Any

import pytest

from sentinel.cli import main
from sentinel.config import get_settings
from sentinel.rag import labels as labels_module
from sentinel.rag.labels import (
    Agreement,
    LabelledAnswer,
    LabelledClaim,
    Rejudged,
    add_label,
    load_labels,
    save_labels,
    to_label,
)
from test_rag_evaluate_answers import RuleJudges

PASSAGES = [{"source": "NVDA 10-K filed 2026-02-25, Item 1A (Risk Factors)", "text": "Rules."}]


def row(answer: str, *claims: tuple[str, bool]) -> dict[str, Any]:
    """An answer's row in a saved run, as `save_results()` writes it."""
    return {
        "question": f"Q about {answer}?",
        "answer": answer,
        "passages": PASSAGES,
        "claims": [{"claim": c, "supported": ok, "passage": 1} for c, ok in claims],
    }


RUN = {
    "golden": "tiny",
    "results": [
        row("A", ("a1", True), ("a2", True)),
        row("B", ("b1", True), ("b2", False)),
        {"question": "Q?", "answer": "old row", "passages": []},  # saved before claim lists
    ],
}


def counts(both_yes: int, both_no: int, missed: int, too_strict: int) -> Agreement:
    return Agreement(both_yes, both_no, missed, too_strict)


# --- the agreement numbers ----------------------------------------------------------------------


def test_kappa_matches_the_worked_example_in_evals_md() -> None:
    # 50 claims, 45 agreements; the judge says "supported" 35 times (70%), the person 36 (72%).
    agreement = counts(both_yes=33, both_no=12, missed=2, too_strict=3)
    assert agreement.total() == 50
    assert agreement.rate() == 0.9
    assert agreement.kappa() == pytest.approx(0.76, abs=0.005)


def test_kappa_is_zero_when_agreement_is_only_luck_and_undefined_without_variety() -> None:
    # The judge says yes to everything; the person says yes to 9 of 10: 90% agreement, all luck.
    assert counts(both_yes=9, both_no=0, missed=1, too_strict=0).kappa() == 0
    assert counts(both_yes=5, both_no=0, missed=0, too_strict=0).kappa() is None  # all "yes"
    assert Agreement().rate() is None and Agreement().kappa() is None


def test_agreement_counts_the_two_kinds_of_mistake() -> None:
    def rejudged(person: bool, judge: bool) -> Rejudged:
        return Rejudged("Q?", LabelledClaim("c", person), judge)

    verdicts = [rejudged(True, True), rejudged(False, False), rejudged(False, True)]
    verdicts += [rejudged(True, False), rejudged(True, False)]
    assert Agreement.count(verdicts) == counts(both_yes=1, both_no=1, missed=1, too_strict=2)


# --- labelling ----------------------------------------------------------------------------------


def test_answers_with_an_unsupported_claim_come_first_and_labelled_claims_are_skipped() -> None:
    assert [(t.row["answer"], t.claim) for t in to_label(RUN, [])] == [
        ("B", "b1"),
        ("B", "b2"),
        ("A", "a1"),
        ("A", "a2"),
    ]
    done = [LabelledAnswer("Q about B?", "B", PASSAGES, "run.json", [LabelledClaim("b2", False)])]
    assert [t.claim for t in to_label(RUN, done)] == ["b1", "a1", "a2"]


def test_labels_group_by_answer_and_round_trip(tmp_path: Any) -> None:
    labels: list[LabelledAnswer] = []
    b1, b2, a1, _ = to_label(RUN, [])
    add_label(labels, b1, "run.json", True)
    add_label(labels, b2, "run.json", False, "hedge turned into a fact")
    add_label(labels, a1, "run.json", True)
    assert [(a.answer, len(a.claims)) for a in labels] == [("B", 2), ("A", 1)]

    path = tmp_path / "labels" / "tiny.json"
    save_labels(path, labels)
    assert load_labels(path) == labels
    saved = json.loads(path.read_text())
    assert saved[0]["passages"] == PASSAGES  # stored with the label, not pointed at
    assert saved[0]["claims"][1] == {
        "claim": "b2",
        "supported": False,
        "note": "hedge turned into a fact",
    }
    assert load_labels(tmp_path / "missing.json") == []


@pytest.fixture
def setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """A saved run in a temporary data folder, and labels written to a temporary folder."""
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    evals = tmp_path / "data" / "evals"
    evals.mkdir(parents=True)
    (evals / "answers-tiny-20261103-000000.json").write_text(json.dumps(RUN))
    monkeypatch.setattr(labels_module, "LABELS_DIR", tmp_path / "labels")
    return tmp_path


def type_in(monkeypatch: pytest.MonkeyPatch, *replies: str) -> None:
    """Answer the label prompts with these replies, then end of input."""
    queue = list(replies)

    def fake_input(prompt: str) -> str:
        if not queue:
            raise EOFError
        return queue.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)


def test_label_command_saves_each_verdict_as_it_goes(
    setup: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    type_in(monkeypatch, "y", "maybe", "n hedge turned into a fact", "s", "q")
    assert main(["rag", "label"]) == 0
    out = capsys.readouterr().out
    assert "claim 2/4 (our judge: UNSUPPORTED): b2" in out
    assert "Type y, n, s or q" in out  # "maybe" isn't an answer: asked again
    assert out.count("QUESTION: Q about B?") == 1  # each answer is shown once
    assert "2 new labels" in out

    (answer,) = load_labels(setup / "labels" / "tiny.json")
    assert answer.run == "answers-tiny-20261103-000000.json"
    assert answer.claims == [
        LabelledClaim("b1", True),
        LabelledClaim("b2", False, "hedge turned into a fact"),
    ]

    type_in(monkeypatch)  # a second session starts where the first stopped
    assert main(["rag", "label"]) == 0
    assert "claim 1/2 (our judge: supported): a1" in capsys.readouterr().out


def test_label_needs_a_run_with_claim_lists(setup: Any, capsys: pytest.CaptureFixture[str]) -> None:
    old = {"golden": "tiny", "results": [{"question": "Q?", "answer": "A", "passages": []}]}
    path = setup / "old.json"
    path.write_text(json.dumps(old))
    assert main(["rag", "label", str(path)]) == 1
    assert "no claim list" in capsys.readouterr().err


# --- calibrating --------------------------------------------------------------------------------


def test_calibrate_rejudges_with_the_current_verifier(
    setup: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = [
        LabelledAnswer(
            "Q?",
            "A",
            PASSAGES,
            "run.json",
            [
                LabelledClaim("rules create burdens", False, "hedge turned into a fact"),
                LabelledClaim("rules may impose burdens", True),
                LabelledClaim("H20 needs a license", True),
            ],
        )
    ]
    save_labels(setup / "labels" / "tiny.json", labels)
    # The fake verifier rejects claims with "may" (too strict) and accepts the rest (one miss).
    rules = RuleJudges(unsupported=("may",))
    monkeypatch.setattr("sentinel.rag.judges.get_chat_model", lambda tier, **k: rules.model(tier))

    assert main(["rag", "calibrate", "tiny"]) == 0
    out = capsys.readouterr().out
    (call,) = rules.calls  # one verifier call per labelled answer, with the saved passages
    assert call[1] == "Verification"
    assert "[1] NVDA 10-K filed 2026-02-25, Item 1A (Risk Factors)\nRules." in call[2]
    assert "missed      rules create burdens  (your note: hedge turned into a fact)" in out
    assert "too strict  rules may impose burdens" in out
    assert "agreement                  1/3  33%" in out
    assert "missed (judge too lenient) 1" in out
    assert "Fewer than 30 labels" in out


def test_calibrate_needs_labels(setup: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["rag", "calibrate", "tiny"]) == 1
    assert "No labels" in capsys.readouterr().err
