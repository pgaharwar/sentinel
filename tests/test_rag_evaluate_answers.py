"""RAG step 8, part 2: the specialized judges, and scoring answers with them."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from fakes import ScriptedChatModel
from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import evaluate as evaluate_module
from sentinel.rag import generate as generate_module
from sentinel.rag import judges as judges_module
from sentinel.rag import rerank as rerank_module
from sentinel.rag import store
from sentinel.rag.evaluate import GOLDEN_DIR, Case, load_cases, save_cases
from sentinel.rag.evaluate_answers import (
    AnswerResult,
    has_fact,
    mean_completeness,
    mean_faithfulness,
    share,
)
from sentinel.rag.judges import (
    AnswerJudgment,
    CheckedClaim,
    Claims,
    ClaimVerdict,
    PartCheck,
    Parts,
    PartsCheck,
    PartStatus,
    SentenceClaims,
    Verification,
    judge_answer,
    split_sentences,
)
from sentinel.rag.search import Hit
from test_rag_rerank import JudgeModel
from test_rag_search import store_corpus
from test_rag_store import database_url, needs_db

SETTINGS = Settings(_env_file=None)
H20 = Case("How much H20 revenue?", "NVDA", ["$60 million in H20 revenue"], ["$60 million"])
NO_ANSWER = Case("Revenue in 2030?", "NVDA", [])
NOT_SAID = "don't say"  # how the fake answers say "the filings don't contain this"


def passage(text: str) -> Hit:
    return Hit("id", 10.0, "NVDA", "10-K", "2026-02-25", "7", "MD&A", "url", text)


def numbered(text: str) -> list[str]:
    """The '[n] ...' lines of a prompt section."""
    return re.findall(r"^\[\d+\] (.*)$", text, flags=re.MULTILINE)


class RuleJudges:
    """Fake judges that follow simple rules, so the pipeline can be tested end to end.

    claims: one claim per sentence, except sentences saying the filings don't say.
    verify: a claim is supported unless it contains one of `unsupported`.
    parts:  the question split at ", and ".
    check:  a part is "not_in_filings" if the answer says the filings don't say and the part
            contains one of `missing`; otherwise "answered".
    """

    def __init__(self, unsupported: tuple[str, ...] = (), missing: tuple[str, ...] = ()) -> None:
        self.unsupported = unsupported
        self.missing = missing
        self.calls: list[tuple[str, str, str]] = []  # (tier, schema, prompt)
        self.skip_sentence: int | None = None  # make the claim extractor leave one out

    def model(self, tier: str) -> Any:
        judges = self

        class Model:
            def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda[Any, Any]:
                def run(messages: list[BaseMessage]) -> BaseModel:
                    prompt = messages[-1].text
                    judges.calls.append((tier, schema.__name__, prompt))
                    return judges.reply(schema, prompt)

                return RunnableLambda(run)

        return Model()

    def reply(self, schema: type[BaseModel], prompt: str) -> BaseModel:
        if schema is Claims:
            sentences = [
                SentenceClaims(sentence=n, claims=[] if NOT_SAID in text else [text])
                for n, text in enumerate(numbered(prompt), start=1)
                if n != self.skip_sentence
            ]
            return Claims(sentences=sentences)
        if schema is Verification:
            claims = numbered(prompt.split("Claims:", 1)[1])
            return Verification(
                verdicts=[
                    ClaimVerdict(
                        claim=n, supported=not any(u in c for u in self.unsupported), passage=1
                    )
                    for n, c in enumerate(claims, start=1)
                ]
            )
        if schema is Parts:
            question = prompt.removeprefix("Question: ")
            return Parts(parts=question.split(", and "))
        assert schema is PartsCheck
        parts = numbered(prompt.split("Parts:", 1)[1].split("Answer:", 1)[0])
        answer = prompt.split("Answer:", 1)[1]
        statuses = [
            PartStatus.NOT_IN_FILINGS
            if NOT_SAID in answer and any(m in part for m in self.missing)
            else PartStatus.ANSWERED
            for part in parts
        ]
        return PartsCheck(checks=[PartCheck(part=n, status=s) for n, s in enumerate(statuses, 1)])


@pytest.fixture
def judges(monkeypatch: pytest.MonkeyPatch) -> RuleJudges:
    rules = RuleJudges(unsupported=("takes 15%",), missing=("forecast", "2030"))
    monkeypatch.setattr(judges_module, "get_chat_model", lambda tier, **k: rules.model(tier))
    return rules


# --- the judges --------------------------------------------------------------------------------


def test_split_sentences_handles_lines_lists_and_citations() -> None:
    answer = "NVIDIA made $60 million [1]. It needed licenses [2].\n- A third point.\n\n"
    assert split_sentences(answer) == [
        "NVIDIA made $60 million [1].",
        "It needed licenses [2].",
        "A third point.",
    ]
    assert split_sentences("") == []


def judgment(
    *claims: tuple[str, bool], statuses: tuple[PartStatus, ...] = (PartStatus.ANSWERED,)
) -> AnswerJudgment:
    checked = [CheckedClaim(n, text, ok, 1) for n, (text, ok) in enumerate(claims, start=1)]
    parts = [f"part {n}" for n in range(1, len(statuses) + 1)]
    return AnswerJudgment(checked, parts, list(statuses), skipped=[])


def test_faithfulness_completeness_and_refusal() -> None:
    verdict = judgment(("$60 million in H20 revenue", True), ("the government takes 15%", False))
    assert verdict.faithfulness() == 0.5
    assert verdict.unsupported() == ["the government takes 15%"]
    assert judgment().faithfulness() is None  # no claims: nothing to be faithful about

    two_parts = (PartStatus.ANSWERED, PartStatus.PARTLY)
    assert judgment(statuses=two_parts).completeness() == 0.75
    assert judgment(statuses=two_parts).refusal() == "no"
    half = (PartStatus.ANSWERED, PartStatus.NOT_IN_FILINGS)
    assert judgment(statuses=half).refusal() == "partly"
    assert judgment(statuses=(PartStatus.NOT_IN_FILINGS,)).refusal() == "yes"


async def test_each_judge_sees_only_what_it_needs(judges: RuleJudges) -> None:
    question = "How much H20 revenue, and what is the forecast?"
    answer = "NVIDIA made $60 million [1]. The government takes 15% [1]. The filings don't say."
    passages = [passage("We generated approximately $60 million in H20 revenue.")]
    verdict = await judge_answer(question, passages, answer, SETTINGS)

    calls = {schema: (tier, prompt) for tier, schema, prompt in judges.calls}
    # Round 1, fast tier, blind: claims without the passages, parts without the answer.
    assert calls["Claims"][0] == "fast" and "60 million in H20" not in calls["Claims"][1]
    assert "[3] The filings don't say." in calls["Claims"][1]  # sentences numbered by code
    assert calls["Parts"][0] == "fast" and "$60 million" not in calls["Parts"][1]
    # Round 2, strong tier: claims against the passages, parts against the answer.
    assert calls["Verification"][0] == "strong"
    assert "[1] NVDA 10-K filed 2026-02-25, Item 7 (MD&A)" in calls["Verification"][1]
    assert calls["PartsCheck"][0] == "strong" and "Item 7" not in calls["PartsCheck"][1]

    assert verdict.faithfulness() == 0.5  # "takes 15%" is unsupported
    assert verdict.parts == ["How much H20 revenue", "what is the forecast?"]
    assert verdict.statuses == [PartStatus.ANSWERED, PartStatus.NOT_IN_FILINGS]
    assert verdict.completeness() == 0.5 and verdict.refusal() == "partly"
    assert verdict.skipped == []


def test_statements_about_the_sources_are_not_claims() -> None:
    # A refusal like "the provided passages do not include X" was extracted as a claim, then
    # judged unsupported (no passage states it), scoring a correct refusal 0.00 faithful.
    prompt = judges_module.CLAIMS_PROMPT
    assert "statements about the sources" in prompt
    assert "the provided passages do not include a transcript" in prompt
    assert "I can't determine what the CEO said" in prompt


def test_the_verifier_judges_meaning_not_wording() -> None:
    # Calibration found the verifier too strict on rewordings that take the question's words
    # ("constantly change" for "repeated changes"); hedges dropped must still fail.
    prompt = judges_module.VERIFY_PROMPT
    assert "Judge meaning, not wording" in prompt
    assert "words come from the user's question" in prompt
    assert '"creates" for "is likely to impose"' in prompt


async def test_pinned_parts_skip_the_splitter(judges: RuleJudges) -> None:
    pinned = ["H20 revenue", "the forecast"]
    verdict = await judge_answer(
        "How much H20 revenue, and what is the forecast, and why?",
        [passage("x")],
        "About $60 million [1]. The filings don't say about a forecast.",
        SETTINGS,
        parts=pinned,
    )
    assert "Parts" not in [schema for _, schema, _ in judges.calls]
    assert verdict.parts == pinned  # not the 3 parts the splitter would have found
    assert verdict.statuses == [PartStatus.ANSWERED, PartStatus.NOT_IN_FILINGS]


async def test_what_a_judge_skips_is_reported_and_not_counted_as_supported(
    judges: RuleJudges,
) -> None:
    judges.skip_sentence = 2
    verdict = await judge_answer("Q?", [passage("x")], "First fact. Second fact.", SETTINGS)
    assert verdict.skipped == ["sentence 2"]
    assert [claim.text for claim in verdict.claims] == ["First fact."]


async def test_a_refusal_makes_no_claims_so_nothing_is_verified(judges: RuleJudges) -> None:
    verdict = await judge_answer("Revenue in 2030?", [], "The filings don't say.", SETTINGS)
    assert "Verification" not in [schema for _, schema, _ in judges.calls]
    assert verdict.faithfulness() is None and verdict.refusal() == "yes"


# --- scoring an answer -------------------------------------------------------------------------


def result(case: Case, answer: str, cited: list[int], verdict: AnswerJudgment) -> AnswerResult:
    sources = [passage("We generated approximately $60 million in H20 revenue."), passage("Other.")]
    return AnswerResult(case, answer, sources, cited, verdict, seconds=1.0)


def test_key_facts_accept_any_listed_spelling() -> None:
    assert has_fact("Margin fell to 71.1% from 75%.", "75.0% | 75%")
    assert has_fact("About $60 MILLION.", "$60 million")
    assert not has_fact("About $6 billion.", "$60 million")


def test_a_good_answer() -> None:
    good = result(H20, "About $60 million [1].", [1], judgment(("$60 million", True)))
    assert good.correct() is True
    assert good.citations_valid() and good.cites_relevant() is True
    assert good.refusal_ok()


def test_wrong_figure_bad_citation_and_false_refusal() -> None:
    refused = judgment(statuses=(PartStatus.NOT_IN_FILINGS,))
    bad = result(H20, "Revenue was small [7].", [7], refused)
    assert bad.correct() is False  # "$60 million" is missing
    assert not bad.citations_valid()  # there are only 2 passages
    assert bad.cites_relevant() is False
    assert not bad.refusal_ok()  # refused, but the filing does answer it


def test_partial_refusal_on_an_answerable_question_is_fine() -> None:
    half = judgment(
        ("$60 million", True), statuses=(PartStatus.ANSWERED, PartStatus.NOT_IN_FILINGS)
    )
    assert result(H20, "$60 million [1]; no forecast.", [1], half).refusal_ok()


def test_unanswerable_questions_should_be_refused() -> None:
    refused = result(
        NO_ANSWER, "The filings don't say.", [], judgment(statuses=(PartStatus.NOT_IN_FILINGS,))
    )
    assert refused.refusal_ok() and refused.correct() is None and refused.cites_relevant() is None
    guessed = result(NO_ANSWER, "About $500 billion.", [], judgment(("$500 billion", False)))
    assert not guessed.refusal_ok()


def test_summary_helpers() -> None:
    half = (PartStatus.ANSWERED, PartStatus.IGNORED)
    results = [
        result(H20, "$60 million [1].", [1], judgment(("a", True), ("b", True))),
        result(H20, "$60 million [1].", [1], judgment(("a", True), ("b", False), statuses=half)),
        result(
            NO_ANSWER, "Not in the filings.", [], judgment(statuses=(PartStatus.NOT_IN_FILINGS,))
        ),
    ]
    assert share([True, False, None, True]) == (2, 3)
    assert mean_faithfulness(results) == pytest.approx(0.75)  # (1 + 0.5) / 2; refusal skipped
    assert mean_completeness(results) == pytest.approx(0.75)  # (1 + 0.5) / 2; answerable only


def test_golden_set_facts_and_complex_questions() -> None:
    cases = load_cases(GOLDEN_DIR / "nvda_10k.json")
    with_facts = [case for case in cases if case.facts]
    assert len(with_facts) >= 5
    assert all(case.evidence for case in with_facts)
    assert all(fact.strip() for case in with_facts for fact in case.facts)
    assert any(", and " in case.question and len(case.facts) == 2 for case in cases)
    # Every question pins its parts, so completeness doesn't depend on a model's split.
    assert all(case.parts for case in cases)
    assert all(len(case.parts) >= 2 for case in cases if ", and " in case.question)


# --- the whole command, against a real Postgres -----------------------------------------------


@needs_db
def test_eval_answers_command(
    judges: RuleJudges,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())
    (tmp_path / "tiny.json").write_text(
        '[{"question": "Does the H20 need an export license, and what is the forecast?",'
        ' "ticker": "NVDA", "evidence": ["H20 chip"], "facts": ["export license"],'
        ' "parts": ["Does the H20 need an export license", "what is the forecast?"]},'
        ' {"question": "What will revenue be in 2030?", "ticker": "NVDA", "evidence": [],'
        ' "parts": ["revenue in 2030"]}]'
    )
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    monkeypatch.setattr(
        rerank_module, "get_chat_model", lambda *a, **k: JudgeModel(grades={"H20 chip": "9"})
    )
    answers = ScriptedChatModel(
        replies=[
            AIMessage("Selling the H20 needs an export license [1]. The filings don't say more."),
            AIMessage("The filings don't say."),
        ]
    )
    monkeypatch.setattr(generate_module, "get_chat_model", lambda *a, **k: answers)

    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    assert main(["rag", "eval-answers", "tiny"]) == 0
    out = capsys.readouterr().out
    (saved,) = (tmp_path / "data" / "evals").glob("answers-tiny-*.json")
    assert f"saved to {saved}" in out
    run = json.loads(saved.read_text())
    assert [row["refusal"] for row in run["results"]] == ["partly", "yes"]
    assert run["results"][0]["passages"][0]["source"].startswith("NVDA 10-K filed")
    claims = run["results"][0]["claims"]  # every claim with its verdict, for `rag label`
    assert claims[0] == {
        "claim": "Selling the H20 needs an export license [1].",
        "supported": True,
        "passage": 1,
    }
    lines = out.splitlines()
    h20 = next(line for line in lines if "Does the H20 need" in line)
    assert h20.split()[:5] == ["yes", "1.00", "0.50", "relevant", "partly"]
    assert any("part: what is the forecast? (not_in_filings)" in line for line in lines)
    no_answer = next(line for line in lines if "2030" in line)
    assert no_answer.split()[:5] == ["-", "-", "0.00", "none", "yes"]
    assert "correct (key facts present)    1/1  100%" in out
    assert "correct refusals (no answer)   1/1  100%" in out
    assert "false refusals (has answer)    0/1  0%" in out
    assert "partial refusals               1" in out


# --- golden parts: required for answer evals, drafted by the splitter --------------------------


def test_save_cases_round_trips_and_keeps_the_file_readable(tmp_path: Any) -> None:
    path = tmp_path / "set.json"
    cases = [
        Case("Q one?", "NVDA", ["e"], ["f"], ["part a", "part b"]),
        Case("Q two?", "AMD", [], [], []),
    ]
    save_cases(path, cases)
    assert load_cases(path) == cases
    assert path.read_text().splitlines()[1] == '  {"question": "Q one?",'


def test_eval_answers_refuses_questions_without_parts(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "set.json").write_text('[{"question": "Q?", "ticker": "NVDA", "evidence": ["e"]}]')
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)
    assert main(["rag", "eval-answers", "set"]) == 1
    err = capsys.readouterr().err
    assert "1 questions in set have no parts" in err
    assert "make rag-golden-parts GOLDEN=set" in err


def test_golden_parts_drafts_only_the_missing_parts(
    judges: RuleJudges,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "set.json"
    save_cases(
        path,
        [
            Case("Revenue, and margin?", "NVDA", ["e"]),  # no parts: drafted
            Case("Risks?", "NVDA", ["e"], [], ["the main risks"]),  # reviewed: kept as is
        ],
    )
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)

    assert main(["rag", "golden-parts", "set"]) == 0
    cases = load_cases(path)
    assert cases[0].parts == ["Revenue", "margin?"]  # the fake splitter splits at ", and "
    assert cases[1].parts == ["the main risks"]
    assert [schema for _, schema, _ in judges.calls] == ["Parts"]  # one call, fast tier
    assert judges.calls[0][0] == "fast"
    assert "Review the diff" in capsys.readouterr().out

    assert main(["rag", "golden-parts", "set"]) == 0  # second run: nothing left to draft
    assert "Nothing to do" in capsys.readouterr().out
