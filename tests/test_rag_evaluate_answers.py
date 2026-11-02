"""RAG step 8, part 2: judging answers (claims, relevance, refusals) and scoring them."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda

from fakes import ScriptedChatModel
from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import evaluate as evaluate_module
from sentinel.rag import generate as generate_module
from sentinel.rag import judge as judge_module
from sentinel.rag import rerank as rerank_module
from sentinel.rag import store
from sentinel.rag.evaluate import GOLDEN_DIR, Case, load_cases
from sentinel.rag.evaluate_answers import (
    AnswerResult,
    has_fact,
    mean_faithfulness,
    mean_relevance,
    share,
)
from sentinel.rag.judge import (
    Claim,
    Judgment,
    SentenceCheck,
    judge_answer,
    missing_sentences,
    split_sentences,
)
from sentinel.rag.search import Hit
from test_rag_rerank import JudgeModel
from test_rag_search import store_corpus
from test_rag_store import database_url, needs_db

SETTINGS = Settings(_env_file=None)
H20 = Case("How much H20 revenue?", "NVDA", ["$60 million in H20 revenue"], ["$60 million"])
NO_ANSWER = Case("Revenue in 2030?", "NVDA", [])


def passage(text: str) -> Hit:
    return Hit("id", 10.0, "NVDA", "10-K", "2026-02-25", "7", "MD&A", "url", text)


def judgment(*claims: tuple[str, bool], relevance: int = 2, refusal: bool = False) -> Judgment:
    checks = [
        SentenceCheck(sentence=n, claims=[Claim(text=text, supported=ok, passage=1)])
        for n, (text, ok) in enumerate(claims, start=1)
    ]
    return Judgment(sentences=checks, relevance=relevance, refusal=refusal)


class FakeJudge:
    """Stands in for the strong-tier model: `with_structured_output` returns a canned verdict
    and records the messages it was given."""

    def __init__(self, verdict: Callable[[list[BaseMessage]], Judgment]) -> None:
        self.verdict = verdict
        self.calls: list[list[BaseMessage]] = []

    def with_structured_output(self, schema: type) -> RunnableLambda[Any, Judgment]:
        assert schema is Judgment

        def run(messages: list[BaseMessage]) -> Judgment:
            self.calls.append(messages)
            return self.verdict(messages)

        return RunnableLambda(run)


# --- the judge ---------------------------------------------------------------------------------


def test_split_sentences_handles_lines_lists_and_citations() -> None:
    answer = "NVIDIA made $60 million [1]. It needed licenses [2].\n- A third point.\n\n"
    assert split_sentences(answer) == [
        "NVIDIA made $60 million [1].",
        "It needed licenses [2].",
        "A third point.",
    ]
    assert split_sentences("") == []


def test_faithfulness_is_supported_claims_over_all_claims() -> None:
    verdict = judgment(("$60 million in H20 revenue", True), ("the government takes 15%", False))
    assert verdict.faithfulness() == 0.5
    assert verdict.unsupported() == ["the government takes 15%"]
    assert judgment(refusal=True).faithfulness() is None  # a refusal makes no claims


def test_missing_sentences_catches_what_the_judge_left_out() -> None:
    verdict = judgment(("a", True))  # only sentence 1 accounted for
    assert missing_sentences(verdict, 3) == [2, 3]


async def test_judge_sees_the_question_passages_and_numbered_sentences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeJudge(lambda _: judgment(("$60 million", True), ("15%", False)))
    tiers: list[object] = []
    monkeypatch.setattr(
        judge_module, "get_chat_model", lambda tier, **k: tiers.append(tier) or fake
    )
    answer = "NVIDIA made $60 million [1]. The government takes 15% [1]. Ask me more."
    verdict, skipped = await judge_answer(
        "How much H20 revenue?",
        [passage("We generated $60 million in H20 revenue.")],
        answer,
        SETTINGS,
    )
    assert tiers == ["strong"]
    system, human = fake.calls[0]
    assert "strict fact-checker" in system.text
    assert "Question: How much H20 revenue?" in human.text
    assert "[1] NVDA 10-K filed 2026-02-25, Item 7 (MD&A)" in human.text
    assert "[3] Ask me more." in human.text  # sentences numbered by code
    assert verdict.faithfulness() == 0.5
    assert skipped == [3]


# --- scoring an answer -------------------------------------------------------------------------


def result(case: Case, answer: str, cited: list[int], verdict: Judgment) -> AnswerResult:
    sources = [passage("We generated approximately $60 million in H20 revenue."), passage("Other.")]
    return AnswerResult(case, answer, sources, cited, verdict, skipped=[], seconds=1.0)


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
    bad = result(H20, "Revenue was small [7].", [7], judgment(refusal=True, relevance=0))
    assert bad.correct() is False  # "$60 million" is missing
    assert not bad.citations_valid()  # there are only 2 passages
    assert bad.cites_relevant() is False
    assert not bad.refusal_ok()  # refused, but the filing does answer it


def test_unanswerable_questions_should_be_refused() -> None:
    refused = result(NO_ANSWER, "The filings don't say.", [], judgment(refusal=True))
    assert refused.refusal_ok() and refused.correct() is None and refused.cites_relevant() is None
    guessed = result(NO_ANSWER, "About $500 billion.", [], judgment(("$500 billion", False)))
    assert not guessed.refusal_ok()


def test_summary_helpers() -> None:
    results = [
        result(H20, "$60 million [1].", [1], judgment(("a", True), ("b", True))),
        result(H20, "$60 million [1].", [1], judgment(("a", True), ("b", False), relevance=1)),
        result(NO_ANSWER, "Not in the filings.", [], judgment(refusal=True, relevance=0)),
    ]
    assert share([True, False, None, True]) == (2, 3)
    assert mean_faithfulness(results) == pytest.approx(0.75)  # (1 + 0.5) / 2; refusal skipped
    assert mean_relevance(results) == pytest.approx(1.5)  # only questions with an answer


def test_golden_set_facts_are_only_on_answerable_questions() -> None:
    cases = load_cases(GOLDEN_DIR / "nvda_10k.json")
    with_facts = [case for case in cases if case.facts]
    assert len(with_facts) >= 5
    assert all(case.evidence for case in with_facts)
    assert all(fact.strip() for case in with_facts for fact in case.facts)


# --- the whole command, against a real Postgres -----------------------------------------------


@needs_db
def test_eval_answers_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())
    golden = tmp_path / "tiny.json"
    golden.write_text(
        '[{"question": "Does the H20 need an export license?", "ticker": "NVDA",'
        ' "evidence": ["H20 chip"], "facts": ["export license"]},'
        ' {"question": "What will revenue be in 2030?", "ticker": "NVDA", "evidence": []}]'
    )
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    monkeypatch.setattr(
        rerank_module, "get_chat_model", lambda *a, **k: JudgeModel(grades={"H20 chip": "9"})
    )
    answers = ScriptedChatModel(
        replies=[
            AIMessage("Yes, selling the H20 needs an export license [1]."),
            AIMessage("The filings don't say."),
        ]
    )
    monkeypatch.setattr(generate_module, "get_chat_model", lambda *a, **k: answers)

    def verdict(messages: list[BaseMessage]) -> Judgment:
        if "2030" in messages[-1].text:
            return Judgment(
                sentences=[SentenceCheck(sentence=1, claims=[])], relevance=0, refusal=True
            )
        return judgment(("H20 needs an export license", True))

    monkeypatch.setattr(judge_module, "get_chat_model", lambda *a, **k: FakeJudge(verdict))

    assert main(["rag", "eval-answers", "tiny"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    h20 = next(line for line in lines if "Does the H20 need" in line)
    assert h20.split()[:5] == ["yes", "1.00", "2", "relevant", "no"]
    no_answer = next(line for line in lines if "2030" in line)
    assert no_answer.split()[:5] == ["-", "-", "0", "none", "yes"]
    assert "correct (key facts present)    1/1  100%" in out
    assert "correct refusals (no answer)   1/1  100%" in out
    assert "false refusals (has answer)    0/1  0%" in out
