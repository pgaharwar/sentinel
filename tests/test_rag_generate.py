"""RAG step 7 (generate): retrieve passages, answer from them, and read back the citations."""

from __future__ import annotations

import asyncio
from typing import Any

import psycopg
import pytest
from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel
from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import generate as generate_module
from sentinel.rag import rerank as rerank_module
from sentinel.rag import store
from sentinel.rag.generate import NOTHING_FOUND, cited_numbers, format_passages, generate
from sentinel.rag.retrieve import retrieve
from sentinel.rag.search import Hit
from test_rag_rerank import JudgeModel
from test_rag_search import corpus, store_corpus  # noqa: F401  (corpus is a fixture)
from test_rag_store import conn, database_url, needs_db  # noqa: F401  (conn is a fixture)

SETTINGS = Settings(_env_file=None)


def hit(chunk_id: str, text: str, item: str = "1A") -> Hit:
    return Hit(chunk_id, 10.0, "NVDA", "10-K", "2026-02-25", item, "Risk Factors", "url", text)


def answering_model(monkeypatch: pytest.MonkeyPatch, text: str) -> ScriptedChatModel:
    usage = {"input_tokens": 120, "output_tokens": 15, "total_tokens": 135}
    model = ScriptedChatModel(replies=[AIMessage(text, usage_metadata=usage)])
    monkeypatch.setattr(generate_module, "get_chat_model", lambda *a, **k: model)
    return model


def test_passages_are_numbered_and_labelled_with_their_source() -> None:
    text = format_passages([hit("a", "Export controls."), hit("b", "H20 revenue.", item="7")])
    assert text == (
        "[1] NVDA 10-K filed 2026-02-25, Item 1A (Risk Factors)\nExport controls.\n\n"
        "[2] NVDA 10-K filed 2026-02-25, Item 7 (Risk Factors)\nH20 revenue."
    )


@pytest.mark.parametrize(
    ("answer", "cited"),
    [
        ("About $60 million [2].", [2]),
        ("Licences were required [1][3], and revenue was small [2].", [1, 2, 3]),
        ("Both say so [1, 3].", [1, 3]),
        ("No citations here.", []),
        ("Fiscal 2026 [2] and [2] again.", [2]),
    ],
)
def test_cited_numbers(answer: str, cited: list[int]) -> None:
    assert cited_numbers(answer) == cited


async def test_generate_sends_the_rules_passages_and_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = answering_model(monkeypatch, "About $60 million in H20 revenue [2].")
    hits = [hit("a", "Export controls."), hit("b", "We generated $60 million in H20 revenue.")]
    answer = await generate("How much H20 revenue?", hits, SETTINGS)

    system, human = model.calls[0]
    assert "using only the numbered passages" in system.text
    assert "[2] NVDA 10-K filed 2026-02-25" in human.text
    assert human.text.endswith("Question: How much H20 revenue?")
    assert answer.cited == [2] and answer.sources == hits
    assert (answer.input_tokens, answer.output_tokens) == (120, 15)


async def test_no_passages_means_no_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    model = answering_model(monkeypatch, "should not be used")
    answer = await generate("Anything?", [], SETTINGS)
    assert answer.text == NOTHING_FOUND and answer.cited == []
    assert model.calls == []


@needs_db
async def test_retrieve_searches_then_reranks(
    corpus: psycopg.AsyncConnection[Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = JudgeModel(grades={"H20 chip": "9", "foundries": "6"})
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: judge)
    settings = Settings(_env_file=None, embedding_model="fake:hash")
    passages = await retrieve(corpus, "export controls", settings, ticker="NVDA", top=2)
    assert [(p.id, p.score) for p in passages] == [
        ("NVDA_10-K_2025-02-26_I-1A_002", 9.0),
        ("NVDA_10-K_2025-02-26_I-1_001", 6.0),
    ]
    assert len(judge.prompts) == 4  # every NVDA candidate was graded


@needs_db
def test_answer_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())  # a plain (not async) test, because the command runs its own loop
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    judge = JudgeModel(grades={"H20 chip": "9"})
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: judge)
    answering_model(monkeypatch, "Selling the H20 needs an export license [1]. See also [7].")

    assert main(["rag", "answer", "Does the H20 need a license?", "--ticker", "NVDA"]) == 0
    out = capsys.readouterr().out
    assert "passages: 4 (search 20, rerank, keep 5)" in out
    assert "120 tokens in, 15 out" in out
    assert "Selling the H20 needs an export license [1]." in out
    assert "[1] cited      grade  9  NVDA 10-K filed 2025-02-26, Item 1A (Risk Factors)" in out
    assert "[2] not cited" in out
    assert "warning: the answer cites [7], but there are only 4" in out
