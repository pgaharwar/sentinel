"""RAG step 8 (evaluate): evidence matching, relevance per stage, and the metrics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import psycopg
import pytest

from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import evaluate as evaluate_module
from sentinel.rag import rerank as rerank_module
from sentinel.rag import store
from sentinel.rag.evaluate import (
    GOLDEN_DIR,
    STAGES,
    Case,
    CaseResult,
    evaluate_case,
    hit_rate,
    is_relevant,
    load_cases,
    mean_reciprocal_rank,
    missing_tickers,
    ndcg_at,
    precision_at,
    recall_at,
    relevant_chunk_ids,
    scored,
)
from test_rag_rerank import JudgeModel
from test_rag_search import corpus, store_corpus  # noqa: F401  (corpus is a fixture)
from test_rag_store import conn, database_url, needs_db  # noqa: F401  (conn is a fixture)

H20 = Case("How much H20 revenue?", "NVDA", ["$60 million in H20 revenue"])
NO_ANSWER = Case("Revenue in 2030?", "NVDA", [])


def result(case: Case, ranked: str, total_relevant: int = 1) -> CaseResult:
    """A result whose lists (every stage the same) are written as text: "x" relevant, "." not."""
    flags = [mark == "x" for mark in ranked]
    return CaseResult(case, dict.fromkeys(STAGES, flags), total_relevant, best_grade=5.0)


def test_evidence_matches_ignoring_case_and_spacing() -> None:
    assert is_relevant("We generated approximately $60 MILLION in\nH20  revenue.", H20)
    assert not is_relevant("We generated H20 revenue.", H20)
    assert not is_relevant("anything at all", NO_ANSWER)  # no evidence: nothing matches


def test_any_evidence_phrase_counts() -> None:
    case = Case("q", "NVDA", ["compliance burdens", "shifting and expanding export control"])
    assert is_relevant("...a series of shifting and expanding export controls...", case)


def test_rank_is_the_first_relevant_position() -> None:
    outcome = result(H20, ".x.x")
    assert outcome.rank("fused") == 2
    assert result(H20, "....").rank("fused") is None


def test_hit_rate_and_mrr() -> None:
    results = [result(H20, "x"), result(H20, "...x"), result(H20, "......." + "x"), result(H20, "")]
    assert hit_rate(results, "fused") == 0.5  # ranks 1 and 4 are in the top 5
    assert hit_rate(results, "fused", k=20) == 0.75
    assert mean_reciprocal_rank(results, "fused") == pytest.approx((1 + 1 / 4 + 1 / 8) / 4)
    assert hit_rate([], "fused") == 0.0 and mean_reciprocal_rank([], "fused") == 0.0


def test_recall_counts_every_relevant_passage() -> None:
    # The fact is in 3 chunks; 2 of them made the top 5.
    assert recall_at([result(H20, "x.x..x", total_relevant=3)], "fused") == pytest.approx(2 / 3)
    assert recall_at([result(H20, "x.x..x", total_relevant=3)], "fused", k=20) == 1.0


def test_precision_is_the_relevant_share_of_the_top_k() -> None:
    assert precision_at([result(H20, "x.x..")], "fused") == pytest.approx(2 / 5)
    assert precision_at([result(H20, "x")], "fused") == pytest.approx(1 / 5)  # the best for 1


def test_ndcg_rewards_relevant_passages_ranked_first() -> None:
    assert ndcg_at([result(H20, "x....")], "fused") == pytest.approx(1.0)
    # one relevant passage at rank 2: 1/log2(3) out of an ideal 1/log2(2) = 1
    assert ndcg_at([result(H20, ".x...")], "fused") == pytest.approx(0.6309, abs=1e-4)
    # two relevant passages, at ranks 1 and 3; ideal is ranks 1 and 2
    ideal = 1 + 1 / 1.5849625
    assert ndcg_at([result(H20, "x.x..", 2)], "fused") == pytest.approx((1 + 0.5) / ideal)
    assert ndcg_at([result(H20, ".....")], "fused") == 0.0


def test_unscorable_questions_are_left_out_of_every_metric() -> None:
    no_answer = result(NO_ANSWER, ".....", total_relevant=0)
    broken_phrase = result(H20, ".....", total_relevant=0)  # no stored chunk has the evidence
    good = result(H20, "x....")
    results = [no_answer, broken_phrase, good]
    assert scored(results) == [good]
    assert hit_rate(results, "fused") == 1.0
    assert ndcg_at(results, "fused") == 1.0


def test_the_shipped_golden_set_is_well_formed() -> None:
    cases = load_cases(GOLDEN_DIR / "nvda_10k.json")
    assert len(cases) >= 10
    assert all(case.ticker == "NVDA" and case.question.endswith("?") for case in cases)
    assert all(all(phrase.strip() for phrase in case.evidence) for case in cases)
    assert any(not case.evidence for case in cases)  # at least one the filing can't answer


def test_eval_command_names_the_sets_it_has(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["rag", "eval", "no_such_set"]) == 1
    assert "Available: nvda_10k" in capsys.readouterr().err


# --- against a real Postgres --------------------------------------------------------------

LICENSE = Case("export license for the H20", "NVDA", ["H20 chip"])


@needs_db
async def test_evaluate_case_records_the_rank_at_every_stage(
    corpus: psycopg.AsyncConnection[Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = JudgeModel(grades={"H20 chip": "9"})
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: judge)
    settings = Settings(_env_file=None, embedding_model="fake:hash")
    outcome = await evaluate_case(corpus, LICENSE, settings)
    assert set(outcome.relevant) == set(STAGES)
    assert outcome.total_relevant == 1  # only one stored chunk says "H20 chip"
    assert outcome.rank("keyword") == 1  # "H20" and "license" are both in that chunk
    assert outcome.rank("reranked") == 1 and outcome.best_grade == 9.0
    assert len(judge.prompts) == 4  # every NVDA candidate graded, not only the top 5


@needs_db
def test_eval_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())  # a plain (not async) test, because the command runs its own loop
    golden = [
        {"question": "export license for the H20", "ticker": "NVDA", "evidence": ["H20 chip"]},
        {"question": "What will revenue be in 2030?", "ticker": "NVDA", "evidence": []},
    ]
    (tmp_path / "tiny.json").write_text(json.dumps(golden))
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    # The prompt holds the question too: every passage for the 2030 question grades 2.
    judge = JudgeModel(grades={"2030": "2", "H20 chip": "9"})
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: judge)

    assert main(["rag", "eval", "tiny"]) == 0
    out = capsys.readouterr().out
    assert "golden set: tiny (2 questions, 1 with an answer)" in out
    assert "#1     9   1  export license for the H20" in out
    assert "(no answer in the filing)" in out
    rows = {line.split()[0]: line.split()[1:] for line in out.splitlines() if line.strip()}
    # hit@5, MRR, recall@5, precision@5 (1 relevant of 5), nDCG@5, found in 20
    assert rows["reranked"] == ["100%", "1.00", "100%", "20%", "1.00", "100%"]
    assert "scored over 1 questions" in out
    assert "best grade for questions the filing can't answer: 2" in out


@needs_db
async def test_missing_tickers_by_ticker_and_model(
    corpus: psycopg.AsyncConnection[Any],  # noqa: F811
) -> None:
    cases = [H20, Case("q", "AMD", ["x"]), Case("q", "TSLA", ["x"])]
    assert await missing_tickers(corpus, cases, "fake:hash") == ["TSLA"]
    # Chunks embedded with another model can't be compared with this model's vectors.
    assert await missing_tickers(corpus, cases, "openai:other") == ["AMD", "NVDA", "TSLA"]


@needs_db
async def test_missing_tickers_when_nothing_was_ever_stored(
    conn: psycopg.AsyncConnection[Any],  # noqa: F811
) -> None:
    await conn.execute("DROP TABLE chunks")
    await conn.commit()
    assert await missing_tickers(conn, [H20], "fake:hash") == ["NVDA"]
    await conn.execute("SELECT 1")  # the connection is still usable afterwards


@needs_db
def test_eval_command_stops_when_nothing_is_stored(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")

    asyncio.run(setup())  # a plain (not async) test, because the command runs its own loop
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    assert main(["rag", "eval", "nvda_10k"]) == 1
    captured = capsys.readouterr()
    assert "no chunks for NVDA embedded with fake:hash" in captured.err
    assert "make rag-store T=NVDA" in captured.err
    assert captured.out == ""  # no table of empty results


@needs_db
async def test_relevant_chunk_ids_finds_every_stored_copy(
    corpus: psycopg.AsyncConnection[Any],  # noqa: F811
) -> None:
    export = Case("q", "NVDA", ["export"])  # in two NVDA chunks, and one AMD chunk
    ids = await relevant_chunk_ids(corpus, export, "fake:hash")
    assert ids == {"NVDA_10-K_2025-02-26_I-1A_001", "NVDA_10-K_2025-02-26_I-1A_002"}
    assert await relevant_chunk_ids(corpus, export, "openai:other") == set()
    assert await relevant_chunk_ids(corpus, NO_ANSWER, "fake:hash") == set()


@needs_db
def test_eval_command_flags_evidence_no_chunk_contains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())
    golden = [{"question": "H20 revenue?", "ticker": "NVDA", "evidence": ["$999 trillion"]}]
    (tmp_path / "typo.json").write_text(json.dumps(golden))
    monkeypatch.setattr(evaluate_module, "GOLDEN_DIR", tmp_path)
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: JudgeModel(grades={}))

    assert main(["rag", "eval", "typo"]) == 0
    out = capsys.readouterr().out
    assert "(! evidence is in no stored chunk: check the phrase)" in out
    assert "scored over 0 questions" in out
