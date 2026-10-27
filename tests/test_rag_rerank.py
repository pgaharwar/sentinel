"""RAG step 6 (rerank): a model grades each search result, and the results are reordered."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from sentinel.cli import main
from sentinel.config import Settings, get_settings
from sentinel.rag import rerank as rerank_module
from sentinel.rag import store
from sentinel.rag.rerank import parse_grade, rerank
from sentinel.rag.search import Hit
from test_rag_search import store_corpus
from test_rag_store import database_url, needs_db


class JudgeModel(BaseChatModel):
    """A fake reranker: grades a passage by which phrase it contains, and records its prompts."""

    grades: dict[str, str]  # phrase in the passage -> the model's reply
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "judge"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = messages[-1].text
        self.prompts.append(prompt)
        reply = next((r for phrase, r in self.grades.items() if phrase in prompt), "0")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(reply))])


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> JudgeModel:
    model = JudgeModel(
        grades={"$60 million in H20": "9", "H20 chip": "7", "Gaming": "1", "foundries": "?"}
    )
    monkeypatch.setattr(rerank_module, "get_chat_model", lambda *a, **k: model)
    return model


def hit(chunk_id: str, text: str, score: float = 0.03) -> Hit:
    return Hit(chunk_id, score, "NVDA", "10-K", "2026-02-25", "1A", "Risk Factors", "url", text)


SETTINGS = Settings(_env_file=None)


async def test_rerank_puts_the_direct_answer_first(judge: JudgeModel) -> None:
    hits = [
        hit("a", "Gaming revenue rose."),
        hit("b", "Sales of the H20 chip require a license."),
        hit("c", "We generated approximately $60 million in H20 revenue under those licenses."),
    ]
    reranked = await rerank("How much H20 revenue?", hits, SETTINGS, top=2)
    assert [(h.id, h.score) for h in reranked] == [("c", 9.0), ("b", 7.0)]
    assert reranked[0].text == hits[2].text  # the hit itself is unchanged, only re-scored


async def test_each_prompt_holds_the_question_and_one_passage(judge: JudgeModel) -> None:
    await rerank("Who makes the chips?", [hit("a", "Gaming revenue rose.")], SETTINGS)
    (prompt,) = judge.prompts
    assert "Question: Who makes the chips?" in prompt
    assert "Gaming revenue rose." in prompt and "NVDA's 10-K, Risk Factors" in prompt


async def test_equal_grades_keep_the_search_order(judge: JudgeModel) -> None:
    hits = [hit("first", "Gaming one."), hit("second", "Gaming two."), hit("third", "Gaming 3.")]
    reranked = await rerank("q", hits, SETTINGS)
    assert [h.id for h in reranked] == ["first", "second", "third"]


async def test_a_reply_without_a_grade_sinks_the_passage(judge: JudgeModel) -> None:
    hits = [hit("confused", "We rely on foundries."), hit("ok", "Gaming revenue rose.")]
    reranked = await rerank("q", hits, SETTINGS)
    assert [(h.id, h.score) for h in reranked] == [("ok", 1.0), ("confused", 0.0)]


async def test_nothing_to_rerank_makes_no_model_calls(judge: JudgeModel) -> None:
    assert await rerank("q", [], SETTINGS) == []
    assert judge.prompts == []


@pytest.mark.parametrize(
    ("reply", "grade"),
    [("7", 7), ("Score: 8/10", 8), (" 10\n", 10), ("42", 10), ("no idea", 0), ("", 0)],
)
def test_parse_grade(reply: str, grade: int) -> None:
    assert parse_grade(reply) == grade


@needs_db
def test_rerank_command(
    judge: JudgeModel, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def setup() -> None:
        async with await store.connect(database_url()) as connection:
            await connection.execute("DROP TABLE IF EXISTS chunks")
            await store.create_schema(connection)
            await store_corpus(connection)

    asyncio.run(setup())  # a plain (not async) test, because the command runs its own loop
    monkeypatch.setenv("SENTINEL_DATABASE_URL", database_url())
    get_settings.cache_clear()
    assert main(["rag", "rerank", "export license for the H20", "--ticker", "NVDA"]) == 0
    out = capsys.readouterr().out
    assert "reranker: fake:fast, one call per candidate" in out
    lines = out.split("the result to use\n")[1].splitlines()
    assert "NVDA_10-K_2025-02-26_I-1A_002" in lines[1]  # the H20 chunk, graded 7
    assert lines[1].split()[:2] == ["1", "7"]
    assert len(judge.prompts) == 4  # every NVDA chunk search found was graded once
