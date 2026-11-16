from __future__ import annotations

import os

import langfuse.langchain
import pytest
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import RunnableLambda

from sentinel.config import Settings
from sentinel.models import EchoChatModel
from sentinel.observability import new_trace_handler, run_config, total_usage

ENV_VAR = "LANGFUSE_TRACING_ENVIRONMENT"


@pytest.fixture
def tracing_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing keys present, no real Langfuse client, and no environment set yet."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv(ENV_VAR, "placeholder")  # recorded, so it's restored after the test
    monkeypatch.delenv(ENV_VAR)
    monkeypatch.setattr(langfuse.langchain, "CallbackHandler", lambda: object())


def test_trace_environment_follows_sentinel_env(tracing_on: None) -> None:
    assert new_trace_handler(Settings(_env_file=None, env="dev", tracing_enabled=True))
    assert os.environ[ENV_VAR] == "dev"


def test_explicit_langfuse_environment_wins(
    tracing_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, "staging")
    new_trace_handler(Settings(_env_file=None, env="dev", tracing_enabled=True))
    assert os.environ[ENV_VAR] == "staging"


def test_no_handler_and_no_environment_when_tracing_is_off(tracing_on: None) -> None:
    assert new_trace_handler(Settings(_env_file=None, tracing_enabled=False)) is None
    assert ENV_VAR not in os.environ


async def test_usage_counts_model_calls_made_inside_other_steps() -> None:
    # A tool that calls a model (like search_filings calling the reranker) doesn't pass the
    # config on by hand; LangChain hands it down, so the run's usage counter still sees the call.
    usage = UsageMetadataCallbackHandler()
    model = EchoChatModel(label="fake:a")

    async def tool_that_calls_a_model(question: str) -> str:
        return (await model.ainvoke(question)).text  # no config passed here

    config = run_config(Settings(_env_file=None), run_name="t", user_id="u", usage=usage)
    await RunnableLambda(tool_that_calls_a_model).ainvoke("one two", config=config)  # 2 in, 3 out
    await model.ainvoke("three", config=config)  # 1 in, 2 out
    assert total_usage(usage) == {"input_tokens": 3, "output_tokens": 5, "total_tokens": 8}
    assert usage in config["callbacks"]


def test_usage_is_zero_when_nothing_was_called() -> None:
    assert total_usage(UsageMetadataCallbackHandler())["total_tokens"] == 0


def test_run_config_leaves_out_ids_it_does_not_have() -> None:
    # Langfuse warns about every None metadata value, once per run (noise in `agent eval`).
    settings = Settings(_env_file=None)
    bare = run_config(settings, run_name="t", user_id="u")
    assert "request_id" not in bare["metadata"]
    assert "langfuse_session_id" not in bare["metadata"]
    full = run_config(settings, run_name="t", user_id="u", request_id="r1", session_id="s1")
    assert full["metadata"]["request_id"] == "r1"
    assert full["metadata"]["langfuse_session_id"] == "s1"
