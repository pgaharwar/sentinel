from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from sentinel.config import Settings, Tier
from sentinel.models import (
    EchoChatModel,
    ModelConfigError,
    ModelSpec,
    build_chat_model,
    get_chat_model,
    missing_provider_keys,
    spec_for,
)


def spec(model: str, effort: str | None) -> ModelSpec:
    return ModelSpec(model=model, reasoning_effort=effort, timeout_s=30, max_retries=1)  # type: ignore[arg-type]


def test_fake_tiers_echo_the_question() -> None:
    fast = get_chat_model(Tier.FAST)
    assert isinstance(fast, EchoChatModel)
    assert fast.invoke([HumanMessage("hello")]).text == "[fake:fast] hello"
    assert get_chat_model(Tier.STRONG).invoke([HumanMessage("hi")]).text == "[fake:strong] hi"


def test_request_effort_overrides_tier_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_FAST_REASONING_EFFORT", "low")
    s = Settings(_env_file=None)
    assert spec_for(Tier.FAST, s).reasoning_effort == "low"
    assert spec_for(Tier.FAST, s, reasoning_effort="high").reasoning_effort == "high"


def test_reasoning_effort_reaches_openai_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model = build_chat_model(spec("openai:gpt-6-luna", "low"))
    assert type(model).__name__ == "ChatOpenAI"
    assert model.reasoning_effort == "low"  # type: ignore[attr-defined]


def test_reasoning_effort_reaches_anthropic_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    model = build_chat_model(spec("anthropic:claude-sonnet-5-5", "medium"))
    assert type(model).__name__ == "ChatAnthropic"
    assert model.reasoning_effort == "medium"  # type: ignore[attr-defined]


def test_effort_the_model_does_not_support_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # gpt-6-luna's profile lists none/low/medium/high/xhigh/max, not "minimal"
    with pytest.raises(ModelConfigError, match="supports reasoning effort"):
        build_chat_model(spec("openai:gpt-6-luna", "minimal"))


def test_missing_keys_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_FAST_MODEL", "openai:gpt-6-luna")
    monkeypatch.setenv("SENTINEL_STRONG_MODEL", "anthropic:claude-sonnet-5-5")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert missing_provider_keys(Settings(_env_file=None)) == [
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ]


def test_fake_tiers_need_no_keys() -> None:
    assert missing_provider_keys() == []
