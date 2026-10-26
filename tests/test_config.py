from __future__ import annotations

import pytest
from pydantic import ValidationError

from sentinel.config import Settings, Tier


def test_defaults_are_cheap_openai_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [
        "SENTINEL_FAST_MODEL",
        "SENTINEL_FAST_REASONING_EFFORT",
        "SENTINEL_STRONG_MODEL",
        "SENTINEL_STRONG_REASONING_EFFORT",
    ]:
        monkeypatch.delenv(key, raising=False)
    s = Settings(_env_file=None)
    assert s.fast_model == "openai:gpt-6-luna"
    assert s.fast_reasoning_effort == "low"
    assert s.strong_model == "openai:gpt-6.1-sol"
    assert s.recursion_limit == 25


def test_model_and_effort_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_STRONG_MODEL", "anthropic:claude-sonnet-5-5")
    monkeypatch.setenv("SENTINEL_STRONG_REASONING_EFFORT", "high")
    s = Settings(_env_file=None)
    assert s.model_for(Tier.STRONG) == "anthropic:claude-sonnet-5-5"
    assert s.effort_for(Tier.STRONG) == "high"
    assert s.providers() == {"fake", "anthropic"}


def test_blank_effort_means_model_default() -> None:
    assert Settings(_env_file=None).effort_for(Tier.FAST) is None  # conftest sets it to ""


def test_unknown_effort_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_FAST_REASONING_EFFORT", "turbo")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("bad", ["gpt-6-luna", "openai:", ":gpt-6-luna"])
def test_model_needs_provider_prefix(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("SENTINEL_FAST_MODEL", bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_coverage_is_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_COVERAGE", " nvda, AMD,nvda ,")
    assert Settings(_env_file=None).coverage == ["NVDA", "AMD"]  # cleaned and de-duplicated
