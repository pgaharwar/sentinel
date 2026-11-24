"""Prompt versioning: Langfuse's production version, the code's copy as fallback, the CLI push."""

from __future__ import annotations

from typing import Any

import pytest

from sentinel.config import get_settings
from sentinel.prompts import Prompt, get_prompt, push_prompt


class Managed:
    def __init__(self, prompt: str, version: int, is_fallback: bool = False) -> None:
        self.prompt, self.version, self.is_fallback = prompt, version, is_fallback


class FakeLangfuse:
    def __init__(self, managed: Managed | Exception) -> None:
        self.managed = managed
        self.created: list[dict[str, Any]] = []

    def get_prompt(self, name: str, **kwargs: Any) -> Managed:
        if isinstance(self.managed, Exception):
            raise self.managed
        return self.managed

    def create_prompt(self, **kwargs: Any) -> Managed:
        self.created.append(kwargs)
        return Managed(kwargs["prompt"], 7)


@pytest.fixture
def tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("SENTINEL_TRACING_ENABLED", "true")
    get_settings.cache_clear()


def use(monkeypatch: pytest.MonkeyPatch, fake: FakeLangfuse) -> FakeLangfuse:
    monkeypatch.setattr("langfuse.get_client", lambda: fake)
    return fake


def test_without_tracing_the_code_is_the_prompt() -> None:
    assert get_prompt("agent-system", "code text", get_settings()) == Prompt(
        "agent-system", "code text", None
    )


def test_langfuse_production_version_wins(tracing: None, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLangfuse(Managed("managed text", 3)))
    prompt = get_prompt("agent-system", "code text", get_settings())
    assert (prompt.text, prompt.version) == ("managed text", 3)
    metadata = prompt.call_metadata()
    assert metadata["prompt_version"] == 3 and metadata["langfuse_prompt"] is prompt.managed


@pytest.mark.parametrize("problem", [Managed("x", 1, is_fallback=True), RuntimeError("down")])
def test_a_missing_or_unreachable_prompt_falls_back_to_the_code(
    tracing: None, monkeypatch: pytest.MonkeyPatch, problem: Any
) -> None:
    use(monkeypatch, FakeLangfuse(problem))
    prompt = get_prompt("agent-system", "code text", get_settings())
    assert (prompt.text, prompt.version) == ("code text", None)
    assert "langfuse_prompt" not in prompt.call_metadata()


def test_push_creates_a_production_version(tracing: None, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = use(monkeypatch, FakeLangfuse(Managed("x", 1)))
    assert push_prompt("agent-system", "new text") == 7
    assert fake.created == [
        {"name": "agent-system", "prompt": "new text", "labels": ["production"], "type": "text"}
    ]
