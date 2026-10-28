"""Chat model factory.

Every LLM call in Sentinel goes through ``get_chat_model(tier)``, so the provider, model and
reasoning effort are configuration (see ``config.py``), never hard-coded in graph nodes.

- ``openai:...`` / ``anthropic:...`` / any ``init_chat_model`` provider: a real model.
- ``fake:<label>``: a deterministic echo model for tests and offline development. No key, no cost.

Reasoning effort is validated against the model's LangChain profile when it declares its
supported levels (e.g. gpt-6-luna: none/low/medium/high/xhigh/max), so a typo fails at startup
instead of on the first request.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from sentinel.config import PROVIDER_KEY_ENV, ReasoningEffort, Settings, Tier, get_settings

FAKE_PROVIDER = "fake"


class ModelConfigError(ValueError):
    """The configured model or reasoning effort is invalid. Raised before any API call."""


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to build a chat model. Frozen, so it can be a cache key."""

    model: str
    reasoning_effort: ReasoningEffort | None
    timeout_s: float
    max_retries: int

    @property
    def provider(self) -> str:
        return self.model.split(":", 1)[0]


class EchoChatModel(BaseChatModel):
    """Deterministic stand-in for a real model: replies ``[<label>] <last user message>``.

    Supports streaming (word by word) so streaming endpoints can be tested without a key.
    """

    label: str = "fake"

    @property
    def _llm_type(self) -> str:
        return "sentinel-echo"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """The echo model never calls tools, so binding them changes nothing."""
        return self

    def _reply(self, messages: Sequence[BaseMessage]) -> str:
        question = next((m.text for m in reversed(messages) if isinstance(m, HumanMessage)), "")
        return f"[{self.label}] {question}".strip()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._reply(messages)
        n_in = sum(len(m.text.split()) for m in messages)
        n_out = len(text.split())
        message = AIMessage(
            content=text,
            response_metadata={"model_name": self.label},  # usage counters key on it
            usage_metadata={
                "input_tokens": n_in,
                "output_tokens": n_out,
                "total_tokens": n_in + n_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for i, word in enumerate(self._reply(messages).split(" ")):
            token = word if i == 0 else f" {word}"
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)  # lets LangGraph stream it
            yield chunk


def supported_efforts(model: BaseChatModel) -> tuple[str, ...] | None:
    """Reasoning-effort levels the model's LangChain profile declares, or None if unknown."""
    profile = getattr(model, "profile", None)
    if not isinstance(profile, Mapping):
        return None
    levels = profile.get("reasoning_effort_levels")
    return tuple(levels) if isinstance(levels, list | tuple) and levels else None


@lru_cache(maxsize=32)
def build_chat_model(spec: ModelSpec) -> BaseChatModel:
    """Build (and cache) a chat model for a spec. Raises ModelConfigError on a bad effort."""
    if spec.provider == FAKE_PROVIDER:
        return EchoChatModel(label=spec.model)

    kwargs: dict[str, Any] = {"timeout": spec.timeout_s, "max_retries": spec.max_retries}
    if spec.reasoning_effort is not None:
        kwargs["reasoning_effort"] = spec.reasoning_effort
    try:
        model = init_chat_model(spec.model, **kwargs)
    except (ValueError, ImportError) as exc:
        raise ModelConfigError(f"cannot build model {spec.model!r}: {exc}") from exc
    if not isinstance(model, BaseChatModel):
        raise ModelConfigError(f"{spec.model!r} did not resolve to a chat model")

    levels = supported_efforts(model)
    if spec.reasoning_effort is not None and levels and spec.reasoning_effort not in levels:
        raise ModelConfigError(
            f"{spec.model} supports reasoning effort {list(levels)}, got {spec.reasoning_effort!r}"
        )
    return model


def spec_for(
    tier: Tier,
    settings: Settings | None = None,
    *,
    reasoning_effort: ReasoningEffort | None = None,
) -> ModelSpec:
    """The spec for a tier; ``reasoning_effort`` overrides the tier's configured effort."""
    s = settings or get_settings()
    return ModelSpec(
        model=s.model_for(tier),
        reasoning_effort=reasoning_effort if reasoning_effort is not None else s.effort_for(tier),
        timeout_s=s.model_timeout_s,
        max_retries=s.model_max_retries,
    )


def get_chat_model(
    tier: Tier = Tier.FAST,
    *,
    reasoning_effort: ReasoningEffort | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    """The one entry point graph nodes use to get a model."""
    return build_chat_model(spec_for(tier, settings, reasoning_effort=reasoning_effort))


def check_model_config(settings: Settings | None = None) -> None:
    """Build every tier's model once, so a bad model id or an effort the model doesn't support
    fails at startup instead of on the first request. Raises ``ModelConfigError``. The models
    are cached, so this also makes the first request faster."""
    for tier in Tier:
        build_chat_model(spec_for(tier, settings))


def missing_provider_keys(settings: Settings | None = None) -> list[str]:
    """Environment variables that configured providers need but that are not set."""
    s = settings or get_settings()
    missing = []
    for provider in sorted(s.providers()):
        env_var = PROVIDER_KEY_ENV.get(provider, f"{provider.upper()}_API_KEY")
        if env_var and not os.environ.get(env_var):
            missing.append(env_var)
    return missing
