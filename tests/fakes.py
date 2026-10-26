"""Test doubles: a scripted chat model and recorded data-source responses."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted replies in order and records what it was asked.

    `tool_choices` records the tool_choice of each bind_tools call, so tests can check that
    the last round forbids tool calls.
    """

    replies: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    tool_choices: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.tool_choices.append(tool_choice)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(messages)
        reply = self.replies.pop(0) if self.replies else AIMessage("(end of script)")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name: str, call_id: str = "call_1", **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class Outcomes(list[Any]):
    """Responses for successive requests to one URL (for retry tests): JSON, status or error."""


def mock_transport(
    routes: dict[str, Any], log: list[httpx.Request] | None = None
) -> httpx.MockTransport:
    """Answer requests by URL path. A value is a JSON body, a str (HTML), an int status, an
    exception, or
    `Outcomes([...])` to answer successive requests differently."""

    def handler(request: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(request)
        answer = routes.get(request.url.path)
        if isinstance(answer, Outcomes):
            answer = answer.pop(0)
        if answer is None:
            return httpx.Response(404)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer)
        if isinstance(answer, str):
            return httpx.Response(200, text=answer)  # an HTML document
        return httpx.Response(200, json=answer)

    return httpx.MockTransport(handler)
