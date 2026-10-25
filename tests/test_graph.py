from __future__ import annotations

from langchain_core.messages import HumanMessage

from sentinel.config import Tier
from sentinel.graphs.ask import SYSTEM_PROMPT, build_ask_graph
from sentinel.graphs.state import RunContext


async def test_ask_graph_answers_with_the_context_tier() -> None:
    graph = build_ask_graph()
    out = await graph.ainvoke(
        {"messages": [HumanMessage("What does AMD sell?")]},
        context=RunContext(user_id="u1", tier=Tier.STRONG),
    )
    assert out["messages"][-1].text == "[fake:strong] What does AMD sell?"
    assert len(out["messages"]) == 2  # the system prompt is not stored in state


async def test_ask_graph_defaults_to_fast_tier_without_context() -> None:
    out = await build_ask_graph().ainvoke({"messages": [HumanMessage("hi there")]})
    assert out["messages"][-1].text == "[fake:fast] hi there"


async def test_ask_graph_streams_tokens() -> None:
    tokens = [
        chunk.text
        async for chunk, meta in build_ask_graph().astream(
            {"messages": [HumanMessage("one two three")]}, stream_mode="messages"
        )
        if meta.get("langgraph_node") == "respond"
    ]
    assert "".join(tokens) == "[fake:fast] one two three"
    assert len(tokens) > 1


def test_system_prompt_rules_out_advice() -> None:
    assert "investment advice" in SYSTEM_PROMPT
