"""Phase 1 graph: START -> respond -> END.

The smallest graph that exercises the whole stack: config, model factory, runtime context,
streaming and tracing. Phase 2 replaces ``respond`` with a tool-calling agent.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from sentinel.graphs.state import AskState, RunContext
from sentinel.models import get_chat_model

SYSTEM_PROMPT = (
    "You are Sentinel, a financial research assistant for an individual investor. "
    "Answer clearly and concisely. Say when you do not know something or when information "
    "may be out of date. Do not give personalised investment advice or buy/sell "
    "recommendations; explain the facts and trade-offs instead."
)


async def respond(state: AskState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context or RunContext()
    model = get_chat_model(ctx.tier, reasoning_effort=ctx.reasoning_effort)
    reply = await model.ainvoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [reply]}


def build_ask_graph() -> CompiledStateGraph[AskState, RunContext, AskState, AskState]:
    builder = StateGraph(AskState, context_schema=RunContext)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(name="ask")
