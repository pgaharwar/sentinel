"""The research agent: a tool-calling loop.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END

`agent` asks the model, with the tools available. If the reply asks for tools, `tools` runs
them (several in parallel when the model asks for several) and the results go back to the
model. When the model answers without tool calls, the run ends.

Cost and runaway protection: after `max_tool_rounds` rounds of tool calls, the model gets one
last turn in which it may not call tools, so it must answer with what it has. With conversation
memory, the model sees the current turn plus as many earlier turns as fit in a token budget
(`context.py`).
"""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from sentinel.config import get_settings
from sentinel.graphs.context import trim_history
from sentinel.graphs.state import AskState, RunContext
from sentinel.models import get_chat_model
from sentinel.profile import format_for_prompt, load_profile
from sentinel.prompts import get_prompt
from sentinel.tools import TOOLS

SYSTEM_PROMPT = """You are Sentinel, a financial research assistant for an individual investor. \
Today is {today}.

You can look up any company that files with the SEC, by ticker. You follow these closely \
(coverage): {coverage}.

How to answer:
- Use the tools for every figure: prices from get_stock_quote, company facts from \
get_company_profile, reported results from get_financials (SEC filings), filings from \
list_sec_filings. Call several tools at once when you need several independent facts.
- For what a company says in its filings (risks, strategy, products, customers, legal \
matters, why results changed), use search_filings and answer from the passages it returns, \
citing each one's source (form, filing date, item) and link. If it finds nothing, say the \
filing text isn't available rather than answering from memory.
- Keep the filing's hedges ("likely", "may", "could") and its scope: don't state a risk as \
certain, and don't add parties or effects the passage doesn't name.
- Never state a number you did not get from a tool in this conversation. If a tool returns \
an error, say what is missing instead of guessing.
- Give the period for every financial figure (for example "fiscal year ended 2026-01-25") and \
cite the source: the SEC filing link for reported results, Finnhub for prices.
- Give every price with the quote's last_trade_at, copied exactly: "<price>, last trade at \
<last_trade_at> (Finnhub)". Don't add caveats about delays or say whether the market is open: \
you don't know the current time, only the date.
- If a ticker can't be found, say so; don't guess another company.
- When the user asks you to remember or forget a ticker to follow or a standing preference, \
call update_profile. Only what the user asks; never market data.
- When the user asks for regular briefs, call schedule_brief; the user approves it first.
- Be clear and concise. Do not give personalised investment advice or buy/sell \
recommendations; explain the facts and trade-offs instead."""

LAST_ROUND_NOTE = (
    "\n\nYou have used all your tool calls for this question. Answer now with the information "
    "you already have, and say clearly what you could not look up."
)


def tool_rounds(messages: list[AnyMessage]) -> int:
    """How many times the model has asked for tools since the user's latest question."""
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds


def tools_used(messages: list[AnyMessage]) -> list[str]:
    """Names of the tools that ran for the latest question, in order."""
    names: list[str] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.name:
            names.append(message.name)
    return names[::-1]


def no_tool_choice(model_id: str) -> str | dict[str, str]:
    """The provider's way of saying "don't call a tool this turn"."""
    return {"type": "none"} if model_id.startswith("anthropic:") else "none"


def make_agent(tools: list[BaseTool]) -> Any:
    """The agent node, with these tools available to the model."""

    async def agent(state: AskState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        ctx = runtime.context or RunContext()
        settings = get_settings()
        model = get_chat_model(ctx.tier, reasoning_effort=ctx.reasoning_effort)
        # Versioned in Langfuse when tracing is on, else the code's copy (prompts.py). The SDK's
        # fetch is synchronous (cached for minutes), so it runs off the event loop.
        managed = await asyncio.to_thread(get_prompt, "agent-system", SYSTEM_PROMPT, settings)
        prompt = managed.text.format(
            today=date.today().isoformat(), coverage=", ".join(settings.coverage)
        )
        prompt += format_for_prompt(await load_profile(runtime.store, ctx.user_id))

        # Tools stay bound on the last round too: providers reject a history that contains tool
        # calls when no tools are defined. tool_choice "none" stops new calls instead.
        # GAP G4: tool rounds are the only cost bound; there is no per-request token budget.
        if tool_rounds(state["messages"]) < settings.max_tool_rounds:
            model_with_tools = model.bind_tools(tools)
        else:
            prompt += LAST_ROUND_NOTE
            tool_choice = no_tool_choice(settings.model_for(ctx.tier))
            # The base class types tool_choice as str; Anthropic's provider also takes a dict.
            model_with_tools = model.bind_tools(tools, tool_choice=tool_choice)  # type: ignore[arg-type]

        history = trim_history(state["messages"], settings.history_token_budget)
        reply = await model_with_tools.ainvoke(
            [SystemMessage(prompt), *history], config={"metadata": managed.call_metadata()}
        )
        return {"messages": [reply]}

    return agent


def build_ask_graph(
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
    extra_tools: list[BaseTool] | None = None,
) -> CompiledStateGraph[AskState, RunContext, AskState, AskState]:
    """The agent graph. With a checkpointer, each thread id keeps its conversation; with a
    store, each user keeps a profile across conversations (memory.py, profile.py);
    `extra_tools` come from configured MCP servers (mcp.py)."""
    tools = [*TOOLS, *(extra_tools or [])]
    builder = StateGraph(AskState, context_schema=RunContext)
    builder.add_node("agent", make_agent(tools))
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    builder.add_edge("tools", "agent")
    return builder.compile(name="ask", checkpointer=checkpointer, store=store)
