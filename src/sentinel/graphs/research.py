"""Research mode: a supervisor splits a question, subagents research the parts, then it reports.

    START -> plan --Send x N--> research (subagents, in parallel) -> report -> END

For a question like "Compare NVIDIA's and AMD's exposure to China export controls", one agent
loop would research both companies in one growing context. A **supervisor** pattern splits the
work instead:

1. **plan** (supervisor, fast tier, structured output) breaks the question into at most
   `MAX_SUBTASKS` self-contained subtasks, usually one per company. It returns a `Command`:
   a state update (the plan) plus `goto` a list of `Send`s, one per subtask.
2. **research** runs once per `Send`, all in the same step, so they run **in parallel**. Each is
   a subagent: the existing research agent (`ask.py`) with a fresh, clean context holding only
   its subtask. Findings are appended to the state through a reducer (`operator.add`), since
   several branches write the same key at once.
3. **report** (supervisor, fast tier) reads only the findings, not the subagents' tool output,
   and writes one answer that keeps their sources.

Why: each subagent's context stays small and on topic (context isolation), independent work
runs at the same time, and the supervisor reasons over conclusions instead of raw data. The
cost: more model calls than one agent (a plan, N agents, a report), and the supervisor only sees
what the subagents chose to report.

Alternatives: one agent with more tool rounds (simpler, one context); a fixed pipeline per
company (no planning call); a supervisor that loops (dispatch, read, dispatch again) instead of
one fan-out; peer agents handing off to each other (the "swarm" pattern).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from sentinel.config import Tier
from sentinel.graphs.ask import build_ask_graph, tools_used
from sentinel.graphs.state import RunContext
from sentinel.models import get_chat_model

MAX_SUBTASKS = 5

PLAN_PROMPT = f"""You plan research for a financial research assistant.

Split the user's question into at most {MAX_SUBTASKS} subtasks that can be researched \
independently, usually one per company. Each subtask is a complete question on its own (name \
the company and the period; never "it" or "the other one"). If the question is about one \
company or one thing, return a single subtask: the question itself, made self-contained."""

REPORT_PROMPT = """You write the final answer for a financial research assistant.

You get the user's question and findings from researchers, one per subtask. Answer the question \
from the findings only: compare where the question asks for a comparison, keep every figure \
exactly as written with its period, and keep the sources and links the findings give. If a \
finding says something isn't available, say so; don't fill the gap. Be clear and concise."""


class Subtask(BaseModel):
    ticker: str | None = Field(default=None, description="The company's ticker, if one company")
    question: str = Field(description="The self-contained question for this subtask")


class Plan(BaseModel):
    subtasks: list[Subtask] = Field(description="At least one, at most five")


class SubtaskInput(TypedDict):
    """What one `Send` carries to a subagent (not the whole graph state)."""

    ticker: str | None
    question: str


class Finding(TypedDict):
    ticker: str | None
    question: str
    answer: str
    tools: list[str]


class ResearchState(TypedDict, total=False):
    question: str
    subtasks: list[dict[str, Any]]
    # Parallel subagents append here at the same time; the reducer concatenates their lists.
    findings: Annotated[list[Finding], operator.add]
    report: str


async def plan(state: ResearchState, runtime: Runtime[RunContext]) -> Command[Any]:
    """Supervisor: split the question, then send each subtask to a subagent."""
    model = get_chat_model(Tier.FAST).with_structured_output(Plan)
    result = await model.ainvoke([SystemMessage(PLAN_PROMPT), HumanMessage(state["question"])])
    subtasks = [s.model_dump() for s in Plan.model_validate(result).subtasks[:MAX_SUBTASKS]]
    if not subtasks:  # a plan with nothing in it: research the question as asked
        subtasks = [{"ticker": None, "question": state["question"]}]
    sends = [Send("research", subtask) for subtask in subtasks]
    return Command(update={"subtasks": subtasks}, goto=sends)


async def research(subtask: SubtaskInput, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Subagent: the research agent on one subtask, in a fresh context."""
    # GAP G24: no budget across subagents; N subtasks cost about N agent runs.
    agent = build_ask_graph()  # no checkpointer: a subagent's context starts and ends here
    result = await agent.ainvoke(
        {"messages": [HumanMessage(subtask["question"])]}, context=runtime.context
    )
    finding: Finding = {
        "ticker": subtask["ticker"],
        "question": subtask["question"],
        "answer": result["messages"][-1].text,
        "tools": tools_used(result["messages"]),
    }
    return {"findings": [finding]}


async def report(state: ResearchState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Supervisor: one answer from the findings."""
    findings = "\n\n".join(f"## {f['question']}\n{f['answer']}" for f in state.get("findings", []))
    prompt = f"Question: {state['question']}\n\nFindings:\n\n{findings or '(none)'}"
    reply = await get_chat_model(Tier.FAST).ainvoke(
        [SystemMessage(REPORT_PROMPT), HumanMessage(prompt)]
    )
    return {"report": reply.text}


def build_research_graph() -> CompiledStateGraph[
    ResearchState, RunContext, ResearchState, ResearchState
]:
    builder = StateGraph(ResearchState, context_schema=RunContext)
    builder.add_node("plan", plan, destinations=("research",))  # Command decides where to go
    # Each Send carries a subtask, not the graph state; LangGraph's overloads don't type that.
    builder.add_node("research", research, input_schema=SubtaskInput)  # type: ignore[call-overload]
    builder.add_node("report", report)
    builder.add_edge(START, "plan")
    builder.add_edge("research", "report")  # runs once, after every subagent has finished
    return builder.compile(name="research")
