"""Evaluate the agent: did it call the right tools, in how many rounds, with what errors and cost?

The RAG eval (`sentinel.rag.evaluate`) scores one stage, retrieval. This one scores the agent's
**trajectory**: the steps it took to answer, not only the answer. An agent can answer well by
luck, or badly after good steps, so the steps get checked on their own.

A golden case is a question plus the tools a good run must call:

    {"question": "What is NVIDIA's stock price right now?", "expected_tools": ["get_stock_quote"]}

We run the real agent on each question and read its message history afterwards:

- **Tool selection**: every expected tool was called (missing tools are the serious failure:
  the agent answered without the data). Extra tools are reported separately: they cost time and
  tokens, and often mean the prompt or a tool description is unclear. A case can list
  `allowed_tools`: fine to call, not required (figures from `get_financials` for a question the
  10-K also answers), so they don't count as extra.
- **Arguments** (tool-call accuracy): `expected_args` names values some tool call must use,
  such as `{"ticker": "MU"}` for "Micron Technology" or `{"period": "quarterly"}`. A list needs
  every value (`{"ticker": ["AMD", "NVDA"]}`); " | " separates acceptable spellings
  (`"GOOGL | GOOG"`). The right tool with the wrong company is still a wrong answer.
- **Rounds**: how many times the model asked for tools. More rounds is slower and costlier; a
  run that hits `max_tool_rounds` was forced to answer with what it had.
- **Tool errors**: tool results starting with "Error:" (our tools return errors as text, never
  raise). A case can say `"expects_error": true` when the error *is* the test, such as an
  unknown ticker; then we look for the error, and the answer should say what's missing.
- **Cost**: tokens of every model call in the run (reranker calls inside `search_filings`
  included) and wall time.

Matching is a **superset** check: the expected tools and arguments must all appear, in any
order, any number of times. Stricter versions (exact sequence, exact argument sets) break on
harmless variation, such as asking for two companies' figures in one round or in two.

All of this is judged by code, from the messages: no model as judge, so it's cheap and
deterministic given a run. The runs themselves use the real model, so results vary a little
between runs, and the eval is an explicit command (`make agent-eval`), not part of `make check`.

Alternatives: RAGAS (tool call accuracy, agent goal accuracy), DeepEval (tool correctness) and
LangSmith/Langfuse trajectory evaluators compute the same things. Each run here is still traced
to Langfuse (one session per eval run), so a surprising row can be opened step by step.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from sentinel.config import Settings
from sentinel.graphs.ask import build_ask_graph, tool_rounds, tools_used
from sentinel.graphs.state import RunContext
from sentinel.observability import new_trace_handler, run_config, total_usage

GOLDEN_DIR = Path(__file__).parent / "golden"


@dataclass
class Case:
    question: str
    expected_tools: list[str]  # empty = a good run calls no tools (a concept question)
    expects_error: bool = False  # the case tests what the agent does when a tool fails
    allowed_tools: list[str] = field(default_factory=list)  # fine to call, not required
    # Argument name -> the values some tool call must use; " | " separates spellings.
    expected_args: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class CaseResult:
    case: Case
    called: list[str]  # tools that ran, in order (repeats included)
    rounds: int
    errors: int  # tool results that start with "Error:"
    args: dict[str, list[str]] = field(default_factory=dict)  # values each argument was given
    tokens: int = 0  # all model calls in the run
    seconds: float = 0.0
    missing: list[str] = field(init=False)
    extra: list[str] = field(init=False)
    wrong_args: list[str] = field(init=False)  # expected "name=value" no call used

    def __post_init__(self) -> None:
        unique = set(self.called)
        fine = set(self.case.expected_tools) | set(self.case.allowed_tools)
        self.missing = [t for t in self.case.expected_tools if t not in unique]
        self.extra = sorted(unique - fine)
        self.wrong_args = [
            f"{name}={value}"
            for name, values in self.case.expected_args.items()
            for value in values
            if not arg_used(value, self.args.get(name, []))
        ]


def load_cases(path: Path) -> list[Case]:
    """Read a golden set: a JSON list of {"question", "expected_tools", "expects_error"?,
    "allowed_tools"?, "expected_args"?}. An argument's value may be one string or a list."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        Case(
            row["question"],
            row["expected_tools"],
            row.get("expects_error", False),
            row.get("allowed_tools", []),
            {
                name: value if isinstance(value, list) else [value]
                for name, value in row.get("expected_args", {}).items()
            },
        )
        for row in rows
    ]


def arg_used(expected: str, given: list[str]) -> bool:
    """Was one of the expected spellings ("GOOGL | GOOG") given? Case and spaces ignored."""
    spellings = {s.strip().lower() for s in expected.split(" | ")}
    return any(value.strip().lower() in spellings for value in given)


def call_args(messages: list[AnyMessage]) -> dict[str, list[str]]:
    """Argument name -> every text value the model passed for it, since the latest question."""
    args: dict[str, list[str]] = {}
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                for name, value in call["args"].items():
                    if isinstance(value, str):
                        args.setdefault(name, []).append(value)
    return args


def tool_errors(messages: list[AnyMessage]) -> int:
    """How many tool results since the latest question were errors."""
    count = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.text.startswith("Error:"):
            count += 1
    return count


def score_run(case: Case, messages: list[AnyMessage]) -> CaseResult:
    """Read one finished run's messages and score its trajectory (cost is added by the caller)."""
    return CaseResult(
        case=case,
        called=tools_used(messages),
        rounds=tool_rounds(messages),
        errors=tool_errors(messages),
        args=call_args(messages),
    )


async def evaluate_case(case: Case, settings: Settings, session_id: str) -> CaseResult:
    """Run the agent on one question, traced under the eval's session, and score the run."""
    handler = new_trace_handler(settings)
    usage = UsageMetadataCallbackHandler()
    config = run_config(
        settings,
        run_name="agent-eval",
        user_id="eval",
        session_id=session_id,
        tags=["agent-eval"],
        handler=handler,
        usage=usage,
    )
    started = time.perf_counter()
    result = await build_ask_graph().ainvoke(
        {"messages": [HumanMessage(case.question)]},
        config=config,
        context=RunContext(user_id="eval"),
    )
    scored = score_run(case, result["messages"])
    scored.tokens = total_usage(usage)["total_tokens"]
    scored.seconds = time.perf_counter() - started
    return scored


def tool_selection_rate(results: list[CaseResult]) -> float:
    """Share of questions where every expected tool was called."""
    if not results:
        return 0.0
    return sum(1 for r in results if not r.missing) / len(results)


def no_extra_rate(results: list[CaseResult]) -> float:
    """Share of questions where no unexpected tool was called."""
    if not results:
        return 0.0
    return sum(1 for r in results if not r.extra) / len(results)


def args_rate(results: list[CaseResult]) -> tuple[int, int]:
    """(questions with every expected argument, questions that expect any)."""
    checked = [r for r in results if r.case.expected_args]
    return sum(1 for r in checked if not r.wrong_args), len(checked)


def error_ok(result: CaseResult) -> bool:
    """Errors where the case expects one, none where it doesn't."""
    return (result.errors > 0) == result.case.expects_error
