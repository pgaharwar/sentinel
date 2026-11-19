"""Evaluate the agent: right tools and arguments, rounds, errors, cost, and was the job done?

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
- **Goal accuracy**: right steps don't guarantee a right answer (the agent can search well and
  then answer from memory, or skip half the question), so the final answer is checked too:
  - **key facts** (code): `facts` are strings a correct answer contains, with " | " between
    spellings, as in the RAG answer eval ("$60 million");
  - **grounded** (judges): every claim in the answer is supported by a tool result. The tool
    results are the passages, and the RAG faithfulness judges (`rag/judges.py`) do the work:
    claims extracted without seeing them, then verified against them. Answers with no tool
    results (a concept question) aren't judged: general knowledge is the point there.

  A question's **goal is met** when the right tools ran with the right arguments, errors are
  as expected, every key fact is in the answer, and every claim is grounded.

Matching is a **superset** check: the expected tools and arguments must all appear, in any
order, any number of times. Stricter versions (exact sequence, exact argument sets) break on
harmless variation, such as asking for two companies' figures in one round or in two.

The steps are judged by code, from the messages: cheap and deterministic given a run. Only
groundedness needs a model (two judge calls per answer, not counted in the agent's tokens).
The runs themselves use the real model, so results vary a little between runs, and the eval is
an explicit command (`make agent-eval`), not part of `make check`.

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
from sentinel.rag.evaluate_answers import has_fact
from sentinel.rag.generate import number_passages
from sentinel.rag.judges import extract_claims, split_sentences, verify_claims

GOLDEN_DIR = Path(__file__).parent / "golden"


@dataclass
class Case:
    question: str
    expected_tools: list[str]  # empty = a good run calls no tools (a concept question)
    expects_error: bool = False  # the case tests what the agent does when a tool fails
    allowed_tools: list[str] = field(default_factory=list)  # fine to call, not required
    # Argument name -> the values some tool call must use; " | " separates spellings.
    expected_args: dict[str, list[str]] = field(default_factory=dict)
    facts: list[str] = field(default_factory=list)  # strings a correct answer contains


@dataclass
class CaseResult:
    case: Case
    called: list[str]  # tools that ran, in order (repeats included)
    rounds: int
    errors: int  # tool results that start with "Error:"
    args: dict[str, list[str]] = field(default_factory=dict)  # values each argument was given
    answer: str = ""  # the agent's final reply
    error_messages: list[str] = field(default_factory=list)  # 'call: Error: ...' per failed tool
    tokens: int = 0  # all model calls in the run
    seconds: float = 0.0
    grounded: float | None = None  # share of claims a tool result supports; None: not judged
    ungrounded: list[str] = field(default_factory=list)  # the claims no tool result supports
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

    def facts_found(self) -> list[bool]:
        return [has_fact(self.answer, fact) for fact in self.case.facts]

    def goal_met(self) -> bool:
        """Right tools and arguments, errors as expected, key facts in, every claim grounded."""
        steps_ok = not self.missing and not self.wrong_args and error_ok(self)
        return steps_ok and all(self.facts_found()) and self.grounded in (None, 1.0)


def load_cases(path: Path) -> list[Case]:
    """Read a golden set: a JSON list of {"question", "expected_tools", "expects_error"?,
    "allowed_tools"?, "expected_args"?, "facts"?}. An argument's value may be one string or a
    list."""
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
            row.get("facts", []),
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


def tool_results(messages: list[AnyMessage]) -> list[tuple[str, str]]:
    """(source, text) for every tool result since the latest question: the agent's evidence.
    The source names the call, such as 'get_financials {"ticker": "NVDA"}'."""
    calls: dict[str, str] = {}
    results: list[tuple[str, str]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            calls, results = {}, []  # only the latest question counts
        elif isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"] or ""] = f"{call['name']} {json.dumps(call['args'])}"
        elif isinstance(message, ToolMessage):
            results.append((calls.get(message.tool_call_id, message.name or "tool"), message.text))
    return results


def final_answer(messages: list[AnyMessage]) -> str:
    last = messages[-1] if messages else None
    return last.text if isinstance(last, AIMessage) else ""


def score_run(case: Case, messages: list[AnyMessage]) -> CaseResult:
    """Read one finished run's messages and score it with code (cost and grounding come later)."""
    return CaseResult(
        case=case,
        called=tools_used(messages),
        rounds=tool_rounds(messages),
        errors=tool_errors(messages),
        args=call_args(messages),
        answer=final_answer(messages),
        error_messages=[
            f"{source}: {text}"
            for source, text in tool_results(messages)
            if text.startswith("Error:")
        ],
    )


async def grounding(
    answer: str, messages: list[AnyMessage], settings: Settings
) -> tuple[float | None, list[str]]:
    """(share of the answer's claims a tool result supports, the unsupported claims).

    None when there's nothing to judge: no tool ran, or the answer makes no factual claims
    (it only says what's missing, for example)."""
    evidence = tool_results(messages)
    if not evidence:
        return None, []
    by_sentence = await extract_claims(split_sentences(answer), settings)
    claims = [claim for n in sorted(by_sentence) for claim in by_sentence[n]]
    if not claims:
        return None, []
    verdicts = await verify_claims(claims, number_passages(evidence), settings)
    # A claim the verifier skipped counts as unsupported, as in `judges.judge_answer()`.
    supported = [verdicts.get(n, (False, None))[0] for n in range(1, len(claims) + 1)]
    unsupported = [claim for claim, ok in zip(claims, supported, strict=True) if not ok]
    return sum(supported) / len(claims), unsupported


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
    scored.seconds = time.perf_counter() - started  # the agent's time, before judging
    scored.grounded, scored.ungrounded = await grounding(
        scored.answer, result["messages"], settings
    )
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


def goal_rate(results: list[CaseResult]) -> tuple[int, int]:
    """(questions whose goal was met, questions)."""
    return sum(1 for r in results if r.goal_met()), len(results)


def error_ok(result: CaseResult) -> bool:
    """Errors where the case expects one, none where it doesn't."""
    return (result.errors > 0) == result.case.expects_error
