"""Online evals: score live answers after the response, as scores on the request's trace.

The offline evals (`make agent-eval`, `make rag-eval-answers`) measure a fixed golden set before
a change ships. Live questions have no golden answer, so online checks are **reference-free**:
they judge each answer on its own terms, with the same machinery as the agent eval's goal
accuracy (`graphs/evaluate.py`):

- **tool_errors** (code, every request): tool results that came back as errors. Free.
- **grounded** (judges, a sample): the share of the answer's claims a tool result of the same
  run supports; the unsupported claims go in the score's comment. Two judge calls (fast tier to
  extract claims, strong tier to verify them), so it runs on a share of requests set by
  `SENTINEL_ONLINE_EVAL_RATE` (0 to 1; off by default because it costs money). Sampling
  measures a *rate*: at volume, judging every request adds cost, not knowledge (EVALS.md,
  section 10). Answers with no tool results (concept questions) aren't judged.

Both run **after the response is sent**, in a background task: a measurement must never slow
down or break the user's request, so any failure here is logged and dropped. The scores go to
Langfuse on the request's trace, so "grounded < 1 this week" is a filter, and each low score
opens the exact request. Without tracing there's nowhere to put them, so nothing runs.

Alternatives: Langfuse's managed LLM-as-judge rules (configured in its UI, no code, but a
different judge from the one we calibrate); a queue and worker for the judging (durable, and
the way to go at scale: Phase 7); judging inside the request to block or correct the answer
(roadmap item 5, self-correction).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import AnyMessage

from sentinel.config import Settings
from sentinel.graphs.evaluate import final_answer, grounding, tool_errors

log = logging.getLogger("sentinel.online_eval")

# Tasks still running. asyncio keeps only weak references to tasks, so an unreferenced one can
# be garbage-collected mid-run; holding them here until they finish prevents that.
_running: set[asyncio.Task[None]] = set()


@dataclass
class OnlineScores:
    tool_errors: int
    grounded: float | None = None  # None: not sampled, no tool results, or no claims
    ungrounded: list[str] = field(default_factory=list)


def should_judge(settings: Settings, draw: Callable[[], float] = random.random) -> bool:
    """Is this request in the judged sample?"""
    return draw() < settings.online_eval_rate


async def score_run(messages: list[AnyMessage], settings: Settings, judge: bool) -> OnlineScores:
    """The free checks always; the grounding judges only when `judge` is true."""
    scores = OnlineScores(tool_errors=tool_errors(messages))
    if judge:
        scores.grounded, scores.ungrounded = await grounding(
            final_answer(messages), messages, settings
        )
    return scores


def record(trace_id: str, scores: OnlineScores) -> None:
    """Attach the scores to the request's trace in Langfuse (the SDK sends them in batches)."""
    from langfuse import get_client  # imported lazily, like the trace handler

    client = get_client()
    client.create_score(
        name="tool_errors", value=scores.tool_errors, trace_id=trace_id, data_type="NUMERIC"
    )
    if scores.grounded is not None:
        client.create_score(
            name="grounded",
            value=scores.grounded,
            trace_id=trace_id,
            data_type="NUMERIC",
            comment="\n".join(f"not in any tool result: {c}" for c in scores.ungrounded) or None,
        )


async def evaluate(messages: list[AnyMessage], trace_id: str, settings: Settings) -> None:
    """Score one finished run and record the scores. Never raises: it's only a measurement."""
    try:
        scores = await score_run(messages, settings, judge=should_judge(settings))
        record(trace_id, scores)
        # Numbers only: claims are answer text, which stays out of INFO logs.
        log.info(
            "online eval trace=%s tool_errors=%d grounded=%s",
            trace_id,
            scores.tool_errors,
            "-" if scores.grounded is None else f"{scores.grounded:.2f}",
        )
    except Exception:
        log.exception("online eval failed for trace %s", trace_id)


# GAP G20: background evals live in memory; a restart drops the ones still running (Phase 7).
def schedule(messages: list[AnyMessage], trace_id: str | None, settings: Settings) -> None:
    """Start `evaluate` in the background and return at once. No trace, nothing to score."""
    if trace_id is None:
        return
    task = asyncio.create_task(evaluate(messages, trace_id, settings))
    _running.add(task)
    task.add_done_callback(_running.discard)
