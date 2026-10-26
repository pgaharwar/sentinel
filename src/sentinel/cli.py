"""Command line: ``sentinel config`` and ``sentinel smoke``.

``sentinel smoke`` makes one real model call through the graph and prints the answer, token
usage, latency and (when tracing is on) the Langfuse trace link. Use it after changing models,
effort levels or keys.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from typing import get_args

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from sentinel.config import ReasoningEffort, Tier, get_settings
from sentinel.graphs.ask import build_ask_graph, tools_used
from sentinel.graphs.state import RunContext
from sentinel.models import ModelConfigError, build_chat_model, missing_provider_keys, spec_for
from sentinel.observability import (
    flush_traces,
    new_trace_handler,
    run_config,
    trace_id_of,
    trace_url,
    tracing_configured,
)


def _print_config() -> int:
    s = get_settings()
    print(f"env:            {s.env}")
    for tier in Tier:
        print(
            f"{tier.value:6} model:   {s.model_for(tier)}  (reasoning effort: {s.effort_for(tier)})"
        )
    print(f"recursion cap:  {s.recursion_limit}")
    print(f"tracing:        {'on' if tracing_configured(s) else 'off'}")
    missing = missing_provider_keys(s)
    print(f"missing keys:   {', '.join(missing) if missing else 'none'}")
    return 0


async def _smoke(tier: Tier, effort: ReasoningEffort | None, question: str) -> int:
    s = get_settings()
    missing = missing_provider_keys(s)
    if missing:
        print(f"Missing API key(s): {', '.join(missing)}. Add them to .env.", file=sys.stderr)
        return 2
    spec = spec_for(tier, s, reasoning_effort=effort)
    try:
        build_chat_model(spec)  # validate only (cached): rejects an unsupported effort early
    except ModelConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    handler = new_trace_handler(s)
    config = run_config(
        s, run_name="smoke", user_id="cli", tags=["smoke", tier.value], handler=handler
    )
    started = time.perf_counter()
    try:
        result = await build_ask_graph().ainvoke(
            {"messages": [HumanMessage(question)]},
            config=config,
            context=RunContext(user_id="cli", tier=tier, reasoning_effort=effort),
        )
    except Exception as exc:
        print(f"Model call failed for {spec.model}: {type(exc).__name__}: {exc}", file=sys.stderr)
        flush_traces(s)
        return 1
    elapsed = time.perf_counter() - started
    reply = result["messages"][-1]
    usage = getattr(reply, "usage_metadata", None) or {}

    print(f"model:     {spec.model} (reasoning effort: {spec.reasoning_effort})")
    print(f"latency:   {elapsed:.1f}s")
    print(f"tokens:    in={usage.get('input_tokens')} out={usage.get('output_tokens')}")
    print(f"tools:     {', '.join(tools_used(result['messages'])) or '(none)'}")
    print(f"answer:    {reply.text}")
    flush_traces(s)
    url = trace_url(s, trace_id_of(handler))
    print(
        f"trace:     {url or ('(tracing off)' if not tracing_configured(s) else '(not available)')}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(prog="sentinel")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="print the effective model and tracing configuration")
    smoke = sub.add_parser("smoke", help="make one real model call through the graph")
    smoke.add_argument("--tier", choices=[t.value for t in Tier], default=Tier.FAST.value)
    smoke.add_argument("--effort", choices=list(get_args(ReasoningEffort)), default=None)
    smoke.add_argument(
        "--question",
        default="What was NVIDIA's revenue in its latest fiscal year, and what is its stock "
        "price now? Cite the sources.",
    )
    args = parser.parse_args(argv)

    if args.command == "config":
        return _print_config()
    return asyncio.run(_smoke(Tier(args.tier), args.effort, args.question))


if __name__ == "__main__":
    raise SystemExit(main())
