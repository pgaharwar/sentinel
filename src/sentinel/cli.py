"""Command line: ``sentinel config``, ``sentinel smoke`` and ``sentinel rag ...``.

``sentinel smoke`` makes one real model call through the graph and prints the answer, token
usage, latency and (when tracing is on) the Langfuse trace link. Use it after changing models,
effort levels or keys.

``sentinel rag load NVDA`` runs RAG step 1 (download a filing, clean it, split it into
sections), prints what it found and saves the result under ``.data/filings/``.
``sentinel rag split NVDA`` runs step 2 on that saved filing and writes ``.data/chunks/``.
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
from sentinel.data.http import DataSourceError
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
from sentinel.rag import load as rag_load
from sentinel.rag import split as rag_split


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


async def _rag_load(ticker: str, form: str, show: str | None) -> int:
    settings = get_settings()
    try:
        filing = await rag_load.load_filing(ticker, form, settings)
    except DataSourceError as exc:
        print(f"Could not load the filing: {exc}", file=sys.stderr)
        return 1
    path = rag_load.save(filing, settings.data_dir)

    print(f"{filing.company} ({filing.ticker}) {filing.form}")
    print(f"filed:  {filing.filed}, period ending {filing.period}")
    print(f"source: {filing.url}")
    print(f"saved:  {path}\n")
    print(f"{'part':4}  {'item':4}  {'chars':>7}  title")
    for s in filing.sections:
        print(f"{s.part or '':4}  {s.item:4}  {len(s.text):7,}  {s.title[:70]}")
    total = sum(len(s.text) for s in filing.sections)
    print(f"\n{len(filing.sections)} sections, {total:,} characters")

    if show:
        matches = [s for s in filing.sections if s.item == show.upper()]
        if not matches:
            print(f"\nNo item {show!r} in this filing.", file=sys.stderr)
            return 1
        for s in matches:
            print(f"\n--- Part {s.part or '-'}, Item {s.item}. {s.title} ---\n{s.text}")
    return 0


def _rag_split(ticker: str, form: str, words: int, overlap: int, show: int | None) -> int:
    settings = get_settings()
    saved = sorted((settings.data_dir / "filings").glob(f"{ticker.upper()}_{form}_*.json"))
    if not saved:
        print(f"No saved {form} for {ticker.upper()}: run `sentinel rag load {ticker}` first.")
        return 1
    filing = rag_load.read_saved(saved[-1])  # file names end with the filing date: last = newest
    try:
        chunks = rag_split.split_filing(filing, words, overlap)
    except ValueError as exc:
        print(f"Can't split: {exc}", file=sys.stderr)
        return 1
    path = rag_split.save_chunks(chunks, filing, settings.data_dir)

    sizes = sorted(c.words for c in chunks)
    print(f"{filing.company} ({filing.ticker}) {filing.form}, filed {filing.filed}")
    print(f"settings: {words} words per chunk, {overlap} words of overlap")
    print(f"saved:    {path}\n")
    print(f"{len(chunks)} chunks; words per chunk: min {sizes[0]}, ", end="")
    print(f"median {sizes[len(sizes) // 2]}, max {sizes[-1]}\n")
    print(f"{'part':4}  {'item':4}  {'chunks':>6}  title")
    for s in filing.sections:
        count = sum(1 for c in chunks if (c.part, c.item) == (s.part, s.item))
        print(f"{s.part or '':4}  {s.item:4}  {count:6}  {s.title[:60]}")

    if show is not None:
        if not 1 <= show <= len(chunks):
            print(f"\nThere are {len(chunks)} chunks; pick --show 1 to {len(chunks)}.")
            return 1
        chunk = chunks[show - 1]
        print(f"\n--- chunk {show} of {len(chunks)}: {chunk.id} ({chunk.words} words) ---")
        print(chunk.embedding_text())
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
    rag = sub.add_parser("rag", help="run RAG pipeline steps one at a time")
    rag_steps = rag.add_subparsers(dest="step", required=True)
    load = rag_steps.add_parser("load", help="step 1: download a filing and split it into sections")
    load.add_argument("ticker")
    load.add_argument("--form", choices=rag_load.FORMS, default="10-K")
    load.add_argument("--show", metavar="ITEM", help="also print one section in full, e.g. 1A")
    split = rag_steps.add_parser("split", help="step 2: cut a loaded filing into chunks")
    split.add_argument("ticker")
    split.add_argument("--form", choices=rag_load.FORMS, default="10-K")
    split.add_argument("--words", type=int, default=rag_split.CHUNK_WORDS, help="chunk size")
    split.add_argument("--overlap", type=int, default=rag_split.OVERLAP_WORDS)
    split.add_argument("--show", type=int, metavar="N", help="also print chunk N in full")
    args = parser.parse_args(argv)

    if args.command == "config":
        return _print_config()
    if args.command == "rag" and args.step == "load":
        return asyncio.run(_rag_load(args.ticker, args.form, args.show))
    if args.command == "rag" and args.step == "split":
        return _rag_split(args.ticker, args.form, args.words, args.overlap, args.show)
    return asyncio.run(_smoke(Tier(args.tier), args.effort, args.question))


if __name__ == "__main__":
    raise SystemExit(main())
