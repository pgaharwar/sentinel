"""Command line: ``sentinel config``, ``smoke``, ``rag ...`` and ``agent eval``.

``sentinel smoke`` makes one real model call through the graph and prints the answer, token
usage, latency and (when tracing is on) the Langfuse trace link. Use it after changing models,
effort levels or keys.

``sentinel rag load NVDA`` runs RAG step 1 (download a filing, clean it, split it into
sections), prints what it found and saves the result under ``.data/filings/``.
``sentinel rag split NVDA`` runs step 2 on that saved filing and writes ``.data/chunks/``.
``sentinel rag embed NVDA`` runs step 3 on those chunks and writes ``.data/vectors/``;
``sentinel rag similar NVDA "question"`` ranks the chunks against a question with them.
``sentinel rag store NVDA`` runs step 4: chunks and vectors into Postgres (``rag db`` lists them).
``sentinel rag search "question"`` runs step 5: vector and keyword search, fused with RRF.
``sentinel rag rerank "question"`` runs step 6: search for 20 candidates, then a model grades each.
``sentinel rag answer "question"`` runs step 7: retrieve the best passages and answer from them.
``sentinel rag eval`` runs step 8: the golden questions through search and rerank, scored.
``sentinel rag eval-answers`` runs the whole pipeline on them and scores the answers (LLM judges).
``sentinel rag golden-parts`` drafts the missing question parts in a golden set, for review.
``sentinel rag crosscheck`` re-scores the last saved answer run with a second judge (DeepEval).
``sentinel rag label`` asks you, claim by claim, whether the passages support it (hand labels);
``sentinel rag calibrate`` measures the faithfulness judge against those labels.
``sentinel agent eval`` runs the agent's golden questions and scores tools, rounds and errors.
Quotes around the question are optional: ``sentinel rag search export controls`` works too.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, get_args

import psycopg
from dotenv import load_dotenv
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage

from sentinel.config import ReasoningEffort, Tier, get_settings
from sentinel.data.http import DataSourceError
from sentinel.graphs import evaluate as agent_eval
from sentinel.graphs.ask import build_ask_graph, tools_used
from sentinel.graphs.research import build_research_graph
from sentinel.graphs.state import RunContext
from sentinel.models import ModelConfigError, build_chat_model, missing_provider_keys, spec_for
from sentinel.observability import (
    flush_traces,
    new_trace_handler,
    run_config,
    total_usage,
    trace_id_of,
    trace_url,
    tracing_configured,
)
from sentinel.rag import embed as rag_embed
from sentinel.rag import evaluate as rag_eval
from sentinel.rag import evaluate_answers as rag_eval_answers
from sentinel.rag import generate as rag_generate
from sentinel.rag import judges as rag_judges
from sentinel.rag import labels as rag_labels
from sentinel.rag import load as rag_load
from sentinel.rag import rerank as rag_rerank
from sentinel.rag import retrieve as rag_retrieve
from sentinel.rag import search as rag_search
from sentinel.rag import split as rag_split
from sentinel.rag import store as rag_store


def _print_config() -> int:
    s = get_settings()
    print(f"env:            {s.env}")
    for tier in Tier:
        print(
            f"{tier.value:6} model:   {s.model_for(tier)}  (reasoning effort: {s.effort_for(tier)})"
        )
    print(f"recursion cap:  {s.recursion_limit}")
    print(f"tracing:        {'on' if tracing_configured(s) else 'off'}")
    keys = len(s.api_keys)
    print(f"authentication: {f'on ({keys} API key(s))' if keys else 'off (x-user-id is trusted)'}")
    # Online evals need tracing: the scores are recorded on the trace.
    rate = f"{s.online_eval_rate:.0%} of answers judged" if s.online_eval_rate else "off"
    print(f"online evals:   {rate}{'' if tracing_configured(s) else ' (inactive: tracing off)'}")
    missing = missing_provider_keys(s)
    print(f"missing keys:   {', '.join(missing) if missing else 'none'}")
    return 0


def _prompts_push() -> int:
    """Upload the code's managed prompts to Langfuse as new `production` versions."""
    from sentinel.graphs.ask import SYSTEM_PROMPT
    from sentinel.prompts import push_prompt

    settings = get_settings()
    if not tracing_configured(settings):
        print("Langfuse isn't configured (LANGFUSE_PUBLIC_KEY / SECRET_KEY).", file=sys.stderr)
        return 2
    version = push_prompt("agent-system", SYSTEM_PROMPT)
    print(f"agent-system: version {version}, labelled production")
    flush_traces(settings)
    return 0


async def _worker() -> int:
    """Run the autonomous-mode worker until stopped (Ctrl+C or SIGTERM from Docker)."""
    import signal

    from sentinel import jobs
    from sentinel.memory import open_memory

    settings = get_settings()
    redis = await jobs.open_queue(settings)
    if redis is None:
        print(f"Redis isn't reachable at {settings.redis_url}.", file=sys.stderr)
        return 2
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)  # finish the current job, then exit
    async with open_memory(settings) as memory:  # the store: watchlists for scheduled briefs
        try:
            await jobs.work(settings, redis, memory.store, stop)
        finally:
            await redis.aclose()
            flush_traces(settings)
    return 0


async def _research(question: str) -> int:
    """Run the research graph once and show its plan, each subagent's finding and the report."""
    s = get_settings()
    missing = missing_provider_keys(s)
    if missing:
        print(f"Missing API key(s): {', '.join(missing)}. Add them to .env.", file=sys.stderr)
        return 2
    handler = new_trace_handler(s)
    usage = UsageMetadataCallbackHandler()
    config = run_config(
        s, run_name="research", user_id="cli", tags=["research"], handler=handler, usage=usage
    )
    started = time.perf_counter()
    try:
        result = await build_research_graph().ainvoke(
            {"question": question}, config=config, context=RunContext(user_id="cli")
        )
    except Exception as exc:
        print(f"Research failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        flush_traces(s)
        return 1
    print(f"plan:      {len(result.get('subtasks', []))} subtask(s)")
    for finding in result.get("findings", []):
        tools = ", ".join(finding["tools"]) or "(none)"
        print(f"\n## {finding['question']}\n   tools: {tools}\n{finding['answer']}")
    tokens = total_usage(usage)
    print(f"\n=== report ===\n{result['report']}\n")
    print(f"{time.perf_counter() - started:.1f} s, {tokens['total_tokens']:,} tokens (all calls)")
    if url := trace_url(s, trace_id_of(handler)):
        print(f"trace:     {url}")
    flush_traces(s)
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
    usage = UsageMetadataCallbackHandler()  # every model call in the run, tools included
    config = run_config(
        s,
        run_name="smoke",
        user_id="cli",
        tags=["smoke", tier.value],
        handler=handler,
        usage=usage,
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
    tokens = total_usage(usage)

    print(f"model:     {spec.model} (reasoning effort: {spec.reasoning_effort})")
    print(f"latency:   {elapsed:.1f}s")
    print(f"tokens:    in={tokens['input_tokens']} out={tokens['output_tokens']} (all calls)")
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


def _latest(folder: Path, ticker: str, form: str, suffix: str) -> Path | None:
    """The newest saved file for a ticker and form. Names end with the filing date, so the
    last one in sorted order is the newest."""
    found = sorted(folder.glob(f"{ticker.upper()}_{form}_*{suffix}"))
    return found[-1] if found else None


def _rag_split(ticker: str, form: str, words: int, overlap: int, show: int | None) -> int:
    settings = get_settings()
    saved = _latest(settings.data_dir / "filings", ticker, form, ".json")
    if saved is None:
        print(f"No saved {form} for {ticker.upper()}: run `sentinel rag load {ticker}` first.")
        return 1
    filing = rag_load.read_saved(saved)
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


async def _rag_embed(ticker: str, form: str) -> int:
    settings = get_settings()
    chunks_path = _latest(settings.data_dir / "chunks", ticker, form, ".jsonl")
    if chunks_path is None:
        print(f"No chunks for {ticker.upper()} {form}: run `sentinel rag split {ticker}` first.")
        return 1
    chunks = rag_split.read_chunks(chunks_path)
    started = time.perf_counter()
    try:
        vectors = await rag_embed.embed_chunks(chunks, settings)
    except Exception as exc:  # a missing key or a provider outage: say so plainly
        print(f"Embedding failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    seconds = time.perf_counter() - started
    saved = rag_embed.SavedVectors(settings.embedding_model, [c.id for c in chunks], vectors)
    path = rag_embed.save_vectors(saved, chunks_path)

    # What was sent: each chunk's header plus its text. English is ~1.3 tokens per word.
    words = sum(len(c.embedding_text().split()) for c in chunks)
    print(f"model:   {settings.embedding_model}")
    requests = math.ceil(len(chunks) / rag_embed.BATCH_SIZE)
    print(f"chunks:  {len(chunks)}, sent in {requests} request{'s' if requests != 1 else ''}")
    print(f"vectors: {len(vectors[0])} numbers each")
    print(f"input:   {words:,} words, about {round(words * 1.3):,} tokens")
    print(f"time:    {seconds:.1f}s")
    print(f"saved:   {path}")
    return 0


def _embedded_chunks(
    ticker: str, form: str
) -> tuple[list[rag_split.Chunk], rag_embed.SavedVectors] | None:
    """The newest saved chunks and their vectors, or None (with a message) if they're missing
    or out of date."""
    settings = get_settings()
    chunks_path = _latest(settings.data_dir / "chunks", ticker, form, ".jsonl")
    vectors_path = (
        chunks_path.parent.parent / "vectors" / f"{chunks_path.stem}.json" if chunks_path else None
    )
    if chunks_path is None or vectors_path is None or not vectors_path.exists():
        print(f"No vectors for {ticker.upper()} {form}: run `sentinel rag embed {ticker}` first.")
        return None
    chunks = rag_split.read_chunks(chunks_path)
    saved = rag_embed.read_vectors(vectors_path)
    if saved.chunk_ids != [c.id for c in chunks]:
        print("The chunks changed since they were embedded: run `sentinel rag embed` again.")
        return None
    return chunks, saved


async def _rag_similar(ticker: str, form: str, question: str, top: int) -> int:
    settings = get_settings()
    embedded = _embedded_chunks(ticker, form)
    if embedded is None:
        return 1
    chunks, saved = embedded
    if saved.model != settings.embedding_model:
        print(
            f"The chunks were embedded with {saved.model}, but the question would be embedded "
            f"with {settings.embedding_model}. Vectors from different models can't be "
            f"compared: run `sentinel rag embed {ticker}` again.",
            file=sys.stderr,
        )
        return 1

    question_vector = await rag_embed.embed_question(question, settings)
    print(f'question: "{question}"  ({settings.embedding_model})\n')
    print(f"{'rank':>4}  {'score':>5}  chunk")
    for rank, (i, score) in enumerate(
        rag_embed.most_similar(question_vector, saved.vectors, top), 1
    ):
        chunk = chunks[i]
        preview = " ".join(chunk.text.split())[:110]
        print(f"{rank:4}  {score:5.3f}  {chunk.id}  ({chunk.title[:40]})")
        print(f"{'':13}{preview}...")
    return 0


def _where(database_url: str) -> str:
    """host:port/database from a URL, without the password, for messages."""
    return database_url.rsplit("@", 1)[-1]


async def _rag_store(ticker: str, form: str) -> int:
    settings = get_settings()
    embedded = _embedded_chunks(ticker, form)
    if embedded is None:
        return 1
    chunks, saved = embedded
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1
    async with conn:
        await rag_store.create_schema(conn)
        try:
            deleted, inserted = await rag_store.replace_filing(
                conn, chunks, saved.vectors, saved.model
            )
        except rag_store.StoreError as exc:
            print(f"Can't store: {exc}", file=sys.stderr)
            return 1
        first = chunks[0]
        print(f"stored:   {inserted} chunks of {first.ticker} {first.form} filed {first.filed}")
        print(f"replaced: {deleted} rows from an earlier run\n")
        await _print_inventory(conn)
    return 0


async def _rag_db() -> int:
    settings = get_settings()
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1
    async with conn:
        await rag_store.create_schema(conn)
        await _print_inventory(conn)
    return 0


async def _rag_search(question: str, ticker: str | None, form: str | None, top: int) -> int:
    settings = get_settings()
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1
    async with conn:
        await rag_store.create_schema(conn)
        results = await rag_search.search(conn, question, settings, ticker, form, top)

    filters = ", ".join(
        f for f in [ticker and f"ticker={ticker.upper()}", form and f"form={form}"] if f
    )
    print(f'question: "{question}"')
    print(f"model:    {settings.embedding_model}   filters: {filters or 'none'}\n")
    _print_ranking("vector search (meaning, cosine similarity)", results.vector[:top])
    _print_ranking("keyword search (words, ts_rank)", results.keyword[:top])
    if not results.vector:
        print(f"(no chunks embedded with {settings.embedding_model}: store them first)\n")

    print(f"fused with RRF (k={rag_search.RRF_K}): the result to use")
    print(f"{'rank':>4}  {'rrf':>6}  {'vector':>6}  {'words':>5}  chunk")
    for rank, hit in enumerate(results.fused, start=1):
        in_vector, in_keyword = results.ranks(hit.id)
        v = f"#{in_vector}" if in_vector else "-"
        k = f"#{in_keyword}" if in_keyword else "-"
        print(f"{rank:4}  {hit.score:6.4f}  {v:>6}  {k:>5}  {hit.id}  ({hit.title[:30]})")
        print(f"{'':30}{' '.join(hit.text.split())[:100]}...")
    if not results.fused:
        print("  nothing found")
    return 0


async def _rag_rerank(question: str, ticker: str | None, form: str | None, top: int) -> int:
    settings = get_settings()
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1
    async with conn:
        await rag_store.create_schema(conn)
        found = await rag_search.search(
            conn, question, settings, ticker, form, top=rag_rerank.CANDIDATES
        )
    candidates = found.fused
    if not candidates:
        print("Search found nothing to rerank: store a filing first (`sentinel rag store`).")
        return 0

    started = time.perf_counter()
    reranked = await rag_rerank.rerank(question, candidates, settings, top)
    seconds = time.perf_counter() - started

    fused_rank = {hit.id: rank for rank, hit in enumerate(candidates, start=1)}
    print(f'question: "{question}"')
    print(f"search:   {len(candidates)} candidates (vector + keyword, RRF)")
    print(f"reranker: {settings.fast_model}, one call per candidate, {seconds:.1f} s\n")
    print("reranked: the result to use")
    print(f"{'rank':>4}  {'grade':>5}  {'search':>6}  chunk")
    for rank, hit in enumerate(reranked, start=1):
        print(
            f"{rank:4}  {hit.score:5.0f}  {'#' + str(fused_rank[hit.id]):>6}  {hit.id}  "
            f"({hit.title[:30]})"
        )
        print(f"{'':21}{' '.join(hit.text.split())[:100]}...")
    return 0


async def _rag_answer(question: str, ticker: str | None, form: str | None, top: int) -> int:
    settings = get_settings()
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1
    async with conn:
        await rag_store.create_schema(conn)
        passages = await rag_retrieve.retrieve(conn, question, settings, ticker, form, top)

    started = time.perf_counter()
    answer = await rag_generate.generate(question, passages, settings)
    seconds = time.perf_counter() - started

    print(f'question: "{question}"')
    print(f"passages: {len(passages)} (search {rag_rerank.CANDIDATES}, rerank, keep {top})")
    print(
        f"answer:   {settings.fast_model}, {answer.input_tokens:,} tokens in, "
        f"{answer.output_tokens:,} out, {seconds:.1f} s\n"
    )
    print(answer.text.strip() + "\n")
    if not answer.sources:
        return 0

    print("sources")
    for n, hit in enumerate(answer.sources, start=1):
        used = "cited" if n in answer.cited else "not cited"
        print(f"  [{n}] {used:9}  grade {hit.score:2.0f}  {rag_generate.source_label(hit)}")
        print(f"       {hit.url}")
    unknown = [n for n in answer.cited if n > len(answer.sources)]
    if unknown:
        print(f"\nwarning: the answer cites {unknown}, but there are only {len(answer.sources)}")
    return 0


async def _rag_eval(golden: str) -> int:
    settings = get_settings()
    path = rag_eval.GOLDEN_DIR / f"{golden}.json"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in rag_eval.GOLDEN_DIR.glob("*.json")))
        print(f"No golden set {golden!r}. Available: {names}", file=sys.stderr)
        return 1
    cases = rag_eval.load_cases(path)
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1

    async with conn:
        # Without stored chunks every row would be "- - - -", which looks like retrieval
        # failing, not like a missing setup step. Stop and say what to store.
        missing = await rag_eval.missing_tickers(conn, cases, settings.embedding_model)
        if missing:
            print(
                f"Nothing to evaluate: no chunks for {', '.join(missing)} embedded with "
                f"{settings.embedding_model}. Store them first: make rag-store T={missing[0]}",
                file=sys.stderr,
            )
            return 1

        answerable = sum(1 for case in cases if case.evidence)
        print(f"golden set: {golden} ({len(cases)} questions, {answerable} with an answer)")
        print(f"embedding:  {settings.embedding_model}   reranker: {settings.fast_model}\n")
        print("rank of the first passage with the evidence (- = not among the 20 candidates);")
        print("rel = stored chunks that contain the evidence")
        print(
            f"{'vector':>6} {'words':>6} {'fused':>6} {'rerank':>6} {'grade':>5} {'rel':>3}"
            "  question"
        )

        started = time.perf_counter()
        results = []
        for case in cases:  # one at a time: each already makes 20 reranker calls at once
            result = await rag_eval.evaluate_case(conn, case, settings)
            results.append(result)
            ranks = [f"#{r}" if (r := result.rank(stage)) else "-" for stage in rag_eval.STAGES]
            note = ""
            if not case.evidence:
                note = "  (no answer in the filing)"
            elif not result.total_relevant:
                note = "  (! evidence is in no stored chunk: check the phrase)"
            print(
                f"{ranks[0]:>6} {ranks[1]:>6} {ranks[2]:>6} {ranks[3]:>6} "
                f"{result.best_grade:5.0f} {result.total_relevant:3}  {case.question[:64]}{note}"
            )
    seconds = time.perf_counter() - started

    k, n = rag_eval.TOP, rag_rerank.CANDIDATES
    print(
        f"\nscored over {len(rag_eval.scored(results))} questions (with evidence in a stored chunk)"
    )
    print(
        f"{'stage':8}  {f'hit@{k}':>5}  {'MRR':>5}  {f'recall@{k}':>8}  {f'prec@{k}':>6}  "
        f"{f'nDCG@{k}':>6}  found in {n}"
    )
    for stage in rag_eval.STAGES:
        print(
            f"{stage:8}  {rag_eval.hit_rate(results, stage):5.0%}  "
            f"{rag_eval.mean_reciprocal_rank(results, stage):5.2f}  "
            f"{rag_eval.recall_at(results, stage):8.0%}  "
            f"{rag_eval.precision_at(results, stage):6.0%}  "
            f"{rag_eval.ndcg_at(results, stage):6.2f}  "
            f"{rag_eval.hit_rate(results, stage, k=n):11.0%}"
        )
    no_answer = [f"{r.best_grade:.0f}" for r in results if not r.case.evidence]
    if no_answer:
        print(f"\nbest grade for questions the filing can't answer: {', '.join(no_answer)}")
    print(f"{len(cases)} questions in {seconds:.0f} s")
    return 0


async def _rag_eval_answers(golden: str) -> int:
    settings = get_settings()
    path = rag_eval.GOLDEN_DIR / f"{golden}.json"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in rag_eval.GOLDEN_DIR.glob("*.json")))
        print(f"No golden set {golden!r}. Available: {names}", file=sys.stderr)
        return 1
    cases = rag_eval.load_cases(path)
    no_parts = [case for case in cases if not case.parts]
    if no_parts:
        print(
            f"{len(no_parts)} questions in {golden} have no parts, e.g. "
            f"{no_parts[0].question!r}. Draft them with `make rag-golden-parts GOLDEN={golden}`, "
            "review the diff, then run this again.",
            file=sys.stderr,
        )
        return 1
    try:
        conn = await rag_store.connect(settings.database_url)
    except psycopg.OperationalError:
        where = _where(settings.database_url)
        print(f"Can't reach Postgres at {where}: is the stack up (`make up`)?", file=sys.stderr)
        return 1

    async with conn:
        missing = await rag_eval.missing_tickers(conn, cases, settings.embedding_model)
        if missing:
            print(
                f"Nothing to evaluate: no chunks for {', '.join(missing)} embedded with "
                f"{settings.embedding_model}. Store them first: make rag-store T={missing[0]}",
                file=sys.stderr,
            )
            return 1

        print(f"golden set: {golden} ({len(cases)} questions)")
        print(
            f"answers:    {settings.fast_model}   "
            f"judges: {settings.fast_model} (prepare), {settings.strong_model} (judge)\n"
        )
        print("facts = key facts present; faith = share of claims the passages support;")
        print("parts = share of the question's parts covered; cites = citations;")
        print("refused = said the filings don't contain it (yes / partly / no)")
        print(f"{'facts':>5} {'faith':>5} {'parts':>5} {'cites':>8} {'refused':>8}  question")

        started = time.perf_counter()
        results = []
        for case in cases:  # one at a time: search, 20 reranker calls, answer, 4 judge calls
            result = await rag_eval_answers.evaluate_answer(conn, case, settings)
            results.append(result)
            _print_answer_row(result)
    seconds = time.perf_counter() - started
    _print_answer_summary(results)
    print(f"{len(cases)} questions in {seconds:.0f} s")
    saved = rag_eval_answers.save_results(results, golden, settings)
    print(f"saved to {saved} (`make rag-crosscheck` scores it with a second judge)")
    return 0


async def _rag_golden_parts(golden: str) -> int:
    """Draft the parts of every golden question that has none, and write them into the file."""
    settings = get_settings()
    path = rag_eval.GOLDEN_DIR / f"{golden}.json"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in rag_eval.GOLDEN_DIR.glob("*.json")))
        print(f"No golden set {golden!r}. Available: {names}", file=sys.stderr)
        return 1
    cases = rag_eval.load_cases(path)
    todo = [case for case in cases if not case.parts]
    if not todo:
        print(f"Every question in {golden} already has parts. Nothing to do.")
        return 0

    print(f"Drafting parts for {len(todo)} of {len(cases)} questions with {settings.fast_model}:\n")
    for case in todo:  # one at a time: a handful of small calls, and readable output
        case.parts = await rag_judges.split_question(case.question, settings)
        print(f"  {case.question}")
        for part in case.parts:
            print(f"    - {part}")
    rag_eval.save_cases(path, cases)
    print(f"\nWritten to {path}. Review the diff (git diff), fix any part that's wrong, commit.")
    return 0


async def _rag_crosscheck(run_file: str | None) -> int:
    """Score a saved `rag eval-answers` run with DeepEval and show where the judges disagree."""
    try:
        from sentinel.rag import crosscheck  # DeepEval is a dev dependency: not in the app image
    except ImportError:
        print("DeepEval isn't installed here. Run it locally: make rag-crosscheck", file=sys.stderr)
        return 1
    settings = get_settings()
    path = Path(run_file) if run_file else rag_eval_answers.latest_run(settings.data_dir / "evals")
    if path is None or not path.exists():
        print("No saved answer run: run `make rag-eval-answers` first.", file=sys.stderr)
        return 1
    run = rag_eval_answers.load_run(path)
    rows = run["results"]
    print(f"run:          {path} ({len(rows)} answers, our judge: {run['judge_model']})")
    print(f"second judge: DeepEval (faithfulness, answer relevancy) on {settings.strong_model}\n")

    judge = crosscheck.SentinelJudge(settings)
    started = time.perf_counter()
    comparisons = await crosscheck.compare_all(
        rows,
        judge,
        on_done=lambda n: print(f"  checked {n}/{len(rows)}", end="\r", file=sys.stderr),
    )
    seconds = time.perf_counter() - started
    print(f"{'faithful: ours / deepeval':>27}   {'relevant: ours / deepeval':>27}   question")
    for comparison in comparisons:
        _print_crosscheck_row(comparison)
    _print_crosscheck_summary(comparisons)
    print(f"{len(rows)} answers in {seconds:.0f} s ({crosscheck.CONCURRENCY} at a time)")
    return 0


LABEL_HELP = """For each claim: do the passages support it, by your own reading?
Our verifier's rule: a passage states it or it follows directly; a wrong figure or period, or
certainty the filing doesn't have ("will" for "may"), is not supported. Where you'd draw the
line differently, label it your way and say why in a note: those notes tune the prompt.
  y  supported      n  not supported      s  skip      q  quit (labels so far are saved)
A note goes after y or n:  n hedge turned into a fact"""


def _rag_label(run_file: str | None) -> int:
    """Ask a person, claim by claim, whether the passages support it; save each verdict."""
    settings = get_settings()
    path = Path(run_file) if run_file else rag_eval_answers.latest_run(settings.data_dir / "evals")
    if path is None or not path.exists():
        print("No saved answer run: run `make rag-eval-answers` first.", file=sys.stderr)
        return 1
    run = rag_eval_answers.load_run(path)
    if not any("claims" in row for row in run["results"]):
        print(
            f"{path.name} has no claim list (saved before labelling existed): "
            "run `make rag-eval-answers` again.",
            file=sys.stderr,
        )
        return 1
    labels_file = rag_labels.labels_path(run["golden"])
    labels = rag_labels.load_labels(labels_file)
    todo = rag_labels.to_label(run, labels)
    print(f"run:    {path}")
    print(f"labels: {labels_file} ({sum(len(a.claims) for a in labels)} so far)\n")
    if not todo:
        print("Every claim in this run is labelled.")
        return 0

    print(LABEL_HELP)
    added = 0
    shown: dict[str, Any] | None = None
    for n, item in enumerate(todo, start=1):
        if item.row is not shown:  # a new answer: show it and its passages once
            _print_for_labelling(item.row)
            shown = item.row
        judge = "supported" if item.judge_supported else "UNSUPPORTED"
        print(f"\nclaim {n}/{len(todo)} (our judge: {judge}): {item.claim}")
        key, note = _ask_label()
        if key == "q":
            break
        if key == "s":
            continue
        rag_labels.add_label(labels, item, path.name, key == "y", note)
        rag_labels.save_labels(labels_file, labels)  # after every label: quitting loses nothing
        added += 1
    print(
        f"\n{added} new labels in {labels_file}. Review them (git diff), then: make rag-calibrate"
    )
    return 0


def _print_for_labelling(row: dict[str, Any]) -> None:
    passages = rag_generate.number_passages([(p["source"], p["text"]) for p in row["passages"]])
    print(f"\n{'=' * 100}\nQUESTION: {row['question']}\n\nANSWER:\n{row['answer']}\n")
    print(f"PASSAGES:\n{passages or '(none)'}\n{'-' * 100}")


def _ask_label() -> tuple[str, str]:
    """("y" | "n" | "s" | "q", note). End of input counts as quit."""
    while True:
        try:
            reply = input("y / n / s / q > ").strip()
        except EOFError:
            return "q", ""
        key, _, note = reply.partition(" ")
        if key in ("y", "n", "s", "q"):
            return key, note.strip()
        print("Type y, n, s or q (and an optional note after y or n).")


async def _rag_calibrate(golden: str) -> int:
    """Re-judge every hand-labelled claim with the current verifier and compare with the labels."""
    settings = get_settings()
    path = rag_labels.labels_path(golden)
    labels = rag_labels.load_labels(path)
    if not labels:
        print(f"No labels in {path}: label a run first (make rag-label).", file=sys.stderr)
        return 1
    count = sum(len(answer.claims) for answer in labels)
    print(f"labels:   {path} ({count} claims in {len(labels)} answers)")
    print(f"verifier: {settings.strong_model}, current prompt (judges.py VERIFY_PROMPT)\n")

    verdicts = await rag_labels.rejudge(labels, settings)
    differ = [v for v in verdicts if v.judge_supported != v.claim.supported]
    if differ:
        print("where the judge and your labels differ:")
    for v in differ:
        kind = "missed" if v.judge_supported else "too strict"
        note = f"  (your note: {v.claim.note})" if v.claim.note else ""
        print(f"  {kind:<10}  {v.claim.claim}{note}")

    agreement = rag_labels.Agreement.count(verdicts)
    rate, kappa = agreement.rate(), agreement.kappa()
    agreed = f"{agreement.both_yes + agreement.both_no}/{agreement.total()}"
    rate_text = "" if rate is None else f"  {rate:.0%}"
    kappa_text = "-" if kappa is None else f"{kappa:.2f}"
    print()
    print(f"labelled claims            {agreement.total()}")
    print(f"agreement                  {agreed}{rate_text}")
    print(f"Cohen's kappa              {kappa_text}  (above about 0.6: good)")
    print(f"missed (judge too lenient) {agreement.missed}  unsupported claims it let through")
    print(f"too strict                 {agreement.too_strict}  supported claims it rejected")
    if agreement.total() < 30:
        print("\nFewer than 30 labels: a first look, not a verdict (EVALS.md, section 9).")
    return 0


def _print_crosscheck_row(c: Any) -> None:
    def pair(ours: float | None, theirs: float, agrees: bool | None) -> str:
        mark = {True: "ok", False: "DIFFER", None: "-"}[agrees]
        ours_text = "-" if ours is None else f"{ours:.2f}"
        return f"{ours_text:>5} / {theirs:.2f}  {mark:<6}"

    faith = pair(c.ours_faithfulness, c.theirs.faithfulness, c.faithfulness_agrees())
    relevant = pair(c.ours_completeness, c.theirs.relevancy, c.relevance_agrees())
    print(f"{faith:>27}   {relevant:>27}   {c.question[:60]}")
    if c.faithfulness_agrees() is False:
        print(f"{'':6}deepeval faithfulness: {c.theirs.faithfulness_reason[:200]}")
    if c.relevance_agrees() is False:
        print(f"{'':6}deepeval relevancy: {c.theirs.relevancy_reason[:200]}")


def _print_crosscheck_summary(comparisons: list[Any]) -> None:
    def ratio(values: list[bool | None]) -> str:
        known = [v for v in values if v is not None]
        return f"{sum(known)}/{len(known)}" + (f"  {sum(known) / len(known):.0%}" if known else "")

    print()
    print(f"faithfulness agreement   {ratio([c.faithfulness_agrees() for c in comparisons])}")
    print(f"relevance agreement      {ratio([c.relevance_agrees() for c in comparisons])}")
    differ = [c.question for c in comparisons if c.disagrees()]
    if differ:
        print("\nlabel these first (the judges disagree):")
        for question in differ:
            print(f"  - {question}")


def _print_answer_row(result: rag_eval_answers.AnswerResult) -> None:
    correct = result.correct()
    facts = "-" if correct is None else ("yes" if correct else "NO")
    faith = result.judgment.faithfulness()
    faith_text = "-" if faith is None else f"{faith:.2f}"
    relevant = result.cites_relevant()
    if not result.citations_valid():
        cites = "INVALID"
    elif not result.cited:
        cites = "none"
    else:
        cites = {True: "relevant", False: "other", None: "ok"}[relevant]
    refused = result.judgment.refusal() + ("" if result.refusal_ok() else " !")
    parts = f"{result.judgment.completeness():.2f}"
    print(
        f"{facts:>5} {faith_text:>5} {parts:>5} {cites:>8} {refused:>8}  "
        f"{result.case.question[:60]}"
    )
    if len(result.judgment.parts) > 1:
        for part, status in zip(result.judgment.parts, result.judgment.statuses, strict=True):
            print(f"{'':38}part: {part} ({status})")
    for claim in result.judgment.unsupported():
        print(f"{'':38}unsupported: {claim}")
    if result.judgment.skipped:
        print(f"{'':38}a judge skipped: {', '.join(result.judgment.skipped)}")


def _print_answer_summary(results: list[rag_eval_answers.AnswerResult]) -> None:
    def ratio(values: list[bool | None]) -> str:
        hits, total = rag_eval_answers.share(values)
        return f"{hits}/{total}" + (f"  {hits / total:.0%}" if total else "")

    answerable = [r for r in results if r.case.evidence]
    unanswerable = [r for r in results if not r.case.evidence]
    faith = rag_eval_answers.mean_faithfulness(results)
    completeness = rag_eval_answers.mean_completeness(results)
    fully = [None if (f := r.judgment.faithfulness()) is None else f == 1.0 for r in results]
    print()
    print(f"correct (key facts present)    {ratio([r.correct() for r in results])}")
    print(f"faithfulness, mean             {'-' if faith is None else f'{faith:.2f}'}")
    print(f"fully faithful answers         {ratio(fully)}")
    print(
        f"completeness, mean             {'-' if completeness is None else f'{completeness:.2f}'}"
    )
    print(f"citations valid                {ratio([r.citations_valid() for r in results])}")
    print(f"cites a relevant passage       {ratio([r.cites_relevant() for r in results])}")
    refused = [r.judgment.refusal() == "yes" for r in unanswerable]
    false_refusals = [r.judgment.refusal() == "yes" for r in answerable]
    print(f"correct refusals (no answer)   {ratio(list(refused))}")
    print(f"false refusals (has answer)    {ratio(list(false_refusals))}")
    print(
        f"partial refusals               {sum(r.judgment.refusal() == 'partly' for r in results)}"
    )
    skipped = sum(1 for r in results if r.judgment.skipped)
    print(f"a judge skipped something in   {skipped} answers")


async def _agent_eval(golden: str, min_goal: float | None = None) -> int:
    settings = get_settings()
    path = agent_eval.GOLDEN_DIR / f"{golden}.json"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in agent_eval.GOLDEN_DIR.glob("*.json")))
        print(f"No golden set {golden!r}. Available: {names}", file=sys.stderr)
        return 1
    missing = missing_provider_keys(settings)
    if missing:
        print(f"Missing API key(s): {', '.join(missing)}. Add them to .env.", file=sys.stderr)
        return 2
    cases = agent_eval.load_cases(path)
    # One Langfuse session per eval run, so its traces can be opened together.
    session_id = f"agent-eval-{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"golden set: {golden} ({len(cases)} questions)")
    print(
        f"model:      {settings.model_for(Tier.FAST)} "
        f"(reasoning effort: {settings.effort_for(Tier.FAST)})   "
        f"max tool rounds: {settings.max_tool_rounds}\n"
    )
    print(
        f"{'goal':4} {'tools':5} {'args':4} {'facts':5} {'ground':>6} {'rounds':>6} "
        f"{'errors':>6} {'tokens':>7} {'secs':>5}  question"
    )

    started = time.perf_counter()
    results = []
    failed = 0
    for case in cases:  # one at a time: a filings search already makes 20 reranker calls
        try:
            result = await agent_eval.evaluate_case(case, settings, session_id)
        except Exception as exc:  # a provider outage shouldn't throw away the finished cases
            failed += 1
            print(f"{'FAIL':5}  {type(exc).__name__}: {exc}  ({case.question[:50]})")
            continue
        results.append(result)
        goal = "yes" if result.goal_met() else "NO"
        verdict = "miss" if result.missing else "ok"
        args = "-" if not case.expected_args else "miss" if result.wrong_args else "ok"
        found = result.facts_found()
        facts = f"{sum(found)}/{len(found)}" if found else "-"
        ground = "-" if result.grounded is None else f"{result.grounded:.2f}"
        errors = f"{result.errors}{'' if agent_eval.error_ok(result) else '!'}"
        print(
            f"{goal:4} {verdict:5} {args:4} {facts:5} {ground:>6} {result.rounds:6} "
            f"{errors:>6} {result.tokens:7,} {result.seconds:5.1f}  {case.question[:60]}"
        )
        notes = [f"called: {', '.join(result.called) or '(none)'}"]
        if result.missing:
            notes.append(f"missing: {', '.join(result.missing)}")
        if result.extra:
            notes.append(f"extra: {', '.join(result.extra)}")
        if result.wrong_args:
            tickers = ", ".join(result.args.get("ticker", [])) or "none"
            notes.append(f"args not used: {', '.join(result.wrong_args)} (tickers: {tickers})")
        missing_facts = [f for f, ok in zip(case.facts, found, strict=True) if not ok]
        if missing_facts:
            notes.append(f"facts missing: {', '.join(missing_facts)}")
        print(f"{'':58}{'   '.join(notes)}")
        for claim in result.ungrounded:
            print(f"{'':58}not in any tool result: {claim}")
        # A failed goal shows what's needed to tell why: the tool errors, with the call that
        # caused them, and the answer itself (did the agent drop a hedge, or the extractor?).
        if not result.goal_met():
            for error in result.error_messages:
                print(f"{'':58}tool error: {error[:200]}")
            answer = " ".join(result.answer.split())
            print(textwrap.indent(textwrap.fill(f"answer: {answer}", width=100), " " * 58))
    seconds = time.perf_counter() - started

    if not results:
        print("\nNo question finished.", file=sys.stderr)
        return 1
    n = len(results)
    rounds = [r.rounds for r in results]
    capped = sum(1 for r in results if r.rounds >= settings.max_tool_rounds)
    errors_wrong = sum(1 for r in results if not agent_eval.error_ok(r))
    tokens = sum(r.tokens for r in results)
    selection = agent_eval.tool_selection_rate(results)
    traces = f"Langfuse session {session_id}" if tracing_configured(settings) else "(tracing off)"
    goals_met, _ = agent_eval.goal_rate(results)
    print(f"\ngoal met:        {goals_met}/{n} (right steps, key facts, every claim grounded)")
    print(f"tool selection:  {selection:.0%} called every expected tool")
    print(f"no extra tools:  {agent_eval.no_extra_rate(results):.0%}")
    args_ok, args_checked = agent_eval.args_rate(results)
    print(f"right arguments: {args_ok}/{args_checked} questions (right company, period)")
    print(
        f"rounds:          mean {sum(rounds) / n:.1f}, max {max(rounds)}; "
        f"{capped} hit the cap of {settings.max_tool_rounds}"
    )
    print(f"tool errors:     {errors_wrong} question(s) not as expected (marked !)")
    print(f"tokens:          {tokens:,} in all, {tokens // n:,} per question")
    print(f"time:            {seconds:.0f} s for {n} questions, {failed} failed")
    print(f"traces:          {traces}")
    flush_traces(settings)
    if failed:
        return 1
    # A quality gate for CI: fail the run when too few goals were met.
    if min_goal is not None and goals_met / n < min_goal:
        print(f"FAILED: goal met {goals_met / n:.0%} is below --min-goal {min_goal:.0%}")
        return 1
    return 0


def _print_ranking(title: str, hits: list[rag_search.Hit]) -> None:
    print(title)
    if not hits:
        print("  nothing found\n")
        return
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank:4}  {hit.score:6.3f}  {hit.id}  ({hit.title[:30]})")
    print()


async def _print_inventory(conn: psycopg.AsyncConnection[Any]) -> None:
    rows = await rag_store.inventory(conn)
    if not rows:
        print("The chunks table is empty: run `sentinel rag store TICKER`.")
        return
    print(f"{'ticker':6}  {'form':4}  {'filed':10}  {'chunks':>6}  {'words':>8}  model")
    for ticker, form, filed, model, count, words in rows:
        print(f"{ticker:6}  {form:4}  {filed!s:10}  {count:6}  {words:8,}  {model}")
    print(f"\ntable size with indexes: {await rag_store.table_size(conn)}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(prog="sentinel")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="print the effective model and tracing configuration")
    sub.add_parser("worker", help="run the autonomous-mode worker (jobs, schedules)")
    sub.add_parser("mcp", help="run Sentinel as an MCP server on stdio (for MCP clients)")
    prompts_cmd = sub.add_parser("prompts", help="prompt versioning in Langfuse")
    prompts_steps = prompts_cmd.add_subparsers(dest="step", required=True)
    prompts_steps.add_parser("push", help="upload the code's prompts as new production versions")
    research_cmd = sub.add_parser(
        "research", help="research a question with a supervisor and parallel subagents"
    )
    research_cmd.add_argument("question", nargs="+", help="the question (quotes optional)")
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
    embed = rag_steps.add_parser("embed", help="step 3: turn the saved chunks into vectors")
    embed.add_argument("ticker")
    embed.add_argument("--form", choices=rag_load.FORMS, default="10-K")
    similar = rag_steps.add_parser("similar", help="rank the chunks against a question")
    similar.add_argument("ticker")
    similar.add_argument("question", nargs="+")
    similar.add_argument("--form", choices=rag_load.FORMS, default="10-K")
    similar.add_argument("--top", type=int, default=5)
    store = rag_steps.add_parser("store", help="step 4: save the embedded chunks in Postgres")
    store.add_argument("ticker")
    store.add_argument("--form", choices=rag_load.FORMS, default="10-K")
    rag_steps.add_parser("db", help="what's stored in the chunks table")
    find = rag_steps.add_parser("search", help="step 5: vector + keyword search, fused (RRF)")
    find.add_argument("question", nargs="+")
    find.add_argument("--ticker", help="only this company, e.g. NVDA")
    find.add_argument("--form", choices=rag_load.FORMS, help="only 10-K or only 10-Q")
    find.add_argument("--top", type=int, default=5)
    rerank = rag_steps.add_parser("rerank", help="step 6: search, then a model grades each result")
    rerank.add_argument("question", nargs="+")
    rerank.add_argument("--ticker", help="only this company, e.g. NVDA")
    rerank.add_argument("--form", choices=rag_load.FORMS, help="only 10-K or only 10-Q")
    rerank.add_argument("--top", type=int, default=5)
    answer = rag_steps.add_parser("answer", help="step 7: retrieve passages and answer from them")
    answer.add_argument("question", nargs="+")
    answer.add_argument("--ticker", help="only this company, e.g. NVDA")
    answer.add_argument("--form", choices=rag_load.FORMS, help="only 10-K or only 10-Q")
    answer.add_argument("--top", type=int, default=5, help="passages to answer from")
    evaluate = rag_steps.add_parser("eval", help="step 8: score search and rerank on a golden set")
    evaluate.add_argument("golden", nargs="?", default="nvda_10k", help="golden set name")
    eval_answers = rag_steps.add_parser(
        "eval-answers", help="step 8, part 2: run the pipeline on a golden set and judge answers"
    )
    eval_answers.add_argument("golden", nargs="?", default="nvda_10k", help="golden set name")
    golden_parts = rag_steps.add_parser(
        "golden-parts", help="draft missing question parts in a golden set, for review"
    )
    golden_parts.add_argument("golden", nargs="?", default="nvda_10k", help="golden set name")
    cross = rag_steps.add_parser(
        "crosscheck", help="re-score the last saved answer run with a second judge (DeepEval)"
    )
    cross.add_argument("run", nargs="?", help="a saved run file (default: the newest)")
    label = rag_steps.add_parser("label", help="label the claims in a saved answer run by hand")
    label.add_argument("run", nargs="?", help="a saved run file (default: the newest)")
    calibrate = rag_steps.add_parser(
        "calibrate", help="measure the faithfulness judge against the hand labels"
    )
    calibrate.add_argument("golden", nargs="?", default="nvda_10k", help="golden set name")
    agent = sub.add_parser("agent", help="evaluate the research agent")
    agent_steps = agent.add_subparsers(dest="step", required=True)
    agent_evaluate = agent_steps.add_parser(
        "eval", help="run the golden questions through the agent; score tools, rounds, errors"
    )
    agent_evaluate.add_argument("golden", nargs="?", default="agent", help="golden set name")
    agent_evaluate.add_argument(
        "--min-goal", type=float, help="exit 1 when the share of goals met is below this (0-1)"
    )
    args = parser.parse_args(argv)
    # A question can arrive as several words: typed without quotes, or split at the spaces by
    # an IDE run configuration. Either way it's one question.
    if args.command == "rag" and args.step in ("similar", "search", "rerank", "answer"):
        args.question = " ".join(args.question)

    if args.command == "config":
        return _print_config()
    if args.command == "rag" and args.step == "load":
        return asyncio.run(_rag_load(args.ticker, args.form, args.show))
    if args.command == "rag" and args.step == "split":
        return _rag_split(args.ticker, args.form, args.words, args.overlap, args.show)
    if args.command == "rag" and args.step == "embed":
        return asyncio.run(_rag_embed(args.ticker, args.form))
    if args.command == "rag" and args.step == "similar":
        return asyncio.run(_rag_similar(args.ticker, args.form, args.question, args.top))
    if args.command == "rag" and args.step == "store":
        return asyncio.run(_rag_store(args.ticker, args.form))
    if args.command == "rag" and args.step == "db":
        return asyncio.run(_rag_db())
    if args.command == "rag" and args.step == "search":
        return asyncio.run(_rag_search(args.question, args.ticker, args.form, args.top))
    if args.command == "rag" and args.step == "rerank":
        return asyncio.run(_rag_rerank(args.question, args.ticker, args.form, args.top))
    if args.command == "rag" and args.step == "answer":
        return asyncio.run(_rag_answer(args.question, args.ticker, args.form, args.top))
    if args.command == "rag" and args.step == "eval":
        return asyncio.run(_rag_eval(args.golden))
    if args.command == "rag" and args.step == "eval-answers":
        return asyncio.run(_rag_eval_answers(args.golden))
    if args.command == "rag" and args.step == "golden-parts":
        return asyncio.run(_rag_golden_parts(args.golden))
    if args.command == "rag" and args.step == "crosscheck":
        return asyncio.run(_rag_crosscheck(args.run))
    if args.command == "rag" and args.step == "label":
        return _rag_label(args.run)
    if args.command == "rag" and args.step == "calibrate":
        return asyncio.run(_rag_calibrate(args.golden))
    if args.command == "agent" and args.step == "eval":
        return asyncio.run(_agent_eval(args.golden, args.min_goal))
    if args.command == "prompts" and args.step == "push":
        return _prompts_push()
    if args.command == "mcp":
        from sentinel.mcp import build_server

        build_server().run("stdio")  # blocks; the MCP client talks over stdin/stdout
        return 0
    if args.command == "worker":
        return asyncio.run(_worker())
    if args.command == "research":
        return asyncio.run(_research(" ".join(args.question)))
    return asyncio.run(_smoke(Tier(args.tier), args.effort, args.question))


if __name__ == "__main__":
    raise SystemExit(main())
