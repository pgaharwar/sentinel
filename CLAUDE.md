# CLAUDE.md: rules for working in this repo

Sentinel is a LangGraph financial research agent: a chat API, autonomous runs on a schedule or
trigger, and (later) its own MCP server. Read `DESIGN.md` for the architecture and roadmap before
making changes.

## Learning first

This project is for **learning** agentic and RAG systems, not for shipping a finished product.
Every change should make the concepts easier to follow, not harder.

- **One concept, one place.** Each pipeline stage (load, split, embed, store, retrieve,
  rerank, generate, evaluate) is its own small, clearly named function or module, so you can
  read the pipeline in order and run each step on its own.
- **Show the mechanism.** Prefer a few explicit lines over a library wrapper that hides the
  concept being learned. Use a library when it *is* the concept (LangGraph, pgvector) or when
  writing it ourselves teaches nothing.
- **Explain as you go.** Module docstrings say what the step does, why it exists and what the
  common alternatives are. Non-obvious choices get a comment or a DESIGN decision row.
- **Build in visible steps.** Add one stage at a time, each with a way to see its output
  (a CLI command, a test or a trace), before adding the next.
- **Don't over-build.** No features, options or abstractions "for later". Production
  hardening comes after the concepts are clear.

## How we work

- **Small, iterative changes.** One feature or fix per branch and pull request. Branch names:
  `feat/<short-name>`, `fix/<short-name>`, `docs/<short-name>`, `chore/<short-name>`.
- **Conventional commits:** `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`, `refactor: ...`, `chore: ...`.
- **Docs move with code.** Every change that alters behaviour, configuration, commands or
  architecture updates `README.md` and/or `DESIGN.md` in the *same* pull request. New decisions
  get a row in the decision log in `DESIGN.md`. Every RAG change also updates `docs/RAG.md`
  (concept, what we do, how to run it, alternatives); every eval change updates `docs/EVALS.md`;
  every memory or context change updates `docs/MEMORY.md`.
- **Known gaps stay visible.** A shortcut taken on purpose (not production-hardened yet) gets a
  row in `docs/GAPS.md` and a `GAP Gn` comment at the spot in the code; closing one removes
  the marker and moves the row to "Closed". `tests/test_gaps.py` keeps the two in sync.
- **Green before merge.** Run `make check` (ruff, mypy, pytest) locally; CI runs the same checks.
- Never push directly to `main` except for the initial scaffold.

## Commands

| Task | Command |
| --- | --- |
| Install dependencies | `make setup` (uses `uv`) |
| Create `.env` with generated secrets | `make env` |
| Start the stack (app, Postgres, Langfuse) | `make up` |
| Lint, type-check, test | `make check` |
| One real model call through the graph | `make smoke` |
| Show effective model config | `make config` |
| RAG step 1: load a filing into sections | `make rag-load T=NVDA` |
| RAG step 2: split it into chunks | `make rag-split T=NVDA` |
| RAG step 3: embed the chunks; rank them against a question | `make rag-embed T=NVDA`, `make rag-similar T=NVDA Q="..."` |
| RAG step 4: store them in Postgres; list what's stored | `make rag-store T=NVDA`, `make rag-db` |
| RAG step 5: hybrid search (vector + keyword, RRF) | `make rag-search Q="..." T=NVDA` |
| RAG step 6: rerank the search results with the model | `make rag-rerank Q="..." T=NVDA` |
| RAG step 7: answer from the filings, with citations | `make rag-answer Q="..." T=NVDA` |
| RAG step 8: score retrieval on the golden set | `make rag-eval` |
| RAG step 8, part 2: answer the golden set and judge the answers | `make rag-eval-answers` |
| Draft missing question parts in a golden set (local; review the diff) | `make rag-golden-parts` |
| Re-score the last answer run with a second judge (local; DeepEval) | `make rag-crosscheck` |
| Label the last run's claims by hand (local; interactive) | `make rag-label` |
| Measure the faithfulness judge against the labels (local) | `make rag-calibrate` |
| Score the agent's tools, rounds and errors on its golden set | `make agent-eval` |
| Research mode: supervisor and parallel subagents | `make research Q="..."` |
| Background reports; the worker's log | `make reports U=<user>`, `make worker-logs` |
| Upload the agent's prompt to Langfuse (new production version) | `make prompts-push` |
| SQL prompt in the app database | `make psql` |

## Code style: simple and readable

Write code the way a pragmatic programmer writes it for a colleague to review: plain, obvious,
easy to follow. It doesn't have to be perfect; it has to be simple.

- **Simple beats clever.** Plain functions and plain data (dicts, dataclasses) over class
  hierarchies, metaprogramming and generic frameworks. Add an abstraction only when there are
  two real uses for it.
- **Easy to read top to bottom.** Small functions with clear names, early returns instead of
  deep nesting, no one-liners that need a second read.
- **Comments say why, not what.** A one- or two-line docstring on public functions; a comment
  wherever a reader would otherwise ask "why is this here?".
- **Robust where it matters.** Handle the edge cases that cost money or break users (timeouts,
  retries, empty or bad data, cancellation, model cost) clearly. Skip speculative ones.
- **Reviewable changes.** A reviewer should be able to read the whole diff in one sitting.

## Code rules

- **Every LLM call goes through `sentinel.models.get_chat_model(tier)`.** Never construct a
  provider client or hard-code a model name in a node. Models and reasoning effort are config
  (`SENTINEL_FAST_*`, `SENTINEL_STRONG_*`). Default to the `fast` tier; use `strong` only where an
  evaluation shows `fast` falls short, and note why in `DESIGN.md`.
- **Graph nodes** take `(state, runtime: Runtime[RunContext])` and return a *partial* state
  update. Never mutate `state` in place. Per-run facts (user, tier, effort) belong in
  `RunContext`, not in state.
- **Every graph run uses `observability.run_config(...)`**, which sets the recursion cap, trace
  callbacks and trace metadata. Never rely on LangGraph's default recursion limit (10,007).
- **Async** for anything that does I/O. No blocking calls inside `async def`.
- **Typed:** `mypy --strict` must pass. Pydantic models at every API boundary.
- **Secrets** come from environment variables only. Never commit `.env`, never log keys, prompts
  containing personal data, or full model responses at INFO level.
- **Dependencies** are added with `uv add` (runtime) or `uv add --dev` (tooling) so `uv.lock`
  stays in sync. Keep version ranges bounded.

## Tests

- Unit tests run on the fake models (`fake:<label>` chat models and the `fake:hash`
  embedder, set in `tests/conftest.py`): no API keys, no network, deterministic. Every new
  node, route or tool gets tests.
- Database tests (marked `@needs_db` in `tests/test_rag_*.py`) run against a real
  Postgres with pgvector when `SENTINEL_TEST_DATABASE_URL` names a database ending in `_test`,
  and skip otherwise. CI provides one.
- Anything that needs a real model or service is an explicit opt-in (`make smoke`, `make rag-eval`,
  `make agent-eval`).

## Layout

```
src/sentinel/
  config.py          settings (env prefix SENTINEL_), model tiers, reasoning effort
  models.py          chat model factory, effort validation, fake model
  observability.py   Langfuse tracing, run config, logging
  db.py              Postgres access
  auth.py            authentication: API key -> user id
  guardrails.py      PII masking on the way in, advice check on the way out
  ratelimit.py       per-user requests per minute (Redis fixed window)
  routing.py         picks the model tier from the question (when enabled)
  memory.py          memory in Postgres: checkpointer (thread = user + session) and store
  profile.py         long-term memory: the per-user profile (watchlist, preferences)
  mcp.py             MCP: Sentinel's tools as a server; configured servers' tools for the agent
  prompts.py         prompt versioning: Langfuse production version, code as fallback
  jobs.py            autonomous mode: Redis job queue, worker, schedules, triggers, reports
  data/              data sources: http.py (retries, cache), edgar.py, finnhub.py, companies.py
  tools.py           agent tools (return JSON or "Error: ..." text, never raise)
  rag/               RAG pipeline, one module per step (load, split, embed, store, search, rerank,
                     retrieve = search + rerank, generate, evaluate, judges,
                     evaluate_answers, crosscheck (DeepEval, dev-only), labels (hand labels,
                     calibration); golden/ question sets, golden/labels/ hand labels)
  graphs/            LangGraph graphs (state.py holds state + RunContext; ask.py is the agent;
                     research.py is the supervisor with parallel subagents;
                     context.py trims the history the model sees; evaluate.py scores the
                     agent's trajectories; online_eval.py scores live
                     answers on their traces; golden/ question sets)
  api/               FastAPI app, routes (jobs.py: autonomous-mode routes), schemas
  cli.py             `sentinel config | smoke | rag ... | agent eval | research | worker | mcp`
deploy/k8s/          Kubernetes manifests (Kustomize): API, worker, config
tests/               pytest suite (fake and scripted models, mocked HTTP; fakes.py, fixtures/)
scripts/             developer scripts (init_env.py)
```
