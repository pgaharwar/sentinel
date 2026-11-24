# Sentinel design

This file is the source of truth for architecture and decisions. Update it in the same pull
request as any change that affects them.

## Goals

Sentinel is first a **learning project**: every pipeline (agent loop, RAG, evaluation,
autonomous runs) is built in explicit, readable steps, so each concept can be followed and
run on its own. See "Learning first" in `CLAUDE.md`.

- Answer research questions about public companies, grounded in SEC filings and market
  data, with citations.
- Run research autonomously (on a schedule or when an event fires) and publish briefings after
  compliance checks and human approval.
- Expose the agent's capabilities as an MCP server for other agents and tools.
- Production habits from day one: typed config, tracing, tests without network access, CI.

Non-goals: personalised investment advice, trade execution.

## Architecture

```
 Chat API clients     MCP clients (Phase 9)     Schedules / triggers (Phase 7)
        |                     |                              |
     FastAPI             MCP server                        Worker
        \____________________ | _____________________________/
                              v
                   LangGraph runtime (graphs/)
        supervisor -> research | market data | news -> writer -> compliance
                              |
     Postgres + pgvector   Redis (Phase 7)   LLM APIs, EDGAR, Finnhub   Langfuse
```

All three entry points are thin layers over the same graphs, so every guardrail, trace and test
applies to all of them.

### Current state (Phase 2)

```
START -> agent --(tool calls?)--> tools -> agent -> ... -> END
```

`agent` calls the configured model with the tools bound; `tools` (LangGraph's `ToolNode`) runs
the requested tools in parallel. The loop is hand-written rather than LangChain's prebuilt
`create_agent`, so the later phases (supervisor, compliance, approval) extend a graph we
already understand. The API exposes it as `/v1/ask` (JSON) and `/v1/ask/stream` (SSE).

Data layer (`src/sentinel/data/`): small async clients for SEC EDGAR and Finnhub on one HTTP
helper (timeouts, retries on network errors, 429 and 5xx, a 10-requests-a-second gap for the
SEC, an in-memory TTL cache). Numbers in reported results come from XBRL facts, never from
model memory or RAG text. Tools accept any SEC-registered ticker; `SENTINEL_COVERAGE` names the
companies followed closely, whose filings Phase 3 indexes.

### Target graph (Phases 4 to 7)

`intake` -> `supervisor` (dispatches subagents with `Send`, loops until it has enough) ->
`writer` -> `compliance` (fixed checks; failures loop back to `writer`, capped) -> chat:
`respond` / autonomous: `approval` (`interrupt()`) -> `publish`.

## Key design rules

| Area | Rule |
| --- | --- |
| Models | Every call goes through `models.get_chat_model(tier)`. Two tiers, each with its own model id and reasoning effort from config. `fast` is the default everywhere. |
| Reasoning effort | Validated against the model's LangChain profile when the model is built, so a bad value fails at startup. Callers may override per request when `SENTINEL_ALLOW_REQUEST_OVERRIDES` is on. |
| State vs context | State (checkpointed) holds what changes during a run. `RunContext` holds per-run facts: user, tier, effort. |
| Run limits | Every run sets `recursion_limit` from config (default 25), never LangGraph's default. |
| Tracing | Every run gets a fresh Langfuse handler; user, session and tags go in run metadata. Tracing failures never fail a request. |
| Streaming | FastAPI's native SSE (`EventSourceResponse`), with automatic 15 s keep-alive pings. Request validation runs in a dependency, so errors are real HTTP statuses, never a 200 stream with an error inside. The graph runs in its own task (`routes._detached`): Starlette's disconnect cancellation is sticky (anyio) and would otherwise cancel LangGraph's cleanup and leave the model call running. A regression test covers it. |
| Simplicity | Prefer the simplest, most readable code that handles real edge cases (cost, failures, disconnects) over stylistic polish. See "Code style" in `CLAUDE.md`. |
| Production | `SENTINEL_ENV=prod` fails startup on unsafe settings (fake chat or embedding models, no tracing, request overrides on) and logs JSON. Checks live in `Settings` (one validator) and the app lifespan, nowhere else. |
| Testing | Unit tests use `fake:` models (deterministic echo, supports streaming) or a scripted tool-calling model. Data sources answer from recorded-format responses via `httpx.MockTransport`; any real network call fails the test. |
| Tools | Tools return compact JSON, or an `Error: ...` string the model can explain; they never raise. Money is pre-formatted (`$60.92B`) because models misread long digit strings. Tool rounds are capped; the last turn binds tools with `tool_choice="none"` (Anthropic: `{"type": "none"}`), since providers reject tool-call history without tool definitions. |
| Secrets | Environment only. `.env` is generated locally by `scripts/init_env.py` and git-ignored. |

## Stack

| Layer | Choice |
| --- | --- |
| Orchestration | LangGraph 1.2 |
| Components | LangChain 1.4 (`init_chat_model`, later loaders, splitters, `PGVector`) |
| Models | Fast: `openai:gpt-6-luna` (effort `low`). Strong: `openai:gpt-6.1-sol` (effort `medium`). Anthropic Haiku 5.5 / Sonnet 5.5 by config. |
| API | FastAPI, versioned `/v1`, SSE streaming |
| Storage | Postgres 17 + pgvector (vectors, checkpoints, long-term memory) |
| Tracing | Langfuse v4 self-hosted (SDK 5) |
| Data (Phase 2+) | SEC EDGAR APIs (filings, XBRL facts), Finnhub free tier (quotes, news, earnings dates) |
| Tooling | Python 3.12, uv, ruff, mypy strict, pytest, GitHub Actions, Docker Compose |

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Foundation: config, model tiers with reasoning effort, minimal graph, API with streaming, Langfuse, Docker Compose, CI | Done |
| 2 | First agent: tool-calling loop with Finnhub and EDGAR company-facts tools | Done |
| 3 | RAG over filings: ingestion, hybrid search, reranking, citations, agentic RAG subgraph | Built (steps 1-8, with retrieval, answer, judge-calibration, agent and online evals) |
| 4 | Memory and context: Postgres checkpointer, long-term store, history trimming | Built (conversations, trimming, per-user profile; smarter selection is gap G22) |
| 5 | Supervisor and subagents (`Command`, `Send`) | Built (`/v1/research`: plan, parallel subagents, report) |
| 6 | Compliance, guardrails, PII masking, authentication, human approval | Built (API keys, PII masking, advice check; human approval comes with the schedules it guards, Phase 7) |
| 7 | Autonomous mode: worker, Redis queue, schedules and event triggers | Built (worker, Redis list queue, schedules, filing trigger, reports, human approval) |
| 8 | Evaluation in CI, LLM-as-judge, dashboards, prompt versioning | Built (weekly eval workflow with a goal gate, agent prompt in Langfuse, dashboard guide; judges since Phase 3) |
| 9 | MCP: consume external servers, expose our own | Built (`sentinel mcp` stdio server; `SENTINEL_MCP_SERVERS` tools for the agent) |
| 10 | Production hardening: rate limits, caching, model routing, Kubernetes | Built (rate limits, search cache, routing, Kubernetes manifests, image publishing; automated deploys are gap G13) |

## Decision log

| Date | Decision | Why |
| --- | --- | --- |
| 2026-10-23 | LangGraph for orchestration, LangChain for components | Loops, durable state, human approval and subagents; LangChain supplies integrations |
| 2026-10-23 | Two model tiers, each with configurable model and reasoning effort; cheapest tier by default | Cost: gpt-6-luna and Claude Haiku 5.5 cost $0.10 / $0.50 per million tokens, about 1/20 of the strong tier |
| 2026-10-23 | OpenAI as the default provider; Anthropic by config | The OpenAI key is available now; switching is configuration only |
| 2026-10-23 | Self-hosted Langfuse for tracing | Open source; data stays local, as a regulated firm would require |
| 2026-10-23 | Postgres + pgvector as the single database | One system for vectors, checkpoints and memory |
| 2026-10-23 | EDGAR + Finnhub free tier for data | Free to start; behind one interface so a paid provider can replace it |
| 2026-10-23 | API first; UI later on the same API | A future web, Slack or mobile client needs no backend changes |
| 2026-10-24 | SSE via FastAPI's `EventSourceResponse`; graph streamed from a detached task | Less code, keep-alive pings built in; a client disconnect provably stops the model call (found in testing: before this, it kept generating) |
| 2026-10-25 | Publish every local port on 127.0.0.1 only | The API has no authentication until Phase 6 and Langfuse holds prompts and answers; nothing should be reachable from other devices on the network |
| 2026-10-25 | Production checks at startup instead of runtime checks | A misconfigured deploy should fail its health check and never serve traffic; development keeps the convenient defaults |
| 2026-10-25 | Hand-written agent loop (`agent` + `ToolNode`) instead of `create_agent` | Same few lines, but every step is visible and the graph grows into the supervisor design without swapping abstractions |
| 2026-10-25 | Numbers from XBRL company facts, dedupe by latest filing, ~3-month periods only for quarters | Comparatives and year-to-date figures otherwise produce wrong "quarterly" numbers |
| 2026-10-25 | Any SEC-registered ticker for live tools; a configurable *coverage* list for depth | The fixed watchlist mixed two ideas. Live lookups are cheap and need no list (CIK from the SEC ticker file); coverage drives what RAG indexes. Per-user watchlists arrive with authentication (Phase 6) |
| 2026-10-25 | RAG pipeline hand-built, one module and one CLI command per step, output saved to `.data/` | Learning first: each stage (load, split, embed, store, search, rerank) can be read, run and inspected on its own instead of hidden inside a framework wrapper |
| 2026-10-25 | Filings split at their own "Item" headings; the longest occurrence of each heading wins | Sections give every chunk its context ("Item 1A. Risk Factors"); the table of contents repeats every heading with no text under it |
| 2026-10-26 | Chunks: ~400 words, 50-word sentence overlap, never across Items, a context header on each, stable ids | A sensible default to measure against in step 8; headers make chunks findable and citable; stable ids make re-indexing idempotent |
| 2026-10-26 | Pipeline files stay local in `.data/` (raw HTML cached once); S3 only when ingestion runs on several machines | Files are easy to open while learning; in production raw HTML goes to object storage and chunks to Postgres, and only four small functions touch files |
| 2026-10-26 | Embeddings: `openai:text-embedding-3-small` by config (`SENTINEL_EMBEDDING_MODEL`), batches of 64, a hashing fake for tests, saved vectors record their model | Cheapest current OpenAI model to start; the choice is measured in step 8. Recording the model prevents silently comparing vectors from different models |
| 2026-10-26 | One `chunks` table in Postgres: metadata, the embedding model, `vector(1536)` with HNSW, a generated `tsvector` with GIN; writes replace a whole filing in one transaction | The data model fits in one readable SQL file; storing the model prevents mixing vector spaces; replacing per filing leaves no stale chunks after a re-split |
| 2026-10-26 | Database tests against a real Postgres (CI service), only on databases named `*_test` | Mocking SQL would test nothing; the name guard protects real data from the tests' DROP TABLE |
| 2026-10-26 | Hybrid search: 20 vector + 20 keyword candidates, merged with RRF (k=60); keyword words ORed; `hnsw.ef_search` 100 | RRF needs no tuning and ignores incomparable score scales; AND-ed keywords fail on natural questions; a wider HNSW search keeps filtered results complete |
| 2026-10-26 | Rerank with the fast-tier chat model as a judge: one call per candidate (20, in parallel), a 0-10 grade, stable sort | No new dependency or key, the prompt is readable, and it goes through `get_chat_model` like every LLM call; a cross-encoder (Cohere, bge-reranker) is the faster, cheaper drop-in if evaluation says reranking pays off |
| 2026-10-27 | Generate from the top 5 reranked passages, numbered [n] with their source; rules: only these passages, cite every statement, say when they don't answer; citations parsed back out | Inline [n] citations are readable and checkable by code; parsing them shows unused passages and invented citation numbers; no passages means no model call |
| 2026-10-27 | Agentic RAG as one tool, `search_filings`, returning passages (source, link, relevance, text), not an answer; the agent generates under a cite-the-source rule | The agent decides when and what to search and can combine text with exact figures; one tool is the smallest step, and a retrieve-grade-rewrite subgraph can come later if evaluation shows single searches miss |
| 2026-10-28 | Token usage per request counted by a `UsageMetadataCallbackHandler` in the run config, not read from the last reply | The last reply covers one call; the callback sees every model call in the run, including those inside tools (the reranker), so `/v1/ask` reports what the request really cost |
| 2026-10-28 | Loader drops page numbers (1-3 digits, `F-n`) and "Table of Contents" lines, and rejoins paragraphs split by a page break | They appeared mid-sentence in retrieved passages; the narrow pattern leaves years and numbers inside sentences or table rows alone |
| 2026-10-28 | Retrieval evaluation on a golden set where relevance is an evidence phrase in the passage, not a chunk id; rank recorded at every stage; hit@5, MRR, found-in-20 | Phrases survive re-chunking and repeated facts; per-stage ranks show what fusion and reranking each add, and found-in-20 shows the reranker's ceiling |
| 2026-11-01 | Agent eval: golden questions with expected tools, scored by code from the run's messages (superset tool match, extra tools, rounds, `Error:` results, tokens); an explicit command, each run traced to one Langfuse session | Trajectory checks need no judge, so they're cheap and readable; a superset match tolerates harmless variation (one round or two) that exact sequences flag; it calls the real model, so it stays out of `make check`; scores move to Langfuse with the golden sets (eval roadmap step 6) |
| 2026-11-01 | A separate eval guide (`docs/EVALS.md`) and an eval roadmap: retrieval metrics, then answer quality, agent trajectories, per-request online scores, feedback | Evals cut across RAG, the agent and production; each kind (offline/online, component/end-to-end, code/LLM/human judge) gets built by hand before adopting a framework |
| 2026-11-01 | `rag eval` checks that each golden-set ticker has chunks for the configured embedding model, and stops if not, instead of creating an empty table | An empty or mismatched index scores 0% and looks like a retrieval failure; failing fast names the missing `rag-store` |
| 2026-11-01 | Recall@5, precision@5 and nDCG@5 (binary) in `rag eval`, with every stored chunk containing the evidence as the relevant set; questions whose evidence no chunk contains are flagged and not scored | Repeated facts make "how many relevant passages exist" matter; a phrase no chunk contains is a labelling error, not a retrieval miss, and would otherwise drag every metric down |
| 2026-11-02 | Intentional shortcuts tracked in `docs/GAPS.md` with stable ids and `GAP Gn` comments at each spot in the code; a test keeps both in sync | The gaps stay visible to anyone reading the code, and a closed gap can't leave a stale marker or an open one lose its marker |
| 2026-11-02 | Faithfulness judged in one structured call (claims + verdicts) with a sentence-coverage check; online judging sampled only at volume; in-request self-correction (rewrite and re-search, regenerate) as a separate, eval-gated roadmap item | One call is enough for short answers if calibrated; sampling is about measuring a rate, not price; correcting a response costs every request latency and calls, so it must earn its place on the golden set |
| 2026-11-02 | Answer evals: key facts and citations checked by code; one **strong-tier** structured judge call per answer (claims per code-numbered sentence, relevance, refusal) | Strong tier because a judge must be at least as capable as the fast-tier model it grades; code-numbered sentences stop the judge skipping unsupported ones; not calibrated yet (GAPS G19) |
| 2026-11-02 | Specialized answer judges instead of one combined call: claims extracted (fast tier) without the passages, then verified (strong tier); question split (fast) without the answer, then each part checked (strong) for completeness and full/partial refusal | One criterion per judge avoids cross-contamination and allows per-judge calibration; blind preparation stops a judge from shaping the task it grades; partial refusals make multi-part and half-answerable questions measurable |
| 2026-11-02 | Offline, a question's parts are pinned in the golden set (none listed = one part); the model splitter only for questions without a golden set | A model's split varies between runs (2 parts, then 3), which would move completeness with no change in the answer |
| 2026-11-02 | Every golden question must list its parts; `rag golden-parts` drafts missing ones with the live splitter for human review, and the answer eval refuses sets with gaps | A missing list silently meant "one part", so a multi-part question without "and" could slip through; offline parts are now the live splitter's output, reviewed and frozen |
| 2026-11-02 | Second judge: **DeepEval** (dev dependency, run locally on saved runs), not RAGAS; RAGAS on hold until it installs cleanly | RAGAS 0.4.3 fails to import with `langchain-community` 0.4.2+ (a top-level Vertex AI import) and would downgrade the app's `openai` 3.37 to 3.3 through `instructor`; DeepEval installs without touching the app's packages (only `click` 8.5 to 8.3). What we miss without RAGAS is listed in EVALS.md section 12; revisit when a RAGAS release fixes the import |
| 2026-11-02 | Claim extraction excludes statements about the sources or the answer itself ("the passages don't include X", "I can't determine X") | The first real `rag eval-answers` run scored a correct refusal 0.00 faithful: such sentences were extracted as claims and judged unsupported, since no passage states its own gaps |
| 2026-11-02 | DeepEval cross-check runs its two metrics concurrently and four answers at a time | About seven sequential strong-model calls per answer made a serial run of 16 answers painfully slow; a small cap keeps clear of provider rate limits, and results are printed in golden-set order |
| 2026-11-02 | Judge calibration: hand labels **per claim**, entered in the terminal (`rag label`), stored with their answer and passages in `golden/labels/` (committed); `rag calibrate` re-judges them with the current verifier | Claims are what our verifier decides on, so labels can test it directly; storing the passages makes the labels a reusable dataset (saved runs are git-ignored and answers change every run), so every prompt change can be re-measured without regenerating answers. DeepEval's claims don't align with ours, so it stays compared per answer. A labelling tool (Langfuse annotation queues, Argilla) can come later with online evals |
| 2026-11-02 | First judge labels drafted by an AI assistant (Claude, a different model family from the OpenAI judge), marked `draft` in their notes; a person reviews the judgment calls and spot-checks the rest before calibration counts | Hand-labelling 63 claims is slow; drafts make review the work instead of labelling, and the `draft` marker keeps unreviewed labels from passing as human ground truth |
| 2026-11-03 | The AI-drafted labels' six judgment calls are decided (each with its reason in the note) and the `draft` markers removed; their provenance (labelled by Claude, not yet reviewed by a person) is recorded in EVALS.md section 9 and GAPS G19 instead of in every note | So calibration can run now; the person reviews later. Notes are kept for the reasoning behind a verdict, which is what tunes the prompt; "stated in the passage" on 57 routine claims added nothing |
| 2026-11-03 | The faithfulness verifier judges meaning, not wording: a rewording is supported even in the question's words; changes in certainty, figures, period or scope are not | First calibration: both disagreements with the labels were rewordings in the question's words ("constantly" for "repeated"), judged unsupported; the rule names a dropped hedge as its counter-example so leniency doesn't creep in. Calibration after the change: too strict 3 (was 2), missed 0, within one run's noise; kept because the rule is right in principle and lets nothing unsupported through (EVALS.md section 9) |
| 2026-11-03 | Agent golden set: a question gets the tools it *needs*, not every tool that could help; a multi-tool case asks for data only two tools have | "Gross margin and what drove it" is answerable from the 10-K alone, so requiring `get_financials` too would mark an efficient run as a miss; revenue plus the current stock price needs `get_financials` and `get_stock_quote` |
| 2026-11-16 | Agent eval read as a regression guard until it has harder cases | First run: 100% tool selection, one defensible extra call; a set at its ceiling can't show improvement. Harder cases (names instead of tickers, vague and two-step questions, unindexed filings) come next |
| 2026-11-17 | Agent eval checks targeted arguments (`expected_args`: company, period) and accepts optional tools (`allowed_tools`); six cases built to fail | The first set passed 100%, so it couldn't show improvement. The right tool with the wrong ticker is a wrong answer, so the arguments that decide the data are checked; checking every argument would break on harmless variation (`periods: 4` vs `5`). `allowed_tools` replaces counting a defensible extra call (figures from `get_financials`) as waste |
| 2026-11-17 | Agent goal accuracy: key facts (code) plus groundedness, the RAG faithfulness judges with the run's tool results as the evidence; goal met = right steps + facts + every claim grounded | The steps passed 17/17, but steps don't show the answer: an agent can fetch the data and answer from memory. Grounding against its own tool results needs no written reference answer and catches exactly that; reusing the calibrated judges avoids a second judge to calibrate. Concept questions (no tools) aren't judged |
| 2026-11-19 | Price freshness comes from the quote's `as_of` only: the vague "may be delayed" left the tool description; the prompt says to call an hours-old quote the last trade | The agent repeated the description's caveat, which no tool result contains, so the grounding judge flagged it (agent eval, 2026-11-17). The timestamp is exact, grounded, and honest at 8 pm, when the price is hours old, not minutes. Provenance belongs with the data |
| 2026-11-19 | Both answer prompts (the agent's and `generate()`'s) tell the model to keep the filing's hedges and scope | The same overstatement ("likely to impose compliance burdens" → "create/increase compliance costs", parties added) appeared in three eval runs across both answer paths, so it's systematic, not noise; the verifier already enforces the rule, the writers didn't know it. Judged over several runs, not one |
| 2026-11-19 | Prices are given as "last trade at `as_of`", with no claim about whether the market is open | The previous rule ("if as_of is hours old, say the market is closed") produced "The market is closed", which no tool result supports: the agent knows the date, not the time, so it was guessing. The timestamp alone tells the user how fresh the price is |
| 2026-11-19 | The quote's time is `last_trade_at`, worded "2026-11-19 21:00 UTC"; the prompt shows only a placeholder, never a sample time | The grounding judge flagged "last trade at 2026-11-19 21:00 UTC" three times in one run: the result said `as_of: 2026-11-19T21:00+00:00`, and the prompt's example used a realistic time on the same day, so a copied example and a real value looked alike. Data named and worded as the answer should say it makes grounding a direct match; placeholders can't be copied as facts |
| 2026-11-20 | Online evals: `tool_errors` (code) on every traced request and a sampled `grounded` judge, as Langfuse scores, in a background task after the response; rate in `SENTINEL_ONLINE_EVAL_RATE`, default 0 | Reuses the agent eval's grounding (the calibrated verifier, tool results as evidence), so online and offline scores mean the same thing. After the response so a measurement never slows or breaks a request; default off because each judged answer costs two judge calls. The stream route now also streams `values` to get the run's final messages. In-memory tasks are gap G20 until the Phase 7 queue |
| 2026-11-20 | Conversation memory: a LangGraph `AsyncPostgresSaver` (connection pool) opened at startup; thread id = `x-user-id` + `session_id`; `/v1/ask` returns the session id it made when none was sent | Postgres is already in the stack, survives restarts and is shared by every app process. The user id in the thread id keeps one user from loading another's conversation by session id. If the database is down at startup the app runs without memory rather than failing. History isn't trimmed yet (next); checkpoints have no retention (gap G21) |
| 2026-11-20 | `docs/MEMORY.md`: a guide to memory and context, kept up to date like `EVALS.md` (CLAUDE.md rule) | The concepts (context windows, checkpointers, trimming, long-term stores, privacy, memory evals, frameworks) and Sentinel's choices in one place, as the learning reference and for interview preparation |
| 2026-11-23 | History trimming: the model sees the current turn whole plus earlier **whole turns**, newest first, within `SENTINEL_HISTORY_TOKEN_BUDGET` (default 8,000, estimated tokens); only the view is trimmed, the checkpointer keeps everything | Whole turns rule out the two errors providers reject (a view starting mid-turn, a tool call without its result) by construction; trimming the view keeps the full record for audit and evals. Our own few lines over `trim_messages` because the turn is the unit and the mechanism is the point. Clearing old tool results is the next lever if recall suffers |
| 2026-11-23 | Long-term memory: one explicit profile per user (watchlist, preferences) in LangGraph's `AsyncPostgresStore`, written by an `update_profile` tool, read into every system prompt; `GET`/`DELETE /v1/profile` | Explicit memory is precise and reviewable, and a small profile needs no search. The store shares the checkpointer's pool. Tools reach the store and user through `get_runtime()`. All access goes through `profile.py` (the adapter rule), so Mem0 or Zep could replace the backend. Gaps: G22 (trimming drops early instructions), G23 (preferences unreviewed in the prompt) |
| 2026-11-23 | Research mode as a separate graph: a supervisor plans up to 5 self-contained subtasks (structured output), returns a `Command` that fans out with `Send`, each subagent is the existing ask agent with a fresh context, findings merge through an `operator.add` reducer, and the supervisor writes the report from findings only | One fan-out (not a looping supervisor) is the simplest version that shows `Command`, `Send`, parallel branches and reducers; reusing the ask agent means subagents get its tools, prompt and evals. Context isolation keeps each subagent small; the cost is N agent runs per question, uncapped for now (gap G24). `/v1/ask` stays the default single-agent path |
| 2026-11-23 | Phase 6 as code checks around the model: API keys (JSON key -> user in `SENTINEL_API_KEYS`, constant-time compare, off when empty), PII masked in the question before the graph runs, and a pattern-based advice check that appends a compliance note; `guardrails` in every response | The user id now comes from a secret, not a header, so threads and profiles are really per user. Masking before the graph keeps PII away from the provider, traces and memory in one place. Pattern checks are free and deterministic; their misses and false positives are visible in `guardrails`. Gaps: G25 (stream tokens precede the check), G26 (plain-text keys); G6 narrows to rate limits |
| 2026-11-23 | Autonomous mode with plain parts: jobs as JSON on a Redis list (`LPUSH` / `BRPOP`), a `worker` container running the research graph, schedules and reports as Postgres tables, a minute scheduler tick inside the worker, a webhook trigger behind a shared secret | Each piece is visible in a few lines (what arq, RQ or Celery wrap), and every result is a row the user can list. A separate Redis for the queue (append-only file on) keeps it apart from Langfuse's. Known shortcuts: lost jobs on a crash and no retries (G28), one job at a time (G29), no pool (G27), trigger scans (G30) |
| 2026-11-23 | Human approval with LangGraph's `interrupt()` inside the `schedule_brief` tool; `/v1/ask` returns `pending_approval`, `/v1/ask/resume` continues with `Command(resume={"approved": ...})` on the same thread | The checkpointer already saves every step, so a paused run costs nothing to keep and resumes exactly where it stopped. The approval lives in the tool, next to the side effect it guards (nothing before `interrupt()` has effects, since the tool re-runs on resume). Tool errors are caught, so `_run` re-raises LangGraph's `GraphBubbleUp`. The stream doesn't surface approvals yet (G31) |
| 2026-11-23 | Phase 8: real-model evals in a weekly / on-demand workflow with a fixed `--min-goal` gate; the agent's system prompt fetched from Langfuse prompt management (production label, 5-minute cache, code fallback, version on every model call); dashboards documented, not coded | Evals on every PR would cost money and minutes for little signal; weekly catches drift from models and data. A fixed gate is the simplest working gate. Langfuse prompts let a prompt change ship without a deploy while every trace records the version; the code fallback keeps answers flowing when Langfuse is down. Only one prompt so far (G32) |
| 2026-11-23 | MCP both ways with the official SDK (1.x, as `langchain-mcp-adapters` requires): FastMCP serves explicit wrappers around the agent's own research tools plus `ask`; configured servers' tools load through `MultiServerMCPClient` at startup and join the agent's tools | Explicit wrappers keep each MCP tool's schema readable and behaviour identical to the agent's tool. Personal tools (profile, schedules) aren't served: stdio has no user identity. A failing server is skipped, not fatal. External tools are uncontrolled for now (G33) |
| 2026-11-23 | Rate limits as a Redis fixed window per user and minute (fail open), routing as an opt-in keyword-and-length heuristic, and an hour's cache for `search_filings` results | A fixed window is two Redis commands and correct across processes; failing open favours availability. Routing off by default means cost never rises without a decision, and the response's tier keeps it measurable. Caching the search, not answers, saves the most expensive step (about 20 reranker calls) without serving stale prices or a stale answer. G6 closes; spending budgets stay G4/G24 |
| 2026-11-23 | Kubernetes as plain Kustomize manifests (API Deployment + Service, worker Deployment, ConfigMap; secrets created by hand), managed Postgres/Redis/Langfuse assumed; CD publishes the image to GHCR on every push to main; CI renders the manifests | Plain manifests show exactly what runs (probes, rolling updates, non-root, graceful worker shutdown) without a Helm layer. Running databases in the cluster is a separate, harder problem than running the app. Publishing images is the safe half of CD; applying them (and rolling back) is gap G13 |
