# Sentinel

A financial research agent built on LangGraph. It answers questions about public
companies through an API, will run research on its own on a schedule or when events fire, and
will expose its tools as an MCP server.

**Status:** Phase 3 of 10: a tool-calling research agent over SEC EDGAR and Finnhub data, with RAG over filings (hybrid search, reranking, cited answers) and evaluations of retrieval, answers, judges and the agent's steps. See [`DESIGN.md`](DESIGN.md) for the architecture and
roadmap, and [`CLAUDE.md`](CLAUDE.md) for contribution rules.

The tools work for any company that files with the SEC. Coverage (companies followed closely,
and whose filings will be searchable): META, GOOGL, NVDA, TSLA, SPCX, MU, AMD, AMAT.

## Quick start

Prerequisites: [Docker Desktop](https://www.docker.com/products/docker-desktop/),
[uv](https://docs.astral.sh/uv/) and an OpenAI or Anthropic API key (API billing is separate
from ChatGPT or Claude subscriptions).

```bash
git clone https://github.com/pgaharwar/sentinel.git && cd sentinel
make env        # creates .env with generated secrets for Postgres and Langfuse
# edit .env: set OPENAI_API_KEY (or ANTHROPIC_API_KEY and switch the SENTINEL_*_MODEL values),
#            FINNHUB_API_KEY and SENTINEL_SEC_USER_AGENT ("Sentinel research you@example.com")
make up         # builds and starts the app, Postgres and Langfuse (first start takes ~3 minutes)
make smoke      # one real question through the agent; prints tools used, answer, tokens, trace link
```

Then:

- API docs: http://localhost:8000/docs
- Langfuse: http://localhost:3000. Sign in with `LF_ADMIN_EMAIL` / `LF_ADMIN_PASSWORD` from `.env`.

All ports are bound to `127.0.0.1`, so the stack is reachable only from your own machine.

```bash
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "What does Applied Materials sell?"}' | python3 -m json.tool

# streamed (Server-Sent Events)
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question": "What does Applied Materials sell?"}'
```

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Meaning |
| --- | --- | --- |
| `SENTINEL_ENV` | `dev` | `dev`, `test` or `prod`. Added to trace tags and used as the Langfuse environment, so traces from each can be filtered apart. `prod` also turns on the production checks below |
| `SENTINEL_FAST_MODEL` | `openai:gpt-6-luna` | Default model for every step (`<provider>:<model>`) |
| `SENTINEL_FAST_REASONING_EFFORT` | `low` | Reasoning effort for the fast tier; blank = model default |
| `SENTINEL_STRONG_MODEL` | `openai:gpt-6.1-sol` | Model for steps that need more capability |
| `SENTINEL_STRONG_REASONING_EFFORT` | `medium` | Reasoning effort for the strong tier |
| `SENTINEL_MODEL_TIMEOUT_S` | `60` | Per-call timeout |
| `SENTINEL_MODEL_MAX_RETRIES` | `2` | Provider retries per call |
| `SENTINEL_RECURSION_LIMIT` | `25` | Max graph steps per run |
| `SENTINEL_MAX_TOOL_ROUNDS` | `6` | Rounds of tool calls per question; then the agent must answer with what it has |
| `SENTINEL_HISTORY_TOKEN_BUDGET` | `8000` | Estimated tokens of earlier conversation turns the model sees; the current turn is always whole, and the saved history isn't trimmed |
| `SENTINEL_SEC_USER_AGENT` | | Required by SEC EDGAR: your name and email |
| `SENTINEL_DATA_TIMEOUT_S` | `15` | Timeout per data-source request (retried twice on network errors, 429 and 5xx) |
| `FINNHUB_API_KEY` | | Finnhub key for quotes and profiles (free tier) |
| `SENTINEL_DATA_DIR` | `.data` | Where RAG steps write their output |
| `SENTINEL_EMBEDDING_MODEL` | `openai:text-embedding-3-small` | Model that turns chunks and questions into vectors (needs that provider's key) |
| `SENTINEL_COVERAGE` | the 8 above | Comma-separated tickers followed closely (named in the agent prompt; Phase 3 indexes their filings) |
| `SENTINEL_ALLOW_REQUEST_OVERRIDES` | `true` | Let API callers choose `tier` / `reasoning_effort` per request (must be `false` in prod) |
| `SENTINEL_DATABASE_URL` | local Postgres | App database (pgvector) |
| `SENTINEL_TRACING_ENABLED` | `true` | Send traces to Langfuse when its keys are set |
| `SENTINEL_REDIS_URL` | `redis://localhost:6379/0` | The job queue for autonomous mode (Compose sets it to its `queue` service) |
| `SENTINEL_WEBHOOK_SECRET` | (unset) | Shared secret for event triggers (`x-webhook-secret` header); unset disables them |
| `SENTINEL_RATE_LIMIT_PER_MINUTE` | `30` | Requests per user per minute on the ask, research and jobs routes (0 = no limit); over it: 429 with `Retry-After` |
| `SENTINEL_ROUTING` | `off` | `heuristic`: comparison, multi-company or long questions go to the strong tier when the request doesn't pick one |
| `SENTINEL_MCP_SERVERS` | (empty) | MCP servers whose tools the agent gets, as JSON: `{"fetch": {"transport": "stdio", "command": "uvx", "args": ["mcp-server-fetch"]}}` |
| `SENTINEL_API_KEYS` | (empty) | JSON object of API key -> user id, e.g. `{"sk-abc": "pawan"}`. Set: every `/v1` route needs `Authorization: Bearer <key>`. Empty: authentication off and `x-user-id` is trusted (development only) |
| `SENTINEL_ONLINE_EVAL_RATE` | `0` | Share of answers (0 to 1) the grounding judges score after the response, as a `grounded` score on the trace; two judge calls each. `1` judges every answer (fine at low traffic) |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | | Provider keys, read by the SDKs |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | generated | Tracing |

Reasoning effort levels: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Which
levels a model accepts is checked against its LangChain model profile at startup (for example,
`gpt-6-luna` accepts `none` through `max` but not `minimal`).

Switching to Claude is configuration only:

```bash
SENTINEL_FAST_MODEL=anthropic:claude-haiku-5-5
SENTINEL_STRONG_MODEL=anthropic:claude-sonnet-5-5
ANTHROPIC_API_KEY=...
```

**Production checks.** With `SENTINEL_ENV=prod` the app refuses to start, listing every problem at
once, if a tier uses a `fake:` test model, if tracing is disabled or the Langfuse keys are
missing, or if per-request overrides are allowed. Logs are then written as JSON lines (one object
per line, uvicorn's access log included; only uvicorn's first two startup lines stay plain text).
In every environment, a model id or reasoning effort the model doesn't support stops startup
rather than failing the first request.

## The research agent

```
START -> agent --(tool calls?)--> tools -> agent -> ... -> END
```

The model decides which tools to call (several at once when it needs several facts), reads the
results, and answers with the period and source of every figure. For what a filing *says*
(risks, strategy, H20 licences) it searches the stored filing text and cites the passages. Tools:

| Tool | Data | Source |
| --- | --- | --- |
| `get_stock_quote` | Price, change, day range | Finnhub (cached 30 s) |
| `get_company_profile` | Exchange, industry, market cap, shares | Finnhub (cached 24 h) |
| `get_financials` | Revenue, gross profit, operating and net income, EPS, R&D, operating cash flow, capex; annual or quarterly | SEC XBRL company facts (cached 6 h) |
| `list_sec_filings` | Recent 10-K / 10-Q / 8-K with links | SEC submissions (cached 30 min) |
| `search_filings` | The 5 passages of stored 10-K / 10-Q text that best answer a question, each with its source and link | The RAG pipeline below (Postgres: search, then rerank) |
| `schedule_brief` | Sets up a recurring brief of your watchlist, **after you approve it** (human in the loop) | Schedules (Postgres; the worker runs them) |
| `update_profile` | Remembers or forgets, across conversations, tickers to follow and standing preferences, when the user asks | Your profile (Postgres store; see Conversations) |

Tickers are cleaned up (`nvda`, `$NVDA`, `brk-b`) and SEC tools find the company's CIK in the
SEC's ticker file (cached for a day). A tool that fails (source down, missing key, unknown
ticker) returns an error message to
the model instead of crashing the run, so the answer says what is missing. After
`SENTINEL_MAX_TOOL_ROUNDS` rounds the model must answer with what it has.

**Research mode (supervisor and subagents).** For questions that span companies ("Compare
NVIDIA's and AMD's exposure to China export controls"), `POST /v1/research` or
`make research Q="..."` runs a supervisor graph (`graphs/research.py`): it plans up to five
self-contained subtasks, fans them out with `Send` to subagents (the research agent, each with
a fresh context) running in parallel, then writes one report from their findings, keeping their
sources. More model calls than `/v1/ask`, with no shared budget yet (gap G24).

**Autonomous mode (worker, queue, schedules, triggers).** Research can run with nobody waiting
(`jobs.py`). `POST /v1/jobs` records a queued report and pushes a job onto a Redis list; the
`worker` container (`sentinel worker`) takes jobs off it one at a time, runs them through the
research graph, applies the same advice guardrail, and stores the report (`GET /v1/reports`).
Once a minute the worker also enqueues a brief of the user's watchlist (from the profile) for
every due schedule (`POST /v1/schedules {"every_hours": 24}`). An event trigger
(`POST /v1/triggers/filing {"ticker": "NVDA"}`, from another system with the webhook secret)
queues a brief for everyone following that ticker.

```bash
make up                      # now also starts the worker and its Redis queue
curl -s localhost:8000/v1/jobs -H 'content-type: application/json' -H 'x-user-id: pawan' \
  -d '{"question": "Compare NVIDIA and AMD gross margins"}'
make reports U=pawan         # queued -> running -> done
make worker-logs
```

**Human approval.** Ask "brief my watchlist every morning" and the agent calls `schedule_brief`,
which pauses the run with LangGraph's `interrupt()`: the response has `pending_approval`
(`{"action": "schedule_brief", "every_hours": 24, "question": "Create a brief ...?"}`) and the
paused run is saved by the checkpointer. `POST /v1/ask/resume {"session_id": ..., "approved":
true}` continues it from the same point (`Command(resume=...)`); `false` cancels. Nothing is
created before the decision, and only the session's own user can resume it. Approvals need
conversation memory, and the stream doesn't report them yet (G31).

Known shortcuts: a crashed worker loses its current job and nothing is retried (G28), one job
at a time (G29), connections aren't pooled (G27), triggers scan every profile (G30).

**Rate limits, routing, caching.** Each user gets `SENTINEL_RATE_LIMIT_PER_MINUTE` requests
per minute, counted in Redis (`ratelimit.py`: a fixed window; if Redis is down, requests go
through). With `SENTINEL_ROUTING=heuristic`, questions that compare, rank, name three or more
companies or years, or run long go to the strong tier (`routing.py`); the response's `tier`
shows the choice. `search_filings` reuses its passages for the same question within an hour,
which saves the reranker's calls (per process: gap G12).

**Deployment.** Every push to `main` publishes the image to GitHub's registry
(`ghcr.io/pgaharwar/sentinel:<sha>` and `:latest`, `.github/workflows/release.yml`).
`deploy/k8s` has Kubernetes manifests (Kustomize): the API (two replicas, rolling updates,
readiness on `/health/ready`, liveness on `/health`, non-root) behind a Service, and the worker
(graceful shutdown lets the current job finish). Postgres with pgvector, Redis and Langfuse are
expected as managed services:

```bash
kubectl create namespace sentinel
kubectl -n sentinel create secret generic sentinel-secrets --from-env-file=prod.env
kubectl apply -k deploy/k8s
```

Applying new images to a cluster isn't automated yet (gap G13).

**MCP.** Sentinel is an MCP server: `sentinel mcp` serves its research tools (quote, profile,
financials, filings list, filings search) and `ask` (the whole agent) over stdio, so Claude
Desktop or any MCP client can use them:

```json
{"mcpServers": {"sentinel": {"command": "uv",
  "args": ["--directory", "/path/to/sentinel", "run", "sentinel", "mcp"]}}}
```

It's also an MCP client: servers listed in `SENTINEL_MCP_SERVERS` are started at app startup
and their tools are added to the agent's (`mcp.py`). A server that fails is skipped with a
warning; there's no allow-list or timeout for their tools yet (gap G33).

**Evals in CI and prompt versions.** The `Evals` GitHub workflow (weekly, or run it from the
Actions tab) indexes NVIDIA's 10-K and runs the retrieval and agent evals with real models; it
fails when the agent's goal-met share drops below `--min-goal` (default 0.8). It needs the API
keys as repository secrets. The agent's system prompt is versioned in Langfuse when tracing is
on: `make prompts-push` uploads the code's version as `production`, edits in Langfuse take
effect within five minutes, and every model call records the prompt version. Suggested Langfuse
dashboard widgets are in [`docs/EVALS.md`](docs/EVALS.md#8-operational-metrics).

**Evaluate the agent:** run 17 golden questions through the agent, each with the tools a good
run must call (and, where it matters, the company or period it must ask for), and report per
question whether those tools ran (plus any extra ones), whether the arguments were right, the
number of tool rounds, tool errors, tokens and time, and whether the **goal was met**: the
answer has the case's key facts, and the judges find every claim in it backed by a tool result
(two judge calls per answer). Then the totals. It assumes NVIDIA's 10-K
is stored and Intel's isn't (one case checks what the agent does with unindexed filings). Run it after changing the
prompt, a tool description, the model or the round cap. See
[`docs/EVALS.md`](docs/EVALS.md#7-agent-metrics) for how to read it.

```bash
make agent-eval    # needs the stack up, API keys, and NVDA's 10-K stored for the filings questions
```

For a step-by-step walkthrough of one request (dependency injection, the graph's nodes and
edges, how the model picks tools, why tool rounds are capped), see
[`docs/HOW_ASK_WORKS.md`](docs/HOW_ASK_WORKS.md). For LangChain itself (messages, chat models,
tools, runnables, callbacks, streaming, `create_agent`, and where Sentinel uses each), see the
tutorial in [`docs/LANGCHAIN.md`](docs/LANGCHAIN.md). What isn't production-hardened yet, on purpose,
is listed in [`docs/GAPS.md`](docs/GAPS.md), with a `GAP Gn` comment at each spot in the code.

## RAG over filings (Phase 3, in progress)

The retrieval pipeline is built one visible step at a time (see `src/sentinel/rag/`). The
concepts behind each stage, and what Sentinel does at each one, are in
[`docs/RAG.md`](docs/RAG.md); how to measure it (kinds of evals, metrics, LLM judges,
frameworks) is in [`docs/EVALS.md`](docs/EVALS.md). Each step
runs on its own and writes output you can open in `.data/` (mounted from the app container).

**Step 1, load:** download the latest 10-K or 10-Q, turn its HTML into clean text (hidden XBRL
data and page numbers removed, tables as `label | value` rows, curly quotes straightened) and split it at the
filing's "Item" headings, skipping the table of contents.

```bash
make rag-load T=NVDA                   # latest 10-K: prints part, item, size and title per section
make rag-load T=AMD FORM=10-Q SHOW=2   # a 10-Q, and print Item 2 (MD&A) in full
# output: .data/filings/NVDA_10-K_<filed>.json (the raw HTML is kept in .data/raw/)
```

**Step 2, split:** cut each section into ~400-word chunks at paragraph and sentence boundaries,
with 50 words of overlap and a context header (company, form, period, item) on every chunk.

```bash
make rag-split T=NVDA                       # chunk counts and sizes per section
make rag-split T=NVDA SHOW=12 WORDS=250     # print chunk 12; try a different chunk size
# output: .data/chunks/NVDA_10-K_<filed>.jsonl
```

**Step 3, embed:** turn every chunk (header plus text) into a vector with the embedding model,
then rank chunks against any question by cosine similarity.

```bash
make rag-embed T=NVDA                         # one real API call per 64 chunks
make rag-similar T=NVDA Q="export controls"   # top 5 chunks with scores
# output: .data/vectors/NVDA_10-K_<filed>.json
```

**Step 4, store:** save the chunks, their vectors and a keyword index in Postgres (pgvector).
The whole data model is `src/sentinel/rag/schema.sql`; storing a filing replaces its old chunks
in one transaction.

```bash
make rag-store T=NVDA      # chunks + vectors into the chunks table
make rag-db                # what's stored, per filing
make psql                  # explore it in SQL
```

**Step 5, search:** vector search (meaning) and keyword search (words) side by side, merged
with Reciprocal Rank Fusion, with optional ticker and form filters.

```bash
make rag-search Q="export controls" T=NVDA   # vector, keyword and fused rankings
```

**Step 6, rerank:** search for the 20 best candidates, then the fast model reads each one with
the question and grades it 0 to 10; the best 5 are kept. Slower and costs tokens (20 calls per
question), but it can tell a passage that answers the question from one that only mentions it.

```bash
make rag-rerank Q="How much revenue did NVIDIA make from H20?" T=NVDA   # grade and old rank
```

**Step 7, generate:** retrieve the best 5 passages (search, then rerank), and have the model
answer only from them, citing each statement as [1], [2]. The output lists every passage, whether
the answer cited it, and the filing link.

```bash
make rag-answer Q="How much revenue did NVIDIA make from H20?" T=NVDA
```

**Step 8, evaluate:** run a golden set of 14 questions about NVIDIA's 10-K, each with a phrase
the answering passage must contain, and report for vector, keyword, fused and reranked results
where the answer ranked, hit@5, MRR, recall@5, precision@5, nDCG@5 and whether search found it
among the 20 candidates.

```bash
make rag-eval      # needs NVDA's 10-K stored; about 280 reranker calls
```

**Step 8, part 2:** run the whole pipeline on the same questions and score the answers: key facts
present, faithfulness (claims extracted without the passages, then checked against them),
completeness (the question split into parts without the answer, then each part checked),
valid and relevant citations, and full or partial refusals. Specialized LLM judges, four calls
per answer. Every golden question lists its parts; `make rag-golden-parts` drafts missing ones
for you to review (it runs locally and edits the golden set). Each run is saved under
`.data/evals/`; `make rag-crosscheck` re-scores it with a second judge (DeepEval) and lists the
answers the two judges disagree on.

```bash
make rag-eval-answers
```

**Calibrating the judge:** `make rag-label` shows you each claim of the last run with its
passages and asks whether they support it (y / n, with an optional note); your labels are saved
with the answer and passages in `src/sentinel/rag/golden/labels/`, for review and commit. `make
rag-calibrate` re-judges every labelled claim with the current verifier prompt and model and
reports agreement, Cohen's kappa, and the claims it **missed** (let through) or was **too
strict** on. Change the prompt, run it again, compare.

```bash
make rag-label        # interactive; q to stop, the next session resumes
make rag-calibrate
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/health/ready` | Database reachable, model keys present, tracing on/off |
| POST | `/v1/ask` | Answer a question: `{question, session_id?, tier?, reasoning_effort?}`; the response includes `session_id` |
| POST | `/v1/ask/stream` | Same, streamed as Server-Sent Events (see below) |
| POST | `/v1/ask/resume` | Answer a pending approval: `{session_id, approved}` → the run continues |
| POST | `/v1/research` | Research mode: a supervisor splits the question, subagents research the parts in parallel, it writes the report: `{report, findings[], usage, latency_ms, trace_id}` |
| POST | `/v1/jobs` | Research a question in the background: `{question}` → `202 {id, status}` |
| GET | `/v1/reports`, `/v1/reports/{id}` | Your background reports: queued, running, done (with the report) or failed |
| POST / GET / DELETE | `/v1/schedules` | A brief of your watchlist every `every_hours` hours |
| POST | `/v1/triggers/filing` | Event trigger (`x-webhook-secret`): `{ticker}` → a brief for everyone following it |
| GET | `/v1/profile` | What Sentinel remembers about you: `{watchlist, preferences}` |
| DELETE | `/v1/profile` | Forget all of it |

`usage` counts the tokens of **every** model call in the run: each agent step and the calls
tools make (the reranker inside `search_filings`), so it should match the trace in Langfuse.

**Authentication.** With `SENTINEL_API_KEYS` set, send `Authorization: Bearer <key>`; the key
decides the user (conversations, profile), and `x-user-id` is ignored. Without keys (local
development) `x-user-id` is trusted, and the app logs a warning at startup. Callers can always
pass `x-request-id`.

**Guardrails** (`guardrails.py`), checks in code around the model:

- **PII masking on the way in:** email addresses, phone numbers, SSNs and card numbers in a
  question become `[EMAIL]`, `[PHONE]`, ... before the agent runs, so the model provider,
  traces and memory never see them.
- **Advice check on the way out:** an answer that reads like a buy/sell recommendation gets a
  compliance note appended.

Responses list what fired in `guardrails` (`["pii:EMAIL", "advice"]`). On the stream, tokens
are sent before the check, so the note arrives in the `done` event (gap G25).

**Conversations.** Every response returns a `session_id`; send it back with the next question
to continue the conversation (the agent sees the earlier questions, answers and tool results).
Omit it to start a new one. Conversations are saved in Postgres (a LangGraph checkpointer,
`memory.py`), so they survive restarts; a session belongs to the `x-user-id` that started it.
If the database is down at startup, the app runs without memory and logs a warning. Long
conversations are trimmed for the model, not in storage: it sees the current turn plus as many
earlier whole turns as fit in `SENTINEL_HISTORY_TOKEN_BUDGET`.

**Profile (long-term memory).** Ask "follow NVIDIA and AMD for me" or "always give figures in
billions" and the agent saves it to your profile (`update_profile`), which it reads into every
later conversation. `GET /v1/profile` shows it, `DELETE /v1/profile` forgets it. Only what you
ask it to remember goes in; market data never does. The
concepts and choices (context windows, checkpointers, trimming, long-term stores, frameworks)
are in [`docs/MEMORY.md`](docs/MEMORY.md).

```bash
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "What was NVIDIA'"'"'s revenue last fiscal year?"}' | jq .session_id
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "And AMD'"'"'s?", "session_id": "<the id from above>"}' | jq .answer
```

**Online evals.** After each answer is sent, a background task scores it on the request's
Langfuse trace: `tool_errors` on every traced request, and `grounded` (the share of the
answer's claims a tool result supports, with the unsupported ones in the score's comment) on
the share set by `SENTINEL_ONLINE_EVAL_RATE`. In Langfuse, filter traces by score (for example
`grounded < 1`) to open the requests worth a look. Needs tracing on; never slows down or breaks
the request.

**Streaming details.** `/v1/ask/stream` sends `event: token` (`{"text": ...}`) for the answer,
`event: tool` (`{"name": ..., "ok": true}`) each time a tool finishes, then `event: done` (model,
tier, effort, tools used, token usage, latency, trace id) or `event: error`. While the model is
thinking and has nothing to send, the server sends a `: ping` comment every 15 seconds so proxies
don't drop the connection; SSE clients ignore it. Bad requests (disabled overrides, an effort the
model doesn't support) fail with a normal `403`/`400` *before* the stream starts. If the client
disconnects, the model call is cancelled, so no tokens are generated (or billed) after that.

## Development

```bash
make setup      # uv sync
make check      # ruff + mypy --strict + pytest (tests use a fake model: no keys needed)
make fmt        # format and auto-fix
make config     # effective model configuration inside the running app
```

To understand how every file was made, rebuild Phase 1 yourself with
[`docs/BUILD_FROM_SCRATCH.md`](docs/BUILD_FROM_SCRATCH.md): 25 small steps, each with a check.

Without Docker you can run the API directly: `uv run uvicorn sentinel.api.app:app --reload`
(set `SENTINEL_DATABASE_URL` to a reachable Postgres for `/health/ready`).

### Debugging in PyCharm

The repo ships shared run configurations in `.run/`; they appear in PyCharm's run menu once the
interpreter is set to `.venv/bin/python` (run `make setup` first).
Your own configurations live in `.idea/workspace.xml`, which isn't in git, so pulling never
changes or removes them. Editing a shared one changes its file in `.run/`: copy it first
(Edit Configurations, then Copy Configuration) and edit the copy, so `git pull` stays clean.

| Configuration | Runs | Use it to |
| --- | --- | --- |
| API (debug) | `uvicorn sentinel.api.app:app --port 8000` | Debug real requests. First run `docker compose stop app` so port 8000 is free; Postgres and Langfuse keep running in Docker |
| smoke | `sentinel smoke` | Step through one real question, no server needed |
| config | `sentinel config` | Check which models, efforts and keys the app will use |
| **rag** folder: rag load, split, embed, similar, store, db, search, rerank, answer, eval, eval-answers, golden-parts, crosscheck, label, calibrate | `sentinel rag <step> ...` | One per RAG step, grouped in the run menu (files in `.run/rag/`). Search and rerank need Postgres running and the filing stored; put a breakpoint in `search()`, `grade_passage()` or `generate()` to see each stage |
| agent eval | `sentinel agent eval` | Run the agent's golden questions (needs keys, Postgres and NVDA's 10-K stored); break in `evaluate_case()` to inspect a trajectory |
| agent tests / all tests | pytest | Watch the agent loop on the scripted fake model: free, instant, repeatable |

The `rag` configurations ask for the ticker and question each time you run them (PyCharm's
`$Prompt:Label:default$` macro), so `T` and `Q` work just like `make rag-search T=... Q=...`.
PyCharm passes a prompted question as separate words, so the `rag` commands accept a question
with or without quotes (`sentinel rag search export controls` works in a terminal too).

Good first breakpoints: `agent()` in `graphs/ask.py` (the prompt and messages the model sees),
`_run()` in `tools.py` (every tool call and result), `extract_financials()` in `data/edgar.py`,
`search()` in `rag/search.py` (the vector, keyword and fused lists side by side).
`.env` is read from the project folder, and its `localhost` addresses already point at the
Docker services. Run `docker compose start app` when you're done.

Every pull request runs the same checks in GitHub Actions, plus a Docker build. See
[`docs/CI.md`](docs/CI.md) for how CI is set up and what to do when it fails.
