# Known gaps

Places where Sentinel is **intentionally not production-hardened yet**: what we skip, what can
go wrong because of it, and what the fix would be. Nothing here is an accident; each one is a
shortcut we chose and want to keep visible.

**How this list works**

- Every gap has a stable id (`G1`, `G2`, ...). Ids are never reused.
- The code carries a comment at the exact spot: `# GAP G3: ...` (`-- GAP` in SQL). Search for
  `GAP G` to find them all. A test (`tests/test_gaps.py`) checks that every marker in the code
  names a gap listed here, and that every open gap has at least one marker.
- A PR that **adds** a shortcut adds a row and a marker. A PR that **closes** one removes the
  markers and moves the row to "Closed" with the PR number.

Areas: **hot path** (every request), **data**, **scale** (more than one process), **quality and
operations**.

## Open

| Id | Area | Where | What we skip | Risk | Fix |
| --- | --- | --- | --- | --- | --- |
| G1 | hot path | `tools.py` `search_filings` | A database connection pool: every search opens a new connection | Connection storms and slower requests under load | `psycopg_pool` created at startup, sized in config |
| G2 | hot path | `rag/store.py` `connect` | A query timeout | One slow query hangs the request that ran it | `statement_timeout` on every connection |
| G3 | hot path | `rag/rerank.py` `rerank`, `rag/labels.py` `rejudge` | A shared limit on concurrent model calls: each search fires 20 at once | Several searches or users together hit provider rate limits (429) and cost spikes | A process-wide semaphore (later a shared limiter) |
| G4 | hot path | `graphs/ask.py` `agent` | A per-request token or cost budget; only tool rounds are capped | A question that searches several times costs several times as much, with no ceiling | A budget checked before expensive steps, with a clear "stopped at budget" answer |
| G5 | hot path | `rag/generate.py` `format_passages`, `tools.py` `search_filings` | Marking retrieved text as untrusted data | Instructions inside a passage reach the model as plain text (prompt injection) | Passages wrapped and labelled as data; prompts say to ignore instructions in them; an eval case |
| G7 | data | `rag/schema.sql` | Migrations: the schema is `CREATE ... IF NOT EXISTS`; `vector(1536)` is fixed | A schema change or a new embedding size means dropping the table and re-indexing by hand | Migrations (Alembic or numbered SQL files) run at deploy |
| G8 | data | `rag/__init__.py` (the `rag` commands) | Automatic ingestion: filings are indexed only when someone runs the commands | New filings are missing until someone notices | An idempotent ingestion job per covered company, on a schedule (Phase 7) |
| G9 | data | `rag/load.py` `download_once` | Shared storage for raw filings: they're cached on local disk (`.data/raw/`) | Not shared between machines; lost with the volume | Object storage (S3 or MinIO) |
| G10 | data | `docker-compose.yml` `db` | Database backups and replicas | Data loss; downtime during maintenance | Managed Postgres, or scheduled backups with restore tests |
| G11 | scale | `data/edgar.py` `rate_limit` | A shared SEC rate limit: the 10-requests-a-second limiter is per process | Several workers together exceed the SEC limit and get blocked | A shared limiter (Redis), or one ingestion worker |
| G12 | scale | `data/http.py` `TTLCache` | A shared cache: caches live in each process's memory | Duplicate API calls across workers; caches lost on restart | A shared cache (Redis) |
| G13 | scale | `docker-compose.yml` `app` | Automated deployment | Kubernetes manifests (`deploy/k8s`) and image publishing exist, but nothing applies a new image to a cluster, runs migrations or rolls back; Postgres, Redis and Langfuse must be provisioned separately | A deploy job (`kubectl apply -k` or Argo CD / Flux) with the new image tag, managed databases, and a rollback step |
| G14 | quality | `rag/evaluate.py` | Automatic evals: `make rag-eval` runs by hand; 14 questions on one filing | A change lowers quality and nobody notices | Answer-quality evals, then an eval gate (thresholds vs a baseline) in CI or a nightly job |
| G15 | quality | `observability.py` `run_config` | Online evals, metrics and alerts | Quality, latency and cost drift is visible only by reading traces | Per-request scores in Langfuse; metrics and alerts for latency, errors and cost |
| G16 | quality | `rag/rerank.py` `parse_grade` | Structured output: a grade the code can't parse becomes 0 with a warning | Silent quality loss if the model's reply format changes | `with_structured_output`, plus a counter or alert on parse failures |
| G18 | operations | `scripts/init_env.py` | A secret manager: keys live in `.env` | Plain-text keys on disk; manual rotation | A secret manager in deployment (cloud secrets, Vault, Docker secrets) |
| G33 | security | `mcp.py` `load_external_tools` | Controls on external MCP tools | Every tool of a configured server goes to the agent, with no allow-list, timeout or output-size limit of ours, and their output is untrusted text in the prompt | An allow-list per server, timeouts and size caps, and the untrusted-data marking of G5 |
| G32 | quality | `prompts.py` `get_prompt` | Versioning for every prompt | Only the agent's system prompt is managed in Langfuse; the reranker, judges, generator and supervisor prompts change only with a deploy, and their versions aren't on traces | Move them to `get_prompt` too, and record prompt versions in saved eval runs |
| G31 | feature | `api/routes.py` `ask_stream` | Approvals on the stream | A tool waiting for approval ends the stream without saying so; only `/v1/ask` returns `pending_approval` | Send a `pending_approval` event from the stream when the run stops at an interrupt |
| G30 | scale | `jobs.py` `enqueue_trigger_briefs` | Indexed lookup of followers | A trigger scans every profile to find who follows a ticker | A watchlist table (ticker, user) with an index, kept in sync with profiles |
| G29 | throughput | `jobs.py` `work` | Concurrent jobs | The worker runs one job at a time; a slow research run delays every other job | Several jobs at once with a semaphore, or more worker replicas |
| G28 | resilience | `jobs.py` `next_job` | Reliable delivery and retries | `BRPOP` removes a job before it runs, so a worker crash mid-job loses it (its report stays "running"); failed jobs aren't retried | Redis Streams with consumer groups and acknowledgements (or a queue library), retries with backoff, a dead-letter list |
| G27 | performance | `jobs.py` `connect` | A connection pool for the jobs tables | Each request and the worker open their own Postgres connection | Share the memory module's pool |
| G26 | security | `auth.py` `authenticate` | Key management | API keys are plain text in an environment variable, with no hashing, expiry, scopes or rotation | Keys hashed in the database with expiry and scopes, or an identity provider (OAuth2 / OIDC) |
| G25 | compliance | `api/routes.py` `ask_stream` | Output guardrails on the stream | Streamed tokens reach the client before the advice check runs; the compliance note only follows in the `done` event | Buffer and check before sending (slower first token), or check sentence by sentence |
| G24 | cost | `graphs/research.py` `research` | A budget across subagents | A research question costs a plan, one agent run per subtask (up to five, each with its own tool rounds and reranker calls) and a report; nothing caps the total | A per-run token or dollar budget shared by the subagents, and fewer subtasks when it's low |
| G23 | security | `profile.py` `format_for_prompt` | Review of what's remembered | Profile preferences are user text, saved when the agent decides the user asked, and replayed into every system prompt: a wrong or injected "preference" persists | Show changes to the user (the API's profile view exists), length and content checks, mark the section as data in the prompt |
| G22 | quality | `graphs/context.py` `trim_history` | Smarter history selection | Trimming drops whole turns, so an early instruction ("only data-center revenue") leaves with the bulky tool results around it | Drop old tool results first and keep every user message; then pinned directives or question rewriting if the multi-turn evals need it (MEMORY.md, section 6) |
| G21 | data | `memory.py` `open_checkpointer` | Retention for saved conversations | Every session's checkpoints are kept forever: the tables grow, and personal data in old conversations is never deleted | A retention job (delete threads idle for N days) and a per-user delete (Phase 6, with authentication) |
| G20 | resilience | `graphs/online_eval.py` `schedule` | A durable queue for online evals | Evals run as in-memory background tasks; a restart or crash drops the ones still running, and a traffic spike runs them all at once | A queue and worker (Phase 7), with a concurrency limit |
| G19 | quality | `rag/judges.py` `verify_claims` | Judge calibration: the judges' verdicts haven't been compared with human labels | Faithfulness and refusal scores may be too lenient or too strict, and we wouldn't know | A second judge exists (`make rag-crosscheck`, DeepEval) and the tooling to calibrate against people (`make rag-label`, `make rag-calibrate`); 63 claims of the first run are labelled by Claude, not yet reviewed by a person; calibration: 95 to 97% agreement, kappa 0.55 to 0.65, missed 0, too strict 2 to 3 (EVALS.md, section 9); still to do: a person reviews the labels, more labelled unsupported claims (2 of 63 is too few for a stable kappa), judging each labelled claim several times to separate prompt effects from run-to-run noise, and the completeness and refusal judges calibrated the same way |

## Already production-grade

Not gaps, for contrast:

- **Startup checks:** prod refuses fake models, disabled tracing and request overrides; every
  environment rejects an unknown model or an unsupported reasoning effort.
- **Bounded calls:** timeouts on model and HTTP calls; retries with backoff on data sources and
  providers; the tool-round cap plus the recursion limit.
- **Failure handling:** tools return errors as text instead of crashing the run; storing a
  filing replaces it in one transaction; a disconnected stream cancels its model call.
- **Visibility:** every request traced in Langfuse; token usage counts every model call,
  tools included; JSON logs in prod.
- **Engineering hygiene:** input validated at the API (Pydantic), `mypy --strict`, CI with
  database tests, `rag eval` refusing to run on an empty index.

## Closed

| Id | Gap | Closed in |
| --- | --- | --- |
| G17 | A checkpointer: conversations weren't persisted | #58 (Postgres checkpointer, `memory.py`) |
| G6 | Authentication and per-user rate limits | #64 (API keys, `auth.py`) and #69 (per-user requests per minute in Redis, `ratelimit.py`); spending budgets stay open as G4 and G24 |
