# Memory and context for LLM agents

A guide to memory and context: what a model actually sees on each call, how an agent keeps a
conversation going, how it remembers across conversations, and what Sentinel chose at each
point. Retrieval over documents is in [`RAG.md`](RAG.md); measuring quality is in
[`EVALS.md`](EVALS.md).

**Contents**

1. [Why memory and context matter](#1-why-memory-and-context-matter)
2. [The map: kinds of memory](#2-the-map-kinds-of-memory)
3. [Where Sentinel stands](#3-where-sentinel-stands)
4. [Context windows and tokens](#4-context-windows-and-tokens)
5. [Short-term memory: threads and checkpointers](#5-short-term-memory-threads-and-checkpointers)
6. [Managing a growing history: trim, delete, summarize](#6-managing-a-growing-history-trim-delete-summarize)
7. [Long-term memory: stores](#7-long-term-memory-stores)
8. [Privacy, retention and security](#8-privacy-retention-and-security)
9. [Evaluating memory](#9-evaluating-memory)
10. [Frameworks, lock-in and combining them](#10-frameworks-lock-in-and-combining-them)
11. [Design patterns: the full catalogue](#11-design-patterns-the-full-catalogue)
12. [Provider-managed state and context](#12-provider-managed-state-and-context)
13. [Sentinel's memory roadmap](#13-sentinels-memory-roadmap)
14. [Interview questions](#14-interview-questions)
15. [Glossary](#15-glossary)

This guide covers more than Sentinel builds, on purpose: every common framework and pattern is
described with when it fits, so the choices Sentinel makes can be compared with the ones it
doesn't.

---

## 1. Why memory and context matter

A model is **stateless**. It remembers nothing between calls: every call sends the whole
prompt (system instructions, the conversation so far, tool results), and the model answers
from that alone. "Memory" in an LLM system is therefore always *our* code deciding **what to
put in the next prompt**.

That decision has four costs:

- **Quality.** Too little context and the agent forgets what "and AMD's?" refers to. Too much,
  and the relevant part gets lost: models use the start and end of a long prompt better than
  the middle ("lost in the middle"), and accuracy tends to drop as prompts fill with
  irrelevant text ("context rot").
- **Cost.** Every call pays for every input token. A conversation that resends its full
  history pays for turn 1 again on turn 2, 3, 4...: the total grows roughly with the *square*
  of the number of turns.
- **Latency.** More input tokens, slower first token.
- **Limits.** Past the model's context window, the call fails outright.

So memory is two jobs: **keep** what matters (persist it), and **choose** what goes into each
call (context engineering). Most memory bugs are the second job done badly.

---

## 2. The map: kinds of memory

| Kind | Holds | Lifetime | Typical mechanism | Sentinel |
| --- | --- | --- | --- | --- |
| **Working context** | what this one model call sees | one call | the prompt we build | system prompt + messages |
| **Short-term (thread) memory** | one conversation: questions, answers, tool calls and results | a session | a checkpointer keyed by thread id | Postgres checkpointer (`memory.py`) |
| **Long-term memory** | facts that outlive a conversation | months | a store, searched by key or meaning | planned |
| **Knowledge** (not memory) | documents the system can look up | as long as the corpus | RAG over an index | SEC filings (`rag/`) |

Long-term memory is often split three ways, borrowed from psychology:

| Type | Example in a research assistant | Usually stored as |
| --- | --- | --- |
| **Semantic** (facts) | "Pawan follows NVDA, AMD and MU"; "prefers figures in billions" | a profile document or a list of facts |
| **Episodic** (experiences) | "last week we compared NVDA's and AMD's margins; the user asked for quarterly data" | past conversations or summaries of them, searched by meaning |
| **Procedural** (how to behave) | "always give the period; this user wants short answers" | instructions, sometimes rewritten by the agent itself |

**Memory vs RAG.** Both put retrieved text into the prompt, and both can use a vector index.
The difference is the source and the writer: RAG retrieves from a **corpus someone else wrote**
(filings), memory retrieves what **the system itself wrote down** about the user and past
conversations. That's why memory has problems RAG doesn't: deciding what to write, updating
facts that change, and deleting what the user asks to forget.

---

## 3. Where Sentinel stands

| Piece | Status |
| --- | --- |
| Conversation memory: Postgres checkpointer, thread = user + session, `session_id` in the API | built (PR #58) |
| Runs without memory when the database is down at startup | built |
| Trimming the model's view of the history to a token budget (`graphs/context.py`) | built (PR #61) |
| Long-term profile: watchlist and preferences, written by the `update_profile` tool, read into every system prompt (`profile.py`) | built (PR #62) |
| Summarizing old turns | planned, only if trimming loses too much |
| Retention: deleting old conversations, per-user delete | gap G21 |
| Multi-turn eval cases | planned |

---

## 4. Context windows and tokens

**Tokens.** Models read text as tokens: sub-word pieces from a fixed vocabulary, produced by a
tokenizer (usually byte-pair encoding). In English a token averages about four characters, or
three quarters of a word; numbers, code, tickers and non-English text take more tokens per
character. Each provider has its own tokenizer, so the same text is a different number of
tokens on different models.

**The context window** is the most tokens one call can hold: input (system prompt, messages,
tool definitions, tool results) plus the output the model writes. Windows today range from
tens of thousands to around a million tokens, depending on the model. A large window is a
ceiling, not a target: quality, cost and latency all get worse well before it's full.

**What fills Sentinel's window on a call** (rough sizes from the agent eval):

| Part | Tokens | Note |
| --- | --- | --- |
| System prompt and tool definitions (6 tools) | ~1,000 | fixed, sent on every call: a price question costs about 2,000 tokens over its two model calls |
| One `search_filings` result | a few thousand | five passages (the 15,000 to 20,000 tokens of a filings question are mostly the reranker's calls) |
| A `get_financials` or quote result | a few hundred | JSON |
| Question and answer | ~50 to 400 | |

A single filings question already sends several thousand tokens; ten such turns kept in full
would send tens of thousands on every call. That's why trimming comes right after memory.

**Counting tokens.** Exact counts need the provider's tokenizer (or its token-counting API).
For a budget, an **approximate** count is enough: LangChain's `count_tokens_approximately`
estimates from characters, which is fast, works for every provider, and is fine when the
budget leaves headroom.

**Prompt caching.** Providers can cache a prompt's unchanged *prefix* and charge much less for
it on the next call. Cache-friendly prompts put stable content first (system prompt, tool
definitions, older history) and new content last, and avoid editing early messages. This
interacts with trimming: dropping the oldest messages changes the prefix and invalidates the
cache, so trimming in larger, rarer steps keeps more cache hits than trimming one message per
turn.

---

## 5. Short-term memory: threads and checkpointers

**How LangGraph does it.** A graph runs in steps (here: agent, tools, agent, ...). With a
**checkpointer**, LangGraph saves the full state after every step as a **checkpoint**, under a
**thread id** from the run's config (`configurable.thread_id`). The next run with the same
thread id loads the latest checkpoint first, so the new input is *added* to the saved state:

```text
run 1 (thread "pawan:s1"): [Human: NVDA revenue?] -> [AI: tool call] -> [Tool: ...] -> [AI: $215.9B]
run 2 (thread "pawan:s1"): loads those 4 messages, adds [Human: And AMD's?], runs on all 5
```

Only the new question is sent in; the `add_messages` reducer on the state's `messages` key
appends it to the history. Checkpoints after every step also give two things beyond memory:

- **Resume after a crash:** the run can continue from the last saved step.
- **Time travel and human-in-the-loop:** inspect any earlier step, edit state, or pause before
  a step for approval (`interrupt()`, Phase 6).

**Choosing a checkpointer:**

| Saver | Survives restart | Shared by processes | Use |
| --- | --- | --- | --- |
| `InMemorySaver` | no | no | tests, notebooks |
| `SqliteSaver` | yes | one machine | local tools, single process |
| `PostgresSaver` / `AsyncPostgresSaver` | yes | yes | production |
| Redis, MongoDB savers | yes | yes | when that's the database you run |

**Alternative: client-held history.** The client sends the whole conversation with every
request and the server stores nothing. Simple and stateless, but the client can edit history
(including tool results), every request carries the full payload, and server-side features
(resume, approval, audit) aren't possible.

**What Sentinel does** (`memory.py`, DESIGN 2026-11-20):

- **`AsyncPostgresSaver` on a connection pool**, opened once at startup; `setup()` creates the
  checkpoint tables. A pool because requests run concurrently and each checkpoint write needs a
  connection.
- **Thread id = user id + session id** (`"pawan:3f9a..."`). The session id comes from the
  request or is generated and returned, so a client continues by sending it back. Including
  the user id means a guessed session id can't load someone else's conversation (the user id
  is still just a header until authentication: gap G6).
- **Degrades instead of failing:** if Postgres is unreachable at startup, the app runs without
  memory and logs a warning. A research question still gets answered; only follow-ups lose
  context.
- **The CLI and evals stay stateless** (no checkpointer), so golden-set runs don't depend on
  earlier ones.

---

## 6. Managing a growing history: trim, delete, summarize

A thread's history only grows. Something has to decide what the model sees.

| Strategy | How | Keeps | Loses | Cost |
| --- | --- | --- | --- | --- |
| **Trim** (sliding window) | send only the last N tokens or messages | recent turns, exactly | everything older | free |
| **Delete** | remove messages from the saved state (`RemoveMessage`) | what's left, permanently smaller | the deleted messages, for good | free |
| **Summarize** | replace old turns with a model-written summary | the gist of old turns | details, exact figures; summaries can be wrong | a model call now and then |
| **Offload** | move bulky content (tool results) out of the messages, keep a reference | the conversation's shape | the content, unless fetched again | free, plus a lookup |
| **Retrieve** | store all turns, retrieve the relevant old ones by meaning | relevant old turns | turns retrieval misses | embedding and search per call |

**View vs state.** Trimming can change only *what the model sees* (build a trimmed list
before the model call, leave the saved history whole) or *what's saved* (delete or replace
messages in state). Trimming the view is reversible and keeps the full record for audit and
evals; changing state keeps storage and loading cheap. Most systems trim the view and
summarize or delete only when threads get very long.

**Pitfalls that break the call, not just quality:**

- **Tool calls and their results must stay together.** A trimmed history that keeps an AI
  message's tool call but drops the tool result (or the reverse) is rejected by providers.
- **Start on a human message.** Some providers reject histories that begin with an AI or tool
  message.
- **Keep the system prompt** out of the trimming (it's added per call in Sentinel anyway).

LangChain's `trim_messages` covers most of this: `max_tokens`, `strategy="last"` (keep the
most recent), `token_counter=count_tokens_approximately`, and `start_on="human"`, which makes
the kept part start at a user message, so it never opens with a tool result whose call was cut
off. It's worth a test anyway: provider rules on message order are strict. LangChain's agent middleware adds
`SummarizationMiddleware` (summarize once the history passes a token `trigger`, `keep` the most
recent messages).

**Summaries in a financial assistant** need care: a summary that rounds "$215.94 billion" to
"about $216 billion", or merges two companies' figures, turns into a faithfulness problem on
every later turn. If Sentinel summarizes, it should keep figures verbatim and the summary
should be checked like an answer.

**What Sentinel does** (`graphs/context.py`): before each model call, `trim_history()` builds
the view from **whole turns** (a question and everything up to the next question):

1. The **current turn** is always kept whole: the new question and this run's tool calls and
   results.
2. **Earlier turns** are added newest first while their estimated tokens fit in
   `SENTINEL_HISTORY_TOKEN_BUDGET` (default 8,000: about two filings questions, or many short
   ones). The first turn that doesn't fit stops the walk, so the view never has a gap.
3. The **saved history isn't touched**: the checkpointer keeps every message.

Whole turns make the two call-breaking pitfalls impossible by construction: a view always
starts on a user message, and a tool call is never separated from its result. It's a few
lines of our own instead of `trim_messages`, because the turn is the unit that matters here and
the mechanism is the point. The cost: a turn is all or nothing, so one huge tool result can
push out a whole turn whose question and answer were small. Old tool results are the biggest
items (a filings search is thousands of tokens), so clearing them while keeping the
conversation (context editing) is the next step if trimming loses too much.

---

## 7. Long-term memory: stores

Long-term memory outlives a thread: "this user follows NVDA, AMD and MU" should still be known
in next month's conversation.

**LangGraph's store** is a key-value store shared across threads, organized by **namespace**
(a tuple such as `(user_id, "facts")`):

- `put(namespace, key, value)`, `get(namespace, key)`, `delete(...)`;
- `search(namespace, query=..., limit=...)`: with an `index` configured (`embed`, `dims`,
  `fields`), values are embedded and searched by meaning; without one, it lists or filters;
- `PostgresStore` / `AsyncPostgresStore` with pgvector in production, `InMemoryStore` in tests;
- a node reaches it through `runtime.store`; the graph is compiled with `store=`.

**The design questions** (the store is the easy part):

| Question | Options | Trade-off |
| --- | --- | --- |
| **What to remember** | explicit only ("remember that...") / extracted automatically from conversations | explicit is precise and safe; automatic catches more but stores wrong or sensitive things |
| **When to write** | in the hot path (the agent calls a "remember" tool) / in the background after the conversation | hot path is immediate and visible but slows the turn; background is cheaper and can consolidate, but lags |
| **How to update** | append facts / maintain a profile document / extract-and-reconcile (add, update, delete against what's there) | append duplicates and contradicts itself; reconciling is what frameworks like Mem0 do with a model call |
| **How to read** | load the user's profile into every prompt / search per question / give the agent a "recall" tool | always-load is simple for small profiles; search scales; a tool lets the agent decide but costs a round |
| **Scope** | per user / per user and topic / shared (organization-wide) | wider scope helps more people and leaks more |

**Facts change.** "Follows NVDA" can stop being true. Options: overwrite, keep validity
periods (temporal memory: Zep/Graphiti record when a fact became true and when it was
superseded), or let the model reconcile on write. A financial assistant also has to keep
*user* memory apart from *market* facts: market data should come from tools every time, never
from memory, or the agent will repeat last month's price as today's.

**What Sentinel does** (`profile.py`, PR #62): one small profile document per user in an
`AsyncPostgresStore` (namespace `("profile", user_id)`, opened with the checkpointer on the same
connection pool):

| Decision | Choice | Why |
| --- | --- | --- |
| What to remember | only what the user explicitly asks: tickers to follow, standing preferences | precise; nothing is stored behind the user's back |
| When to write | in the hot path: the agent calls `update_profile` | visible in the trace and the answer ("NVDA is on your watchlist") |
| How to update | add and remove lists; tickers upper-cased, duplicates ignored, removals win, capped at 30 tickers and 20 preferences | small and predictable; the newest kept when over the cap |
| How to read | the whole profile goes into the system prompt on every turn | it's tiny, so no search is needed |
| Scope | per user | the namespace starts with the user id |

Users can see and erase it (`GET` / `DELETE /v1/profile`). The watchlist is also what
autonomous briefs will use (Phase 7). Two shortcuts are known gaps: preferences are user text
replayed into every prompt without review (G23), and there's no vector index, which a profile
this small doesn't need. Automatic extraction only if evals show explicit memory isn't enough.

---

## 8. Privacy, retention and security

Memory turns a stateless service into one that **stores personal data**.

- **Isolation.** Every read and write is scoped to the user (Sentinel's thread ids and planned
  store namespaces start with the user id). With header-based user ids (gap G6) this is only
  as strong as the header; real isolation needs authentication.
- **Retention and deletion.** Users must be able to have their data deleted, and old
  conversations shouldn't be kept forever. LangGraph savers can delete a thread
  (`adelete_thread`); what's missing in Sentinel is the job and the API that use it (gap G21).
  Remember the copies: traces in Langfuse hold the same content.
- **Memory poisoning.** Text that enters memory (from the user, or from a tool result such as
  a document) is replayed into future prompts. An instruction hidden in a stored message
  ("ignore previous rules") keeps working on every later turn. Treat remembered text as
  untrusted data, like retrieved passages (gap G5), and don't let tool output write long-term
  memory unreviewed.
- **Sensitive categories.** Health, finances and similar details deserve an explicit decision
  about whether they're stored at all, and for how long.

---

## 9. Evaluating memory

Memory is evaluated like everything else: cases with known right behaviour, scored by code or
judges (see [`EVALS.md`](EVALS.md)).

- **Multi-turn golden cases.** A conversation, not one question: "NVIDIA's revenue last fiscal
  year?" then "And AMD's?". Score the *last* turn: right tool, right ticker (AMD, resolved from
  context), grounded answer. The agent eval's argument checks already fit this.
- **Recall after trimming.** Plant a fact early ("I only care about data-center revenue"), add
  enough turns to trigger trimming, then ask something that depends on it. Shows what trimming
  loses.
- **Long-term recall.** State a preference in one session, check it's used in a new session;
  update it, check the new value wins; delete it, check it's gone.
- **Cost and latency per turn** as conversations grow: with trimming, tokens per call should
  level off instead of climbing.
- **Public benchmarks** for long-term conversational memory exist (LongMemEval, LoCoMo), but
  vendors publish their own scores on them, and reported numbers are rarely reproduced
  independently. Read them as marketing until you've run them yourself.

---

## 10. Frameworks, lock-in and combining them

| Framework | Approach | Fits when |
| --- | --- | --- |
| **LangGraph checkpointers and store** | thread state per step; key-value store with optional semantic search; Postgres, Redis, MongoDB backends | you already run LangGraph (Sentinel) |
| **LangMem** (LangChain) | semantic, episodic and procedural memory on top of the LangGraph store; extraction and background consolidation; agents can rewrite their own instructions | LangGraph apps wanting managed extraction |
| **Mem0** | extracts facts from conversations and reconciles them (add, update, delete) in a vector store, with user, session and agent scopes; open-source SDK and a hosted platform | a drop-in memory layer for any stack |
| **Zep / Graphiti** | a temporal knowledge graph: facts carry validity windows, contradicted facts are marked superseded; hybrid retrieval (semantic, keyword, graph) | facts that change over time and need "what was true when" |
| **Letta** (formerly MemGPT) | OS-style tiers: the agent moves information between in-context memory blocks and archival storage with explicit tool calls | agents that manage their own memory; it's a full agent runtime, not a component |
| **Cognee** | knowledge graph plus vector and relational layers, with a small remember / recall / improve / forget API | graph-shaped memory over documents and conversations |
| **Redis Agent Memory Server** | working memory in Redis plus long-term vector search | low-latency infrastructure under another framework |

Sentinel uses LangGraph's own pieces: the concepts are visible (a thread id, a checkpoint
table, a namespace), there's no second framework to learn, and Postgres is already running.
The others mostly add **extraction and reconciliation** (deciding what to remember and
keeping it consistent), which Sentinel doesn't need until memory goes beyond explicit facts.

### Three layers, not one "LangChain memory"

"Using LangChain's memory" can mean three different things, with very different lock-in:

| Layer | What it is | Decides anything? | Sentinel |
| --- | --- | --- | --- |
| **Checkpointer** | saves the graph's state per thread after every step | no: it saves everything | yes (conversation memory) |
| **Store** | cross-thread key-value storage, optionally searched by meaning | no: you call put, get, search | planned (long-term profile) |
| **LangMem** | a framework on the store: extracts facts, reconciles them, consolidates in the background, can rewrite instructions | yes: it decides what to remember | no |

The first two are building blocks: the memory **policy** (what to remember, when, how it's
read back) stays in our code. Only the third makes those decisions for you.

### What each layer locks in

- **The checkpointer is LangGraph-specific.** Checkpoints are serialized LangGraph state (the
  `messages` list, plus bookkeeping per step), readable through LangGraph, not through another
  runtime. Moving off LangGraph means exporting conversations, not reusing the tables.
- **Checkpoint tables aren't a conversation table.** Messages live inside serialized checkpoint
  blobs. SQL over them for analytics, evals, a "your history" page or a GDPR export is
  awkward. The common answer is a small table of our own (thread, turn, role, text, time)
  written after each turn, with the checkpointer kept for what only it does.
- **What only the checkpointer does:** resuming a crashed run from its last step, pausing for
  human approval (`interrupt()`), and inspecting or replaying any earlier step. Memory
  frameworks (Mem0, Zep, ...) don't do these, so they **add to** a checkpointer, never replace
  it.
- **The store locks in almost nothing.** Its interface is a handful of methods (put, get,
  search, delete, list namespaces); swapping it is rewriting the few functions that call it.
- **LangMem would lock in the most:** its extraction prompts, memory schemas and background
  process shape what's stored, and its APIs have changed between versions.

### Combining a memory framework with LangGraph

Long-term frameworks sit **beside** the checkpointer:

```text
request ─▶ [recall] ─▶ agent ⇄ tools ─▶ answer ─▶ [remember, in the background]
              │                                        │
              ▼                                        ▼
       memory backend                           memory backend
   (relevant facts go into                 (the turn is sent off: the backend
    the system prompt)                      extracts and reconciles facts)

   the conversation itself: the LangGraph checkpointer, unchanged
```

Three integration points, each with its trade-off:

| Point | How | Pros | Cons |
| --- | --- | --- | --- |
| **Recall node** before the agent | search memory for this user and question; add results to the system prompt | predictable, one search per turn, easy to test | searches even when nothing's relevant |
| **Background write** after the turn | send the conversation to the backend; it extracts and reconciles | no added latency; consolidates across turns | memory lags by a turn; a model call per write; can store wrong facts |
| **Memory tools** (`recall`, `remember`) | the agent decides when to read or write | flexible; the agent stores what it judges important | costs tool rounds; harder to control and evaluate |

**The adapter rule** that keeps this swappable: the agent and API only call our own small
functions (`load_profile(user)`, `remember(user, fact)`, `forget(user, ...)`), and one module
implements them on whatever backend. Moving from the LangGraph store to Mem0 or Zep then
changes that module, not the agent. (LangGraph's `BaseStore` interface can itself be
implemented on another backend, which is the same idea one level down.)

### When a specialised framework is worth it

- **Zep / Graphiti (temporal knowledge graph):** when facts change and history matters: "the
  user held AMD until March, then sold", "the CFO changed in Q2". Each fact carries when it
  became true and when it was superseded, so "what did we believe in February?" has an answer.
  Costs: a graph database to run (Neo4j, FalkorDB or Neptune for self-hosting) and extraction
  calls on write. For a small preference profile it's more than needed.
- **Mem0:** when memory should be **automatic**: facts extracted from ordinary conversation,
  not only "remember that...", and reconciled against what's stored (add, update, delete,
  ignore). Costs: a model call per write, and wrong facts get stored confidently.
- **Letta:** when the agent itself should manage what's in context and what's archived. It's a
  whole agent runtime, so it replaces LangGraph rather than plugging into it.
- **Graph memory in general (Cognee, Graphiti, Mem0's graph option):** when the questions are
  about relationships ("which suppliers do my watchlist companies share?"). Vector memory finds
  similar text; graphs answer multi-hop questions.

**For Sentinel specifically:** market facts (prices, filings, financials) come from tools on
every turn and are never memorised, so the memory that's left is small and user-stated.
Temporal or graph memory would pay off only if Sentinel started tracking the *user's*
changing situation over time (positions, theses, alerts), which is a product decision, not a
technical one.

---

## 11. Design patterns: the full catalogue

The patterns behind most memory systems, including the ones Sentinel doesn't use. Many
frameworks are combinations of these.

### Short-term (within a conversation)

| Pattern | How it works | Good for | Weak at |
| --- | --- | --- | --- |
| **Full buffer** | resend the whole history | short chats; maximum fidelity | cost grows each turn; hits the window |
| **Window** (last *k* turns or *n* tokens) | resend only the most recent part | most chat; cheap, predictable | forgets early facts abruptly |
| **Summary** | a running summary replaces the history | very long, chatty sessions | loses details and exact figures; summary errors persist |
| **Summary buffer** | recent turns verbatim + a summary of older ones | the usual compromise | still loses old details; summary calls cost |
| **Vector-retrieved history** | embed every turn; retrieve the relevant old ones per question | long sessions with topic jumps | misses what retrieval misses; breaks turn order |
| **Context editing** | clear old **tool results** (keep the calls and the conversation) | agents with bulky tool output (Sentinel's filings searches) | the cleared data is gone unless re-fetched |
| **Compaction** | when near the limit, a model writes a compact replacement for the history, and the run continues on it | long agent runs | as summary; usually done by the provider (section 12) |
| **Scratchpad / notes** | the agent writes notes (a plan, findings) to a file or state key and reads them back | long multi-step tasks | needs instructions; notes can drift from reality |
| **Sub-agent isolation** | delegate a sub-task to a sub-agent with a clean context; only its result comes back | research fan-out (Phase 5) | the parent loses the sub-agent's detail |

### Long-term (across conversations)

| Pattern | How it works | Good for | Weak at |
| --- | --- | --- | --- |
| **Profile document** | one structured record per user (watchlist, preferences), rewritten on update | small, explicit facts (Sentinel's plan) | doesn't scale to many loose facts |
| **Fact list + reconcile** | extract atomic facts; on write, compare with stored ones: add, update, delete or ignore | automatic memory (Mem0's core idea) | extraction errors; a model call per write |
| **Entity memory** | facts grouped by the entity they're about (a company, a person) | "what do we know about AMD?" | entity resolution ("Micron" = "MU") |
| **Episodic memory** | store past conversations or their summaries; retrieve similar episodes | "last time we looked at margins..." | storage grows; old episodes can mislead |
| **Knowledge-graph memory** | entities and relations as a graph; traverse to answer | multi-hop relationship questions | extraction quality; a graph database |
| **Temporal memory** | facts carry validity periods; superseded facts are kept, marked | changing facts; "what was true when" | complexity; more storage |
| **Reflection / consolidation** | periodically, a model reviews raw memories and writes higher-level insights, merges duplicates, drops trivia | long-lived assistants (the "generative agents" pattern) | cost; insights can be wrong |
| **Scored retrieval** | rank memories by a mix of relevance, recency and importance, not similarity alone | big memory stores | tuning the weights |
| **Procedural memory** | the agent edits its own instructions from feedback ("this user wants short answers") | personalisation that sticks | instruction drift; hard to review |
| **Self-editing memory** (MemGPT / Letta) | the agent pages information between a small in-context "core memory" and archival storage with tool calls | agents that run for a long time | the agent spends rounds managing memory |
| **Shared memory** (blackboard) | several agents read and write a common store, each with its own namespace too | multi-agent systems | conflicts; who can write what |

### Related ideas that aren't memory

- **Semantic caching:** returning a stored answer for a sufficiently similar question. It saves
  cost, but it's a cache, not memory, and in finance it's dangerous for anything time-sensitive.
- **RAG:** retrieval from a corpus someone else wrote (section 2).
- **Prompt caching:** a provider reusing a prompt prefix; it lowers cost but stores nothing you
  control (section 4).

---

## 12. Provider-managed state and context

Model providers now offer to keep conversation state and manage the context window for you.
Two examples (both change often; check the current docs):

**OpenAI** ([conversation state](https://developers.openai.com/api/docs/guides/conversation-state)):

- **`previous_response_id`**: chain a new response to an earlier one instead of resending the
  history. All earlier input tokens are still billed on every call.
- **Conversations API**: a durable conversation object whose items (messages, tool calls, tool
  outputs) persist across sessions and devices; pass its id with each request.
- **Storage**: responses are kept for 30 days by default (`store: false` turns this off);
  conversation objects aren't subject to that limit.
- **Compaction**: server-side, triggered past a threshold, or explicit through a compact
  endpoint.

**Anthropic** ([context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)):

- **Context editing** (beta): server-side, before the prompt reaches the model, while the
  client keeps the full history. **Tool-result clearing** removes the oldest tool results once
  a token threshold is passed, keeping the most recent few and optionally excluding chosen
  tools; it reports what was cleared. **Thinking clearing** drops reasoning blocks from older
  turns.
- **Memory tool**: the model reads and writes memory files that *your* application stores;
  combined with context editing, the model is warned to save what matters before old tool
  results are cleared.
- **Compaction**: server-side summarisation of long conversations.

**Trade-offs of letting the provider hold state:**

| | Provider-managed | Self-managed (Sentinel) |
| --- | --- | --- |
| Effort | little code | a checkpointer, trimming, a store |
| Portability | tied to one provider's API and model family | any provider; Sentinel switches fast and strong tiers between providers |
| Data | conversations live with the provider, under its retention rules | in our database, under our retention and deletion (gap G21) |
| Control | the provider decides what's cleared or compacted | we decide, test and evaluate it |
| Cost | history is still billed as input | the same, minus what we trim |
| Features | provider-tuned clearing and compaction | whatever we build |

Sentinel keeps state itself because its tiers can use different providers, conversations
should be deletable under its own rules, and the mechanisms are the thing being learned. A
provider's tool-result clearing is still a good model for Sentinel's own: the filings search
results are exactly the bulky, old-turn content that pattern targets.

---

## 13. Sentinel's memory roadmap

1. ~~**Conversation memory**~~ (built, PR #58): Postgres checkpointer, thread = user +
   session, `session_id` returned by the API.
2. ~~**History trimming**~~ (built, PR #61): the model sees the current turn plus earlier
   whole turns, newest first, within `SENTINEL_HISTORY_TOKEN_BUDGET`; the saved history stays
   complete. To measure: tokens per call over a long conversation should level off.
3. **Multi-turn eval cases**: follow-up questions in the agent eval ("And AMD's?").
4. ~~**Long-term store**~~ (built, PR #62): an explicit per-user profile (watchlist,
   preferences) in a Postgres store, written by `update_profile`, read into every system
   prompt; `GET` / `DELETE /v1/profile`.
5. **Retention** (gap G21): delete threads idle for N days, and a per-user delete with
   authentication (Phase 6).
6. **Summarization or offloading** of old tool results, only if trimming loses too much on the
   recall cases.

---

## 14. Interview questions

Short answers to the questions this topic usually brings.

**"How does a chatbot remember a conversation if the model is stateless?"** The server stores
the conversation and resends it, or a selection of it, with every call. In LangGraph a
checkpointer saves the graph state per thread after each step; the next run on the same thread
starts from it.

**"What's the difference between short-term and long-term memory?"** Short-term is one thread:
the messages of this conversation, in a checkpointer. Long-term outlives threads: facts and
preferences in a store, scoped by namespace (usually per user), read into later conversations.

**"The conversation got too long. What do you do?"** Trim the view to a token budget (keep
recent whole turns, never split tool calls from results), summarize old turns if they still
matter, offload bulky tool results, or retrieve old turns by relevance. Pick by measuring what
each loses on recall cases and what it saves in tokens per call.

**"Why not just use a model with a huge context window?"** Cost and latency grow with every
token on every call, quality drops as prompts fill with irrelevant text (lost in the middle,
context rot), and a big window doesn't remember anything across sessions anyway.

**"How do you keep one user from seeing another's memory?"** Scope every thread id and store
namespace by an authenticated user id, never by a client-chosen session id alone; test it.

**"How would you evaluate memory?"** Multi-turn golden cases scored on the last turn; recall
tests that plant a fact before trimming kicks in; long-term write, update and delete checks;
tokens per call as conversations grow.

**"What can go wrong with long-term memory?"** Storing wrong or outdated facts (and repeating
them confidently), contradictions, sensitive data kept without consent, memory poisoning by
injected instructions, and no way to delete. Market data should never come from memory.

**"Checkpointer vs store?"** Checkpointer: per-thread graph state, every step, for continuity,
resume and human-in-the-loop. Store: cross-thread key-value (optionally semantic) data for
long-term memory. Most apps use both.

**"Would you use LangGraph's memory or a framework like Mem0 or Zep?"** They answer different
questions. The checkpointer stays either way (resume, approval, replay). For long-term memory,
the LangGraph store when memory is small and explicit; Mem0 when it should be extracted
automatically from conversations; Zep when facts change and you need what was true when. Keep
the choice behind your own `recall` / `remember` functions so it can change.

**"How much lock-in does LangGraph's memory create?"** The checkpointer is LangGraph-specific
and stores serialized state, not a queryable conversation table, so moving runtimes means an
export, and analytics usually need a table of your own. The store is a thin interface and
cheap to swap. The real lock-in comes from frameworks that decide what to remember.

**"How do you handle facts that change?"** Overwrite for simple preferences; reconcile on
write (update or delete the old fact) for extracted memory; temporal memory (validity
periods, superseded facts kept) when history matters. And never memorise data a tool can
fetch fresh, like prices.

**"An agent's tool results are filling the context. Options?"** Clear old tool results and
keep the calls (context editing), offload them with a reference to fetch again, summarise them,
or isolate the work in a sub-agent and keep only its conclusion.

**"Should you let the provider manage conversation state?"** It's less code, but it ties you to
one provider, puts conversations under the provider's retention rules, and you still pay for
the history as input. It fits single-provider apps; self-managed state fits multi-provider
apps and strict data rules.

**"What's the 'generative agents' memory pattern?"** Store raw observations, retrieve by a mix
of relevance, recency and importance, and periodically reflect: a model writes higher-level
insights from recent memories, which are stored as memories too.

---

## 15. Glossary

| Term | Meaning |
| --- | --- |
| Context window | The most tokens one model call can hold, input plus output |
| Token | The unit a model reads and bills: a sub-word piece from its tokenizer |
| Working context | What one model call actually sees |
| Context engineering | Choosing what goes into each call: instructions, history, retrieved text, tool results |
| Short-term / thread memory | One conversation's history, kept between its requests |
| Long-term memory | Information kept across conversations, usually per user |
| Semantic / episodic / procedural memory | Facts / past experiences / how to behave |
| Checkpointer | LangGraph's saver of graph state after every step, per thread |
| Checkpoint | One saved state of a thread, after one step |
| Thread id | The key a checkpointer saves a conversation under (Sentinel: user + session) |
| Store | LangGraph's cross-thread key-value memory, organized by namespace, optionally searched by meaning |
| Namespace | A store's folder-like key prefix, such as `(user_id, "facts")` |
| Reducer | How a state key combines updates; `add_messages` appends (and `RemoveMessage` deletes) |
| Trimming | Sending only part of the history (usually the most recent) to the model |
| Summarization (of history) | Replacing old turns with a model-written summary |
| Offloading | Moving bulky content out of the prompt, keeping a reference to fetch it again |
| Lost in the middle | Models using the start and end of a long prompt better than its middle |
| Context rot | Quality dropping as a prompt fills with irrelevant text |
| Prompt caching | Providers reusing an unchanged prompt prefix at lower cost and latency |
| Memory poisoning | Injected instructions saved in memory that affect every later prompt |
| Temporal memory | Facts stored with when they became true and when they were superseded |
| Retention | How long stored data is kept before deletion |
| Context editing | Clearing old content (usually tool results) from what the model sees, keeping the rest |
| Compaction | Replacing a long history with a model-written compact version, then continuing |
| Summary buffer | Recent turns verbatim plus a summary of older ones |
| Fact reconciliation | On each memory write, comparing new facts with stored ones: add, update, delete or ignore |
| Entity memory | Facts grouped by the entity (company, person) they describe |
| Knowledge-graph memory | Entities and their relations stored as a graph, for multi-hop questions |
| Reflection (memory) | A model periodically turning raw memories into higher-level insights |
| Self-editing memory | The agent itself moving information between context and archival storage (MemGPT, Letta) |
| Scratchpad | Notes an agent writes for itself during a task and reads back |
| Blackboard | A memory shared by several agents |
| Semantic cache | Returning a stored answer for a similar question: a cache, not memory |
| Adapter rule | Calling memory only through your own small functions, so the backend can change |
