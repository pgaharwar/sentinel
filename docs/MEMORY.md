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
10. [Frameworks](#10-frameworks)
11. [Sentinel's memory roadmap](#11-sentinels-memory-roadmap)
12. [Interview questions](#12-interview-questions)
13. [Glossary](#13-glossary)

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
| Trimming long histories to a token budget | next |
| Long-term store (user facts and preferences across sessions) | planned |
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
| System prompt and tool definitions (5 tools) | ~1,000 | fixed, sent on every call: a price question costs about 2,000 tokens over its two model calls |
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

**What Sentinel will do next:** trim the *view* before each model call to a token budget
(config), keeping whole turns and never splitting a tool call from its result; the saved
history stays complete. Old tool results are the biggest items (a filings search is thousands
of tokens), so they're the first candidates for offloading if trimming alone loses too much.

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

**What Sentinel plans:** a Postgres store for a small, explicit per-user profile (watchlist,
preferred units and period style), written when the user states it and loaded into the system
prompt. Automatic extraction only if evals show explicit memory isn't enough.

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

## 10. Frameworks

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

---

## 11. Sentinel's memory roadmap

1. ~~**Conversation memory**~~ (built, PR #58): Postgres checkpointer, thread = user +
   session, `session_id` returned by the API.
2. **History trimming**: trim the model's view to a token budget before each call, keeping
   whole turns and tool-call pairs; the saved history stays complete. Measured by tokens per
   call over a long conversation.
3. **Multi-turn eval cases**: follow-up questions in the agent eval ("And AMD's?").
4. **Long-term store**: a small explicit per-user profile (watchlist, preferences) in
   Postgres, loaded into the system prompt.
5. **Retention** (gap G21): delete threads idle for N days, and a per-user delete with
   authentication (Phase 6).
6. **Summarization or offloading** of old tool results, only if trimming loses too much on the
   recall cases.

---

## 12. Interview questions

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

---

## 13. Glossary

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
