# LangChain: a tutorial, and how Sentinel uses it

LangChain is the layer between Sentinel's code and the model providers. It gives every chat
model, embedding model and tool the same interface, so the rest of the code doesn't care whether
it talks to OpenAI, Anthropic or a fake model in a test. This guide teaches the pieces one at a
time, in the order you meet them, and for each one shows **where Sentinel uses it** (or why it
doesn't).

The agent's graph (LangGraph) has its own walkthrough: [`HOW_ASK_WORKS.md`](HOW_ASK_WORKS.md).
The RAG pipeline is in [`RAG.md`](RAG.md).

**Contents**

1. [The packages](#1-the-packages)
2. [Messages](#2-messages)
3. [Chat models](#3-chat-models)
4. [Runnables, config and composition](#4-runnables-config-and-composition)
5. [Prompts](#5-prompts)
6. [Tools and tool calling](#6-tools-and-tool-calling)
7. [Structured output](#7-structured-output)
8. [Embeddings](#8-embeddings)
9. [Callbacks: tracing and token counting](#9-callbacks-tracing-and-token-counting)
10. [Streaming](#10-streaming)
11. [LangGraph in five minutes](#11-langgraph-in-five-minutes)
12. [Agents: `create_agent` and middleware](#12-agents-create_agent-and-middleware)
13. [LangChain's RAG building blocks (and why we built our own)](#13-langchains-rag-building-blocks-and-why-we-built-our-own)
14. [Testing LangChain code](#14-testing-langchain-code)
15. [Map: Sentinel file to LangChain pieces](#15-map-sentinel-file-to-langchain-pieces)
16. [Exercises](#16-exercises)

The examples use fake models where they can, so you can paste them into
`uv run python` without an API key. Versions in this project: `langchain` 1.4, `langchain-core`
1.7, `langgraph` 1.2 (see `uv.lock`).

---

## 1. The packages

LangChain is a family of packages. Knowing which is which explains most import lines:

| Package | What's in it | Sentinel |
| --- | --- | --- |
| `langchain-core` | The interfaces: messages, `BaseChatModel`, `Embeddings`, tools, runnables, callbacks, prompts. Small, few dependencies. | most imports come from here |
| `langchain` | Ready-made pieces on top of core: `init_chat_model`, `init_embeddings`, `create_agent`, agent middleware | `init_chat_model`, `init_embeddings` |
| `langchain-openai`, `langchain-anthropic`, ... | One package per provider, implementing the core interfaces (`ChatOpenAI`, `OpenAIEmbeddings`, `ChatAnthropic`) | installed; loaded for us by `init_chat_model` |
| `langgraph` | Graphs of steps with state: the agent loop, persistence, streaming | the agent (`graphs/ask.py`) |
| `langchain-text-splitters`, `langchain-community`, `langchain-postgres`, `langchain-classic` | Document loaders, text splitters, vector stores, older chains and retrievers | not installed: we built those steps ourselves (section 13) |

Rule of thumb: **depend on `langchain-core` interfaces** in your own code (`BaseChatModel`,
`Embeddings`, `BaseTool`), and let one factory pick the concrete provider class.

---

## 2. Messages

A chat model takes a list of **messages** and returns one message. Everything in an LLM app is
built from these four:

| Class | Who says it | Carries |
| --- | --- | --- |
| `SystemMessage` | you, as instructions | rules for the model ("answer only from the passages") |
| `HumanMessage` | the user | the question |
| `AIMessage` | the model | text, and/or `tool_calls`; `usage_metadata` (tokens); `response_metadata` (model name, finish reason) |
| `ToolMessage` | your code, after running a tool | the tool's result, linked to the call by `tool_call_id` |

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

messages = [
    SystemMessage("You are a financial research assistant."),
    HumanMessage("What does NVIDIA sell?"),
]
reply = AIMessage("Mainly data center GPUs and systems.")
print(reply.text)  # the text content, as a plain string
print(reply.content_blocks)  # the same content as typed blocks: [{"type": "text", ...}]
```

`.content` can be a string *or* a list of blocks (text, images, reasoning, tool calls), depending
on the provider. **`.text`** always gives the plain text, which is why Sentinel uses it everywhere.

**In Sentinel:** the agent's state is a list of messages (`graphs/state.py`, `MessagesState`).
`agent()` in `graphs/ask.py` puts a `SystemMessage` in front of the conversation; `tools_used()`
reads `ToolMessage`s back out; `rag/generate.py` sends a `SystemMessage` and one `HumanMessage`
with the numbered passages.

---

## 3. Chat models

Every chat model implements `BaseChatModel`. The important methods:

| Method | Does |
| --- | --- |
| `invoke(messages)` / `await ainvoke(messages)` | one call, returns an `AIMessage` |
| `stream(...)` / `astream(...)` | yields `AIMessageChunk`s as tokens arrive |
| `batch([...])` / `abatch([...])` | several inputs, run concurrently |
| `bind_tools(tools, tool_choice=...)` | a copy of the model that may call these tools (section 6) |
| `with_structured_output(Schema)` | a copy that returns a parsed object (section 7) |

### Creating one: `init_chat_model`

Instead of importing `ChatOpenAI` or `ChatAnthropic`, give a `"provider:model"` string:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-6-luna", reasoning_effort="low", timeout=60, max_retries=2)
# init_chat_model("anthropic:claude-haiku-5-5") gives a ChatAnthropic with the same interface
```

Extra keyword arguments go to the provider class (`timeout`, `max_retries`, `reasoning_effort`).
`max_retries` retries rate limits and server errors for you.

### Model profiles

Each model object carries a **profile**: what the model supports, from LangChain's model data.

```python
model.profile["tool_calling"]  # True
model.profile["reasoning_effort_levels"]  # ['none', 'low', 'medium', 'high', 'xhigh', 'max']
model.profile["max_input_tokens"]  # 1050000
```

**In Sentinel** (`models.py`):

- `get_chat_model(tier)` is the **only** way code gets a model (a project rule). It looks up the
  tier's model and effort in config, then `build_chat_model()` calls `init_chat_model` once per
  setting (`lru_cache`), so the same client is reused.
- `supported_efforts()` reads the profile, so a reasoning effort the model doesn't accept stops
  the app at startup instead of failing the first request.
- `fake:<label>` builds `EchoChatModel`, a tiny custom model for tests (section 14).

Swapping OpenAI for Anthropic is one line of config (`SENTINEL_FAST_MODEL=anthropic:...`); no
code changes, because nothing imports a provider class.

---

## 4. Runnables, config and composition

Almost everything in LangChain (models, prompts, tools, retrievers, parsers, compiled
LangGraph graphs) is a **Runnable**: an object with `invoke`, `ainvoke`, `stream`, `astream`,
`batch` and `abatch`. That shared interface is what lets pieces plug together.

### RunnableConfig

Every runnable method takes an optional `config`, a dict of run settings:

```python
config = {
    "run_name": "ask",  # the name shown in traces
    "tags": ["sentinel", "dev"],  # labels for filtering traces
    "metadata": {"request_id": "r-123"},  # free-form facts about the run
    "callbacks": [],  # handlers that see every step (section 9)
    "recursion_limit": 25,  # LangGraph only: maximum steps
}
```

The config **flows down** to everything the run calls, even code that doesn't pass it on by
hand: LangChain keeps it in a context variable. That's how one callback in the agent's config
also sees the reranker's model calls *inside* the `search_filings` tool.

**In Sentinel:** `observability.run_config()` builds this config for every graph run (another
project rule): recursion cap, tags, Langfuse metadata, the Langfuse trace handler and the token
counter.

### Composition with `|` (LCEL)

Runnables can be chained with `|`: the output of one becomes the input of the next. This is the
**LangChain Expression Language (LCEL)**.

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [("system", "You answer questions about {ticker}."), ("human", "{question}")]
)
model = GenericFakeChatModel(messages=iter([AIMessage("Data center GPUs.")]))
chain = prompt | model | StrOutputParser()  # dict -> messages -> AIMessage -> str

print(chain.invoke({"ticker": "NVDA", "question": "What do they sell?"}))  # Data center GPUs.
```

`RunnableLambda(fn)` turns any function into a runnable, so plain Python can join a chain.

**In Sentinel:** we don't use `|` chains. Each step is a plain `async` function you can read top
to bottom and put a breakpoint in (`retrieve()` is `search()` then `rerank()`), and the agent
loop is a LangGraph graph, which handles branching and loops that a pipe can't. LCEL shines for
short linear chains (prompt, model, parser); exercise 5 rebuilds `rag answer` as one.

---

## 5. Prompts

`ChatPromptTemplate` builds message lists from templates with `{variables}`:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [("system", "Today is {today}. You follow: {coverage}."), ("human", "{question}")]
)
messages = prompt.invoke(
    {"today": "2026-11-01", "coverage": "NVDA, AMD", "question": "NVDA price?"}
).to_messages()
```

Templates are useful when prompts are shared, versioned in a prompt hub, or contain a
`MessagesPlaceholder` for a conversation history.

**In Sentinel:** prompts are plain module-level strings with `.format()` (`SYSTEM_PROMPT` in
`graphs/ask.py`, `PROMPT` in `rag/rerank.py`, `SYSTEM_PROMPT` in `rag/generate.py`). With one
system prompt per step, a string is the simplest thing that shows exactly what the model reads.
The conversation history is already a list of messages in the graph state, so no placeholder is
needed.

---

## 6. Tools and tool calling

**Tool calling** lets the model ask *your code* to do something. The model never runs anything:
it returns an `AIMessage` with `tool_calls` (a name and arguments), your code runs the
function, and the result goes back as a `ToolMessage`. Then the model is called again.

### Defining a tool

`@tool` turns a function into a `BaseTool`. The **name**, the **docstring** and the **type
hints** become the schema the model sees, so they are part of the prompt:

```python
from typing import Literal

from langchain_core.tools import tool


@tool(parse_docstring=True)
def get_financials(ticker: str, period: Literal["annual", "quarterly"] = "annual") -> str:
    """Reported results from SEC filings.

    Args:
        ticker: Stock ticker, for example "MU".
        period: "annual" (from 10-Ks) or "quarterly" (from 10-Qs).
    """
    return '{"revenue": 1}'


print(get_financials.tool_call_schema.model_json_schema())
# {'description': 'Reported results from SEC filings.', 'properties': {'ticker': {...},
#  'period': {'enum': ['annual', 'quarterly'], 'description': '"annual" (from 10-Ks) or ...'}}, ...}
```

`parse_docstring=True` turns the `Args:` lines into per-argument descriptions; `Literal` becomes
an `enum` the model must pick from. `async def` tools work the same way and run with `ainvoke`.

### Letting the model call tools

```python
model_with_tools = model.bind_tools([get_financials])  # "auto": the model decides
reply = await model_with_tools.ainvoke(messages)
for call in reply.tool_calls:  # [{"name": "get_financials", "args": {...}, "id": "call_1"}]
    ...
```

`tool_choice` changes the rule: `"auto"` (default), a tool's name (must call that one),
`"any"`/`"required"` (must call some tool), or `"none"` (may not call tools). The exact
spelling differs by provider: Anthropic takes `{"type": "none"}`.

**In Sentinel** (`tools.py`, `graphs/ask.py`):

- Five tools: `get_stock_quote`, `get_company_profile`, `get_financials`, `list_sec_filings`,
  `search_filings`. Their docstrings are written for the model: when to use the tool and what
  it returns.
- Tools **never raise**: `_run()` turns failures into `"Error: ..."` text, so the model reads
  what went wrong and says so, instead of the run crashing.
- `agent()` binds the tools on every round; on the last allowed round it binds them with
  `tool_choice="none"` (`no_tool_choice()` picks the provider's spelling), so the model must
  answer with what it has.
- LangGraph's `ToolNode` runs the requested tools (in parallel) and adds the `ToolMessage`s.

---

## 7. Structured output

When you need data, not prose, ask for an object:

```python
from pydantic import BaseModel, Field


class Grade(BaseModel):
    reason: str = Field(description="One sentence: why this grade.")
    grade: int = Field(ge=0, le=10, description="10 = answers it directly, 0 = unrelated.")


grader = model.with_structured_output(Grade)
result = await grader.ainvoke(prompt)  # a Grade instance, validated by Pydantic
```

Under the hood this uses the provider's JSON-schema or tool-calling mode, so the reply is
parsed and validated instead of read with a regular expression.

**In Sentinel:** not used yet. The reranker asks for "a single whole number" and parses it with
`parse_grade()` (a regex, with "no number grades 0" as the fallback), which shows the failure
mode structured output removes. It's the natural fit for the reranker and for the LLM judges
in the eval roadmap (`EVALS.md`), where a `reason` field also makes grades explainable.
Exercise 3.

---

## 8. Embeddings

`Embeddings` is the interface for text-to-vector models:

| Method | For |
| --- | --- |
| `embed_documents(texts)` / `aembed_documents` | many passages, one vector each, batched |
| `embed_query(text)` / `aembed_query` | one question |

Some providers embed documents and queries differently, which is why there are two methods.

```python
from langchain.embeddings import init_embeddings

embedder = init_embeddings("openai:text-embedding-3-small")  # an OpenAIEmbeddings
vectors = await embedder.aembed_documents(["passage one", "passage two"])  # 1,536 numbers each
```

**In Sentinel** (`rag/embed.py`): `get_embedder()` calls `init_embeddings` with the configured
model; `embed_chunks()` sends 64 chunks per request; `embed_question()` embeds the question.
`HashEmbeddings` is a custom `Embeddings` subclass for tests (deterministic, no network). Cosine
similarity, storage and search are our own code (steps 3 to 5 in `RAG.md`).

---

## 9. Callbacks: tracing and token counting

A **callback handler** gets told about every step of a run: a model started, a token arrived, a
model finished (with usage), a tool started or failed. Handlers go in `config["callbacks"]`
and, like the rest of the config, reach nested calls.

| Handler | Does | Sentinel |
| --- | --- | --- |
| Langfuse `CallbackHandler` | sends every step to Langfuse as a trace | `observability.new_trace_handler()` |
| `UsageMetadataCallbackHandler` | adds up `usage_metadata` from every model call | `run_config(usage=...)`, `total_usage()` |
| your own `BaseCallbackHandler` | anything: logging, metrics, cost alerts | not needed yet |

```python
from langchain_core.callbacks import UsageMetadataCallbackHandler

usage = UsageMetadataCallbackHandler()
await graph.ainvoke(graph_input, config={"callbacks": [usage]})
print(usage.usage_metadata)  # {"gpt-6-luna": {"input_tokens": ..., "output_tokens": ...}}
```

**In Sentinel:** the counter is how `/v1/ask` reports the tokens of *every* call in a request,
including the reranker's calls inside `search_filings`. Before that fix it read only the last
reply's `usage_metadata`, which covers a single call (PR #27). The counter keys on
`response_metadata["model_name"]`, which is why the fake model sets one.

---

## 10. Streaming

`astream()` yields **chunks** as the model produces them. `AIMessageChunk`s can be added
together (`chunk1 + chunk2`) to rebuild the full message.

```python
async for chunk in model.astream(messages):
    print(chunk.text, end="", flush=True)
```

A LangGraph graph streams in several **modes**: `"values"` (the whole state after each step),
`"updates"` (each node's change), `"messages"` (model tokens as they arrive, from any node),
and `"custom"`.

**In Sentinel:** `/v1/ask/stream` runs `graph.astream(..., stream_mode="messages")` and turns
what arrives into Server-Sent Events: token chunks from the `agent` node become `token` events,
`ToolMessage`s from the `tools` node become `tool` events. `EchoChatModel._stream()` calls
`run_manager.on_llm_new_token()` for each word, which is how LangGraph sees a fake model's
tokens in tests.

---

## 11. LangGraph in five minutes

LangChain gives you one model call; **LangGraph** runs many steps with **state**: loops,
branches, tool rounds, pauses for a human, and saving progress.

```python
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

builder = StateGraph(MessagesState)  # state: {"messages": [...]}, appended to, not replaced
builder.add_node("agent", agent)  # a function: (state, runtime) -> partial state update
builder.add_node("tools", ToolNode(TOOLS))  # runs the tool calls in the last AIMessage
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # tool calls? "tools" : END
builder.add_edge("tools", "agent")  # results go back to the model
graph = builder.compile()  # a Runnable: ainvoke, astream, ...
```

Key ideas:

- **State + reducers:** `MessagesState`'s `messages` uses the `add_messages` reducer, so a node
  returns `{"messages": [reply]}` and it's *appended*.
- **Nodes return partial updates** and never mutate state.
- **Runtime context:** per-run facts that aren't state (user, tier, effort) are passed as
  `context=` and read in a node as `runtime.context` (Sentinel's `RunContext`).
- **`recursion_limit`** caps the number of steps; Sentinel sets it in `run_config()` and also
  caps tool rounds itself.
- **Checkpointers** save state per thread, for memory and resuming (a later Sentinel phase).

The line-by-line walkthrough of Sentinel's graph is in [`HOW_ASK_WORKS.md`](HOW_ASK_WORKS.md).

---

## 12. Agents: `create_agent` and middleware

LangChain 1.x ships a ready-made agent, built on LangGraph:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware

agent = create_agent(
    model=get_chat_model(),  # a model object, or a "provider:model" string
    tools=TOOLS,
    system_prompt="You are Sentinel, a financial research assistant...",
    middleware=[ModelCallLimitMiddleware(run_limit=7, exit_behavior="end")],
)
result = await agent.ainvoke({"messages": [HumanMessage("NVDA price?")]})
```

It is the same loop as Sentinel's graph (model, tools, model, ..., answer). **Middleware** hooks
into that loop to change it without writing the graph yourself. A few of the built-in ones:

| Middleware | Does |
| --- | --- |
| `ModelCallLimitMiddleware` / `ToolCallLimitMiddleware` | caps model or tool calls per run or thread |
| `ModelRetryMiddleware` / `ToolRetryMiddleware` / `ModelFallbackMiddleware` | retries, or falls back to another model |
| `SummarizationMiddleware` | summarises old messages when the conversation gets long |
| `HumanInTheLoopMiddleware` | pauses before chosen tool calls for a person to approve |
| `PIIMiddleware` | detects and redacts personal data |
| `LLMToolSelectorMiddleware` | picks a relevant subset of many tools before the model sees them |
| `TodoListMiddleware`, `ContextEditingMiddleware`, ... | planning, trimming old tool results |

`create_agent` also takes `response_format=` (structured final answer), `context_schema=`,
`checkpointer=` and interrupts. (Sentinel passes its Postgres checkpointer to
`builder.compile(checkpointer=...)` the same way: `memory.py`.)

**In Sentinel:** the agent is a hand-written graph (`build_ask_graph()`), on purpose: the loop,
the tool-round cap and the `tool_choice="none"` last round are visible in about 40 lines, which
is the concept being learned. `create_agent` with a call-limit middleware is the production
shortcut for the same thing; exercise 4 builds it and compares the traces.

---

## 13. LangChain's RAG building blocks (and why we built our own)

LangChain has a ready-made piece for each RAG step. Sentinel built each step by hand to learn
what it does, so here is the map, if you want to swap one in later:

| Sentinel step | Our code | LangChain equivalent | Package |
| --- | --- | --- | --- |
| 1 Load | `rag/load.py` (BeautifulSoup, Item headings, page numbers) | document loaders (`UnstructuredHTMLLoader`, `BSHTMLLoader`, ...) returning `Document(page_content, metadata)` | `langchain-community` |
| 2 Split | `rag/split.py` (paragraphs, sentence overlap, context header) | `RecursiveCharacterTextSplitter`, token-based and markdown/HTML-header splitters | `langchain-text-splitters` |
| 3 Embed | `rag/embed.py` | `init_embeddings` (we use it) | `langchain` |
| 4 Store | `rag/store.py` + `schema.sql` | `PGVectorStore` (manages its own table), Chroma, Qdrant, ... | `langchain-postgres`, others |
| 5 Search | `rag/search.py` (vector + `tsvector`, RRF) | `vector_store.as_retriever()`; hybrid via an ensemble retriever (weighted RRF) | vector store packages; `langchain-classic` in 1.x |
| 6 Rerank | `rag/rerank.py` (model as judge) | contextual-compression retrievers with a cross-encoder or Cohere reranker | `langchain-classic`, `langchain-cohere` |
| 7 Generate | `rag/generate.py` | a prompt + model chain, or an agent with a retriever tool | `langchain-core`, `langchain` |

The shared data type is `Document`: `page_content` (text) plus `metadata` (source, page, ...).
Our `Chunk` and `Hit` dataclasses play that role, with typed fields instead of a metadata dict.

The trade-off, as in `RAG.md`: the library pieces are quicker to start with and hide the
details; our versions are a few hundred lines you can read, test and change (for example, the
keyword search ORs the question's words, and the store records which embedding model made each
vector).

---

## 14. Testing LangChain code

Real models are slow, cost money and give different answers each time, so tests use **fakes**
that implement the same interfaces.

| Fake | From | Use |
| --- | --- | --- |
| `GenericFakeChatModel(messages=iter([...]))` | `langchain_core.language_models.fake_chat_models` | returns the given `AIMessage`s in order |
| `FakeListChatModel(responses=[...])` | same | returns strings in order |
| `DeterministicFakeEmbedding(size=...)` | `langchain_core.embeddings` | same text, same vector (needs `numpy`, not installed here) |
| `EchoChatModel` | Sentinel, `models.py` | echoes the question; streams; usage; a no-op `bind_tools` |
| `ScriptedChatModel` | Sentinel, `tests/fakes.py` | scripted replies, including tool calls; records every call it got |
| `HashEmbeddings` | Sentinel, `rag/embed.py` | 1,536-number vectors from word hashes |
| `JudgeModel` | Sentinel, `tests/test_rag_rerank.py` | grades a passage by which phrase it contains |

Writing your own fake chat model means subclassing `BaseChatModel` and implementing
`_generate()` (and `_llm_type`); add `_stream()` for streaming. `EchoChatModel` is about 50 lines.

**How Sentinel's tests swap models:** `tests/conftest.py` sets every model to `fake:...`, so
`get_chat_model()` returns fakes everywhere; a test that needs specific replies replaces the
factory in one module, for example
`monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: ScriptedChatModel(replies=[...]))`.
That's another payoff of the "one model factory" rule.

---

## 15. Map: Sentinel file to LangChain pieces

| File | LangChain / LangGraph pieces |
| --- | --- |
| `models.py` | `init_chat_model`, `BaseChatModel`, model profiles, a custom chat model (`EchoChatModel`) |
| `observability.py` | `RunnableConfig`, Langfuse `CallbackHandler`, `UsageMetadataCallbackHandler` |
| `tools.py` | `@tool(parse_docstring=True)`, `BaseTool`, async tools |
| `graphs/state.py` | `MessagesState` (with the `add_messages` reducer) |
| `graphs/ask.py` | messages, `bind_tools`, `tool_choice`, `StateGraph`, `ToolNode`, `tools_condition`, `Runtime` |
| `api/routes.py` | `ainvoke` and `astream(stream_mode="messages")` on the graph, the usage counter |
| `rag/embed.py` | `init_embeddings`, `Embeddings` (and a custom one) |
| `rag/rerank.py`, `rag/generate.py` | `get_chat_model`, `ainvoke` with messages, `usage_metadata` |
| `tests/fakes.py`, `tests/conftest.py` | custom fake chat models, swapping the model factory |

---

## 16. Exercises

Each one is small and teaches one idea; do them on a branch.

1. **One call by hand.** In `uv run python`, get the fast model with `get_chat_model()` and
   `await model.ainvoke([...])` a question; print `.text`, `.usage_metadata` and
   `.response_metadata`. Then the same with `astream` and watch the chunks.
2. **A new tool.** Add `get_price_history(ticker, days)` to `tools.py` with a good docstring,
   return mocked data, add it to `TOOLS`, and ask the agent a question that needs it. Look at
   the tool schema the model received in the Langfuse trace.
3. **Structured output in the reranker.** Replace the number parsing in `rerank.py` with
   `model.with_structured_output(Grade)` (section 7), run `make rag-eval`, and compare the
   tie counts and hit@5.
4. **`create_agent`.** Build the agent with `create_agent` and `ModelCallLimitMiddleware`
   (section 12), call it with the same `run_config`, and compare its Langfuse trace with
   `build_ask_graph()`'s.
5. **An LCEL version of `rag answer`.** Write `ChatPromptTemplate | model | StrOutputParser`
   for step 7's prompt, feed it `format_passages(hits)`, and compare it with `generate()`:
   what got shorter, and what got harder to see?
6. **A callback.** Write a `BaseCallbackHandler` that logs each model call's name and token
   count (`on_llm_end`), add it to `run_config`, and watch a `search_filings` question.
