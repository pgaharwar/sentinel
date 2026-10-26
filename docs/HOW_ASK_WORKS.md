# How `/v1/ask` works

A walkthrough of one question, from the HTTP request to the answer, with the LangGraph and
LangChain parts unpacked. Read it next to the code; to watch it happen, set a breakpoint in
`agent()` (`src/sentinel/graphs/ask.py`) and run the **agent tests** configuration in PyCharm.

**The short version:** nothing in the app writes a plan. The graph is a fixed loop of two nodes.
At every turn the *model* decides what happens next: "call these tools" or "here is the
answer". LangGraph only follows that decision.

## 1. What gets created, and when

The abstractions are easier to follow once you know each object's lifetime.

```mermaid
flowchart TD
    subgraph P["Once per process (api/app.py)"]
        P1["create_app(): load_dotenv(), FastAPI(lifespan=...), middleware, router"]
        P2["lifespan(): get_settings() (cached), check_model_config() (models cached),<br/>build_ask_graph() stored in app.state.ask_graph"]
        P1 --> P2
    end
    subgraph R["Once per request (api/routes.py)"]
        R1["AskRequest parsed from the JSON body (Pydantic, 422 if invalid)"]
        R2["Depends(prepare_run) builds Run: RunContext, ModelSpec, run_config(...), graph_input"]
        R3["ask(): graph.ainvoke(graph_input, config=..., context=...)"]
        R1 --> R2 --> R3
    end
    subgraph S["Once per graph step (graphs/ask.py)"]
        S1["agent(state, runtime): cached model + bind_tools(TOOLS), returns an AIMessage"]
        S2["tools_condition(state): 'tools' or END"]
        S3["ToolNode(TOOLS): runs the tool calls in parallel, returns ToolMessages"]
    end
    P --> R --> S
```

| Object | Created | Why there |
| --- | --- | --- |
| `Settings` | once, by `get_settings()` (`@lru_cache`) | Configuration doesn't change while the process runs |
| Chat models | once per model spec, by `build_chat_model()` (`@lru_cache`) | Building a client is slow; the same object can serve every request |
| The compiled graph | once, in `lifespan()`, kept in `app.state.ask_graph` | It holds only structure (nodes and edges), no per-request data, so it's safe to share |
| `Run` (context, spec, config, input) | per request, by the `prepare_run` dependency | Validation runs before the route, so bad requests get a real 4xx, even on the streaming route |
| Messages | per graph step, returned by nodes | The state grows by one or more messages each step |

## 2. The call that starts the graph

```python
result = await request.app.state.ask_graph.ainvoke(
    run.graph_input, config=run.config, context=run.ctx
)
```

| Argument | What it is | Where it ends up |
| --- | --- | --- |
| `run.graph_input` | `{"messages": [HumanMessage(question)]}`: the starting **state** | Merged into the state by the `add_messages` reducer: `state["messages"] == [Human]` |
| `config=run.config` | A `RunnableConfig`: `recursion_limit=25`, `callbacks=[Langfuse handler]`, tags, metadata | Passed down to every node, model call and tool call automatically, which is why tracing works without handing the handler to the model |
| `context=run.ctx` | `RunContext(user_id, tier, reasoning_effort)` | Injected as `runtime.context` into every node that has a `runtime` parameter. Read-only for the run, never stored in state |

Three kinds of data travel separately: **state** changes from step to step, **context** is fixed
for the run, and **config** is plumbing (limits and tracing).

## 3. `build_ask_graph()`, line by line

```python
def build_ask_graph() -> CompiledStateGraph[AskState, RunContext, AskState, AskState]:
    builder = StateGraph(AskState, context_schema=RunContext)  # 1
    builder.add_node("agent", agent)  # 2
    builder.add_node("tools", ToolNode(TOOLS))  # 3
    builder.add_edge(START, "agent")  # 4
    builder.add_conditional_edges("agent", tools_condition)  # 5
    builder.add_edge("tools", "agent")  # 6
    return builder.compile(name="ask")  # 7
```

The graph these lines build (drawn by LangGraph itself with
`build_ask_graph().get_graph().draw_mermaid()`; dotted arrows are conditional):

```mermaid
graph TD;
    __start__([__start__]) --> agent(agent);
    agent -.-> __end__([__end__]);
    agent -.-> tools(tools);
    tools --> agent;
```

1. **`StateGraph(AskState, context_schema=RunContext)`** starts a *builder* (nothing runs yet).
   `AskState` is the shape of the state: a typed dict with one key, `messages`, inherited from
   `MessagesState`. That key comes with a **reducer**, `add_messages`, which says how a node's
   update is merged: append new messages (or replace one with the same id). `context_schema`
   declares the type of `runtime.context`.
2. **`add_node("agent", agent)`** registers our function as a node named `"agent"`. A node takes
   the current state (and, here, the runtime) and returns a *partial update*, for example
   `{"messages": [reply]}`. It never changes the state itself; LangGraph applies the update
   through the reducer.
3. **`add_node("tools", ToolNode(TOOLS))`** registers LangGraph's prebuilt node that executes tool
   calls. It reads the last message's `tool_calls`, runs each matching tool (async tools in
   parallel with `asyncio.gather`), and returns one `ToolMessage` per call, linked to it by
   `tool_call_id`. The name **must** be `"tools"`: `tools_condition` (line 5) returns that exact
   string.
4. **`add_edge(START, "agent")`**: every run begins at `agent`.
5. **`add_conditional_edges("agent", tools_condition)`**: after `agent`, call
   `tools_condition(state)` and go to the node whose name it returns. See section 4.
6. **`add_edge("tools", "agent")`**: after the tools run, *always* go back to `agent`. **This line
   is the loop.** There is no `while` anywhere in our code; the cycle `agent -> tools -> agent`
   lives in the graph, and LangGraph keeps stepping around it until `tools_condition` returns
   `END`.
7. **`compile(name="ask")`** checks the graph (every edge points at a real node, everything is
   reachable) and builds the runnable object: one *channel* per state key (with its reducer),
   plus the step-by-step executor. The result has `invoke`, `ainvoke` and `astream`, like any
   LangChain runnable. `name="ask"` is what traces show.

## 4. How `tools_condition` decides to END

There is nothing implicit in it; this is LangGraph's whole function, minus input handling:

```python
def tools_condition(state, messages_key="messages") -> Literal["tools", "__end__"]:
    ai_message = state[messages_key][-1]
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "__end__"  # this string is the END constant
```

- It looks only at the **last message**, which is always the reply `agent` just added.
- The model asked for tools, so the route is `"tools"`. The model answered in plain text, so the route
  is `"__end__"`, and the run stops and returns the final state.
- The return type `Literal["tools", "__end__"]` is how LangGraph knows the two possible targets
  when it draws the graph (the two dotted arrows). At runtime it just uses the returned string.
- Writing our own condition would be as simple: any function `state -> node name`. For example
  routing to a `compliance` node instead of `END` is how Phase 6 will add checks.

## 5. A real run, step by step

The question "NVDA price and last revenue?", run with a scripted model and recorded data:

```mermaid
sequenceDiagram
    participant G as LangGraph
    participant A as agent node
    participant M as Model
    participant T as tools node
    G->>A: step 1, state = [Human]
    A->>M: system prompt + 1 message + 4 tool schemas
    M-->>A: AIMessage(tool_calls: get_stock_quote(NVDA), get_financials(NVDA, 1))
    Note over G: state = [Human, AI], tools_condition -> "tools"
    G->>T: step 2
    T->>T: run both tools in parallel
    Note over G: state = [Human, AI, Tool, Tool], fixed edge -> "agent"
    G->>A: step 3
    A->>M: system prompt + 4 messages + 4 tool schemas
    M-->>A: AIMessage("NVIDIA trades at $190.50 ... revenue was $130.50B ...")
    Note over G: state = 5 messages, tools_condition -> END
    G-->>G: ainvoke returns the final state
```

`ask()` then reads the result: the answer is the last message, `tools_used` comes from the
`ToolMessage`s, and token usage comes from the last reply.

## 6. Why `tool_rounds()` exists, if the loop is in the graph

Because the loop *is* real (line 6), and nothing in the graph stops it except the model choosing
to answer. A model that keeps asking for tools (a failing data source it retries, a question it
can't settle) would go around forever, spending money on every turn.

`tool_rounds()` doesn't keep or update a counter. Each time `agent` runs, it **recounts from the
history**: the number of model replies with tool calls since the user's latest question. That
needs no extra state, and it can't drift out of sync.

```python
rounds = tool_rounds(state["messages"])  # 0 on the first turn, 1 after one round, ...
if rounds < settings.max_tool_rounds:
    model_with_tools = model.bind_tools(TOOLS)  # may call tools
else:
    model_with_tools = model.bind_tools(TOOLS, tool_choice="none")  # must answer now
```

There are two safety nets, and they behave very differently. An experiment with a model that
asks for a tool on every turn shows how:

| | What happens | Result |
| --- | --- | --- |
| **Round cap** (`SENTINEL_MAX_TOOL_ROUNDS=2`) | agent, tools, agent, tools, agent (rounds = 2, `tool_choice="none"`), END | 5 steps, and the user gets an answer that says what's missing |
| **Only `recursion_limit`** (6) | agent, tools, agent, tools, agent, tools... | `GraphRecursionError`, so the request fails with a 502 and no answer |

`recursion_limit` counts graph steps; each tool round is two steps (`agent`, `tools`) plus one
for the final answer. That's why settings require
`recursion_limit >= 2 * max_tool_rounds + 1`: the graceful cap must trigger before the hard one.

The tools stay bound on the last round (with `tool_choice="none"`) because providers reject a
conversation that contains tool calls when no tools are defined.

## 7. How the model chooses tools

On each `agent` step one API request goes to the model. `bind_tools(TOOLS)` converts every
`@tool` function into a JSON schema: its name, its docstring, and its argument types
(`Literal["annual", "quarterly"]` becomes an enum). These are sent with the request (abridged):

```text
POST /v1/responses   (OpenAI Responses API, reasoning effort "low")
input:  [system: "You are Sentinel ... Use the tools for every figure ..."]
        [user:   "NVDA price and last revenue?"]
tools:  [{name: "get_stock_quote", description: "Latest stock price ...", parameters: {ticker}},
         {name: "get_financials",  description: "Reported financial results ...",
                                   parameters: {ticker, period: [annual, quarterly], periods}},
         ... 2 more]
```

The model replies with function calls instead of text, and LangChain parses them into
`AIMessage.tool_calls`. That reply is the whole "plan", one step deep; after seeing the results,
the model decides again. This step-by-step pattern is often called **ReAct** (reason, act,
observe). The alternative, **plan-and-execute** (a planner writes all the steps first), arrives
with the supervisor in Phase 5.

What we control, which is where to steer behaviour:

| Lever | Where | Effect |
| --- | --- | --- |
| Tool docstrings and argument types | `tools.py` | The only description of a tool the model ever sees |
| System prompt rules | `SYSTEM_PROMPT` in `graphs/ask.py` | "Use tools for every figure", "call several at once", "cite the period" |
| Model and reasoning effort | `get_chat_model(tier, reasoning_effort)` | More effort: better tool choices, more cost and latency |
| Round cap | `tool_rounds()`, `SENTINEL_MAX_TOOL_ROUNDS` | Forces an answer after N rounds |
| Graph shape | `build_ask_graph()` | The fixed loop; only the model's replies choose the path |

## 8. Code and the concept each piece shows

| Code | Concept |
| --- | --- |
| `lifespan()` → `app.state.ask_graph` | Build expensive, stateless things once at startup |
| `Annotated[Run, Depends(prepare_run)]` | FastAPI dependency injection; failures become 4xx before the route runs |
| `@lru_cache` on `get_settings` / `build_chat_model` | A process-wide singleton without a framework |
| `StateGraph(AskState)` + `add_messages` | State is a typed dict; each key's reducer says how updates merge |
| `agent()` returns `{"messages": [reply]}` | A node returns a partial update; it never mutates state |
| `runtime: Runtime[RunContext]` | LangGraph injects per-run context by parameter name |
| `add_conditional_edges("agent", tools_condition)` | A transition chosen at runtime by a function of the state |
| `add_edge("tools", "agent")` | A cycle: how an agent loop is expressed in a graph |
| `ToolNode(TOOLS)` | Executes tool calls, in parallel, matched by `tool_call_id` |
| `recursion_limit=25` | Hard cap on steps; `max_tool_rounds` is the graceful one |

## Try it yourself

- **Watch the steps:** in a Python shell, run
  `async for update in graph.astream(input, config, stream_mode="updates"): print(update)`. Each
  item is one step: `{node_name: the update it returned}`.
- **Draw the graph:** `build_ask_graph().get_graph().draw_mermaid()`.
- **Step through it:** in PyCharm, put a breakpoint on the `ainvoke` line in `agent()` and debug
  `tests/test_agent.py::test_agent_calls_tools_then_answers`. Inspect `state["messages"]`
  on each stop.
- **See it with a real model:** run `make smoke`, then open the printed trace link in Langfuse.
