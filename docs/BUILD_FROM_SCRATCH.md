# Build Sentinel Phase 1 from scratch

This guide rebuilds Phase 1 (the foundation) one small step at a time, in an order where every
step works on its own. Each step has the same shape:

- **Do:** the commands to run or the file to write
- **Why:** what the step is for
- **Check:** a command that must work before you move on

The full version of every file is linked at the Phase 1 commit
([`78497a9`](https://github.com/pgaharwar/sentinel/tree/78497a91fad8f9e98354e3c58fac584590b4ba1e)).
The snippets here show the lines that matter; type them in yourself, or copy the linked file and
read it line by line.

Every step and check was rehearsed from an empty folder against that commit (Docker steps 21 to 23
were checked by CI and by `docker compose config`).

**Contents**

| Part | Steps |
| --- | --- |
| A. Tools and project skeleton | 1 to 5 |
| B. Configuration and models | 6 to 8 |
| C. The graph | 9 to 10 |
| D. Tracing | 11 |
| E. The API | 12 to 16 |
| F. Command line and quality gate | 17 to 18 |
| G. Secrets, containers, live run | 19 to 23 |
| H. CI and docs | 24 to 25 |

---

## A. Tools and project skeleton

### Step 1: install the tools

**Do** (macOS):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv: Python versions, venvs, dependencies
# Docker Desktop: https://www.docker.com/products/docker-desktop/
```

**Why:** `uv` replaces pip, venv and pyenv with one fast tool and a lock file. Docker runs
Postgres and Langfuse without installing them on your Mac.

**Check:**

```bash
uv --version && docker --version && git --version
```

### Step 2: create the project

**Do:**

```bash
mkdir -p ~/Code/sentinel-rebuild && cd ~/Code/sentinel-rebuild
git init -b main
uv init --package --name sentinel --python 3.12
```

**Why:** `--package` gives the *src layout* (`src/sentinel/`), which makes tests import the
installed package rather than loose files. uv creates `pyproject.toml`, `README.md`,
`.python-version` and `src/sentinel/__init__.py`.

**Check:**

```bash
find . -path ./.git -prune -o -type f -print   # the four files above
```

### Step 3: ignore what must never be committed

**Do:** create [`.gitignore`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/.gitignore). The important lines:

```gitignore
.env
.env.*
!.env.example
.venv/
__pycache__/
```

**Why:** `.env` will hold your API keys. Ignoring it *before* it exists means it can never be
committed by accident.

**Check:** `git check-ignore .env` prints `.env`.

### Step 4: add dependencies

**Do:**

```bash
uv add "langgraph>=1.2,<1.3" "langchain>=1.4,<1.5" "langchain-core>=1.7,<2" \
       "langchain-openai>=1.7,<2" "langchain-anthropic>=1.7,<2" "langfuse>=5,<6" \
       "fastapi>=0.161,<1" "uvicorn[standard]>=0.38" "pydantic>=2.13,<3" \
       "pydantic-settings>=2.16,<3" "python-dotenv>=1.1" "psycopg[binary]>=3.2,<4"

uv add --dev "pytest>=9" "pytest-asyncio>=1.2" "httpx>=0.28" "ruff>=0.14" "mypy>=1.18"
```

**Why:** `uv add` writes each package into `pyproject.toml`, resolves exact versions into
`uv.lock`, and installs them into `.venv`. The upper bounds (`<1.3`) stop a future major
release from silently changing behaviour; `uv.lock` pins the exact versions for everyone.

| Package | Used for |
| --- | --- |
| `langgraph` | The agent graph: nodes, edges, state, checkpoints |
| `langchain`, `langchain-core` | `init_chat_model`, messages, the chat model interface |
| `langchain-openai`, `langchain-anthropic` | Provider integrations |
| `langfuse` | Tracing |
| `fastapi`, `uvicorn` | The HTTP API and the server that runs it |
| `pydantic`, `pydantic-settings`, `python-dotenv` | Validated settings from env vars and `.env` |
| `psycopg` | Postgres driver |
| dev: `pytest`, `pytest-asyncio`, `httpx` | Tests (including async and HTTP) |
| dev: `ruff`, `mypy` | Lint/format and type checking |

**Check:**

```bash
uv run python -c "import langgraph, langchain, fastapi, langfuse, psycopg; print('imports ok')"
```

### Step 5: configure the build and the tools

**Do:** edit `pyproject.toml`.

1. Change `description` to a real one. You can delete the `authors` block.
2. **Delete** these two lines (we add a real command in Step 17):

   ```toml
   [project.scripts]
   sentinel = "sentinel:main"
   ```

3. **Replace** the whole `[build-system]` block, which uv wrote as:

   ```toml
   [build-system]
   requires = ["uv_build>=0.11.32,<0.12.0"]
   build-backend = "uv_build"
   ```

   with the build and tool configuration below (paste it at the end of the file):

   ```toml
   [build-system]
   requires = ["hatchling>=1.27"]
   build-backend = "hatchling.build"

   [tool.hatch.build.targets.wheel]
   packages = ["src/sentinel"]

   [tool.pytest.ini_options]
   testpaths = ["tests"]
   asyncio_mode = "auto"
   asyncio_default_fixture_loop_scope = "function"
   addopts = "-ra"

   [tool.ruff]
   line-length = 100
   target-version = "py312"
   src = ["src", "tests"]

   [tool.ruff.lint]
   select = ["E", "F", "W", "I", "B", "UP", "SIM", "RUF", "ASYNC", "S"]
   ignore = ["S101"]

   [tool.ruff.lint.per-file-ignores]
   "tests/**" = ["S105", "S106"]
   "scripts/**" = ["S311"]

   [tool.mypy]
   python_version = "3.12"
   strict = true
   mypy_path = "src"
   packages = ["sentinel"]
   plugins = ["pydantic.mypy"]

   [[tool.mypy.overrides]]
   module = ["langfuse.*"]
   ignore_missing_imports = true
   ```

**Why:** hatchling is a widely used build backend (uv's own `uv_build` works too; we standardised
on hatchling). `asyncio_mode = "auto"` lets `async def` tests run without decorators.
`strict = true` makes mypy reject untyped code. Ruff's `S` rules catch security mistakes such as
hard-coded passwords.

**Check:**

```bash
uv sync && uv run ruff --version && uv run mypy --version
```

---

## B. Configuration and models

### Step 6: settings (`config.py`)

**Do:** replace `src/sentinel/__init__.py` with one line, `__version__ = "0.1.0"`, then write
[`src/sentinel/config.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/config.py). Key lines:

```python
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

class Tier(StrEnum):
    FAST = "fast"
    STRONG = "strong"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SENTINEL_", env_file=".env", extra="ignore")

    fast_model: str = "openai:gpt-6-luna"
    fast_reasoning_effort: ReasoningEffort | None = "low"
    strong_model: str = "openai:gpt-6.1-sol"
    strong_reasoning_effort: ReasoningEffort | None = "medium"
    recursion_limit: int = Field(default=25, ge=1, le=500)
    ...

@lru_cache
def get_settings() -> Settings:
    return Settings()
```

**Why:** every setting has a type and a default, and comes from an env var with the `SENTINEL_`
prefix (`fast_model` is read from `SENTINEL_FAST_MODEL`). A bad value fails at startup with a
clear message. `@lru_cache` makes settings load once per process.

**Check:**

```bash
uv run python -c "from sentinel.config import get_settings; s = get_settings(); print(s.fast_model, s.fast_reasoning_effort)"
# openai:gpt-6-luna low
```

### Step 7: the model factory (`models.py`)

**Do:** write [`src/sentinel/models.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/models.py). It has three parts.

1. **`build_chat_model(spec)`** turns config into a LangChain chat model:

   ```python
   kwargs = {"timeout": spec.timeout_s, "max_retries": spec.max_retries}
   if spec.reasoning_effort is not None:
       kwargs["reasoning_effort"] = spec.reasoning_effort
   model = init_chat_model(spec.model, **kwargs)        # "openai:gpt-6-luna" -> ChatOpenAI

   levels = supported_efforts(model)                     # from the model's LangChain profile
   if spec.reasoning_effort is not None and levels and spec.reasoning_effort not in levels:
       raise ModelConfigError(...)
   ```

2. **`get_chat_model(tier)`**, the one function graph nodes call. It reads the tier's model and
   effort from settings, so nodes never name a model.

3. **`EchoChatModel`**, a fake model for tests (see the box below).

> **What is `EchoChatModel`?** A stand-in LLM. It subclasses LangChain's `BaseChatModel`, so
> the rest of the code cannot tell it from a real model, but instead of calling an API it
> replies `[<label>] <your question>`. You select it with config, `SENTINEL_FAST_MODEL=fake:fast`,
> not with code changes. That gives us:
>
> - **Tests with no keys, no network and no cost**, so CI can run them on every pull request.
> - **Exact answers to assert on** (`"[fake:fast] hello"`), because real models never answer
>   the same way twice.
> - **Streaming that can be tested:** `_stream` yields one word at a time and calls
>   `on_llm_new_token`, which is how LangGraph sees tokens to stream.
> - **Fake token counts**, so the API's `usage` field is exercised too.
>
> This is a *test double*: the same idea as a mock, but implemented as a real component behind
> the same interface, so the graph, the API and streaming all run for real around it.

**Why:** one place decides which model runs, with what effort. Switching to Claude is
`SENTINEL_FAST_MODEL=anthropic:claude-haiku-5-5` and nothing else.

**Check:**

```bash
SENTINEL_FAST_MODEL=fake:fast uv run python -c "from sentinel.models import get_chat_model; print(get_chat_model().invoke('What does AMD sell?').text)"
# [fake:fast] What does AMD sell?

OPENAI_API_KEY=sk-test uv run python -c "
from sentinel.models import ModelSpec, build_chat_model
try:
    build_chat_model(ModelSpec('openai:gpt-6-luna', 'minimal', 60, 2))
except Exception as e:
    print(type(e).__name__, '->', e)"
# ModelConfigError -> openai:gpt-6-luna supports reasoning effort ['none', 'low', ...], got 'minimal'
```

The second check proves a bad effort level fails before any API call (the dummy key is never
used).

### Step 8: first tests

**Do:** write [`tests/conftest.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/tests/conftest.py), [`tests/test_config.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/tests/test_config.py) and [`tests/test_models.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/tests/test_models.py). The core of `conftest.py`:

```python
@pytest.fixture(autouse=True)          # runs around every test automatically
def fake_models(monkeypatch):
    monkeypatch.setenv("SENTINEL_FAST_MODEL", "fake:fast")
    monkeypatch.setenv("SENTINEL_STRONG_MODEL", "fake:strong")
    monkeypatch.setenv("SENTINEL_TRACING_ENABLED", "false")
    get_settings.cache_clear()         # settings are cached; re-read the new env
    build_chat_model.cache_clear()
    yield
```

**Why:** `monkeypatch.setenv` changes env vars for one test and undoes it afterwards. Clearing
the caches matters because `get_settings` and `build_chat_model` are memoised.

**Check:** `uv run pytest -q` shows `14 passed`.

---

## C. The graph

### Step 9: state, context and the first graph

**Do:** write [`graphs/__init__.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/graphs/__init__.py) (a docstring), [`graphs/state.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/graphs/state.py) and [`graphs/ask.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/graphs/ask.py).

```python
# state.py
class AskState(MessagesState):          # a "messages" list with an append reducer
    """Phase 1 state: just the conversation."""

@dataclass(frozen=True)
class RunContext:                       # fixed for one run, never stored in state
    user_id: str = "anonymous"
    tier: Tier = Tier.FAST
    reasoning_effort: ReasoningEffort | None = None

# ask.py
async def respond(state: AskState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context or RunContext()
    model = get_chat_model(ctx.tier, reasoning_effort=ctx.reasoning_effort)
    reply = await model.ainvoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [reply]}         # a partial update; the reducer appends it

def build_ask_graph():
    builder = StateGraph(AskState, context_schema=RunContext)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(name="ask")
```

**Why:** this is the smallest real graph: `START -> respond -> END`. *State* is what changes
and gets saved. *Context* is who is asking and which model settings to use. The system prompt is
added at call time, not stored in state, so it never piles up in the conversation.

**Check:**

```bash
SENTINEL_FAST_MODEL=fake:fast uv run python -c "
import asyncio
from langchain_core.messages import HumanMessage
from sentinel.graphs.ask import build_ask_graph
out = asyncio.run(build_ask_graph().ainvoke({'messages': [HumanMessage('What does NVIDIA sell?')]}))
print(out['messages'][-1].text)"
# [fake:fast] What does NVIDIA sell?
```

### Step 10: graph tests

**Do:** write [`tests/test_graph.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/tests/test_graph.py): the context picks the tier, no context
falls back to `fast`, and `stream_mode="messages"` yields more than one token.

**Check:** `uv run pytest -q` shows `18 passed`.

---

## D. Tracing

### Step 11: Langfuse and the run config (`observability.py`)

**Do:** write [`src/sentinel/observability.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/observability.py). The function every run uses:

```python
def run_config(settings, *, run_name, user_id, session_id=None, request_id=None, tags=None, handler=None):
    all_tags = ["sentinel", settings.env, *(tags or [])]
    config = {
        "run_name": run_name,
        "recursion_limit": settings.recursion_limit,   # LangGraph 1.x default is 10,007
        "tags": all_tags,
        "metadata": {"langfuse_user_id": user_id, "langfuse_tags": all_tags, ...},
    }
    if handler is not None:
        config["callbacks"] = [handler]                # a fresh Langfuse CallbackHandler per run
    return config
```

**Why:** one place sets the step cap and the trace metadata, so no run can forget them. Langfuse
reads `langfuse_user_id`, `langfuse_session_id` and `langfuse_tags` from the metadata and turns
them into trace attributes. Tracing is off unless the Langfuse keys are set, and errors while
sending traces are logged, never raised.

**Check:**

```bash
uv run python -c "
from sentinel.config import get_settings
from sentinel.observability import run_config
print(run_config(get_settings(), run_name='demo', user_id='pawan'))"
# {'run_name': 'demo', 'recursion_limit': 25, 'tags': ['sentinel', 'dev'], 'metadata': {...}}
```

---

## E. The API

### Step 12: database readiness (`db.py`)

**Do:** write [`src/sentinel/db.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/db.py): one async function that connects and runs `SELECT 1`.

**Why:** `/health/ready` uses it. Later phases add the checkpointer and vector store here.

**Check:** `uv run python -c "import sentinel.db; print('ok')"`

### Step 13: request and response models (`api/schemas.py`)

**Do:** write [`api/__init__.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/api/__init__.py) (a docstring) and [`api/schemas.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/api/schemas.py).

```python
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128)
    tier: Tier | None = None
    reasoning_effort: ReasoningEffort | None = None
```

**Why:** FastAPI validates every request against these models and answers `422` with details
when input is wrong, before your code runs. They also generate the OpenAPI docs at `/docs`.

**Check:** `uv run python -c "from sentinel.api.schemas import AskRequest; print(AskRequest(question='hello there'))"`

### Step 14: routes (`api/routes.py`)

**Do:** write [`src/sentinel/api/routes.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/api/routes.py): `/health`, `/health/ready`, `/v1/ask` and
`/v1/ask/stream`. The core of `/v1/ask`:

```python
ctx = _run_context(body, request, settings)              # user, tier, effort (403 if overrides are off)
handler = new_trace_handler(settings)
config = run_config(settings, run_name="ask", user_id=ctx.user_id, handler=handler, ...)
result = await request.app.state.ask_graph.ainvoke(
    {"messages": [HumanMessage(body.question)]}, config=config, context=ctx
)
```

The streaming route runs the same graph with `astream(..., stream_mode="messages")` and sends
each token as a Server-Sent Event: `event: token`, then `event: done` (or `event: error`).

**Why:** routes stay thin. They validate, build the context, call the graph and shape the
response. All the logic lives in the graph.

**Check:** `uv run python -c "from sentinel.api.routes import router; print([r.path for r in router.routes])"`

### Step 15: the app (`api/app.py`) and a first request

**Do:** write [`src/sentinel/api/app.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/api/app.py). The startup hook:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    for tier in Tier:
        get_chat_model(tier, settings=settings)    # a bad model or effort fails at startup
    app.state.ask_graph = build_ask_graph()        # build the graph once, reuse it per request
    yield
    flush_traces(settings)                         # send buffered traces on shutdown
```

It also adds a middleware that gives every request an `x-request-id`.

**Check**, in two terminals:

```bash
# terminal 1
SENTINEL_FAST_MODEL=fake:fast SENTINEL_STRONG_MODEL=fake:strong SENTINEL_TRACING_ENABLED=false \
  uv run uvicorn sentinel.api.app:app --reload

# terminal 2
curl -s localhost:8000/health
curl -s localhost:8000/v1/ask -H 'content-type: application/json' -d '{"question": "What does Applied Materials sell?"}'
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' -d '{"question": "stream this please"}'
```

Then open http://localhost:8000/docs.

### Step 16: API tests

**Do:** write [`tests/test_api.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/tests/test_api.py). It uses FastAPI's `TestClient`, which runs the app
in-process (no server), and `monkeypatch` to fake the database for the readiness checks.

**Check:** `uv run pytest -q` shows `28 passed`.

---

## F. Command line and quality gate

### Step 17: the `sentinel` command (`cli.py`)

**Do:** write [`src/sentinel/cli.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/src/sentinel/cli.py), then add this to `pyproject.toml` (above
`[dependency-groups]`) and run `uv sync`:

```toml
[project.scripts]
sentinel = "sentinel.cli:main"
```

**Why:** `sentinel config` shows the effective model setup; `sentinel smoke` makes one real call
through the graph and prints the answer, tokens, latency and trace link. You use it after changing
models, effort or keys.

**Check:**

```bash
SENTINEL_FAST_MODEL=fake:fast SENTINEL_STRONG_MODEL=fake:strong uv run sentinel config
SENTINEL_FAST_MODEL=fake:fast SENTINEL_STRONG_MODEL=fake:strong SENTINEL_TRACING_ENABLED=false \
  uv run sentinel smoke --question "What does Tesla sell?"
# answer:    [fake:fast] What does Tesla sell?
```

### Step 18: `Makefile` and `make check`

**Do:** write the [`Makefile`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/Makefile). Recipe lines must start with a
**tab**, not spaces.

**Why:** short, memorable commands for everything, the same ones CI runs.

**Check:**

```bash
make check     # ruff: "All checks passed!", mypy: "Success", pytest: "28 passed"
make           # lists every target
```

If ruff complains about formatting, run `make fmt` and check again.

---

## G. Secrets, containers, live run

### Step 19: `.env.example` and `init_env.py`

**Do:** write [`.env.example`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/.env.example) and
[`scripts/init_env.py`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/scripts/init_env.py). In the template, every secret is a placeholder:

```bash
SENTINEL_DB_PASSWORD={{generate:db_password:password}}
SENTINEL_DATABASE_URL=postgresql://sentinel:{{generate:db_password:password}}@localhost:5433/sentinel
LANGFUSE_PUBLIC_KEY={{generate:lf_public:pk}}
```

The script copies the template to `.env` and replaces each placeholder with a random value. The
same name always gets the same value, which is why the password matches in both lines above.

**Why:** the template is committed; real secrets never are. Nobody has to invent a dozen
passwords by hand.

**Check:**

```bash
make env
grep -cE '\{\{generate:\w+:\w+\}\}' .env   # 0: every placeholder was filled
git check-ignore .env                      # .env: not committable
```

### Step 20: the container image (`Dockerfile`)

**Do:** write [`Dockerfile`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/Dockerfile) and
[`.dockerignore`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/.dockerignore).

**Why:** two stages. The first installs dependencies with uv; copying `pyproject.toml` and
`uv.lock` *before* the source means code changes don't trigger a full reinstall. The second stage
copies only the virtual environment into a slim image and runs as a non-root user.
`.dockerignore` keeps `.env` and `.git` out of the image.

**Check:** `docker build -t sentinel:local .`

### Step 21: compose, part 1 (app and database)

**Do:** start `docker-compose.yml` with just your own services:

```yaml
name: sentinel

services:
  app:
    build: .
    env_file: .env
    environment:
      SENTINEL_DATABASE_URL: postgresql://sentinel:${SENTINEL_DB_PASSWORD}@db:5432/sentinel
    ports:
      - "8000:8000"
    depends_on:
      db:
        condition: service_healthy
    restart: unless-stopped

  db:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: sentinel
      POSTGRES_PASSWORD: ${SENTINEL_DB_PASSWORD:?run make env}
      POSTGRES_DB: sentinel
    ports:
      - "127.0.0.1:5433:5432"
    volumes:
      - sentinel_db:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U sentinel -d sentinel"]
      interval: 3s
      timeout: 3s
      retries: 10
    restart: unless-stopped

volumes:
  sentinel_db:
```

Set `SENTINEL_TRACING_ENABLED=false` in `.env` until Step 22 (there is no Langfuse yet).

**Why:** inside Docker the app reaches Postgres by service name (`db:5432`); from your Mac it is
`localhost:5433` (5433 avoids clashing with a local Postgres). `service_healthy` makes the app
wait until Postgres accepts connections.

**Check:**

```bash
docker compose up -d --build
curl -s localhost:8000/health/ready    # database "ok"; model_keys "ok" once a key is in .env
```

### Step 22: compose, part 2 (Langfuse)

**Do:** replace the file with the full
[`docker-compose.yml`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/docker-compose.yml). The Langfuse services
come from [Langfuse's official compose file](https://github.com/langfuse/langfuse/blob/main/docker-compose.yml), with its hard-coded passwords
replaced by `.env` variables and `LANGFUSE_INIT_*` settings that create the admin user, project
and API keys on first start. Set `SENTINEL_TRACING_ENABLED=true` again.

| Service | Role |
| --- | --- |
| `langfuse-web` | UI and trace API (port 3000) |
| `langfuse-worker` | Processes incoming traces in the background |
| `langfuse-postgres` | Langfuse's users, projects, keys, prompts |
| `clickhouse` | Fast analytics store for traces |
| `redis` | Queue between web and worker |
| `minio` | S3-compatible storage for raw events and media (port 9090) |

**Why:** inside Docker the app sends traces to `http://langfuse-web:3000`; your browser uses
`http://localhost:3000`.

**Check:**

```bash
docker compose config --quiet && echo valid
make up                                  # first start takes about 3 minutes
open http://localhost:3000               # log in with LF_ADMIN_EMAIL / LF_ADMIN_PASSWORD from .env
```

### Step 23: the first real model call

**Do:** put your key in `.env` (`OPENAI_API_KEY=...`), then:

```bash
docker compose up -d     # restart the app so it reads the new key
make config              # fast tier: openai:gpt-6-luna (low), missing keys: none
make smoke               # a real answer, token counts, and a Langfuse trace link
```

**Check:** open the trace link. You should see the run `smoke` with the `respond` node, the model
call, its tokens and its latency.

---

## H. CI and docs

### Step 24: continuous integration

**Do:** write [`.github/workflows/ci.yml`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/.github/workflows/ci.yml). It runs two jobs on
every pull request: ruff, mypy and pytest; and a compose validation plus a Docker build.

**Why:** nothing merges unless it lints, type-checks, passes tests and builds.

**Gotcha:** `astral-sh/setup-uv` publishes no floating major tag, so `@v10` fails with "unable to
find version". Pin the full version (`@v10.3.2`).

**Check:** push a branch, open a pull request, and see both jobs pass.

### Step 25: the docs

**Do:** write [`README.md`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/README.md) (how to run and configure it),
[`DESIGN.md`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/DESIGN.md) (architecture, rules, roadmap, decision log) and
[`CLAUDE.md`](https://github.com/pgaharwar/sentinel/blob/78497a91fad8f9e98354e3c58fac584590b4ba1e/CLAUDE.md) (rules for anyone, human or AI, changing the code).

**Why:** the code says *how*; these files say *what*, *why* and *how we work*. From here on,
every pull request updates them along with the code.

---

## Where each file came from

| File | Source |
| --- | --- |
| `pyproject.toml` | `uv init` and `uv add`, then the tool configuration in Step 5 |
| `src/sentinel/*.py`, `tests/*.py` | Written by hand following the official docs for pydantic-settings, LangChain `init_chat_model`, LangGraph (`StateGraph`, runtime context, streaming), FastAPI (lifespan, middleware, `StreamingResponse`, `TestClient`) and Langfuse (LangChain integration) |
| `scripts/init_env.py` | Written by hand (standard-library `secrets` and `uuid`) |
| `Dockerfile` | The two-stage pattern from uv's Docker integration guide |
| `docker-compose.yml` | `app` and `db` by hand; Langfuse services adapted from Langfuse's official compose file |
| `.github/workflows/ci.yml` | `actions/checkout` and `astral-sh/setup-uv` usage from their READMEs |

Starter templates exist too: `langgraph new` (from `langgraph-cli`) creates a project from
LangGraph's templates, and `copier` or `cookiecutter` can apply community templates such as
FastAPI's full-stack template.
