# Continuous integration with GitHub Actions

This guide sets up the CI that checks every pull request in this repository, one small step at a
time. The finished file is [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

## What CI does here

On every pull request, and on every push to `main`, GitHub starts two fresh Linux machines and
runs two jobs on them at the same time:

| Job | What it checks | Typical time |
| --- | --- | --- |
| `lint, types, tests` | ruff lint, ruff format, mypy `--strict`, pytest (with a pgvector Postgres for the database tests) | ~45 s |
| `image builds, compose file valid` | `docker-compose.yml` is valid, the `Dockerfile` builds | ~35 s |

Both must be green before a pull request is merged (see the rules in [`CLAUDE.md`](../CLAUDE.md)).
No API keys are needed: the tests use the fake model.

```
git push ──> GitHub sees .github/workflows/ci.yml ──> starts 2 runners in parallel
                                                        ├─ job 1: uv sync → ruff → mypy → pytest
                                                        └─ job 2: init_env → compose config → docker build
             pull request page <── ✓ / ✗ status for each job
```

Words used below:

- **Workflow:** a YAML file in `.github/workflows/`. GitHub runs it when its trigger fires.
- **Job:** a group of steps that runs on one fresh machine (a *runner*). Jobs run in parallel.
- **Step:** either a shell command (`run:`) or a reusable *action* (`uses:`).
- **Action:** a published building block, such as `actions/checkout` (clones the repo).

---

## Step 1: make the checks pass locally

**Do:**

```bash
make check     # = uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

**Why:** CI runs exactly these commands. If they pass on your machine they will almost always pass
in CI, and a failure in CI can be reproduced locally with the same command.

**Check:** every command exits without errors.

## Step 2: create the workflow file

**Do:**

```bash
mkdir -p .github/workflows
touch .github/workflows/ci.yml
```

**Why:** GitHub only looks for workflows in `.github/workflows/`. Any `.yml` file there is a
workflow; the file name is up to you.

## Step 3: name it and choose when it runs

**Do:** start the file with:

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
```

**Why:**

- `pull_request` runs the checks on every pull request, against the code *as it would look after
  merging* into its base branch. This is the run that gates a merge.
- `push` to `main` re-checks `main` after each merge, so a broken `main` shows up immediately.
- Pushes to other branches don't trigger a run on their own; opening a pull request does. This
  avoids running everything twice.

## Step 4: limit what the workflow is allowed to do

**Do:** add:

```yaml
permissions:
  contents: read
```

**Why:** every run gets a temporary `GITHUB_TOKEN`. CI only needs to read the code, so we give
the token read-only access. A compromised dependency or action then can't push code or edit
pull requests.

## Step 5: cancel outdated runs

**Do:** add:

```yaml
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true
```

**Why:** if you push three commits to a pull request in a minute, only the latest result matters.
Runs with the same `group` (here, the same branch or pull request) cancel the older run. This
saves time and Actions minutes.

## Step 6: job 1, lint, types and tests

**Do:** add:

```yaml
jobs:
  check:
    name: lint, types, tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      # setup-uv publishes no floating major tag (v10); pin the exact release.
      - uses: astral-sh/setup-uv@v10.3.2
        with:
          enable-cache: true
      - run: uv sync --locked
      - run: uv run ruff check .
      - run: uv run ruff format --check .
      - run: uv run mypy
      - run: uv run pytest
```

**Why each line:**

| Line | Purpose |
| --- | --- |
| `check:` | The job's id, used inside the file. |
| `name: lint, types, tests` | The name shown on the pull request. Required status checks (Step 11) refer to this name, so don't rename it casually. |
| `runs-on: ubuntu-latest` | A fresh GitHub-hosted Linux machine, deleted after the job. |
| `actions/checkout@v7` | Clones this repository at the commit being tested. |
| `astral-sh/setup-uv@v10.3.2` | Installs uv. `enable-cache: true` caches downloaded packages between runs, keyed on `uv.lock`. |
| `uv sync --locked` | Installs Python 3.12 and the exact versions in `uv.lock`. `--locked` **fails** if `uv.lock` is out of date with `pyproject.toml`, which catches a forgotten `uv lock`. |
| `ruff check` / `ruff format --check` | Lint errors and unformatted files fail the job. CI only checks; it never changes code. |
| `mypy` | Strict type checking of `src/sentinel` (configured in `pyproject.toml`). |
| `pytest` | The test suite, on the fake model: no keys, no network. |

Every step runs in order; the first failing step stops the job and marks it red.

**A database for the database tests.** The job also declares a `services:` block: GitHub starts
a `pgvector/pgvector:pg17` container next to the runner, waits for its health check, and the job
reaches it on `localhost:5432`. The job's `env:` sets `SENTINEL_TEST_DATABASE_URL` to it, which
turns on the tests in `tests/test_rag_store.py` (without it they're skipped). See the workflow
file for the exact block.

## Step 7: job 2, the Docker image and compose file

**Do:** add a second job under `jobs:` (same indentation as `check:`):

```yaml
  docker:
    name: image builds, compose file valid
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: python3 scripts/init_env.py
      - run: docker compose config --quiet
      - run: docker build -t sentinel:ci .
```

**Why:**

- `scripts/init_env.py` creates a throwaway `.env` with generated secrets. `docker compose
  config` needs it, because the compose file reads values from `.env`. Nothing is published.
- `docker compose config --quiet` validates `docker-compose.yml` without starting anything.
- `docker build` proves the image still builds, for example after a dependency change.
- Docker is pre-installed on GitHub's Ubuntu runners, so no setup step is needed.

## Step 8: push it and open a pull request

**Do:**

```bash
git checkout -b chore/ci
git add .github/workflows/ci.yml
git commit -m "chore: add CI workflow"
git push -u origin chore/ci
gh pr create --fill          # or open the pull request on github.com
```

**Check:** the pull request page shows a "Checks" box with both jobs running.

## Step 9: watch the run

Any of these:

- **Pull request page:** the checks box at the bottom; click **Details** for the logs.
- **Actions tab** on the repository: every run, with each step's log.
- **Terminal:**

```bash
gh pr checks              # status of each job on the current branch's pull request
gh run watch              # follow a run live
gh run view --log-failed  # only the logs of the steps that failed
```

## Step 10: when a check fails

1. Open the failed job and find the first red step.
2. Run the same command locally (every step is a plain command: `uv run ruff format --check .`).
3. Fix it (`make fmt` fixes most lint and format failures), commit, push. CI runs again
   automatically, and the older run is cancelled (Step 5).

**A real example from this repository:** the pull request that added `docs/BUILD_FROM_SCRATCH.md`
failed `ruff format --check .`, even though no Python file changed. Ruff 0.17 also formats Python
code blocks inside Markdown files, and the guide's snippets had aligned inline comments. Running
`uv run ruff format docs/BUILD_FROM_SCRATCH.md` fixed it.

## Step 11: require green CI before merging (optional)

**Do:** on github.com, open **Settings → Rules → Rulesets → New branch ruleset**:

1. Name it `main`, set **Enforcement status** to *Active*.
2. **Target branches:** *Include default branch*.
3. Tick **Require a pull request before merging**.
4. Tick **Require status checks to pass**, then add `lint, types, tests` and
   `image builds, compose file valid` (the job `name:` values from Steps 6 and 7).
5. Tick **Block force pushes**, then **Create**.

**Why:** the merge button stays disabled until both jobs pass, so a broken change can't reach
`main` by accident.

**Note:** branch protection and rulesets on a *private* repository need a paid plan (GitHub Pro,
Team or Enterprise). On the Free plan with a private repository, the rule in `CLAUDE.md` ("green
before merge") is enforced by habit instead.

## Step 12: keep the actions up to date (optional)

**Do:** add `.github/dependabot.yml`:

```yaml
version: 2
updates:
  - package-ecosystem: github-actions
    directory: /
    schedule:
      interval: monthly
```

**Why:** Dependabot opens a pull request when `actions/checkout` or `astral-sh/setup-uv` releases
a new version. CI then runs on that pull request, so you see whether the upgrade is safe before
merging it.

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Unable to resolve action astral-sh/setup-uv@v10` | setup-uv has no floating `v10` tag | Pin the full version: `@v10.3.2` |
| `uv sync --locked` fails: the lockfile needs to be updated | `pyproject.toml` changed without updating `uv.lock` | Use `uv add` (it updates both), or run `uv lock` and commit `uv.lock` |
| `ruff format --check` fails but no `.py` file changed | Ruff formats Python code blocks in `.md` files too | `make fmt`, or `uv run ruff format <file>.md` |
| Passes locally, fails in CI | Different tool versions, or a file you didn't commit | Always run tools through `uv run` (locked versions); check `git status` |
| `docker compose config` fails | `.env.example` and `docker-compose.yml` disagree about a variable | Add the variable to `.env.example` (and `init_env.py` if it's a secret) |
| No run starts at all | Wrong folder or invalid YAML, or Actions disabled | Check the path `.github/workflows/`, the YAML indentation, and **Settings → Actions → General** |

## Cost

GitHub-hosted runners are free for public repositories. Private repositories get a monthly
allowance of minutes on every plan (see GitHub's billing documentation for the current amount).
Each job is billed rounded up to the next minute, so one CI run here uses about 2 minutes.

## Later phases

- **Real model calls in CI** (Phase 8 evaluations, a nightly smoke test) need API keys. Store them
  under **Settings → Secrets and variables → Actions**, read them as `${{ secrets.OPENAI_API_KEY }}`,
  and run those jobs on a schedule or by hand (`on: schedule` / `workflow_dispatch`), not on
  every pull request, to control cost.
- **Publishing the image** to a registry (for deployment) is a separate workflow that needs
  `packages: write` permission, added only to that workflow.
