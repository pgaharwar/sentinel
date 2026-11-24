.DEFAULT_GOAL := help
.PHONY: help setup env up down logs ps check lint fmt typecheck test smoke config rag-load rag-split rag-embed rag-similar rag-store rag-db rag-search rag-rerank rag-answer rag-eval rag-eval-answers rag-golden-parts rag-crosscheck rag-label rag-calibrate agent-eval psql research reports worker-logs prompts-push

help: ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup: ## Install dependencies (uv)
	uv sync

env: ## Create .env from .env.example with generated secrets
	python3 scripts/init_env.py

up: ## Build and start the stack (app, Postgres, Langfuse)
	docker compose up -d --build
	@echo "API: http://localhost:8000/docs   Langfuse: http://localhost:3000 (first start ~3 min)"

down: ## Stop the stack (data volumes are kept)
	docker compose down

logs: ## Follow the app logs
	docker compose logs -f app

ps: ## Show service status
	docker compose ps

check: lint typecheck test ## Everything CI runs

lint: ## Ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## mypy --strict
	uv run mypy

test: ## pytest (fake model, no keys needed)
	uv run pytest

smoke: ## One real model call through the graph, inside the running app container
	docker compose exec app sentinel smoke

config: ## Effective model and tracing configuration of the running app
	docker compose exec app sentinel config

psql: ## SQL prompt in the app database
	docker compose exec db psql -U sentinel sentinel

rag-load: ## RAG step 1 for a ticker, e.g. make rag-load T=NVDA FORM=10-Q SHOW=1A
	docker compose exec app sentinel rag load $(T) --form $(or $(FORM),10-K) $(if $(SHOW),--show $(SHOW))

rag-split: ## RAG step 2 on a loaded filing, e.g. make rag-split T=NVDA WORDS=300 OVERLAP=40 SHOW=5
	docker compose exec app sentinel rag split $(T) --form $(or $(FORM),10-K) \
		$(if $(WORDS),--words $(WORDS)) $(if $(OVERLAP),--overlap $(OVERLAP)) $(if $(SHOW),--show $(SHOW))

rag-embed: ## RAG step 3: embed the saved chunks, e.g. make rag-embed T=NVDA
	docker compose exec app sentinel rag embed $(T) --form $(or $(FORM),10-K)

rag-similar: ## Rank chunks against a question, e.g. make rag-similar T=NVDA Q="export controls"
	docker compose exec app sentinel rag similar $(T) "$(Q)" --form $(or $(FORM),10-K)

rag-store: ## RAG step 4: save embedded chunks in Postgres, e.g. make rag-store T=NVDA
	docker compose exec app sentinel rag store $(T) --form $(or $(FORM),10-K)

rag-db: ## What's stored in the chunks table
	docker compose exec app sentinel rag db

rag-search: ## RAG step 5: hybrid search, e.g. make rag-search Q="export controls" T=NVDA
	docker compose exec app sentinel rag search "$(Q)" $(if $(T),--ticker $(T)) $(if $(FORM),--form $(FORM))

rag-rerank: ## RAG step 6: search, then rerank with the model, e.g. make rag-rerank Q="H20 revenue" T=NVDA
	docker compose exec app sentinel rag rerank "$(Q)" $(if $(T),--ticker $(T)) $(if $(FORM),--form $(FORM))

rag-answer: ## RAG step 7: answer from the filings with citations, e.g. make rag-answer Q="How much H20 revenue?" T=NVDA
	docker compose exec app sentinel rag answer "$(Q)" $(if $(T),--ticker $(T)) $(if $(FORM),--form $(FORM))

rag-eval: ## RAG step 8: score search and rerank on a golden set, e.g. make rag-eval (or GOLDEN=nvda_10k)
	docker compose exec app sentinel rag eval $(or $(GOLDEN),nvda_10k)

rag-eval-answers: ## RAG step 8, part 2: answer the golden set and judge the answers (strong tier)
	docker compose exec app sentinel rag eval-answers $(or $(GOLDEN),nvda_10k)

# Runs on your machine, not in Docker: it edits the golden set in src/ for you to review.
rag-golden-parts: ## Draft missing question parts in a golden set (review the git diff after)
	uv run sentinel rag golden-parts $(or $(GOLDEN),nvda_10k)

# Runs on your machine: DeepEval is a dev dependency, not in the app image. Reads .data/evals/.
rag-crosscheck: ## Re-score the last `rag-eval-answers` run with a second judge (DeepEval)
	uv run sentinel rag crosscheck $(RUN)

# Runs on your machine: interactive, and writes the labels into src/ for you to review and commit.
rag-label: ## Label the claims of the last `rag-eval-answers` run by hand (interactive)
	uv run sentinel rag label $(RUN)

# Runs on your machine, where the labels are: the app image has the labels from its last build.
rag-calibrate: ## Measure the faithfulness judge against the hand labels (agreement, kappa)
	uv run sentinel rag calibrate $(or $(GOLDEN),nvda_10k)

reports: ## Your latest background reports (autonomous mode)
	curl -s localhost:8000/v1/reports -H "x-user-id: $${U:-anonymous}" | python3 -m json.tool

worker-logs: ## Follow the autonomous-mode worker
	docker compose logs -f worker

prompts-push: ## Upload the code's managed prompts to Langfuse as new production versions
	docker compose exec app sentinel prompts push

research: ## Research a question with a supervisor and parallel subagents: make research Q="..."
	docker compose exec app sentinel research $(Q)

agent-eval: ## Score the agent's tool choice, rounds and errors on its golden set
	docker compose exec app sentinel agent eval $(or $(GOLDEN),agent)
