# filings-qa-rag developer targets. `make help` lists them.
# Override tools with e.g. `make eval-ci PY=python CLI=filings-qa` (CI does this).

VENV ?= .venv
PY ?= $(VENV)/bin/python
CLI ?= $(VENV)/bin/filings-qa
CORPUS_ACCESSION_CI := 0000320193-26-000020
export FILINGS_QA_DSN ?= postgresql://filings:filings@localhost:55432/filings

.DEFAULT_GOAL := help
.PHONY: help setup setup-ml db-up db-down db-wait migrate ingest process index index-ablations \
        validate-eval eval-main eval-all report test lint fmt serve docker-build \
        ci-fixture eval-ci clean

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

setup: ## create .venv (Python 3.11) and install dev dependencies
	uv venv --python 3.11 $(VENV)
	uv pip install --python $(PY) -e ".[dev]"

setup-ml: ## also install sentence-transformers + torch (needed for the real embedder/reranker)
	uv pip install --python $(PY) -e ".[dev,ml]"

db-up: ## start Postgres+pgvector in docker compose and wait until healthy
	docker compose up -d db
	$(MAKE) db-wait

db-wait:
	@for i in $$(seq 1 60); do docker compose exec -T db pg_isready -U filings -d filings >/dev/null 2>&1 && exit 0; sleep 1; done; echo "database did not become ready"; exit 1

db-down: ## stop the database container (data volume is kept)
	docker compose down

migrate: ## create tables and the pgvector extension
	$(CLI) migrate

ingest: ## download the configured 10-K/10-Q filings from SEC EDGAR (requires SEC_USER_AGENT)
	@test -n "$$SEC_USER_AGENT" || { echo "set SEC_USER_AGENT='Your Name you@example.org'"; exit 1; }
	$(CLI) ingest

process: ## parse raw filings into sections -> data/processed/documents.jsonl
	$(CLI) process

index: migrate ## chunk (256 words, 32 overlap), embed with bge-small, store in pgvector
	$(CLI) index --chunk-words 256 --chunk-overlap 32 --embedder st

index-ablations: migrate ## also build the 128- and 512-word chunk sets used by the ablations
	$(CLI) index --chunk-words 128 --chunk-overlap 16 --embedder st
	$(CLI) index --chunk-words 512 --chunk-overlap 64 --embedder st

validate-eval: ## check every gold quote and answer key occurs in its filing
	$(CLI) validate-eval --questions eval/questions.jsonl --documents data/processed/documents.jsonl

eval-main: ## evaluate the main configuration (hybrid + cross-encoder reranker)
	$(CLI) eval --name retrieval-hybrid-ce --mode hybrid --rerank --reranker ce --chunk-words 256 --chunk-overlap 32

eval-all: ## run every configuration in configs/eval_plan.json (writes eval/results/)
	$(CLI) ablate --plan configs/eval_plan.json

report: ## regenerate docs/RESULTS.md from eval/results/*.json
	$(CLI) report --results-dir eval/results --plan configs/eval_plan.json --out docs/RESULTS.md

test: ## run pytest (integration tests run only when FILINGS_QA_DSN is reachable)
	$(PY) -m pytest

lint: ## ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

fmt: ## auto-format and auto-fix lint
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

serve: ## run the FastAPI service on :8000
	$(CLI) serve --port 8000

docker-build: ## build the API image
	docker build -t filings-qa-rag .

ci-fixture: ## rebuild the small committed CI fixture from the ingested corpus
	$(CLI) build-ci-fixture --accession $(CORPUS_ACCESSION_CI) --out-dir eval/fixtures

eval-ci: ## the CI eval: fixture corpus, hash embedder, lexical reranker, mock LLM, threshold gate
	$(CLI) migrate
	$(CLI) index --documents eval/fixtures/ci_documents.jsonl --chunk-set ci-fixture \
	    --chunk-words 256 --chunk-overlap 32 --embedder hash
	$(CLI) validate-eval --questions eval/fixtures/ci_questions.jsonl \
	    --documents eval/fixtures/ci_documents.jsonl
	mkdir -p build
	$(CLI) eval --questions eval/fixtures/ci_questions.jsonl --chunk-set ci-fixture \
	    --chunk-words 256 --chunk-overlap 32 --embedder hash --mode hybrid --rerank \
	    --reranker lexical --llm mock --name ci-hybrid --out build/ci-hybrid.json
	$(PY) scripts/check_thresholds.py build/ci-hybrid.json eval/ci_thresholds.json

clean: ## remove build outputs and caches (keeps data/ and eval/results/)
	rm -rf build .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
