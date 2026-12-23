# filings-qa-rag

Cited question answering over SEC 10-K and 10-Q filings, with an evaluation harness that
measures retrieval, faithfulness, latency and cost against 106 labelled questions.

Every number in this README and in `docs/RESULTS.md` comes from a command recorded in
`eval/results/*.json`. Read `docs/LIMITATIONS.md` before quoting any figure. The generator
used for the numbers is an offline extractive mock. The Anthropic backend is implemented and
unit-tested but has **not** been run against the live API.

## What it does

1. Downloads 10-K and 10-Q filings from SEC EDGAR (`SEC_USER_AGENT` required; throttled; cached).
2. Parses inline-XBRL HTML into sections by Part and Item. Financial table rows are flattened
   so numbers stay attached to their labels.
3. Chunks by section (128, 256 or 512 words, with overlap), embeds with `bge-small-en-v1.5`,
   and stores vectors in Postgres with pgvector.
4. Retrieves by BM25, dense, or hybrid (reciprocal-rank fusion). An optional cross-encoder
   reranks the top candidates.
5. Generates a cited answer behind a pluggable LLM interface. The default `mock` backend is
   offline and deterministic. The `anthropic` backend calls the Messages API (`claude-haiku-5-5`)
   over httpx.
6. Checks each answer for faithfulness with a deterministic lexical check and reports cost per
   query from list prices.
7. Serves `POST /query` and `GET /health` through FastAPI, with a Dockerfile and a docker-compose
   stack (Postgres + pgvector + API).

## Quick start

Requirements: Python 3.11 (3.10+ works per `pyproject.toml`; 3.11 is what CI and the numbers use),
Docker (for the database), and `uv` (optional, for `make setup`).

```bash
make setup                       # .venv with dev dependencies (ruff, pytest)
make test                        # unit tests (66) — integration test skipped without a DB
make lint                        # ruff check + format check
make db-up                       # Postgres 16 + pgvector on host port 55432
make migrate

export SEC_USER_AGENT="Your Name you@example.org"   # required by the SEC; use your own details
make ingest process              # downloads 14 filings, parses them (needs network)
make setup-ml                    # sentence-transformers + torch (for the real embedder/reranker)
make index index-ablations       # three chunk sets, embedded with bge-small
make validate-eval               # every gold quote and answer key is in its filing
make eval-all                    # all configurations in configs/eval_plan.json
make report                      # regenerates docs/RESULTS.md from eval/results/
make serve                       # FastAPI on :8000
```

Query from the command line:

```bash
.venv/bin/filings-qa query "What were Apple's total net sales in fiscal 2026?" --mode hybrid --rerank --json
```

CI-equivalent check (no downloads, no API keys, no GPU):

```bash
make eval-ci PY=.venv/bin/python CLI=.venv/bin/filings-qa   # threshold gate on the committed fixture
```

## Results (summary)

Main comparison: 106 questions, 256-word chunks, seed 0. The full tables, confidence intervals and
per-category breakdown are in `docs/RESULTS.md`.

| configuration | recall@5 | MRR | p50 latency (ms) |
|---|---|---|---|
| BM25 | 0.580 | 0.405 | 0.8 |
| Dense (bge-small) | 0.425 | 0.283 | 12.5 |
| Hybrid (RRF) | 0.599 | 0.425 | 14.6 |
| Hybrid + cross-encoder rerank | 0.509 | 0.372 | 280.8 |

Hybrid retrieval without reranking was the best configuration on this set. The cross-encoder
rerank lowered recall@5 and added roughly 270 ms at the median. Chunk size made little difference
once reranking was on (recall@5 0.505–0.509 across 128, 256 and 512 words). Bootstrap 95%
intervals on recall@5 are about ±0.09 for each configuration, so differences of a few points are
within noise.

Faithfulness is 1.000 for every configuration. That is true by construction for the extractive
mock, which copies sentences from its sources, so it is not evidence about generation quality. The
answer-key hit rate (0.2–0.3) measures the extractive baseline. Measuring real answer quality needs
the Anthropic backend, which has not been run.

## Architecture

```
SEC EDGAR ──▶ ingest (throttled, cached, SHA-256 manifest)
           ──▶ parse (iXBRL → text, Part/Item sections, flattened tables)
           ──▶ chunk (section-aware, W words, O overlap)
           ──▶ embed (bge-small) ──▶ Postgres + pgvector (chunks, emb_<model>_<dim>)
                                        │
question ──▶ retrieve: BM25 | dense | hybrid(RRF) ──▶ [rerank: cross-encoder]
                                        │
           ──▶ prompt with <source> blocks ──▶ LLM (mock | anthropic)
           ──▶ citation parse + faithfulness check ──▶ answer + citations + cost
```

Code layout (`src/filings_qa/`):

| module | role |
|---|---|
| `edgar.py`, `ingest.py` | SEC client (User-Agent, rate limit, cache), download, process, index |
| `parse.py`, `chunking.py` | HTML → sections; section-aware chunking |
| `bm25.py`, `embeddings.py`, `rerank.py` | lexical, dense and reranker backends |
| `retrieval/core.py` | BM25 / dense / hybrid fusion, reranking, candidate pools |
| `store.py` | Postgres + pgvector schema, upserts, HNSW indexes, dense search |
| `generation/` | LLM interface (`mock`, `anthropic`), prompt, citations, faithfulness |
| `pipeline.py`, `factory.py` | end-to-end answer, component wiring, cost estimate |
| `evaluation/` | dataset validation, metrics, runner, ablation plan, report, CI fixture |
| `api.py`, `cli.py` | FastAPI service and `filings-qa` command-line interface |

## Evaluation

* `eval/questions.jsonl`: 106 questions (74 numeric, 11 narrative, 11 risk, 10 comparison). Each has
  verbatim evidence quotes from the ingested filings and answer keys. `make validate-eval` checks
  that every quote and key is present; the current set has 0 problems.
* Metrics are defined in `docs/METHODS.md`: recall@k, full-hit@k, MRR, answer-key hit, faithfulness
  (lexical proxy), latency, cost per query, and bootstrap confidence intervals (seed 0).
* Ablations: chunk size (128 / 256 / 512 words), reranker on / off, and cross-encoder versus a
  lexical reranker. Plan in `configs/eval_plan.json`.
* The labels are written by a single automated annotator from the filing text and checked
  mechanically for presence. They have not been double-labelled. See `eval/README.md`.

## Reproducibility

* Seeds: bootstrap resampling uses seed 0. Retrieval is deterministic given the cached models.
  Eval runs set `HF_HUB_OFFLINE=1`.
* Each run stores its command line, config, dataset SHA-256, per-question records and environment.
* Corpus: `configs/corpus.json` selects the filings. `configs/corpus_manifest.json` records each
  download's accession and SHA-256. The raw HTML is under `data/` and is git-ignored.

## Repository layout

```
configs/        corpus spec, ingested-filing manifest, ablation plan
eval/           labelled questions, CI fixture + thresholds, per-run results
docs/           RESULTS.md (generated), METHODS.md, LIMITATIONS.md
src/filings_qa/ package
tests/          unit tests; one Postgres integration test (needs FILINGS_QA_DSN)
scripts/        CI threshold gate
Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Status

| item | state |
|---|---|
| EDGAR ingestion, parsing, chunking | done; 14 filings from 5 companies |
| Postgres + pgvector index, docker-compose | done; compose DB verified; API image built and smoke-tested |
| BM25, dense, hybrid retrieval | done |
| Cross-encoder reranker | done (CPU); lowered recall on this set |
| Labelled eval set (≥100) | done; 106 questions labelled by an automated annotator, evidence verified present |
| Metrics, ablations | done; see `docs/RESULTS.md` |
| FastAPI service, Dockerfile | done |
| Citation-grounded generation, Anthropic backend | implemented and unit-tested; **live API not run** |
| Minimal web UI | not done |
| Model-size ablation | not done |

Not pushed. No remote is configured.

## Design
See [docs/DESIGN.md](docs/DESIGN.md) for the high-level design and [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md) for the plan.
