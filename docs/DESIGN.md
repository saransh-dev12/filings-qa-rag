# High-level design

## Problem
Answer analyst-style questions about company filings with passages the user can verify.

## Pipeline
1. **Ingestion**: SEC EDGAR filings fetched politely (declared User-Agent, rate limited), parsed and cleaned.
2. **Chunking**: section-aware chunks with metadata (company, form, period, section).
3. **Indexing**: Postgres + pgvector for dense vectors; BM25 for lexical search.
4. **Retrieval**: hybrid (BM25 + dense) with a cross-encoder reranker.
5. **Generation**: pluggable LLM interface, citation-grounded answers; deterministic offline backend for tests and CI.
6. **Evaluation**: labelled question set in `eval/` (labels written by an automated annotator); recall@k, MRR, faithfulness, latency, cost per query; ablations (chunk size, reranker on/off).
7. **Serving**: FastAPI service, docker-compose for Postgres, Docker image, eval run in CI.

## Stack
Python 3.11, FastAPI, Postgres + pgvector, sentence-transformers, rank-bm25, Docker, pytest, ruff, GitHub Actions.
