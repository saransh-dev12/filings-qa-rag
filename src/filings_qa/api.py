"""FastAPI service.

GET  /health   liveness plus the active LLM backend and chunk set
POST /query    answer a question with citations, faithfulness and cost estimate

Run locally with ``filings-qa serve`` or ``uvicorn filings_qa.api:app``. The pipeline is built
from environment variables at startup (see filings_qa.config). Tests inject a pipeline directly.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from filings_qa import __version__
from filings_qa.pipeline import QAPipeline

log = logging.getLogger("filings_qa.api")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = True
    n_context: int = Field(default=5, ge=1, le=10)
    tickers: list[str] = Field(default_factory=list, max_length=20)


class CitationOut(BaseModel):
    index: int
    chunk_id: int
    ticker: str
    form: str
    filing_date: str
    section: str
    snippet: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    invalid_citations: list[int]
    faithfulness: float | None
    stop_reason: str
    usage_is_estimate: bool
    input_tokens: int
    output_tokens: int
    cost_usd_estimate: float
    timings_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    version: str
    llm: str
    retriever_chunks: int


def create_app(pipeline_factory: Callable[[], QAPipeline] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if pipeline_factory is not None:
            app.state.pipeline = pipeline_factory()
        else:
            from filings_qa.config import Settings
            from filings_qa.factory import build_components

            app.state.pipeline = build_components(Settings.from_env()).pipeline
        log.info("pipeline ready: llm=%s", app.state.pipeline.llm.name)
        yield

    app = FastAPI(title="filings-qa-rag", version=__version__, lifespan=lifespan)

    def pipeline_of(request: Request) -> QAPipeline:
        pipeline = getattr(request.app.state, "pipeline", None)
        if pipeline is None:
            raise HTTPException(status_code=503, detail="pipeline not initialised")
        return pipeline

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        pipeline = pipeline_of(request)
        return HealthResponse(
            status="ok",
            version=__version__,
            llm=pipeline.llm.name,
            retriever_chunks=len(pipeline.retriever.chunks),
        )

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest, request: Request) -> QueryResponse:
        pipeline = pipeline_of(request)
        if body.mode in {"dense", "hybrid"} and pipeline.retriever.dense is None:
            raise HTTPException(status_code=400, detail=f"mode {body.mode!r} is not available")
        result = pipeline.answer(
            body.question,
            mode=body.mode,
            rerank=body.rerank,
            n_context=body.n_context,
            tickers=body.tickers or None,
        )
        return QueryResponse(
            question=result.question,
            answer=result.answer,
            citations=[CitationOut(**c.__dict__) for c in result.citations],
            invalid_citations=result.invalid_citations,
            faithfulness=result.faithfulness.score,
            stop_reason=result.stop_reason,
            usage_is_estimate=result.usage_is_estimate,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd_estimate=result.cost_usd,
            timings_ms={k: round(v, 2) for k, v in result.timings_ms.items()},
        )

    return app


app = create_app()
