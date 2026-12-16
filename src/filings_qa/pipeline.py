"""End-to-end question answering: retrieve -> build cited prompt -> generate -> verify."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from filings_qa.config import HAIKU_55_PRICE
from filings_qa.generation.answer import (
    SYSTEM_PROMPT,
    SourceBlock,
    build_user_prompt,
    parse_citations,
)
from filings_qa.generation.faithfulness import FaithfulnessReport, check_faithfulness
from filings_qa.generation.llm import LLM
from filings_qa.retrieval import Retriever

SNIPPET_CHARS = 400


@dataclass(frozen=True)
class Citation:
    index: int
    chunk_id: int
    ticker: str
    form: str
    filing_date: str
    section: str
    snippet: str


@dataclass
class AnswerResult:
    question: str
    answer: str
    citations: list[Citation]
    invalid_citations: list[int]
    retrieved_ids: list[int]
    faithfulness: FaithfulnessReport
    input_tokens: int
    output_tokens: int
    usage_is_estimate: bool
    stop_reason: str
    cost_usd: float
    timings_ms: dict[str, float] = field(default_factory=dict)


def estimate_cost_usd(input_tokens: int, output_tokens: int, price: dict = HAIKU_55_PRICE) -> float:
    """Per-request cost at list price. Prompts above the long-context threshold pay higher rates."""
    long = input_tokens > price["long_threshold_tokens"]
    in_rate = price["long_input_per_mtok"] if long else price["input_per_mtok"]
    out_rate = price["long_output_per_mtok"] if long else price["output_per_mtok"]
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000


class QAPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, max_answer_tokens: int = 400) -> None:
        self.retriever = retriever
        self.llm = llm
        self.max_answer_tokens = max_answer_tokens

    def answer(
        self,
        question: str,
        mode: str = "hybrid",
        rerank: bool = True,
        candidate_k: int = 50,
        n_context: int = 5,
        tickers: Sequence[str] | None = None,
    ) -> AnswerResult:
        t0 = time.perf_counter()
        retrieval = self.retriever.retrieve(
            question,
            mode=mode,
            candidate_k=candidate_k,
            depth=max(n_context, 50),
            rerank=rerank,
            tickers=tickers,
        )
        ids = retrieval.chunk_ids[:n_context]
        sources = [
            SourceBlock(
                index=i,
                chunk_id=cid,
                label=self.retriever.by_id[cid].label,
                text=self.retriever.by_id[cid].text,
            )
            for i, cid in enumerate(ids, start=1)
        ]
        user = build_user_prompt(question, sources)
        t1 = time.perf_counter()
        resp = self.llm.complete(SYSTEM_PROMPT, user, max_tokens=self.max_answer_tokens)
        t2 = time.perf_counter()

        valid, invalid = parse_citations(resp.text, len(sources))
        by_index = {s.index: s for s in sources}
        citations = [
            Citation(
                index=i,
                chunk_id=by_index[i].chunk_id,
                ticker=self.retriever.by_id[by_index[i].chunk_id].ticker,
                form=self.retriever.by_id[by_index[i].chunk_id].form,
                filing_date=self.retriever.by_id[by_index[i].chunk_id].filing_date,
                section=self.retriever.by_id[by_index[i].chunk_id].section,
                snippet=by_index[i].text[:SNIPPET_CHARS],
            )
            for i in valid
        ]
        faith = check_faithfulness(resp.text, {s.index: s.text for s in sources})
        timings = dict(retrieval.timings_ms)
        timings["generate_ms"] = (t2 - t1) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return AnswerResult(
            question=question,
            answer=resp.text,
            citations=citations,
            invalid_citations=invalid,
            retrieved_ids=retrieval.chunk_ids,
            faithfulness=faith,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            usage_is_estimate=resp.usage_is_estimate,
            stop_reason=resp.stop_reason,
            cost_usd=estimate_cost_usd(resp.input_tokens, resp.output_tokens),
            timings_ms=timings,
        )
