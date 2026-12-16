"""Run one evaluation configuration over the labelled questions and write a JSON result."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filings_qa import __version__
from filings_qa.config import Settings
from filings_qa.evaluation.dataset import EvalQuestion
from filings_qa.evaluation.metrics import (
    answer_key_hit,
    bootstrap_ci,
    mean,
    percentile,
    retrieval_metrics,
)
from filings_qa.text import normalize_for_match

SEED = 0


@dataclass(frozen=True)
class EvalConfig:
    name: str
    mode: str = "hybrid"
    rerank: bool = True
    chunk_words: int = 256
    chunk_overlap: int = 32
    embedder: str = "st"
    reranker: str = "ce"
    llm: str = "mock"
    candidate_k: int = 50
    n_context: int = 5
    seed: int = SEED
    chunk_set: str | None = None  # default: w{chunk_words}o{chunk_overlap}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_eval(
    settings: Settings,
    questions: list[EvalQuestion],
    cfg: EvalConfig,
    dataset_path: Path,
    out_path: Path,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    # Imported here so that `filings-qa --help` does not load models.
    from filings_qa.factory import build_components

    run_settings = Settings.from_env(
        dsn=settings.dsn,
        data_dir=settings.data_dir,
        embedder=cfg.embedder,
        embed_model=settings.embed_model,
        reranker=cfg.reranker,
        rerank_model=settings.rerank_model,
        llm=cfg.llm,
        llm_model=settings.llm_model,
        anthropic_api_key=settings.anthropic_api_key,
        chunk_words=cfg.chunk_words,
        chunk_overlap_words=cfg.chunk_overlap,
        chunk_set=cfg.chunk_set,
    )
    comp = build_components(run_settings)
    chunk_info = {c.id: (c.accession, normalize_for_match(c.text)) for c in comp.retriever.chunks}
    # Gold quotes that no chunk of their own filing contains, in this chunk set. Such quotes
    # cannot be retrieved by any method, so they bound recall and are reported explicitly.
    unreachable = 0
    for q in questions:
        for ev in q.evidence:
            quote = normalize_for_match(ev.quote)
            if not any(acc == ev.accession and quote in text for acc, text in chunk_info.values()):
                unreachable += 1
    # Warm-up query so model loading and first-call costs are excluded from latency numbers.
    comp.pipeline.answer(
        questions[0].question,
        mode=cfg.mode,
        rerank=cfg.rerank,
        candidate_k=cfg.candidate_k,
        n_context=cfg.n_context,
    )

    records: list[dict[str, Any]] = []
    for q in questions:
        evidence = [(e.accession, normalize_for_match(e.quote)) for e in q.evidence]
        result = comp.pipeline.answer(
            q.question,
            mode=cfg.mode,
            rerank=cfg.rerank,
            candidate_k=cfg.candidate_k,
            n_context=cfg.n_context,
        )
        metrics = retrieval_metrics(result.retrieved_ids, evidence, chunk_info)
        records.append(
            {
                "id": q.id,
                "category": q.category,
                "metrics": metrics,
                "answer_key_hit": answer_key_hit(result.answer, q.answer_keys),
                "faithfulness": result.faithfulness.score,
                "n_claims": result.faithfulness.n_claims,
                "invalid_citations": len(result.invalid_citations),
                "stop_reason": result.stop_reason,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "usage_is_estimate": result.usage_is_estimate,
                "cost_usd": result.cost_usd,
                "timings_ms": {k: round(v, 3) for k, v in result.timings_ms.items()},
                "top10_ids": result.retrieved_ids[:10],
                "answer": result.answer,
            }
        )

    aggregate = _aggregate(records)
    total_quotes = sum(len(q.evidence) for q in questions)
    aggregate["gold_quotes_total"] = total_quotes
    aggregate["gold_quotes_unreachable_in_chunk_set"] = unreachable
    payload: dict[str, Any] = {
        "name": cfg.name,
        "config": asdict(cfg),
        "command": argv if argv is not None else sys.argv,
        "dataset": {
            "path": str(dataset_path),
            "sha256": _sha256(dataset_path),
            "n_questions": len(questions),
        },
        "chunk_set": comp.chunk_set,
        "embedder": comp.embedder.name,
        "embedding_dim": comp.embedder.dim,
        "reranker": run_settings.reranker if cfg.rerank else "none",
        "llm": comp.pipeline.llm.name,
        "aggregate": aggregate,
        "per_question": records,
        "environment": {
            "filings_qa_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    agg: dict[str, Any] = {"n": len(records)}
    metric_keys = [k for k in records[0]["metrics"]] if records else []
    for key in metric_keys:
        vals = [r["metrics"][key] for r in records]
        agg[key] = mean(vals)
    for key in ("recall@5", "reciprocal_rank"):
        vals = [float(r["metrics"][key]) for r in records]
        ci = bootstrap_ci(vals, n_resamples=1000, seed=SEED)
        agg[f"{key}_ci95"] = list(ci) if ci else None
    agg["answer_key_hit"] = mean([1.0 if r["answer_key_hit"] else 0.0 for r in records])
    agg["faithfulness"] = mean([r["faithfulness"] for r in records])
    agg["claims_per_answer"] = mean([float(r["n_claims"]) for r in records])
    agg["invalid_citations_per_answer"] = mean([float(r["invalid_citations"]) for r in records])
    totals = [r["timings_ms"]["total_ms"] for r in records]
    agg["latency_ms_p50"] = percentile(totals, 50)
    agg["latency_ms_p95"] = percentile(totals, 95)
    agg["latency_ms_mean"] = mean(totals)
    agg["retrieve_ms_p50"] = percentile([r["timings_ms"]["retrieve_ms"] for r in records], 50)
    agg["rerank_ms_p50"] = percentile([r["timings_ms"]["rerank_ms"] for r in records], 50)
    agg["generate_ms_p50"] = percentile([r["timings_ms"]["generate_ms"] for r in records], 50)
    agg["input_tokens_mean"] = mean([float(r["input_tokens"]) for r in records])
    agg["output_tokens_mean"] = mean([float(r["output_tokens"]) for r in records])
    agg["cost_usd_per_query"] = mean([r["cost_usd"] for r in records])
    agg["cost_usd_per_1000_queries"] = (agg["cost_usd_per_query"] or 0.0) * 1000
    agg["cost_tokens_are_estimates"] = any(r["usage_is_estimate"] for r in records)
    return agg
