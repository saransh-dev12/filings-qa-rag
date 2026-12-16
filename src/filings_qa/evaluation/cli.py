"""Evaluation subcommands: ``eval``, ``ablate``, ``report``, ``build-ci-fixture``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from filings_qa.config import Settings
from filings_qa.evaluation.dataset import load_questions

DEFAULT_QUESTIONS = Path("eval/questions.jsonl")
DEFAULT_RESULTS = Path("eval/results")


def _run_one(args: argparse.Namespace, argv: list[str] | None = None) -> dict:
    from filings_qa.evaluation.runner import EvalConfig, run_eval

    settings = Settings.from_env(dsn=args.dsn)
    questions = load_questions(Path(args.questions))
    if args.limit:
        questions = questions[: args.limit]
    cfg = EvalConfig(
        name=args.name,
        mode=args.mode,
        rerank=args.rerank,
        chunk_words=args.chunk_words,
        chunk_overlap=args.chunk_overlap,
        embedder=args.embedder,
        reranker=args.reranker,
        llm=args.llm,
        candidate_k=args.candidate_k,
        n_context=args.n_context,
        chunk_set=getattr(args, "chunk_set", None),
    )
    out = Path(args.out) if args.out else DEFAULT_RESULTS / f"{args.name}.json"
    payload = run_eval(settings, questions, cfg, Path(args.questions), out, argv=argv)
    agg = payload["aggregate"]
    print(
        json.dumps(
            {
                k: agg.get(k)
                for k in (
                    "n",
                    "recall@1",
                    "recall@5",
                    "recall@10",
                    "reciprocal_rank",
                    "answer_key_hit",
                    "faithfulness",
                    "latency_ms_p50",
                    "latency_ms_p95",
                    "cost_usd_per_1000_queries",
                )
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    return payload


def cmd_eval(args: argparse.Namespace) -> int:
    _run_one(args, argv=["filings-qa", *sys.argv[1:]])
    return 0


def _equivalent_eval_argv(run: dict, questions: str) -> list[str]:
    """The exact `filings-qa eval` invocation that reproduces one ablation-plan entry."""
    rerank = "--rerank" if run.get("rerank", True) else "--no-rerank"
    return [
        "filings-qa",
        "eval",
        "--name",
        run["name"],
        "--questions",
        questions,
        "--mode",
        run.get("mode", "hybrid"),
        rerank,
        "--reranker",
        run.get("reranker", "ce"),
        "--llm",
        run.get("llm", "mock"),
        "--chunk-words",
        str(run.get("chunk_words", 256)),
        "--chunk-overlap",
        str(run.get("chunk_overlap", 32)),
        "--embedder",
        run.get("embedder", "st"),
        "--candidate-k",
        str(run.get("candidate_k", 50)),
        "--n-context",
        str(run.get("n_context", 5)),
    ]


def cmd_ablate(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan).read_text())
    for run in plan["runs"]:
        ns = argparse.Namespace(
            dsn=args.dsn,
            questions=args.questions,
            limit=None,
            out=None,
            name=run["name"],
            mode=run.get("mode", "hybrid"),
            rerank=run.get("rerank", True),
            chunk_words=run.get("chunk_words", 256),
            chunk_overlap=run.get("chunk_overlap", 32),
            embedder=run.get("embedder", "st"),
            reranker=run.get("reranker", "ce"),
            llm=run.get("llm", "mock"),
            candidate_k=run.get("candidate_k", 50),
            n_context=run.get("n_context", 5),
            chunk_set=None,
        )
        argv = _equivalent_eval_argv(run, args.questions)
        print(f"== {run['name']}")
        _run_one(ns, argv=argv)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from filings_qa.evaluation.report import render_results_markdown

    text = render_results_markdown(Path(args.results_dir), Path(args.plan))
    Path(args.out).write_text(text)
    print(f"wrote {args.out}")
    return 0


def cmd_build_ci_fixture(args: argparse.Namespace) -> int:
    from filings_qa.evaluation.fixture import build_ci_fixture

    summary = build_ci_fixture(
        documents=Path(args.documents),
        questions=Path(args.questions),
        out_dir=Path(args.out_dir),
        accession=args.accession,
    )
    print(json.dumps(summary, indent=2))
    return 0


def register(sub, add_index_opts: Callable[[argparse.ArgumentParser], None]) -> None:
    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
        p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
        p.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--reranker", choices=["ce", "lexical", "none"], default="ce")
        p.add_argument("--llm", choices=["mock", "anthropic"], default="mock")
        p.add_argument("--chunk-words", type=int, default=256)
        p.add_argument("--chunk-overlap", type=int, default=32)
        p.add_argument("--embedder", choices=["st", "hash"], default="st")
        p.add_argument("--candidate-k", type=int, default=50)
        p.add_argument("--n-context", type=int, default=5)
        p.add_argument(
            "--limit", type=int, default=None, help="evaluate only the first N questions"
        )
        p.add_argument(
            "--chunk-set", default=None, help="chunk set to evaluate (default w{words}o{overlap})"
        )

    p = sub.add_parser("eval", help="evaluate one configuration over the labelled questions")
    common(p)
    p.add_argument("--name", required=True)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("ablate", help="run every configuration in an ablation plan (JSON)")
    p.add_argument("--plan", required=True)
    p.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("report", help="render docs/RESULTS.md from saved eval results")
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    p.add_argument("--plan", default="configs/eval_plan.json")
    p.add_argument("--out", default="docs/RESULTS.md")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("build-ci-fixture", help="build the small CI fixture from ingested filings")
    p.add_argument("--documents", default="data/processed/documents.jsonl")
    p.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    p.add_argument("--out-dir", default="eval/fixtures")
    p.add_argument("--accession", required=True, help="filing used as the CI corpus")
    p.set_defaults(func=cmd_build_ci_fixture)
