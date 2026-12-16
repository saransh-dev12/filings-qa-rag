"""Command-line interface: ``filings-qa <command>``. Run ``filings-qa --help`` for details."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from filings_qa.config import ConfigError, Settings

CORPUS_SPEC = Path("configs/corpus.json")
MANIFEST = Path("configs/corpus_manifest.json")


def _settings(args: argparse.Namespace) -> Settings:
    overrides = {
        "embedder": getattr(args, "embedder", None),
        "reranker": getattr(args, "reranker", None),
        "llm": getattr(args, "llm", None),
        "chunk_words": getattr(args, "chunk_words", None),
        "chunk_overlap_words": getattr(args, "chunk_overlap", None),
        "dsn": getattr(args, "dsn", None),
        "chunk_set": getattr(args, "chunk_set", None),
    }
    return Settings.from_env(**overrides)


def cmd_migrate(args: argparse.Namespace) -> int:
    from filings_qa.factory import open_store

    store = open_store(_settings(args))
    store.migrate()
    print(json.dumps(store.counts()))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from filings_qa.ingest import CorpusSpec, ingest

    settings = _settings(args)
    spec = CorpusSpec.load(Path(args.spec))
    entries = ingest(settings, spec, Path(args.manifest))
    print(f"downloaded or cached {len(entries)} filings -> {args.manifest}")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    from filings_qa.ingest import load_manifest, process

    settings = _settings(args)
    out = process(settings, load_manifest(Path(args.manifest)))
    print(f"wrote {out}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from filings_qa.factory import build_embedder, open_store
    from filings_qa.ingest import index

    settings = _settings(args)
    store = open_store(settings)
    store.migrate()
    embedder = None if args.no_embed else build_embedder(settings)
    stats = index(
        settings,
        store,
        embedder,
        settings.chunk_words,
        settings.chunk_overlap_words,
        Path(args.documents),
    )
    print(json.dumps(stats))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    from filings_qa.factory import build_components

    settings = _settings(args)
    comp = build_components(settings)
    result = comp.pipeline.answer(
        args.question,
        mode=args.mode,
        rerank=args.rerank,
        n_context=args.n_context,
        tickers=args.ticker or None,
    )
    if args.json:
        payload = {
            "answer": result.answer,
            "citations": [c.__dict__ for c in result.citations],
            "invalid_citations": result.invalid_citations,
            "faithfulness": result.faithfulness.score,
            "timings_ms": result.timings_ms,
            "cost_usd": result.cost_usd,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(result.answer)
        for c in result.citations:
            print(f"[{c.index}] {c.ticker} {c.form} {c.filing_date} | {c.section}")
    return 0


def cmd_validate_eval(args: argparse.Namespace) -> int:
    from filings_qa.evaluation.dataset import load_questions, validate_against_documents

    questions = load_questions(Path(args.questions))
    report = validate_against_documents(questions, Path(args.documents))
    print(json.dumps(report.summary(), indent=2))
    for problem in report.problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    return 0 if report.ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("filings_qa.api:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="filings-qa", description=__doc__)
    parser.add_argument("--dsn", default=None, help="Postgres DSN (env FILINGS_QA_DSN)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_index_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--chunk-words", type=int, default=None)
        p.add_argument("--chunk-overlap", type=int, default=None)
        p.add_argument("--embedder", choices=["st", "hash"], default=None)

    sub.add_parser("migrate", help="create tables and the pgvector extension").set_defaults(
        func=cmd_migrate
    )

    p = sub.add_parser("ingest", help="download filings from SEC EDGAR (needs SEC_USER_AGENT)")
    p.add_argument("--spec", default=str(CORPUS_SPEC))
    p.add_argument("--manifest", default=str(MANIFEST))
    p.set_defaults(func=cmd_ingest)

    sub.add_parser("process", help="parse raw HTML into sections").set_defaults(
        func=lambda a: cmd_process(_with_manifest(a))
    )
    p = sub.add_parser("index", help="chunk, embed and store")
    add_index_opts(p)
    p.add_argument("--chunk-set", default=None, help="chunk set name (default w{words}o{overlap})")
    p.add_argument("--no-embed", action="store_true", help="store chunks only (BM25 only)")
    p.add_argument("--documents", default=str(Path("data/processed/documents.jsonl")))
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("query", help="answer one question with citations")
    add_index_opts(p)
    p.add_argument("question")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reranker", choices=["ce", "lexical", "none"], default=None)
    p.add_argument("--llm", choices=["mock", "anthropic"], default=None)
    p.add_argument("--n-context", type=int, default=5)
    p.add_argument("--ticker", action="append", default=[])
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("validate-eval", help="check every gold quote appears in its filing")
    p.add_argument("--questions", default="eval/questions.jsonl")
    p.add_argument("--documents", default="data/processed/documents.jsonl")
    p.set_defaults(func=cmd_validate_eval)

    p = sub.add_parser("serve", help="run the FastAPI service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    from filings_qa.evaluation.cli import register as register_eval

    register_eval(sub, add_index_opts)
    return parser


def _with_manifest(args: argparse.Namespace) -> argparse.Namespace:
    args.manifest = str(MANIFEST)
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
