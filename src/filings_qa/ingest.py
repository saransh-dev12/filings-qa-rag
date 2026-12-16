"""Corpus pipeline: download (ingest), parse to sections (process), chunk+embed+store (index)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filings_qa.chunking import chunk_sections
from filings_qa.config import Settings
from filings_qa.edgar import EdgarClient, FilingRef
from filings_qa.embeddings import Embedder
from filings_qa.parse import Section, html_to_text, split_sections
from filings_qa.store import Store, embedding_table_name

log = logging.getLogger(__name__)
PROCESSED_NAME = "documents.jsonl"


@dataclass(frozen=True)
class CorpusSpec:
    forms: dict[str, int]
    companies: list[dict[str, Any]]

    @classmethod
    def load(cls, path: Path) -> CorpusSpec:
        raw = json.loads(path.read_text())
        return cls(forms=dict(raw["forms"]), companies=list(raw["companies"]))


def ingest(settings: Settings, spec: CorpusSpec, manifest_out: Path) -> list[dict[str, Any]]:
    user_agent = settings.require_sec_user_agent()
    entries: list[dict[str, Any]] = []
    with EdgarClient(user_agent, cache_dir=settings.data_dir / "edgar_cache") as client:
        for company in spec.companies:
            refs = client.list_filings(int(company["cik"]), spec.forms)
            log.info(
                "%s (CIK %s): %d filings selected", company["ticker"], company["cik"], len(refs)
            )
            for ref in refs:
                path, digest = client.download(ref, settings.raw_dir)
                entries.append(_manifest_entry(ref, path, digest, settings.raw_dir))
        log.info("SEC requests made in this run: %d", client.request_count)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps({"filings": entries}, indent=2) + "\n")
    return entries


def _manifest_entry(ref: FilingRef, path: Path, digest: str, raw_dir: Path) -> dict[str, Any]:
    return {
        "accession": ref.accession,
        "cik": ref.cik,
        "ticker": ref.ticker,
        "company": ref.company,
        "form": ref.form,
        "filing_date": ref.filing_date,
        "report_date": ref.report_date,
        "primary_document": ref.primary_document,
        "source_url": ref.source_url,
        "sha256": digest,
        "raw_path": str(path.relative_to(raw_dir)),
    }


def load_manifest(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text())["filings"]


def process(settings: Settings, manifest: list[dict[str, Any]]) -> Path:
    """Parse each downloaded filing into sections and write one JSON object per line."""
    out = settings.processed_dir / PROCESSED_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for entry in manifest:
            html = (settings.raw_dir / entry["raw_path"]).read_bytes()
            sections = split_sections(html_to_text(html))
            record = {
                "accession": entry["accession"],
                "cik": entry["cik"],
                "ticker": entry["ticker"],
                "company": entry["company"],
                "form": entry["form"],
                "filing_date": entry["filing_date"],
                "report_date": entry["report_date"],
                "source_url": entry["source_url"],
                "sha256": entry["sha256"],
                "sections": [
                    {"label": s.label, "title": s.title, "text": s.text} for s in sections
                ],
            }
            fh.write(json.dumps(record) + "\n")
            log.info("%s %s: %d sections", entry["ticker"], entry["form"], len(sections))
    return out


def iter_documents(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def index(
    settings: Settings,
    store: Store,
    embedder: Embedder | None,
    chunk_words: int,
    chunk_overlap: int,
    documents_path: Path,
    batch_size: int = 256,
) -> dict[str, int]:
    """Chunk every document into ``chunk_set``, then embed the chunks that lack vectors."""
    chunk_set = settings.chunk_set or f"w{chunk_words}o{chunk_overlap}"
    n_chunks = 0
    filing_ids: dict[str, int] = {}
    for doc in iter_documents(documents_path):
        filing_id = store.upsert_filing(
            {
                "accession": doc["accession"],
                "cik": int(doc["cik"]),
                "ticker": doc["ticker"],
                "company": doc["company"],
                "form": doc["form"],
                "filing_date": doc["filing_date"],
                "report_date": doc["report_date"] or "",
                "source_url": doc["source_url"],
                "sha256": doc["sha256"],
            }
        )
        filing_ids[doc["accession"]] = filing_id
        sections = [Section(s["label"], s["title"], s["text"]) for s in doc["sections"]]
        chunks = chunk_sections(sections, chunk_words, chunk_overlap)
        store.replace_chunks(chunk_set, filing_id, chunks)
        n_chunks += len(chunks)
        log.info("%s %s: %d chunks (%s)", doc["ticker"], doc["form"], len(chunks), chunk_set)

    embedded = 0
    if embedder is not None:
        table = embedding_table_name(embedder.name, embedder.dim)
        store.ensure_embedding_table(table, embedder.dim)
        missing = store.chunk_ids_missing_embeddings(chunk_set, table)
        texts = _chunk_texts(store, chunk_set, missing)
        for start in range(0, len(missing), batch_size):
            ids = missing[start : start + batch_size]
            vecs = embedder.embed_documents(texts[start : start + batch_size])
            embedded += store.write_embeddings(table, ids, vecs)
        log.info("embedded %d chunks with %s into %s", embedded, embedder.name, table)
    return {"chunks": n_chunks, "embedded": embedded, "filings": len(filing_ids)}


def _chunk_texts(store: Store, chunk_set: str, ids: list[int]) -> list[str]:
    if not ids:
        return []
    wanted = set(ids)
    by_id = {c.id: c.text for c in store.load_chunks(chunk_set) if c.id in wanted}
    return [by_id[i] for i in ids]
