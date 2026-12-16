"""Build the small CI fixture: one ingested filing and the questions whose evidence lies in it.

The fixture is real SEC text copied from the corpus, so CI exercises the same parser, chunker,
retriever and metrics as the full run, on a corpus small enough to run without downloads.
"""

from __future__ import annotations

import json
from pathlib import Path

from filings_qa.evaluation.dataset import load_documents, load_questions, validate_against_documents


def build_ci_fixture(documents: Path, questions: Path, out_dir: Path, accession: str) -> dict:
    docs = load_documents(documents)
    if accession not in docs:
        raise ValueError(f"accession {accession} is not in {documents}")
    qs = [q for q in load_questions(questions) if all(e.accession == accession for e in q.evidence)]
    if not qs:
        raise ValueError(f"no questions have all evidence in {accession}")
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_out = out_dir / "ci_documents.jsonl"
    q_out = out_dir / "ci_questions.jsonl"
    doc_out.write_text(json.dumps(docs[accession]) + "\n")
    raw_lines = [json.loads(line) for line in questions.read_text().splitlines() if line.strip()]
    keep = {q.id for q in qs}
    q_out.write_text("".join(json.dumps(r) + "\n" for r in raw_lines if r["id"] in keep))
    report = validate_against_documents(qs, doc_out)
    if not report.ok:
        raise ValueError(f"fixture failed validation: {report.problems[:3]}")
    return {
        "accession": accession,
        "documents": str(doc_out),
        "questions": str(q_out),
        "n_questions": len(qs),
        **report.summary(),
    }
