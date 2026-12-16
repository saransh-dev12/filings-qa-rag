"""Gold-evidence dataset.

Each question in ``eval/questions.jsonl`` is a JSON object:

  id           unique slug
  question     the user question
  category     numeric | narrative | comparison | risk
  evidence     list of {"accession": ..., "quote": ...}; each quote is copied verbatim from the
               named filing's text (after whitespace/quote normalisation). A question is answered
               when the retrieved context contains its quotes.
  answer_keys  strings a correct answer must contain (figures, names). Each must occur inside
               some evidence quote, which validate_against_documents() checks.
  notes        free text for the labeller

Labels were written by reading the processed filing text and then checked mechanically by
``filings-qa validate-eval``. That check proves each quote exists in the ingested filing, not
that the question is a good one; see docs/LIMITATIONS.md.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filings_qa.text import normalize_for_match

CATEGORIES = {"numeric", "narrative", "comparison", "risk"}


@dataclass(frozen=True)
class Evidence:
    accession: str
    quote: str


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    category: str
    evidence: tuple[Evidence, ...]
    answer_keys: tuple[str, ...]
    notes: str = ""


@dataclass
class ValidationReport:
    n_questions: int = 0
    n_evidence: int = 0
    n_evidence_verified: int = 0
    n_keys: int = 0
    n_keys_verified: int = 0
    problems: list[str] = field(default_factory=list)
    categories: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> dict[str, Any]:
        return {
            "questions": self.n_questions,
            "evidence_quotes": self.n_evidence,
            "evidence_verified": self.n_evidence_verified,
            "answer_keys": self.n_keys,
            "answer_keys_verified": self.n_keys_verified,
            "categories": self.categories,
            "problems": len(self.problems),
        }


def load_questions(path: Path) -> list[EvalQuestion]:
    out: list[EvalQuestion] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        qid = raw["id"]
        if qid in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {qid!r}")
        seen.add(qid)
        if raw["category"] not in CATEGORIES:
            raise ValueError(f"{path}:{lineno}: unknown category {raw['category']!r}")
        out.append(
            EvalQuestion(
                id=qid,
                question=raw["question"],
                category=raw["category"],
                evidence=tuple(Evidence(e["accession"], e["quote"]) for e in raw["evidence"]),
                answer_keys=tuple(raw["answer_keys"]),
                notes=raw.get("notes", ""),
            )
        )
    return out


def load_documents(path: Path) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            doc = json.loads(line)
            docs[doc["accession"]] = doc
    return docs


def document_text(doc: dict[str, Any]) -> str:
    return "\n".join(s["text"] for s in doc["sections"])


def validate_against_documents(
    questions: list[EvalQuestion], documents_path: Path
) -> ValidationReport:
    docs = load_documents(documents_path)
    normalized = {acc: normalize_for_match(document_text(d)) for acc, d in docs.items()}
    report = ValidationReport(n_questions=len(questions))
    report.categories = dict(Counter(q.category for q in questions))
    for q in questions:
        if not q.evidence:
            report.problems.append(f"{q.id}: no evidence")
        if not q.answer_keys:
            report.problems.append(f"{q.id}: no answer_keys")
        quotes_joined = []
        for ev in q.evidence:
            report.n_evidence += 1
            if ev.accession not in docs:
                report.problems.append(f"{q.id}: accession {ev.accession} not ingested")
                continue
            quote_norm = normalize_for_match(ev.quote)
            quotes_joined.append(quote_norm)
            if quote_norm and quote_norm in normalized[ev.accession]:
                report.n_evidence_verified += 1
            else:
                report.problems.append(
                    f"{q.id}: quote not found in {ev.accession}: {ev.quote[:80]!r}"
                )
        for key in q.answer_keys:
            report.n_keys += 1
            key_norm = normalize_for_match(key).replace(",", "")
            if any(key_norm in qj.replace(",", "") for qj in quotes_joined):
                report.n_keys_verified += 1
            else:
                report.problems.append(f"{q.id}: answer key {key!r} not contained in its evidence")
    return report
