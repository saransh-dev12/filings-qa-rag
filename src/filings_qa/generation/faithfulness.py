"""Deterministic faithfulness check for citation-grounded answers.

This is a *lexical proxy*, not an entailment model. For every answer sentence that makes a
claim:
  1. it must cite at least one valid source;
  2. at least ``MIN_COVERAGE`` of its content terms must appear in the cited sources;
  3. every number in the sentence must appear in the cited sources (after normalising
     '$383,285' -> '383285').
The threshold was fixed before any evaluation run and was not tuned on the eval set.
Known blind spots: a paraphrase can be marked unsupported (false negative) and a sentence can
pass by reusing right words and numbers in the wrong relation (false positive).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from filings_qa.generation.answer import ABSTAIN_TEXT, CITATION_RE
from filings_qa.text import content_terms, extract_numbers, split_sentences

MIN_COVERAGE = 0.6


@dataclass
class FaithfulnessReport:
    n_claims: int = 0
    n_supported: int = 0
    n_abstain: int = 0
    invalid_citations: list[int] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        """Fraction of claim sentences that are supported. None if the answer made no claims."""
        return self.n_supported / self.n_claims if self.n_claims else None


def check_faithfulness(answer: str, sources: Mapping[int, str]) -> FaithfulnessReport:
    report = FaithfulnessReport()
    for sentence in split_sentences(answer):
        body = CITATION_RE.sub("", sentence).strip()
        if body.rstrip(".") == ABSTAIN_TEXT.rstrip("."):
            report.n_abstain += 1
            continue
        report.n_claims += 1
        cited = [int(m) for m in CITATION_RE.findall(sentence)]
        valid = [c for c in cited if c in sources]
        for c in cited:
            if c not in sources and c not in report.invalid_citations:
                report.invalid_citations.append(c)
        if not valid:
            report.unsupported.append(body)
            continue
        cited_text = " ".join(sources[c] for c in valid)
        body_terms = content_terms(body)
        coverage = (
            len(body_terms & content_terms(cited_text)) / len(body_terms) if body_terms else 1.0
        )
        missing_numbers = extract_numbers(body) - extract_numbers(cited_text)
        if coverage >= MIN_COVERAGE and not missing_numbers:
            report.n_supported += 1
        else:
            report.unsupported.append(body)
    return report
