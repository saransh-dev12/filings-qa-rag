import json

import pytest

from filings_qa.evaluation.dataset import load_questions, validate_against_documents
from filings_qa.evaluation.metrics import answer_key_hit, bootstrap_ci, retrieval_metrics
from filings_qa.text import normalize_for_match

DOC = {
    "accession": "ACC-1",
    "ticker": "AAPL",
    "sections": [{"label": "Item 7", "title": "", "text": "Total net sales | 478,834 | 416,161"}],
}


@pytest.fixture
def docs_path(tmp_path):
    p = tmp_path / "documents.jsonl"
    p.write_text(json.dumps(DOC) + "\n")
    return p


def _write_questions(tmp_path, rows):
    p = tmp_path / "q.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_valid_question_verifies(tmp_path, docs_path):
    q = _write_questions(
        tmp_path,
        [
            {
                "id": "ok",
                "question": "net sales?",
                "category": "numeric",
                "evidence": [{"accession": "ACC-1", "quote": "Total net sales | 478,834"}],
                "answer_keys": ["478,834"],
            }
        ],
    )
    report = validate_against_documents(load_questions(q), docs_path)
    assert report.ok and report.n_evidence_verified == 1 and report.n_keys_verified == 1


def test_quote_not_in_filing_is_a_problem(tmp_path, docs_path):
    q = _write_questions(
        tmp_path,
        [
            {
                "id": "bad",
                "question": "x?",
                "category": "numeric",
                "evidence": [{"accession": "ACC-1", "quote": "Net income | 1"}],
                "answer_keys": ["1"],
            }
        ],
    )
    report = validate_against_documents(load_questions(q), docs_path)
    assert not report.ok
    assert any("quote not found" in p for p in report.problems)


def test_answer_key_outside_evidence_is_a_problem(tmp_path, docs_path):
    q = _write_questions(
        tmp_path,
        [
            {
                "id": "key",
                "question": "x?",
                "category": "numeric",
                "evidence": [{"accession": "ACC-1", "quote": "Total net sales"}],
                "answer_keys": ["416,161"],
            }
        ],
    )
    report = validate_against_documents(load_questions(q), docs_path)
    assert any("answer key" in p for p in report.problems)


def test_duplicate_ids_and_bad_categories_are_rejected(tmp_path):
    row = {
        "id": "a",
        "question": "q?",
        "category": "numeric",
        "evidence": [{"accession": "x", "quote": "y"}],
        "answer_keys": ["y"],
    }
    dup = _write_questions(tmp_path, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(dup)
    bad = _write_questions(tmp_path, [dict(row, id="b", category="vibes")])
    with pytest.raises(ValueError, match="category"):
        load_questions(bad)


def test_retrieval_metrics_recall_and_reciprocal_rank():
    chunk_info = {
        1: ("ACC-1", normalize_for_match("unrelated text")),
        2: ("ACC-1", normalize_for_match("Total net sales | 478,834")),
        3: ("ACC-2", normalize_for_match("Total net sales | 478,834")),  # same quote, other filing
    }
    evidence = [("ACC-1", normalize_for_match("Total net sales | 478,834"))]
    m = retrieval_metrics([1, 3, 2], evidence, chunk_info)
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == 1.0
    assert m["reciprocal_rank"] == pytest.approx(1 / 3)
    assert m["first_relevant_rank"] == 3.0


def test_reciprocal_rank_is_zero_when_nothing_relevant():
    m = retrieval_metrics([1], [("ACC-9", "missing")], {1: ("ACC-1", "text")})
    assert m["reciprocal_rank"] == 0.0 and m["recall@10"] == 0.0


def test_answer_key_match_ignores_commas_and_case():
    assert answer_key_hit("Net sales were 478,834 million.", ["478,834"])
    assert not answer_key_hit("Net sales were 416,161 million.", ["478,834"])


def test_bootstrap_ci_is_deterministic_for_a_seed():
    vals = [0.0, 1.0, 1.0, 0.5, 0.25, 1.0]
    assert bootstrap_ci(vals, seed=0) == bootstrap_ci(vals, seed=0)
    lo, hi = bootstrap_ci(vals, seed=0)
    assert lo <= sum(vals) / len(vals) <= hi
