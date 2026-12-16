from pathlib import Path

from filings_qa.evaluation.dataset import load_questions, validate_against_documents

FIXTURES = Path(__file__).resolve().parent.parent / "eval" / "fixtures"


def test_committed_ci_fixture_validates_against_its_own_documents():
    docs = FIXTURES / "ci_documents.jsonl"
    questions = load_questions(FIXTURES / "ci_questions.jsonl")
    assert len(questions) == 8  # all questions whose evidence lies in the Apple Q3 FY26 10-Q
    report = validate_against_documents(questions, docs)
    assert report.ok, report.problems[:3]
