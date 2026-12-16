import pytest

from filings_qa.chunking import chunk_sections
from filings_qa.parse import Section


def _words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_chunks_respect_word_budget_and_overlap():
    sec = Section(label="Part II Item 7", title="MD&A", text=_words(100))
    chunks = chunk_sections([sec], max_words=30, overlap_words=5)
    assert all(c.n_words <= 30 for c in chunks)
    # consecutive chunks share the overlap words
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-5:] == second[:5]


def test_chunks_never_cross_section_boundaries():
    a = Section(label="Item 1", title="", text=_words(40, "a"))
    b = Section(label="Item 2", title="", text=_words(40, "b"))
    chunks = chunk_sections([a, b], max_words=25, overlap_words=0)
    for c in chunks:
        assert not ("a0" in c.text and "b0" in c.text)
    assert {c.section for c in chunks} == {"Item 1", "Item 2"}


def test_table_rows_are_kept_whole_when_they_fit():
    rows = "\n".join(f"Row {i} | {1000 + i} | {2000 + i}" for i in range(20))
    chunks = chunk_sections([Section("Item 8", "", rows)], max_words=12, overlap_words=0)
    for c in chunks:
        for line in c.text.split("\n"):
            assert line.count("|") == 2


def test_oversized_line_is_split_into_windows():
    chunks = chunk_sections([Section("Item 1", "", _words(90))], max_words=20, overlap_words=0)
    assert len(chunks) >= 5 and all(c.n_words <= 20 for c in chunks)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_sections([Section("x", "", "a b c")], max_words=10, overlap_words=10)
