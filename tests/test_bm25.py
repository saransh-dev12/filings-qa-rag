import math

from filings_qa.bm25 import BM25Index


def test_exact_term_match_ranks_first():
    docs = [
        ["apple", "iphone", "sales"],
        ["microsoft", "cloud", "revenue"],
        ["visa", "payments", "volume"],
    ]
    idx = BM25Index(docs)
    ranked = idx.search(["cloud", "revenue"], k=3)
    assert ranked[0][0] == 1
    assert [i for i, _ in ranked] == [1]  # other docs do not match and are not returned


def test_idf_matches_formula_for_a_single_term():
    docs = [["a", "x"], ["b", "x"], ["c"], ["d"]]
    idx = BM25Index(docs, k1=1.5, b=0.75)
    df, n = 2, 4
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf, dl, avgdl = 1, 2, (2 + 2 + 1 + 1) / 4
    expected = idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert math.isclose(idx.scores(["x"])[0], expected, rel_tol=1e-9)


def test_unknown_terms_score_zero_and_ties_break_by_index():
    docs = [["a"], ["a"], ["b"]]
    idx = BM25Index(docs)
    assert idx.search(["zzz"], k=5) == []
    assert [i for i, _ in idx.search(["a"], k=5)] == [0, 1]
