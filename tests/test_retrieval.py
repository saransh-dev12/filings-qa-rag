import pytest

from filings_qa.embeddings import HashingEmbedder
from filings_qa.rerank import LexicalReranker
from filings_qa.retrieval import NumpyDenseIndex, Retriever, reciprocal_rank_fusion
from filings_qa.store import StoredChunk
from filings_qa.text import tokenize


def _chunk(i, ticker, text):
    return StoredChunk(
        id=i,
        filing_id=1,
        accession=f"acc-{ticker}",
        ticker=ticker,
        form="10-K",
        filing_date="2026-01-01",
        section="Part II Item 7",
        text=text,
        ord=i,
    )


@pytest.fixture
def corpus():
    return [
        _chunk(1, "AAPL", "Total net sales were 478,834 million for fiscal 2026 across products."),
        _chunk(2, "MSFT", "Microsoft Cloud revenue increased 27% to $214.4 billion this year."),
        _chunk(3, "V", "Payments volume and cross-border volume drove network revenue."),
        _chunk(4, "AAPL", "Greater China net sales declined on currency and tariffs."),
    ]


@pytest.fixture
def retriever(corpus):
    emb = HashingEmbedder(dim=256)
    vecs = emb.embed_documents([c.text for c in corpus])
    dense = NumpyDenseIndex([c.id for c in corpus], vecs, [c.ticker for c in corpus])
    return Retriever(corpus, embedder=emb, dense=dense, reranker=LexicalReranker())


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert fused[:2] in ([1, 2], [2, 1])
    assert set(fused) == {1, 2, 3, 4}


def test_rrf_is_deterministic_on_ties():
    assert reciprocal_rank_fusion([[5], [6]]) == [5, 6]


def test_bm25_mode_finds_lexical_match(retriever):
    res = retriever.retrieve("Microsoft Cloud revenue", mode="bm25")
    assert res.chunk_ids[0] == 2


def test_dense_mode_returns_candidates(retriever):
    res = retriever.retrieve("Greater China net sales tariffs", mode="dense", candidate_k=4)
    assert res.chunk_ids[0] == 4


def test_hybrid_returns_union_without_duplicates(retriever):
    res = retriever.retrieve("net sales revenue", mode="hybrid", candidate_k=4)
    assert len(res.chunk_ids) == len(set(res.chunk_ids))
    assert set(res.chunk_ids) <= {1, 2, 3, 4}


def test_ticker_filter_restricts_results(retriever):
    res = retriever.retrieve("net sales", mode="hybrid", tickers=["AAPL"])
    assert res.chunk_ids and all(retriever.by_id[c].ticker == "AAPL" for c in res.chunk_ids)


def test_rerank_reorders_candidates(retriever):
    base = retriever.retrieve("tariffs currency China", mode="bm25", rerank=False)
    reranked = retriever.retrieve("tariffs currency China", mode="bm25", rerank=True)
    assert set(base.chunk_ids) == set(reranked.chunk_ids)
    assert reranked.chunk_ids[0] == 4
    assert "rerank_ms" in reranked.timings_ms


def test_dense_mode_requires_an_index(corpus):
    bare = Retriever(corpus)
    with pytest.raises(ValueError):
        bare.retrieve("anything", mode="dense")


def test_bm25_tokenisation_matches_text_module(corpus):
    assert tokenize(corpus[0].text)[:3] == ["total", "net", "sales"]
