from fastapi.testclient import TestClient

from filings_qa.api import create_app
from filings_qa.embeddings import HashingEmbedder
from filings_qa.generation.llm import MockLLM
from filings_qa.pipeline import QAPipeline
from filings_qa.retrieval import NumpyDenseIndex, Retriever
from filings_qa.store import StoredChunk


def _pipeline():
    chunks = [
        StoredChunk(
            1,
            1,
            "ACC-1",
            "AAPL",
            "10-K",
            "2026-11-03",
            "Part II Item 7",
            "Total net sales | 478,834 | 416,161",
            0,
        ),
        StoredChunk(
            2,
            1,
            "ACC-1",
            "AAPL",
            "10-K",
            "2026-11-03",
            "Part I Item 1A",
            "Competition is intense in all markets.",
            1,
        ),
    ]
    emb = HashingEmbedder(dim=128)
    dense = NumpyDenseIndex(
        [c.id for c in chunks],
        emb.embed_documents([c.text for c in chunks]),
        [c.ticker for c in chunks],
    )
    return QAPipeline(Retriever(chunks, embedder=emb, dense=dense), MockLLM())


def test_health_reports_backend_and_size():
    with TestClient(create_app(_pipeline)) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm"] == "mock-extractive"
    assert body["retriever_chunks"] == 2


def test_query_returns_cited_answer_and_metadata():
    with TestClient(create_app(_pipeline)) as client:
        resp = client.post(
            "/query",
            json={"question": "What were total net sales?", "mode": "bm25", "rerank": False},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert "478,834" in body["answer"]
    assert body["citations"][0]["ticker"] == "AAPL"
    assert body["citations"][0]["section"] == "Part II Item 7"
    assert body["faithfulness"] == 1.0
    assert body["usage_is_estimate"] is True
    assert set(body["timings_ms"]) >= {"retrieve_ms", "generate_ms", "total_ms"}


def test_query_validates_input():
    with TestClient(create_app(_pipeline)) as client:
        assert client.post("/query", json={"question": "hi"}).status_code == 422
        assert (
            client.post("/query", json={"question": "net sales?", "mode": "magic"}).status_code
            == 422
        )


def test_dense_mode_is_rejected_when_no_dense_index():
    from filings_qa.retrieval import Retriever as R

    base = _pipeline()
    no_dense = QAPipeline(R(base.retriever.chunks), MockLLM())
    with TestClient(create_app(lambda: no_dense)) as client:
        resp = client.post("/query", json={"question": "net sales?", "mode": "dense"})
    assert resp.status_code == 400
