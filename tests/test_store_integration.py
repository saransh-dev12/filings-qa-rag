"""Needs a running Postgres with pgvector. Skipped unless FILINGS_QA_DSN is set."""

import os

import pytest

from filings_qa.chunking import Chunk

pytestmark = pytest.mark.integration


@pytest.fixture
def store():
    dsn = os.environ.get("FILINGS_QA_DSN")
    if not dsn:
        pytest.skip("FILINGS_QA_DSN not set")
    from filings_qa.store import Store, connect

    try:
        conn = connect(dsn)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"cannot connect to Postgres: {exc}")
    s = Store(conn)
    s.migrate()
    yield s
    conn.execute("DELETE FROM filings WHERE accession LIKE 'TEST-%'")
    conn.commit()
    conn.close()


def test_pgvector_dense_search_round_trip(store):
    from filings_qa.embeddings import HashingEmbedder
    from filings_qa.store import embedding_table_name

    emb = HashingEmbedder(dim=64)
    fid = store.upsert_filing(
        {
            "accession": "TEST-0001",
            "cik": 1,
            "ticker": "TST",
            "company": "Test Co",
            "form": "10-K",
            "filing_date": "2026-01-01",
            "report_date": "",
            "source_url": "https://example.invalid/x",
            "sha256": "0" * 64,
        }
    )
    texts = ["cloud revenue grew strongly", "visa payments volume and fees", "tariff risk in china"]
    chunks = [Chunk(ord=i, section="Part II Item 7", text=t) for i, t in enumerate(texts)]
    store.replace_chunks("test-set", fid, chunks)
    rows = [c for c in store.load_chunks("test-set") if c.accession == "TEST-0001"]
    table = embedding_table_name(emb.name, emb.dim)
    store.ensure_embedding_table(table, emb.dim)
    store.write_embeddings(table, [r.id for r in rows], emb.embed_documents([r.text for r in rows]))
    hits = store.dense_search("test-set", table, emb.embed_query("tariff risk china"), k=2)
    best = next(r for r in rows if r.id == hits[0][0])
    assert best.text == "tariff risk in china"
    assert hits[0][1] <= hits[1][1]
    filtered = store.dense_search(
        "test-set", table, emb.embed_query("cloud"), k=3, tickers=["NOPE"]
    )
    assert filtered == []
