"""Retrieval: BM25, dense, or hybrid (reciprocal-rank fusion), with an optional reranker.

Pipeline for ``rerank=True``: candidates = top ``candidate_k`` from the first stage; the
reranker re-scores those candidates against the query; the result is the reranked order.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from filings_qa.bm25 import BM25Index
from filings_qa.embeddings import Embedder
from filings_qa.rerank import Reranker
from filings_qa.store import Store, StoredChunk
from filings_qa.text import tokenize

RRF_K = 60  # standard reciprocal-rank-fusion constant (Cormack et al., 2009)
MODES = ("bm25", "dense", "hybrid")


class DenseIndex(Protocol):
    def search(
        self, query_vec: np.ndarray, k: int, tickers: Sequence[str] | None
    ) -> list[tuple[int, float]]: ...


class PgDenseIndex:
    """pgvector-backed dense index for one (chunk_set, embedder) pair."""

    def __init__(self, store: Store, chunk_set: str, table: str) -> None:
        self.store = store
        self.chunk_set = chunk_set
        self.table = table

    def search(
        self, query_vec: np.ndarray, k: int, tickers: Sequence[str] | None
    ) -> list[tuple[int, float]]:
        return self.store.dense_search(self.chunk_set, self.table, query_vec, k, tickers)


class NumpyDenseIndex:
    """In-memory exact cosine index. Used by unit tests; same contract as PgDenseIndex."""

    def __init__(self, chunk_ids: Sequence[int], vectors: np.ndarray, tickers: Sequence[str]):
        self.chunk_ids = list(chunk_ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.tickers = list(tickers)

    def search(
        self, query_vec: np.ndarray, k: int, tickers: Sequence[str] | None
    ) -> list[tuple[int, float]]:
        sims = self.vectors @ np.asarray(query_vec, dtype=np.float32)
        keep = np.array([tickers is None or t in tickers for t in self.tickers], dtype=bool)
        dist = np.where(keep, 1.0 - sims, np.inf)
        order = np.lexsort((np.arange(len(dist)), dist))
        return [(self.chunk_ids[i], float(dist[i])) for i in order[:k] if np.isfinite(dist[i])]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores, key=lambda i: (-scores[i], first_seen[i]))


@dataclass
class RetrievalResult:
    chunk_ids: list[int]
    timings_ms: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        chunks: Sequence[StoredChunk],
        embedder: Embedder | None = None,
        dense: DenseIndex | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.by_id = {c.id: c for c in self.chunks}
        self.embedder = embedder
        self.dense = dense
        self.reranker = reranker
        self._bm25 = BM25Index([tokenize(c.text) for c in self.chunks])

    def _bm25_ids(self, question: str, k: int, tickers: Sequence[str] | None) -> list[int]:
        # Over-fetch when filtering by ticker, then keep the first k that match.
        pool = k * 20 if tickers else k
        ranked = self._bm25.search(tokenize(question), pool)
        ids = [self.chunks[i].id for i, _ in ranked]
        if tickers:
            wanted = {t.upper() for t in tickers}
            ids = [cid for cid in ids if self.by_id[cid].ticker in wanted]
        return ids[:k]

    def retrieve(
        self,
        question: str,
        mode: str = "hybrid",
        candidate_k: int = 50,
        depth: int = 50,
        rerank: bool = False,
        tickers: Sequence[str] | None = None,
    ) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode in {"dense", "hybrid"} and (self.dense is None or self.embedder is None):
            raise ValueError(f"mode {mode!r} needs a dense index and an embedder")
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        lexical: list[int] = []
        dense: list[int] = []
        if mode in {"bm25", "hybrid"}:
            lexical = self._bm25_ids(question, candidate_k, tickers)
        if mode in {"dense", "hybrid"}:
            assert self.embedder is not None and self.dense is not None
            qvec = self.embedder.embed_query(question)
            dense = [cid for cid, _ in self.dense.search(qvec, candidate_k, tickers)]
        if mode == "bm25":
            fused = lexical
        elif mode == "dense":
            fused = dense
        else:
            fused = reciprocal_rank_fusion([lexical, dense])
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        if rerank and self.reranker is not None and fused:
            pool = fused[:candidate_k]
            scores = self.reranker.score(question, [self.by_id[c].text for c in pool])
            order = np.lexsort((np.arange(len(pool)), -np.asarray(scores)))
            ranked = [pool[i] for i in order][:depth]
        else:
            ranked = fused[:depth]
        timings["rerank_ms"] = (time.perf_counter() - t1) * 1000 if rerank else 0.0
        return RetrievalResult(chunk_ids=ranked, timings_ms=timings)
