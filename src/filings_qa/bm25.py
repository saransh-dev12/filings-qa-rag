"""Okapi BM25 implemented with numpy postings (no external search engine).

idf uses the Lucene-style ``log(1 + (N - df + 0.5) / (df + 0.5))`` which is always >= 0.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np


class BM25Index:
    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        lengths = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(lengths.mean()) if self.n_docs else 0.0
        norm = k1 * (1 - b + b * lengths / self.avgdl) if self.avgdl else np.ones(self.n_docs)
        self._norm = norm
        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for doc_idx, tokens in enumerate(docs):
            counts: dict[str, int] = defaultdict(int)
            for tok in tokens:
                counts[tok] += 1
            for tok, tf in counts.items():
                ids, tfs = postings[tok]
                ids.append(doc_idx)
                tfs.append(tf)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, (ids, tfs) in postings.items():
            df = len(ids)
            idf = float(np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)))
            self._postings[term] = (np.array(ids), np.array(tfs, dtype=np.float64), idf)

    def scores(self, query_terms: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float64)
        for term in set(query_terms):  # each distinct query term counts once
            entry = self._postings.get(term)
            if entry is None:
                continue
            ids, tfs, idf = entry
            out[ids] += idf * tfs * (self.k1 + 1) / (tfs + self._norm[ids])
        return out

    def search(self, query_terms: Sequence[str], k: int) -> list[tuple[int, float]]:
        scores = self.scores(query_terms)
        order = np.lexsort((np.arange(self.n_docs), -scores))  # score desc, index asc
        out: list[tuple[int, float]] = []
        for idx in order[:k]:
            if scores[idx] <= 0:
                break
            out.append((int(idx), float(scores[idx])))
        return out
