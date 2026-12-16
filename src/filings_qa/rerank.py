"""Second-stage rerankers that score (query, passage) pairs.

``CrossEncoderReranker`` uses a sentence-transformers cross-encoder (default
``cross-encoder/ms-marco-MiniLM-L-6-v2``). ``LexicalReranker`` is an offline, deterministic
IDF-weighted term-overlap scorer used in tests and CI.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from filings_qa.text import tokenize


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> np.ndarray: ...


class LexicalReranker:
    name = "lexical-idf-overlap"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        q_terms = set(tokenize(query))
        if not q_terms or not passages:
            return np.zeros(len(passages))
        passage_terms = [set(tokenize(p)) for p in passages]
        n = len(passages)
        df = {t: sum(1 for pt in passage_terms if t in pt) for t in q_terms}
        idf = {t: float(np.log(1.0 + (n + 0.5) / (df[t] + 0.5))) for t in q_terms}
        total = sum(idf.values())
        return np.array([sum(idf[t] for t in q_terms if t in pt) / total for pt in passage_terms])


class CrossEncoderReranker:
    def __init__(self, model_id: str, batch_size: int = 32) -> None:
        from sentence_transformers import CrossEncoder  # lazy: optional 'ml' extra

        self.model = CrossEncoder(model_id)
        self.batch_size = batch_size
        self.name = f"cross-encoder:{model_id}"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0)
        pairs = [(query, p) for p in passages]
        return np.asarray(
            self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False),
            dtype=np.float64,
        )


def make_reranker(kind: str, model_id: str) -> Reranker | None:
    if kind == "none":
        return None
    if kind == "lexical":
        return LexicalReranker()
    if kind == "ce":
        return CrossEncoderReranker(model_id)
    raise ValueError(f"unknown reranker {kind!r}")
