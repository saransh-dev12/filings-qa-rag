"""Embedding backends.

``SentenceTransformerEmbedder`` is the real dense retriever (default ``BAAI/bge-small-en-v1.5``).
``HashingEmbedder`` is a deterministic, dependency-free fallback (signed feature hashing over
unigrams and bigrams) so that tests and CI run offline. Its results are *not* comparable to a
neural model and are reported as such.
"""

from __future__ import annotations

import re
import zlib
from typing import Protocol

import numpy as np

from filings_qa.text import tokenize

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in feats:
            h = zlib.crc32(feat.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 == 0 else -1.0
            vec[h % self.dim] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class SentenceTransformerEmbedder:
    def __init__(
        self, model_id: str, query_prefix: str | None = None, batch_size: int = 32
    ) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: optional 'ml' extra

        self.model_id = model_id
        self.model = SentenceTransformer(model_id)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"st-{_slug(model_id)}"
        self.batch_size = batch_size
        if query_prefix is None and "bge" in model_id.lower():
            query_prefix = BGE_QUERY_PREFIX
        self.query_prefix = query_prefix or ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode(
            [self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vec[0], dtype=np.float32)


def make_embedder(kind: str, model_id: str) -> Embedder:
    if kind == "hash":
        return HashingEmbedder()
    if kind == "st":
        return SentenceTransformerEmbedder(model_id)
    raise ValueError(f"unknown embedder {kind!r}")
