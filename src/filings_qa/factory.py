"""Wire settings into concrete components. Heavy models load lazily, only when first used."""

from __future__ import annotations

from dataclasses import dataclass

from filings_qa.config import Settings
from filings_qa.embeddings import Embedder, make_embedder
from filings_qa.generation.llm import LLM, make_llm
from filings_qa.pipeline import QAPipeline
from filings_qa.rerank import Reranker, make_reranker
from filings_qa.retrieval import PgDenseIndex, Retriever
from filings_qa.store import Store, connect, embedding_table_name


@dataclass
class Components:
    store: Store
    chunk_set: str
    embedder: Embedder
    table: str
    retriever: Retriever
    pipeline: QAPipeline


def open_store(settings: Settings) -> Store:
    return Store(connect(settings.dsn))


def build_embedder(settings: Settings) -> Embedder:
    return make_embedder(settings.embedder, settings.embed_model)


def build_reranker(settings: Settings) -> Reranker | None:
    return make_reranker(settings.reranker, settings.rerank_model)


def build_llm(settings: Settings) -> LLM:
    return make_llm(
        settings.llm, settings.llm_model, settings.anthropic_api_key, settings.anthropic_base_url
    )


def build_components(settings: Settings, store: Store | None = None) -> Components:
    store = store or open_store(settings)
    chunk_set = settings.chunk_set_name
    embedder = build_embedder(settings)
    table = embedding_table_name(embedder.name, embedder.dim)
    chunks = store.load_chunks(chunk_set)
    if not chunks:
        raise RuntimeError(f"no chunks for chunk_set {chunk_set!r}; run `filings-qa index` first")
    retriever = Retriever(
        chunks=chunks,
        embedder=embedder,
        dense=PgDenseIndex(store, chunk_set, table),
        reranker=build_reranker(settings),
    )
    pipeline = QAPipeline(retriever, build_llm(settings))
    return Components(store, chunk_set, embedder, table, retriever, pipeline)
