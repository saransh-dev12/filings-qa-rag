"""Postgres + pgvector storage.

Tables
------
filings                 one row per SEC accession (idempotent upsert)
chunks                  one row per chunk, per chunk_set (e.g. 'w256o32')
emb_<embedder>_<dim>    one table per embedder: chunk_id -> vector(dim), with an HNSW index

Keeping one vector table per embedder makes the vector dimension a fixed column type, which
is what pgvector's HNSW index requires.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from filings_qa.chunking import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS filings (
    id           SERIAL PRIMARY KEY,
    accession    TEXT NOT NULL UNIQUE,
    cik          INTEGER NOT NULL,
    ticker       TEXT NOT NULL,
    company      TEXT NOT NULL,
    form         TEXT NOT NULL,
    filing_date  DATE NOT NULL,
    report_date  DATE,
    source_url   TEXT NOT NULL,
    sha256       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id         BIGSERIAL PRIMARY KEY,
    filing_id  INTEGER NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    chunk_set  TEXT NOT NULL,
    ord        INTEGER NOT NULL,
    section    TEXT NOT NULL,
    text       TEXT NOT NULL,
    n_words    INTEGER NOT NULL,
    UNIQUE (chunk_set, filing_id, ord)
);
CREATE INDEX IF NOT EXISTS chunks_set_idx ON chunks (chunk_set);
"""

_TABLE_RE = re.compile(r"^emb_[a-z0-9_]+_\d+$")


@dataclass(frozen=True)
class StoredChunk:
    id: int
    filing_id: int
    accession: str
    ticker: str
    form: str
    filing_date: str
    section: str
    text: str
    ord: int

    @property
    def label(self) -> str:
        return f"{self.ticker} {self.form} filed {self.filing_date} | {self.section}"


def connect(dsn: str) -> psycopg.Connection:
    conn = psycopg.connect(dsn)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def embedding_table_name(embedder_name: str, dim: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", embedder_name.lower()).strip("_")
    table = f"emb_{slug}_{dim}"
    if not _TABLE_RE.match(table):
        raise ValueError(f"unsafe table name {table!r}")
    return table


class Store:
    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn

    def migrate(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(SCHEMA)
        self.conn.commit()

    def upsert_filing(self, meta: dict[str, Any]) -> int:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO filings (accession, cik, ticker, company, form, filing_date,
                                     report_date, source_url, sha256)
                VALUES (%(accession)s, %(cik)s, %(ticker)s, %(company)s, %(form)s,
                        %(filing_date)s, NULLIF(%(report_date)s, '')::date, %(source_url)s,
                        %(sha256)s)
                ON CONFLICT (accession) DO UPDATE SET
                    ticker = EXCLUDED.ticker, company = EXCLUDED.company,
                    source_url = EXCLUDED.source_url, sha256 = EXCLUDED.sha256
                RETURNING id
                """,
                meta,
            )
            (filing_id,) = cur.fetchone()
        self.conn.commit()
        return int(filing_id)

    def replace_chunks(self, chunk_set: str, filing_id: int, chunks: Sequence[Chunk]) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chunks WHERE chunk_set = %s AND filing_id = %s",
                (chunk_set, filing_id),
            )
            if chunks:
                cur.execute(
                    """
                    INSERT INTO chunks (filing_id, chunk_set, ord, section, text, n_words)
                    SELECT %s, %s, t.ord, t.section, t.text, t.n_words
                    FROM unnest(%s::int[], %s::text[], %s::text[], %s::int[])
                         AS t(ord, section, text, n_words)
                    """,
                    (
                        filing_id,
                        chunk_set,
                        [c.ord for c in chunks],
                        [c.section for c in chunks],
                        [c.text for c in chunks],
                        [c.n_words for c in chunks],
                    ),
                )
        self.conn.commit()

    def ensure_embedding_table(self, table: str, dim: int) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    chunk_id  BIGINT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    embedding vector({int(dim)}) NOT NULL
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
                "USING hnsw (embedding vector_cosine_ops)"
            )
        self.conn.commit()

    def write_embeddings(self, table: str, chunk_ids: Iterable[int], vectors: np.ndarray) -> int:
        rows = [(cid, vec) for cid, vec in zip(chunk_ids, vectors, strict=True)]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s) "
                "ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding",
                rows,
            )
        self.conn.commit()
        return len(rows)

    def chunk_ids_missing_embeddings(self, chunk_set: str, table: str) -> list[int]:
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.id FROM chunks c
                LEFT JOIN {table} e ON e.chunk_id = c.id
                WHERE c.chunk_set = %s AND e.chunk_id IS NULL
                ORDER BY c.id
                """,
                (chunk_set,),
            )
            return [int(r[0]) for r in cur.fetchall()]

    def load_chunks(self, chunk_set: str) -> list[StoredChunk]:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, c.filing_id, f.accession, f.ticker, f.form,
                       f.filing_date::text, c.section, c.text, c.ord
                FROM chunks c JOIN filings f ON f.id = c.filing_id
                WHERE c.chunk_set = %s
                ORDER BY c.id
                """,
                (chunk_set,),
            )
            return [StoredChunk(*row) for row in cur.fetchall()]

    def dense_search(
        self,
        chunk_set: str,
        table: str,
        query_vec: np.ndarray,
        k: int,
        tickers: Sequence[str] | None = None,
    ) -> list[tuple[int, float]]:
        """Top-k chunk ids by cosine distance (ascending). Exact scan at this scale."""
        params: list[Any] = [query_vec, chunk_set]
        ticker_clause = ""
        if tickers:
            ticker_clause = "AND f.ticker = ANY(%s)"
            params.append([t.upper() for t in tickers])
        params.append(k)
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT e.chunk_id, e.embedding <=> %s AS distance
                FROM {table} e
                JOIN chunks c ON c.id = e.chunk_id
                JOIN filings f ON f.id = c.filing_id
                WHERE c.chunk_set = %s {ticker_clause}
                ORDER BY distance
                LIMIT %s
                """,
                params,
            )
            return [(int(r[0]), float(r[1])) for r in cur.fetchall()]

    def counts(self) -> dict[str, int]:
        with self.conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM filings")
            (n_filings,) = cur.fetchone()
            cur.execute("SELECT chunk_set, count(*) FROM chunks GROUP BY chunk_set ORDER BY 1")
            out = {"filings": int(n_filings)}
            out.update({f"chunks[{k}]": int(v) for k, v in cur.fetchall()})
        return out
