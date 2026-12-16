"""Metric definitions. All are computed from first principles and documented in docs/METHODS.md."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from filings_qa.text import normalize_for_match

KS = (1, 3, 5, 10)


Evidence = tuple[str, str]  # (accession, normalised quote)
ChunkInfo = dict[int, tuple[str, str]]  # chunk id -> (accession, normalised text)


def evidence_covered(evidence: Sequence[Evidence], chunks: Sequence[tuple[str, str]]) -> list[bool]:
    """A gold quote is covered when a chunk from the same filing contains it."""
    return [
        any(acc == c_acc and quote in text for c_acc, text in chunks) for acc, quote in evidence
    ]


def retrieval_metrics(
    ranked_ids: Sequence[int],
    evidence: Sequence[Evidence],
    chunk_info: ChunkInfo,
) -> dict[str, float | None]:
    """Recall@k (fraction of gold quotes covered by the top-k chunks), full-hit@k, reciprocal rank.

    Reciprocal rank uses the first rank at which any gold quote is covered (0 if none in depth).
    """
    out: dict[str, float | None] = {}
    n = len(evidence)
    for k in KS:
        top = [chunk_info[c] for c in ranked_ids[:k] if c in chunk_info]
        covered = evidence_covered(evidence, top)
        out[f"recall@{k}"] = sum(covered) / n if n else None
        out[f"full_hit@{k}"] = 1.0 if n and all(covered) else 0.0
    first = None
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in chunk_info and any(
            acc == chunk_info[cid][0] and quote in chunk_info[cid][1] for acc, quote in evidence
        ):
            first = rank
            break
    out["reciprocal_rank"] = 1.0 / first if first else 0.0
    out["first_relevant_rank"] = float(first) if first else None
    return out


def answer_key_hit(answer: str, keys: Sequence[str]) -> bool:
    text = normalize_for_match(answer).replace(",", "")
    return all(normalize_for_match(k).replace(",", "") in text for k in keys)


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(sum(vals) / len(vals)) if vals else None


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Percentile bootstrap CI for the mean. Deterministic for a fixed seed."""
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
