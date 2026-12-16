"""Prompt construction and citation parsing for grounded answers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You answer questions about SEC filings using only the numbered <source> blocks provided. "
    "Cite the source number in square brackets after every claim, for example [2]. "
    "Quote figures exactly as they appear in the sources. If the sources do not contain the "
    "answer, reply exactly: I cannot find this in the provided filings. Do not use outside "
    "knowledge."
)
CITATION_RE = re.compile(r"\[(\d+)\]")
ABSTAIN_TEXT = "I cannot find this in the provided filings."


@dataclass(frozen=True)
class SourceBlock:
    index: int  # 1-based, as cited in the answer
    chunk_id: int
    label: str
    text: str


def build_user_prompt(question: str, sources: Sequence[SourceBlock]) -> str:
    parts = []
    for src in sources:
        label = src.label.replace('"', "'")
        parts.append(f'<source id="{src.index}" label="{label}">\n{src.text}\n</source>')
    blocks = "\n".join(parts)
    return f"<sources>\n{blocks}\n</sources>\n<question>\n{question}\n</question>"


def parse_citations(answer: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Return (valid cited indices, invalid cited indices) in order of first appearance."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in CITATION_RE.finditer(answer):
        idx = int(match.group(1))
        bucket = valid if 1 <= idx <= n_sources else invalid
        if idx not in bucket:
            bucket.append(idx)
    return valid, invalid
