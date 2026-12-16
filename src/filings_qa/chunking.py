"""Section-aware, word-budgeted chunking with overlap.

Lines (paragraphs and table rows) are never split unless a single line exceeds the
budget. Each chunk stays inside one section, so every chunk carries a truthful section label.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from filings_qa.parse import Section


@dataclass(frozen=True)
class Chunk:
    ord: int
    section: str
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def _window_words(words: list[str], size: int, overlap: int) -> Iterable[list[str]]:
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        window = words[start : start + size]
        yield window
        if start + size >= len(words):
            break


def chunk_sections(sections: Iterable[Section], max_words: int, overlap_words: int) -> list[Chunk]:
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be in [0, max_words)")
    chunks: list[Chunk] = []
    ordinal = 0

    def emit(section: str, text: str) -> None:
        nonlocal ordinal
        text = text.strip()
        if text:
            chunks.append(Chunk(ord=ordinal, section=section, text=text))
            ordinal += 1

    for section in sections:
        buf: list[str] = []
        buf_words = 0
        for line in section.text.splitlines():
            words = line.split()
            if not words:
                continue
            if len(words) > max_words:
                if buf:
                    emit(section.label, "\n".join(buf))
                    buf, buf_words = [], 0
                for window in _window_words(words, max_words, overlap_words):
                    emit(section.label, " ".join(window))
                continue
            if buf and buf_words + len(words) > max_words:
                body = "\n".join(buf)
                emit(section.label, body)
                tail = body.split()[-overlap_words:] if overlap_words else []
                if len(tail) + len(words) > max_words:
                    tail = []  # never let the carried-over overlap push a chunk past budget
                buf = [" ".join(tail)] if tail else []
                buf_words = len(tail)
            buf.append(line)
            buf_words += len(words)
        if buf:
            emit(section.label, "\n".join(buf))
    return chunks
