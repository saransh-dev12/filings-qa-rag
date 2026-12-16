"""Text normalisation shared by BM25, the mock LLM, faithfulness checks and gold matching."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "within",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
    ]
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SPACE_RE = re.compile(r"\s+")

_PUNCT_MAP = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
)


def normalize_space(text: str) -> str:
    return _SPACE_RE.sub(" ", text.translate(_PUNCT_MAP)).strip()


def normalize_for_match(text: str) -> str:
    """Case-, punctuation- and whitespace-insensitive form used for gold-quote containment."""
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT_MAP).lower()
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed (used for lexical scoring)."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def content_terms(text: str) -> set[str]:
    return set(tokenize(text))


def extract_numbers(text: str) -> set[str]:
    """Numbers as they should compare: '$383,285' -> '383285', '26.3%' -> '26.3'."""
    out: set[str] = set()
    for raw in _NUMBER_RE.findall(text):
        cleaned = raw.replace(",", "").rstrip(".")
        if cleaned:
            out.add(cleaned)
    return out


def split_sentences(text: str) -> list[str]:
    """Sentence-ish units. Table rows (joined with ' | ') are kept whole."""
    pieces: list[str] = []
    for line in text.splitlines():
        line = normalize_space(line)
        if not line:
            continue
        for part in re.split(r"(?<=[.!?;])\s+(?=[A-Z(\"'])", line):
            part = part.strip()
            if part:
                pieces.append(part)
    return pieces
