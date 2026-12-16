"""Turn SEC filing HTML (inline XBRL) into clean text split by Item / Part headings.

Financial tables are flattened to one row per line, cells joined by ' | ', with
currency and punctuation-only cells dropped, so a number stays attached to its label
(e.g. ``Total net sales | 383,285 | 394,328``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag

_BLOCK_TAGS = [
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "ul",
    "ol",
    "table",
]
_DROP_CELLS = {"", "$", "%", ")", "(", "—", "-"}
# "Item 7. Management's ..." at the start of a line. The lookahead requires a capital letter
# after the number, which rejects cross-references such as "Item 7 of this report".
_ITEM_RE = re.compile(
    r"^(?i:item)\s+(\d{1,2}[a-cA-C]?)\b\s*[.:\-–—]?\s*(?:\|\s*)?(?=[A-Z(]|$)(.*)$"
)
_PART_RE = re.compile(r"^(?i:part)\s+(i{1,3}|iv)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    label: str  # e.g. "Item 1A", "Part I Item 2", or "Preamble"
    title: str
    text: str


def _flatten_tables(soup: BeautifulSoup) -> None:
    for table in list(soup.find_all("table")):
        rows: list[str] = []
        for tr in table.find_all("tr"):
            cells = [
                " ".join(td.get_text(" ", strip=True).split()) for td in tr.find_all(["td", "th"])
            ]
            cells = [c for c in cells if c not in _DROP_CELLS]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with(NavigableString("\n" + "\n".join(rows) + "\n"))


def html_to_text(html: str | bytes) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "head", "title"]):
        tag.decompose()
    # Inline XBRL keeps machine-readable facts in a hidden header; drop it.
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    _flatten_tables(soup)
    for tag in soup.find_all(_BLOCK_TAGS):
        if isinstance(tag, Tag):
            tag.insert_before("\n")
            tag.insert_after("\n")
    lines = []
    for raw in soup.get_text("").replace("\xa0", " ").splitlines():
        line = " ".join(raw.split())
        if line:
            lines.append(line)
    return "\n".join(lines)


def split_sections(text: str) -> list[Section]:
    """Split cleaned text on Part / Item headings. Text before the first Item is 'Preamble'."""
    sections: list[Section] = []
    label, title = "Preamble", ""
    buf: list[str] = []
    part = ""

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(label=label, title=title, text=body))

    for line in text.splitlines():
        part_match = _PART_RE.match(line)
        if part_match and len(line) < 60:
            part = f"Part {part_match.group(1).upper()}"
            continue
        item_match = _ITEM_RE.match(line)
        if item_match and len(line) < 240:
            flush()
            buf = []
            number = item_match.group(1).upper()
            label = f"{part} Item {number}".strip()
            title = item_match.group(2).strip(" |.-")[:200]
            continue
        buf.append(line)
    flush()
    return sections
