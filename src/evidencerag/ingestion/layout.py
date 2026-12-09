"""Layout handling for PDF text blocks: reading order, header/footer removal, section headings.

Research papers are frequently two-column. Sorting blocks purely top-to-bottom interleaves the two
columns (left paragraph, right paragraph, left paragraph...), which destroys the meaning of chunks.
These are deliberately simple, testable heuristics — not a layout model. Known failure cases: three-column
layouts, side notes, and pages with fewer than two narrow blocks per column.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

Layout = Literal["single_column", "two_column", "empty"]


@dataclass
class Block:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def width(self) -> float:
        return self.x1 - self.x0


@dataclass
class RawPage:
    index: int
    label: str
    width: float
    height: float
    blocks: list[Block] = field(default_factory=list)


# --------------------------------------------------------------------------- reading order


def _column_of(block: Block, page_width: float) -> Literal["left", "right", "full"]:
    mid = page_width / 2
    tolerance = 0.05 * page_width
    narrow = block.width < 0.55 * page_width
    if narrow and block.x1 <= mid + tolerance:
        return "left"
    if narrow and block.x0 >= mid - tolerance:
        return "right"
    return "full"


def order_blocks(blocks: list[Block], page_width: float) -> tuple[list[Block], Layout]:
    """Return blocks in reading order plus the detected layout.

    Two-column pages are read in horizontal *bands* separated by full-width blocks (title, abstract,
    wide figures): within a band, the whole left column is read before the right column.
    """
    if not blocks:
        return [], "empty"
    columns = [_column_of(b, page_width) for b in blocks]
    if columns.count("left") >= 2 and columns.count("right") >= 2:
        ordered: list[Block] = []
        left: list[Block] = []
        right: list[Block] = []

        def flush() -> None:
            ordered.extend(sorted(left, key=lambda b: b.y0))
            ordered.extend(sorted(right, key=lambda b: b.y0))
            left.clear()
            right.clear()

        for block, column in sorted(zip(blocks, columns, strict=True), key=lambda bc: bc[0].y0):
            if column == "full":
                flush()
                ordered.append(block)
            elif column == "left":
                left.append(block)
            else:
                right.append(block)
        flush()
        return ordered, "two_column"
    return sorted(blocks, key=lambda b: (round(b.y0, 1), b.x0)), "single_column"


# --------------------------------------------------------------------------- headers / footers

_PAGE_NUMBER_RE = re.compile(r"^\W*(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\W*$", re.IGNORECASE)


def _margin_key(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.lower())).strip()


def remove_repeating_margin_blocks(
    pages: list[RawPage], *, margin_fraction: float = 0.08, min_repeat_fraction: float = 0.5
) -> int:
    """Remove running headers/footers and bare page numbers. Mutates ``pages``; returns #blocks removed.

    A margin block is removed when (a) it is a bare page number, or (b) the same text (digits
    ignored) appears in the top/bottom margin of at least ``min_repeat_fraction`` of pages (>= 3 pages).
    """

    def in_margin(block: Block, page: RawPage) -> bool:
        return block.y1 <= page.height * margin_fraction or block.y0 >= page.height * (1 - margin_fraction)

    counts: dict[str, int] = {}
    for page in pages:
        keys = {_margin_key(b.text) for b in page.blocks if in_margin(b, page)}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(3, math.ceil(min_repeat_fraction * len(pages)))
    repeated = {k for k, c in counts.items() if c >= threshold and k}

    removed = 0
    for page in pages:
        kept = []
        for block in page.blocks:
            if in_margin(block, page) and (
                _PAGE_NUMBER_RE.match(block.text.strip()) or _margin_key(block.text) in repeated
            ):
                removed += 1
                continue
            kept.append(block)
        page.blocks = kept
    return removed


# --------------------------------------------------------------------------- section headings

KNOWN_SECTIONS = {
    "abstract", "introduction", "background", "related work", "related works", "preliminaries",
    "method", "methods", "methodology", "approach", "proposed method", "model", "models",
    "experiments", "experiment", "experimental setup", "experimental results", "setup",
    "results", "evaluation", "discussion", "analysis", "ablation study", "ablations",
    "limitations", "conclusion", "conclusions", "future work", "conclusion and future work",
    "acknowledgments", "acknowledgements", "references", "bibliography", "appendix",
}
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-H]\.)\s+[A-Z][^.!?]{1,80}$")
_LEADING_NUMBER_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-H]\.)\s+")


def detect_heading(text: str) -> str | None:
    """Return a normalised heading if ``text`` looks like a section heading, else None."""
    t = text.strip()
    if not (2 < len(t) <= 90) or "\n" in t:
        return None
    bare = _LEADING_NUMBER_RE.sub("", t).strip().rstrip(":").lower()
    if bare in KNOWN_SECTIONS:
        return t.rstrip(":")
    if _NUMBERED_HEADING_RE.match(t) and len(t.split()) <= 10:
        return t
    return None


def is_references_heading(heading: str | None) -> bool:
    if not heading:
        return False
    bare = _LEADING_NUMBER_RE.sub("", heading).strip().lower()
    return bare in {"references", "bibliography"}
