"""Benchmark schema, loading/validation and gold-span location.

Gold evidence is stored as *text spans* (document + page + verbatim quote), never as chunk ids.
Chunk ids change whenever chunk size/overlap/strategy changes, so chunk-id labels would make chunking
experiments incomparable. Spans are mapped onto whatever chunks a configuration produces at
evaluation time (see relevance.py).

File format: JSON Lines. The first line is a header ``{"_benchmark": {...}}``; every other line is
one ``BenchmarkQuestion``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Category = Literal["factual", "multi_passage", "technical", "comparative", "numerical", "unanswerable"]


class GoldEvidence(BaseModel):
    document: str  # file name as listed in the corpus manifest
    page: int = Field(..., ge=1)  # 1-based physical page
    quote: str = Field(..., min_length=8)  # copied verbatim from the PDF
    grade: Literal[1, 2] = 2  # 2 = essential evidence, 1 = related/partially useful


class BenchmarkQuestion(BaseModel):
    id: str
    question: str
    category: Category
    difficulty: Literal["easy", "medium", "hard"]
    answerable: bool
    expected_answer: str | None = None
    evidence: list[GoldEvidence] = Field(default_factory=list)
    split: Literal["dev", "test"] = "test"
    verified_by: str | None = None  # name/initials of the human who checked it; None = unverified
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> BenchmarkQuestion:
        if self.answerable and not self.evidence:
            raise ValueError(f"{self.id}: answerable questions need at least one gold evidence span")
        if not self.answerable and self.evidence:
            raise ValueError(f"{self.id}: unanswerable questions must not have gold evidence")
        if (self.category == "unanswerable") == self.answerable:
            raise ValueError(f"{self.id}: category 'unanswerable' must match answerable=false")
        return self


class BenchmarkHeader(BaseModel):
    name: str
    version: str
    status: Literal["incomplete", "draft", "verified", "synthetic"]
    description: str = ""
    corpus_manifest: str | None = None


class Benchmark(BaseModel):
    header: BenchmarkHeader
    questions: list[BenchmarkQuestion]

    def select(self, split: str) -> list[BenchmarkQuestion]:
        return self.questions if split == "all" else [q for q in self.questions if q.split == split]

    @property
    def verified_fraction(self) -> float:
        return sum(1 for q in self.questions if q.verified_by) / len(self.questions) if self.questions else 0.0


def load_benchmark(path: str | Path) -> Benchmark:
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines or "_benchmark" not in json.loads(lines[0]):
        raise ValueError(f"{path}: first line must be a {{\"_benchmark\": ...}} header")
    header = BenchmarkHeader(**json.loads(lines[0])["_benchmark"])
    questions = [BenchmarkQuestion(**json.loads(line)) for line in lines[1:]]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return Benchmark(header=header, questions=questions)


# ----------------------------------------------------------------------------- span location

_WS_RE = re.compile(r"\s+")


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-case, collapse whitespace, unify dashes/quotes; return normalised text + index map to raw."""
    table = str.maketrans({"‐": "-", "‑": "-", "–": "-", "—": "-", "’": "'", "‘": "'",
                           "“": '"', "”": '"'})
    out: list[str] = []
    index: list[int] = []
    previous_space = False
    for i, ch in enumerate(text.translate(table).lower()):
        if ch.isspace():
            if previous_space or not out:
                continue
            out.append(" ")
            index.append(i)
            previous_space = True
        else:
            out.append(ch)
            index.append(i)
            previous_space = False
    return "".join(out), index


def locate_quote(page_text: str, quote: str) -> tuple[int, int] | None:
    """Character span of ``quote`` inside ``page_text`` (whitespace/case-insensitive), or None."""
    norm_page, index = _normalise_with_map(page_text)
    norm_quote, _ = _normalise_with_map(quote.strip())
    pos = norm_page.find(norm_quote)
    if pos < 0 or not norm_quote:
        return None
    return index[pos], index[pos + len(norm_quote) - 1] + 1
