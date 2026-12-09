"""Chunking strategies.

Two strategies, both producing chunks that are exact substrings of the document text:

* ``fixed_tokens`` — sliding windows of N tokens with O tokens of overlap over the whole document.
  Ignores sentences, paragraphs and pages. This is the textbook baseline.
* ``sentence`` — packs whole sentences into chunks of at most N tokens; consecutive chunks share
  trailing sentences worth at most O tokens; optionally starts a new chunk at every section heading.
  Sentences longer than N tokens are split with token windows.

Chunks may span page boundaries; ``page_start``/``page_end`` record the range exactly.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from evidencerag.chunking.sentences import split_sentences
from evidencerag.chunking.tokenizer import TokenCounter
from evidencerag.config import ChunkingConfig
from evidencerag.models import ChunkDraft, ExtractedDocument


@dataclass
class _Unit:
    start: int
    end: int
    section: str | None
    is_heading: bool


class _Locator:
    """Maps a character offset to its page number and section in O(log n)."""

    def __init__(self, doc: ExtractedDocument) -> None:
        self._page_ends = [p.char_end for p in doc.pages]
        self._pages = doc.pages
        self._para_starts = [p.char_start for p in doc.paragraphs]
        self._paras = doc.paragraphs

    def page_number(self, offset: int) -> int:
        i = bisect.bisect_right(self._page_ends, offset)
        return self._pages[min(i, len(self._pages) - 1)].page_number

    def section(self, offset: int) -> str | None:
        i = bisect.bisect_right(self._para_starts, offset) - 1
        return self._paras[i].section if i >= 0 else None


def _make_chunk(
    doc: ExtractedDocument, locator: _Locator, counter: TokenCounter, ordinal: int, start: int, end: int
) -> ChunkDraft:
    text = doc.text[start:end]
    return ChunkDraft(
        ordinal=ordinal,
        char_start=start,
        char_end=end,
        page_start=locator.page_number(start),
        page_end=locator.page_number(end - 1),
        text=text,
        n_tokens=counter.count(text),
        section=locator.section(start),
    )


def _token_windows(
    offsets: list[tuple[int, int]], size: int, overlap: int
) -> list[tuple[int, int]]:
    """Character spans of token windows of ``size`` tokens advancing by ``size - overlap``."""
    if not offsets:
        return []
    stride = size - overlap
    spans = []
    for i in range(0, len(offsets), stride):
        window = offsets[i : i + size]
        spans.append((window[0][0], window[-1][1]))
        if i + size >= len(offsets):
            break
    return spans


def chunk_fixed_tokens(
    doc: ExtractedDocument, config: ChunkingConfig, counter: TokenCounter
) -> list[ChunkDraft]:
    locator = _Locator(doc)
    spans = _token_windows(counter.offsets(doc.text), config.size_tokens, config.overlap_tokens)
    return [_make_chunk(doc, locator, counter, i, s, e) for i, (s, e) in enumerate(spans)]


def _sentence_units(doc: ExtractedDocument, counter: TokenCounter, max_tokens: int) -> list[_Unit]:
    units: list[_Unit] = []
    for para in doc.paragraphs:
        para_text = doc.text[para.char_start : para.char_end]
        spans = [(para.char_start, para.char_end)] if para.is_heading else split_sentences(
            para_text, offset=para.char_start
        )
        for start, end in spans:
            sentence = doc.text[start:end]
            if counter.count(sentence) <= max_tokens:
                units.append(_Unit(start, end, para.section, para.is_heading))
                continue
            # Over-long "sentence" (tables, equations, run-on text): fall back to token windows.
            local = [(start + s, start + e) for s, e in counter.offsets(sentence)]
            for ws, we in _token_windows(local, max_tokens, 0):
                units.append(_Unit(ws, we, para.section, False))
    return units


def chunk_sentences(
    doc: ExtractedDocument, config: ChunkingConfig, counter: TokenCounter
) -> list[ChunkDraft]:
    locator = _Locator(doc)
    units = _sentence_units(doc, counter, config.size_tokens)
    chunks: list[ChunkDraft] = []
    current: list[_Unit] = []

    def flush(carry_overlap: bool) -> None:
        nonlocal current
        if not current:
            return
        chunks.append(
            _make_chunk(doc, locator, counter, len(chunks), current[0].start, current[-1].end)
        )
        carried: list[_Unit] = []
        if carry_overlap and config.overlap_tokens > 0:
            chunk_end = current[-1].end
            for unit in reversed(current[1:]):  # never carry the whole chunk (guarantees progress)
                if counter.count(doc.text[unit.start : chunk_end]) > config.overlap_tokens:
                    break
                carried.insert(0, unit)
        current = carried

    for unit in units:
        if config.respect_sections and unit.is_heading and current:
            flush(carry_overlap=False)
        if current:
            candidate_tokens = counter.count(doc.text[current[0].start : unit.end])
            if candidate_tokens > config.size_tokens:
                flush(carry_overlap=True)
                # The carried overlap plus this unit may still be too long: drop carried units.
                while current and counter.count(doc.text[current[0].start : unit.end]) > config.size_tokens:
                    current.pop(0)
        current.append(unit)
    flush(carry_overlap=False)
    return chunks


def chunk_document(
    doc: ExtractedDocument, config: ChunkingConfig, counter: TokenCounter
) -> list[ChunkDraft]:
    if not doc.text.strip():
        return []
    if config.strategy == "fixed_tokens":
        return chunk_fixed_tokens(doc, config, counter)
    return chunk_sentences(doc, config, counter)
