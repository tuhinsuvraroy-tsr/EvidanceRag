"""Rule-based sentence splitting tuned for scientific prose.

A regex splitter is used instead of NLTK/spaCy to avoid model downloads; its weaknesses are
documented (abbreviations not in the list, decimals, citations like "[3]. We").
"""

from __future__ import annotations

import re

_ABBREVIATIONS = {
    "e.g", "i.e", "et al", "etc", "fig", "figs", "eq", "eqs", "sec", "secs", "tab", "vs", "cf",
    "dr", "prof", "no", "nos", "approx", "resp", "al", "ref", "refs", "ch", "vol", "pp", "ed", "eds",
    "mr", "ms", "jr", "sr", "st", "inc", "ltd", "dept", "univ", "appx", "def", "thm", "lem",
}
# Candidate boundary: sentence punctuation (optionally followed by a closing quote/bracket),
# whitespace, then something that can start a sentence.
_BOUNDARY_RE = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(\[])")
_WORD_BEFORE_RE = re.compile(r"([A-Za-z][A-Za-z.]*)$")


def split_sentences(text: str, offset: int = 0) -> list[tuple[int, int]]:
    """Return sentence spans ``(start, end)`` in coordinates shifted by ``offset``."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY_RE.finditer(text):
        punct_pos = match.start()
        word = _WORD_BEFORE_RE.search(text[start:punct_pos])
        if word:
            token = word.group(1).lower().rstrip(".")
            if token in _ABBREVIATIONS or len(token) == 1:  # "J. Smith", "Fig. 3"
                continue
        end = match.end()
        stripped_end = len(text[:end].rstrip())
        if stripped_end > start:
            spans.append((start + offset, stripped_end + offset))
        start = end
    tail = text[start:].rstrip()
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        spans.append((start + lead + offset, start + len(tail) + offset))
    return spans
