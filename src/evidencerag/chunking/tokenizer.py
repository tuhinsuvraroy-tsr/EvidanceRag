"""Token counting for chunking.

Chunk sizes are counted in *approximate tokens*: words and punctuation marks. The Gemini embedding
tokenizer is not available offline, and calling ``countTokens`` per sentence would be slow and
costly. Sub-word tokenizers produce roughly 1.2–1.5 tokens per word for English technical text, so
``check_chunk_fits_model`` keeps a 1.6× safety margin below the model's input limit — a chunk is
therefore never silently truncated by the embedding model.
"""

from __future__ import annotations

import re
from typing import Protocol


class TokenCounter(Protocol):
    name: str

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character span of every token in ``text``."""
        ...

    def count(self, text: str) -> int: ...


class RegexTokenCounter:
    """Words and individual punctuation marks as tokens."""

    _TOKEN_RE = re.compile(r"\w+|[^\w\s]")

    def __init__(self) -> None:
        self.name = "regex-word-punct"

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in self._TOKEN_RE.finditer(text)]

    def count(self, text: str) -> int:
        return sum(1 for _ in self._TOKEN_RE.finditer(text))
