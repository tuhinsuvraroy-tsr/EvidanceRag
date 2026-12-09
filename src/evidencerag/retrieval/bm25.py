"""Okapi BM25, implemented from scratch (no dependency).

score(q, d) = Σ_{t ∈ q} idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))

Lexical retrieval complements dense retrieval: exact identifiers ("BLEU-4", "Table 3", dataset
names, numbers) are matched literally, where embeddings may blur them.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "which", "who", "whom", "how", "why", "when", "where", "with", "does", "did", "do", "their", "there", "these", "those", "than", "then", "into", "also", "can", "could", "would", "should", "we", "our", "you", "your", "they", "them", "he", "she", "his", "her", "not", "no"]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        if len(ids) != len(texts):
            raise ValueError("ids and texts must have the same length")
        self.ids = ids
        self.k1, self.b = k1, b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths: list[int] = []
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            self._lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self._postings[term].append((i, tf))
        n = len(texts)
        self._avgdl = (sum(self._lengths) / n) if n else 0.0
        self._idf = {
            term: math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5)) for term, post in self._postings.items()
        }

    def search(self, query: str, top_k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in self._postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self._lengths[i] / (self._avgdl or 1.0))
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(
            ((self.ids[i], s) for i, s in scores.items() if allowed is None or self.ids[i] in allowed),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return ranked[:top_k]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """RRF: score(d) = Σ_r 1 / (k + rank_r(d)). Uses ranks only, so incomparable score scales
    (cosine vs. BM25) never need to be normalised against each other."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
