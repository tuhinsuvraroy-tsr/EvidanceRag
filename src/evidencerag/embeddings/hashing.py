"""Deterministic lexical embedder (feature hashing). No network, no model.

Each word unigram and bigram is hashed into one of ``dim`` buckets with a ±1 sign; counts are
log-scaled and the vector is L2-normalised. Similar wording → similar vectors, but there is no
semantic understanding ("car" and "automobile" are unrelated). Used only by tests and offline
development; never presented as a semantic model.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from evidencerag.embeddings.base import EmbedderInfo, l2_normalise

_WORD_RE = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.info = EmbedderInfo(backend="hashing", model=f"hashing-v1-{dim}", dim=dim, max_input_tokens=10**6)

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.info.dim, dtype=np.float32)
        words = _WORD_RE.findall(text.lower())
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        for feature in features:
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            vec[h % self.info.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return np.sign(vec) * np.log1p(np.abs(vec))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.info.dim), dtype=np.float32)
        return l2_normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalise(self._vector(text)[None, :])[0]
