"""Embedder interface.

Every embedder returns L2-normalised float32 vectors, so inner product == cosine similarity.
``EmbedderInfo.fingerprint`` identifies everything that changes the vector space (backend, model,
dimension, task types). An index built with one fingerprint must never be queried with vectors from
another — mixing vector spaces produces meaningless scores without any error.
"""

from __future__ import annotations

import hashlib
import json
from typing import Protocol

import numpy as np
from pydantic import BaseModel


class EmbedderInfo(BaseModel):
    backend: str
    model: str
    dim: int
    max_input_tokens: int
    document_task: str = ""
    query_task: str = ""

    @property
    def fingerprint(self) -> str:
        identity = {
            "backend": self.backend,
            "model": self.model,
            "dim": self.dim,
            "document_task": self.document_task,
            "query_task": self.query_task,
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return f"{self.backend}:{self.model}:{self.dim}:{digest[:10]}"


class Embedder(Protocol):
    info: EmbedderInfo

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Shape (len(texts), dim), float32, L2-normalised."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Shape (dim,), float32, L2-normalised."""
        ...


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)
