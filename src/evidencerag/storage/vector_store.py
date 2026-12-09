"""Vector store interface.

The vector store holds only vectors plus minimal location metadata (doc_id, pages, ordinal) — never
chunk text. Text stays in Postgres, so a leaked/misconfigured vector index exposes no document prose.

* Namespace = document collection (Pinecone namespaces physically partition an index).
* ``doc_ids`` restricts a search to specific documents (single-document questions).
* Vector ids are ``<doc_id>-<ordinal>`` so all vectors of a document can be listed/deleted by prefix.

``InMemoryVectorStore`` is an exact brute-force implementation used by tests. Because it computes
cosine similarity directly with NumPy, it doubles as a reference ("oracle") for the Pinecone store.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class VectorItem:
    id: str
    vector: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class VectorMatch:
    id: str
    score: float  # cosine similarity in [-1, 1]


class VectorStore(Protocol):
    name: str

    def ensure_ready(self, dim: int, fingerprint: str) -> None:
        """Create the index if missing; raise IndexInconsistent if it was built for another embedder."""
        ...

    def upsert(self, namespace: str, items: list[VectorItem]) -> None: ...

    def query(
        self, namespace: str, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorMatch]: ...

    def list_ids(self, namespace: str, prefix: str = "") -> list[str]: ...

    def delete_ids(self, namespace: str, ids: list[str]) -> None: ...

    def namespace_counts(self) -> dict[str, int]: ...


class InMemoryVectorStore:
    name = "memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, VectorItem]] = {}
        self._dim: int | None = None
        self.fingerprint: str | None = None

    def ensure_ready(self, dim: int, fingerprint: str) -> None:
        from evidencerag.errors import IndexInconsistent

        with self._lock:
            if self.fingerprint is not None and self.fingerprint != fingerprint:
                raise IndexInconsistent(
                    f"Vector index was built with {self.fingerprint}, current embedder is {fingerprint}."
                )
            self._dim, self.fingerprint = dim, fingerprint

    def upsert(self, namespace: str, items: list[VectorItem]) -> None:
        with self._lock:
            space = self._data.setdefault(namespace, {})
            for item in items:
                if self._dim is not None and item.vector.shape[-1] != self._dim:
                    raise ValueError(f"vector dim {item.vector.shape[-1]} != index dim {self._dim}")
                space[item.id] = item

    def query(
        self, namespace: str, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorMatch]:
        with self._lock:
            items = [
                it
                for it in self._data.get(namespace, {}).values()
                if doc_ids is None or it.metadata.get("doc_id") in doc_ids
            ]
        if not items:
            return []
        matrix = np.stack([it.vector for it in items]).astype(np.float32)
        q = np.asarray(vector, dtype=np.float32)
        scores = (matrix @ q) / (np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0) + 1e-12)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [VectorMatch(items[i].id, float(scores[i])) for i in order]

    def list_ids(self, namespace: str, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(i for i in self._data.get(namespace, {}) if i.startswith(prefix))

    def delete_ids(self, namespace: str, ids: list[str]) -> None:
        with self._lock:
            space = self._data.get(namespace, {})
            for i in ids:
                space.pop(i, None)

    def namespace_counts(self) -> dict[str, int]:
        with self._lock:
            return {ns: len(items) for ns, items in self._data.items() if items}
