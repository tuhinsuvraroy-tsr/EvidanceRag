"""Metadata repository: the system of record for documents, pages, chunks and stored embeddings.

Postgres (Neon) is the source of truth. Pinecone is a *derived* search index that can always be
rebuilt from the embeddings stored here — without paying to re-embed.

``InMemoryRepository`` implements the same interface for tests and offline development.

Ownership: ``owner_id=None`` in a query means "no owner filter" (CLI and evaluation runs). The API
always passes the signed-in user's id, so a user only ever sees their own documents.
"""

from __future__ import annotations

import copy
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol

import numpy as np

from evidencerag.models import (
    ChunkDraft,
    ChunkRecord,
    DocumentRecord,
    DocumentStatus,
    ExtractedDocument,
    StoredPage,
    make_chunk_id,
)

if TYPE_CHECKING:
    from evidencerag.storage.accounts import AccountStore

PAGE_SEPARATOR = "\n\n"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MetadataRepository(Protocol):
    def init_schema(self) -> None: ...
    def create_document(self, record: DocumentRecord, pdf_bytes: bytes) -> None: ...
    def get_document(self, doc_id: str) -> DocumentRecord | None: ...
    def find_by_sha(self, sha256: str, owner_id: str | None = None) -> DocumentRecord | None: ...
    def list_documents(self, collection: str | None = None, owner_id: str | None = None) -> list[DocumentRecord]: ...
    def count_documents(self, owner_id: str | None = None) -> int: ...
    def update_document(self, doc_id: str, **fields) -> None: ...
    def save_pages(self, doc_id: str, extracted: ExtractedDocument) -> None: ...
    def replace_chunks(
        self, doc_id: str, drafts: list[ChunkDraft], embeddings: np.ndarray
    ) -> list[ChunkRecord]: ...
    def get_chunks(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]: ...
    def list_chunks(
        self, *, doc_ids: list[str] | None = None, collection: str | None = None, owner_id: str | None = None
    ) -> list[ChunkRecord]: ...
    def get_embeddings(self, doc_id: str) -> tuple[list[str], np.ndarray]: ...
    def get_pages(self, doc_id: str) -> list[StoredPage]: ...
    def get_pdf(self, doc_id: str) -> bytes | None: ...
    def delete_document(self, doc_id: str) -> None: ...
    def list_collections(self, owner_id: str | None = None) -> dict[str, int]: ...
    def assign_unowned(self, owner_id: str) -> int: ...
    def total_stored_bytes(self) -> int: ...
    def data_version(self) -> str: ...
    def account_store(self) -> AccountStore: ...


def document_text(pages: list[StoredPage]) -> str:
    """Reassemble the extracted document text (identical to ExtractedDocument.text)."""
    return PAGE_SEPARATOR.join(p.text for p in sorted(pages, key=lambda p: p.page_number))


class InMemoryRepository:
    """Thread-safe in-memory implementation (tests / offline development only)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._docs: dict[str, DocumentRecord] = {}
        self._pdfs: dict[str, bytes] = {}
        self._pages: dict[str, list[StoredPage]] = {}
        self._chunks: dict[str, ChunkRecord] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._version = 0

    def _bump(self) -> None:
        self._version += 1

    def init_schema(self) -> None:
        return None

    def create_document(self, record: DocumentRecord, pdf_bytes: bytes) -> None:
        with self._lock:
            if record.doc_id in self._docs:
                raise ValueError("duplicate doc_id")
            self._docs[record.doc_id] = record.model_copy(deep=True)
            self._pdfs[record.doc_id] = pdf_bytes
            self._bump()

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            doc = self._docs.get(doc_id)
            return doc.model_copy(deep=True) if doc else None

    def find_by_sha(self, sha256: str, owner_id: str | None = None) -> DocumentRecord | None:
        with self._lock:
            for doc in self._docs.values():
                if doc.sha256 == sha256 and doc.owner_id == owner_id:
                    return doc.model_copy(deep=True)
            return None

    def list_documents(self, collection: str | None = None, owner_id: str | None = None) -> list[DocumentRecord]:
        with self._lock:
            docs = [
                d for d in self._docs.values()
                if (collection is None or d.collection == collection) and (owner_id is None or d.owner_id == owner_id)
            ]
            return [d.model_copy(deep=True) for d in sorted(docs, key=lambda d: d.created_at, reverse=True)]

    def count_documents(self, owner_id: str | None = None) -> int:
        with self._lock:
            return sum(1 for d in self._docs.values() if owner_id is None or d.owner_id == owner_id)

    def update_document(self, doc_id: str, **fields) -> None:
        with self._lock:
            doc = self._docs[doc_id]
            self._docs[doc_id] = doc.model_copy(update={**copy.deepcopy(fields), "updated_at": now_iso()})
            self._bump()

    def save_pages(self, doc_id: str, extracted: ExtractedDocument) -> None:
        with self._lock:
            self._pages[doc_id] = [
                StoredPage(
                    doc_id=doc_id,
                    page_number=p.page_number,
                    page_label=p.page_label,
                    char_start=p.char_start,
                    char_end=p.char_end,
                    has_text=p.has_text,
                    layout=p.layout,
                    text=extracted.text[p.char_start : p.char_end],
                )
                for p in extracted.pages
            ]

    def replace_chunks(self, doc_id: str, drafts: list[ChunkDraft], embeddings: np.ndarray) -> list[ChunkRecord]:
        with self._lock:
            for cid in [c for c, rec in self._chunks.items() if rec.doc_id == doc_id]:
                del self._chunks[cid]
                self._embeddings.pop(cid, None)
            records = []
            for draft, vector in zip(drafts, embeddings, strict=True):
                record = ChunkRecord(chunk_id=make_chunk_id(doc_id, draft.ordinal), doc_id=doc_id, **draft.model_dump())
                self._chunks[record.chunk_id] = record
                self._embeddings[record.chunk_id] = np.asarray(vector, dtype=np.float32)
                records.append(record)
            self._bump()
            return records

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        with self._lock:
            return {cid: self._chunks[cid].model_copy() for cid in chunk_ids if cid in self._chunks}

    def list_chunks(
        self, *, doc_ids: list[str] | None = None, collection: str | None = None, owner_id: str | None = None
    ) -> list[ChunkRecord]:
        with self._lock:
            out = []
            for chunk in self._chunks.values():
                doc = self._docs.get(chunk.doc_id)
                if doc is None or doc.status != "ready":
                    continue
                if doc_ids is not None and chunk.doc_id not in doc_ids:
                    continue
                if collection is not None and doc.collection != collection:
                    continue
                if owner_id is not None and doc.owner_id != owner_id:
                    continue
                out.append(chunk.model_copy())
            return sorted(out, key=lambda c: (c.doc_id, c.ordinal))

    def get_embeddings(self, doc_id: str) -> tuple[list[str], np.ndarray]:
        with self._lock:
            ids = sorted(c for c, rec in self._chunks.items() if rec.doc_id == doc_id)
            if not ids:
                return [], np.zeros((0, 0), dtype=np.float32)
            return ids, np.stack([self._embeddings[c] for c in ids])

    def get_pages(self, doc_id: str) -> list[StoredPage]:
        with self._lock:
            return [p.model_copy() for p in self._pages.get(doc_id, [])]

    def get_pdf(self, doc_id: str) -> bytes | None:
        with self._lock:
            return self._pdfs.get(doc_id)

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._docs.pop(doc_id, None)
            self._pdfs.pop(doc_id, None)
            self._pages.pop(doc_id, None)
            for cid in [c for c, rec in self._chunks.items() if rec.doc_id == doc_id]:
                del self._chunks[cid]
                self._embeddings.pop(cid, None)
            self._bump()

    def list_collections(self, owner_id: str | None = None) -> dict[str, int]:
        with self._lock:
            out: dict[str, int] = {}
            for doc in self._docs.values():
                if owner_id is None or doc.owner_id == owner_id:
                    out[doc.collection] = out.get(doc.collection, 0) + 1
            return dict(sorted(out.items()))

    def assign_unowned(self, owner_id: str) -> int:
        with self._lock:
            owned = {d.sha256 for d in self._docs.values() if d.owner_id == owner_id}
            n = 0
            for doc_id, doc in self._docs.items():
                if doc.owner_id is None and doc.sha256 not in owned:
                    self._docs[doc_id] = doc.model_copy(update={"owner_id": owner_id, "updated_at": now_iso()})
                    owned.add(doc.sha256)
                    n += 1
            self._bump()
            return n

    def total_stored_bytes(self) -> int:
        with self._lock:
            pdfs = sum(len(b) for b in self._pdfs.values())
            pages = sum(len(p.text.encode()) for pages in self._pages.values() for p in pages)
            chunks = sum(len(c.text.encode()) + self._embeddings[c.chunk_id].nbytes for c in self._chunks.values())
            return pdfs + pages + chunks

    def data_version(self) -> str:
        with self._lock:
            return str(self._version)

    def account_store(self) -> AccountStore:
        from evidencerag.storage.accounts import InMemoryAccountStore

        if not hasattr(self, "_accounts"):
            self._accounts = InMemoryAccountStore()
        return self._accounts


def _status_ok(status: str) -> DocumentStatus:  # small helper for typed casts in backends
    return status  # type: ignore[return-value]
