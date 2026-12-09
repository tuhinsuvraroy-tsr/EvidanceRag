"""Document lifecycle: submit → process → ready | failed; delete; reprocess; consistency repair.

Consistency model:
  * Postgres is the source of truth. A document is searchable only when its status is ``ready``,
    and retrieval always filters vector hits to ready documents — so a half-written document is
    never returned even if some of its vectors already reached Pinecone.
  * Chunk embeddings are stored in Postgres, so Pinecone can be rebuilt without re-embedding.
  * ``reconcile()`` (run at start-up and on demand) repairs every interruption point:
      - documents stuck in pending/processing (process died)  → failed("interrupted"), vectors removed
      - documents stuck in deleting                            → deletion completed
      - vectors whose document is missing / not ready          → deleted (orphans)
      - ready documents with missing vectors                   → re-upserted from stored embeddings
      - ready documents embedded with a *different* model      → failed("embedding_model_changed"); their stored
                                                                 vectors are never copied into the index (mixing
                                                                 vector spaces gives meaningless scores silently)
"""

from __future__ import annotations

import hashlib
import logging
import time

import numpy as np
import pymupdf
from pydantic import BaseModel, Field

from evidencerag.chunking.chunker import chunk_document
from evidencerag.chunking.tokenizer import TokenCounter
from evidencerag.config import ChunkingConfig, Settings
from evidencerag.embeddings.base import Embedder
from evidencerag.errors import DuplicateDocument, EvidenceRAGError, NotFound, UploadRejected, ValidationError
from evidencerag.ingestion.pdf_extractor import extract_pdf
from evidencerag.ingestion.validation import validate_upload
from evidencerag.models import DocumentRecord, StoredPage
from evidencerag.retrieval.retriever import validate_collection
from evidencerag.storage.repository import MetadataRepository, now_iso
from evidencerag.storage.vector_store import VectorItem, VectorStore

log = logging.getLogger(__name__)


# Failures that re-embedding can fix (quota, outage, model change, restart) — see ``reembed_outdated``.
REEMBEDDABLE_ERRORS = {"embedding_model_changed", "embedding_rate_limited", "embedding_failed",
                       "embedding_quota_exhausted", "interrupted"}


class ConsistencyReport(BaseModel):
    interrupted_marked_failed: list[str] = Field(default_factory=list)
    embedding_model_changed: list[str] = Field(default_factory=list)
    deletions_completed: list[str] = Field(default_factory=list)
    orphan_vectors_deleted: int = 0
    documents_reindexed: list[str] = Field(default_factory=list)
    consistent: bool = True
    checked_at: str = Field(default_factory=now_iso)


class DocumentService:
    def __init__(
        self,
        repo: MetadataRepository,
        vectors: VectorStore,
        embedder: Embedder,
        counter: TokenCounter,
        settings: Settings,
        *,
        visibility_timeout_s: float = 30.0,
    ) -> None:
        self._repo = repo
        self._vectors = vectors
        self._embedder = embedder
        self._counter = counter
        self._settings = settings
        self._visibility_timeout_s = visibility_timeout_s

    # ------------------------------------------------------------------ queries

    def list(self, collection: str | None = None, owner_id: str | None = None) -> list[DocumentRecord]:
        return self._repo.list_documents(collection, owner_id)

    def get(self, doc_id: str) -> DocumentRecord:
        doc = self._repo.get_document(doc_id)
        if doc is None:
            raise NotFound("Document not found.")
        return doc

    def pages(self, doc_id: str) -> list[StoredPage]:
        self.get(doc_id)
        return self._repo.get_pages(doc_id)

    def original_pdf(self, doc_id: str) -> bytes:
        """The uploaded file exactly as received (for the in-app viewer and download)."""
        self.get(doc_id)
        data = self._repo.get_pdf(doc_id)
        if data is None:
            raise NotFound("Original file not available.")
        return data

    def render_page(self, doc_id: str, page_number: int, *, zoom: float = 1.5) -> bytes:
        """Render one page of the stored original PDF to PNG (citation navigation)."""
        doc = self.get(doc_id)
        if not doc.page_count or not 1 <= page_number <= doc.page_count:
            raise NotFound("Page not found.")
        data = self._repo.get_pdf(doc_id)
        if data is None:
            raise NotFound("Original file not available.")
        zoom = max(0.5, min(zoom, 3.0))
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            pixmap = pdf[page_number - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            return pixmap.tobytes("png")

    def collections(self, owner_id: str | None = None) -> dict[str, int]:
        return self._repo.list_collections(owner_id)

    def claim_unowned(self, owner_id: str) -> int:
        """Assign documents uploaded before user accounts existed to one user."""
        return self._repo.assign_unowned(owner_id)

    # ------------------------------------------------------------------ submit / process

    def submit(
        self, filename: str | None, data: bytes, collection: str = "default", owner_id: str | None = None
    ) -> DocumentRecord:
        """Validate and register an upload (status=pending). Parsing happens in ``process``."""
        validate_collection(collection)
        upload = validate_upload(data, filename, max_bytes=self._settings.max_upload_bytes)
        existing = self._repo.find_by_sha(upload.sha256, owner_id)
        if existing is not None:
            raise DuplicateDocument(
                f"This file was already uploaded as '{existing.filename}' in collection '{existing.collection}'."
            )
        if owner_id is not None and self._repo.count_documents(owner_id) >= self._settings.max_documents_per_user:
            raise UploadRejected(
                f"You have reached the limit of {self._settings.max_documents_per_user} documents. "
                "Delete some to upload more.", code="document_limit")
        if self._repo.count_documents() >= self._settings.max_documents:
            raise UploadRejected(
                f"The document limit ({self._settings.max_documents}) has been reached.", code="document_limit"
            )
        budget = self._settings.max_total_storage_mb * 1024 * 1024
        # Stored size ≈ PDF + extracted text + embeddings; 2× the PDF is a conservative estimate.
        if self._repo.total_stored_bytes() + 2 * upload.size_bytes > budget:
            raise UploadRejected(
                f"Storage limit reached ({self._settings.max_total_storage_mb} MB). Delete documents to make room.",
                code="storage_limit",
            )
        now = now_iso()
        # Two users may upload the same file: each gets their own copy, so the id includes the owner.
        doc_id = upload.doc_id if owner_id is None else hashlib.sha256(
            f"{owner_id}:{upload.sha256}".encode()).hexdigest()[:16]
        record = DocumentRecord(
            doc_id=doc_id,
            collection=collection,
            owner_id=owner_id,
            filename=upload.filename,
            sha256=upload.sha256,
            size_bytes=upload.size_bytes,
            status="pending",
            chunk_config=self._settings.chunking.model_dump(),
            embedding_fingerprint=self._embedder.info.fingerprint,
            created_at=now,
            updated_at=now,
        )
        self._repo.create_document(record, upload.data)
        log.info("Registered document %s (%d bytes) in collection %s", record.doc_id, record.size_bytes, collection)
        return record

    def process(self, doc_id: str, chunking: ChunkingConfig | None = None) -> DocumentRecord:
        doc = self.get(doc_id)
        chunking = chunking or self._settings.chunking
        timings: dict[str, float] = {}
        self._repo.update_document(doc_id, status="processing", error_code=None, error_message=None)
        try:
            data = self._repo.get_pdf(doc_id)
            if data is None:
                raise NotFound("Original file not available.")

            t = time.perf_counter()
            extracted = extract_pdf(data, max_pages=self._settings.max_pages)
            timings["extract_ms"] = (time.perf_counter() - t) * 1000
            self._repo.save_pages(doc_id, extracted)

            t = time.perf_counter()
            drafts = chunk_document(extracted, chunking, self._counter)
            timings["chunk_ms"] = (time.perf_counter() - t) * 1000
            if not drafts:
                raise EvidenceRAGError("No text chunks could be produced.", code="no_chunks")

            t = time.perf_counter()
            vectors = self._embedder.embed_documents([d.text for d in drafts])
            timings["embed_ms"] = (time.perf_counter() - t) * 1000

            t = time.perf_counter()
            records = self._repo.replace_chunks(doc_id, drafts, vectors)
            self._remove_vectors(doc.collection, doc_id)  # reprocessing: drop stale vectors first
            # All-zero rows: passages the embedding provider refused (content screening). They stay in
            # Postgres (keyword search, citations) but are not put in the vector index.
            items = [
                VectorItem(r.chunk_id, v, {"doc_id": doc_id, "page_start": r.page_start,
                                           "page_end": r.page_end, "ordinal": r.ordinal})
                for r, v in zip(records, vectors, strict=True) if np.any(v)
            ]
            self._vectors.upsert(doc.collection, items)
            visible = self._wait_until_visible(doc.collection, doc_id, len(items))
            timings["index_ms"] = (time.perf_counter() - t) * 1000

            warnings = list(extracted.warnings)
            if extracted.removed_header_footer_blocks:
                warnings.append(f"Removed {extracted.removed_header_footer_blocks} running header/footer block(s).")
            if not visible:
                warnings.append("Search index is still catching up; results may be incomplete for a few seconds.")
            if len(items) < len(records):
                warnings.append(f"{len(records) - len(items)} passage(s) were rejected by the embedding provider's "
                                "content filter; they are found by keyword search only.")
            self._repo.update_document(
                doc_id,
                status="ready",
                page_count=len(extracted.pages),
                title=extracted.title,
                author=extracted.author,
                n_chunks=len(records),
                text_chars=len(extracted.text),
                warnings=warnings,
                chunk_config=chunking.model_dump(),
                embedding_fingerprint=self._embedder.info.fingerprint,
                timings={k: round(v, 1) for k, v in timings.items()},
            )
            log.info("Document %s ready: %d pages, %d chunks", doc_id, len(extracted.pages), len(records))
        except EvidenceRAGError as exc:
            self._fail(doc, exc.code, exc.message, timings)
        except Exception as exc:  # never leave a document stuck in "processing"
            log.exception("Unexpected failure processing %s", doc_id)
            self._fail(doc, "internal_error", f"Unexpected error ({type(exc).__name__}).", timings)
        return self.get(doc_id)

    def _fail(self, doc: DocumentRecord, code: str, message: str, timings: dict[str, float]) -> None:
        log.warning("Document %s failed: %s", doc.doc_id, code)
        try:
            self._remove_vectors(doc.collection, doc.doc_id)
        except Exception:
            log.exception("Could not remove vectors of failed document %s (reconcile will retry)", doc.doc_id)
        self._repo.update_document(
            doc.doc_id, status="failed", error_code=code, error_message=message, n_chunks=0,
            timings={k: round(v, 1) for k, v in timings.items()},
        )

    def _wait_until_visible(self, collection: str, doc_id: str, expected: int) -> bool:
        deadline = time.monotonic() + self._visibility_timeout_s
        while True:
            if len(self._vectors.list_ids(collection, prefix=f"{doc_id}-")) >= expected:
                return True
            if time.monotonic() > deadline:
                return False
            time.sleep(1.0)

    def _remove_vectors(self, collection: str, doc_id: str) -> int:
        ids = self._vectors.list_ids(collection, prefix=f"{doc_id}-")
        if ids:
            self._vectors.delete_ids(collection, ids)
        return len(ids)

    def reprocess(self, doc_id: str) -> DocumentRecord:
        doc = self.get(doc_id)
        if doc.status in ("processing", "deleting"):
            raise ValidationError(f"Document is currently {doc.status}.", code="document_busy")
        return self.process(doc_id)

    # ------------------------------------------------------------------ delete

    def delete(self, doc_id: str) -> None:
        """Delete vectors first, then rows (cascade removes PDF, pages, chunks, embeddings).

        If the process dies in between, the document stays in status 'deleting' and is invisible to
        retrieval; ``reconcile`` completes the deletion.
        """
        doc = self.get(doc_id)
        self._repo.update_document(doc_id, status="deleting")
        self._remove_vectors(doc.collection, doc_id)
        self._repo.delete_document(doc_id)
        log.info("Deleted document %s", doc_id)

    # ------------------------------------------------------------------ consistency

    def reconcile(self, *, startup: bool = False) -> ConsistencyReport:
        report = ConsistencyReport()
        docs = self._repo.list_documents()
        for doc in docs:
            if doc.status == "deleting":
                self.delete(doc.doc_id)
                report.deletions_completed.append(doc.doc_id)
            elif startup and doc.status in ("pending", "processing"):
                self._fail(doc, "interrupted", "Processing was interrupted (server restart). Reprocess the document.", {})
                report.interrupted_marked_failed.append(doc.doc_id)
            elif doc.status == "ready" and doc.embedding_fingerprint != self._embedder.info.fingerprint:
                self._fail(doc, "embedding_model_changed", "This document was indexed with a different embedding "
                           "model. Reprocess it to make it searchable again.", {})
                report.embedding_model_changed.append(doc.doc_id)

        ready = {d.doc_id: d for d in self._repo.list_documents() if d.status == "ready"}
        busy = {d.doc_id for d in self._repo.list_documents() if d.status in ("pending", "processing")}
        namespaces = set(self._vectors.namespace_counts()) | {d.collection for d in ready.values()}
        for namespace in namespaces:
            ids = self._vectors.list_ids(namespace)
            by_doc: dict[str, list[str]] = {}
            for vid in ids:
                by_doc.setdefault(vid.rsplit("-", 1)[0], []).append(vid)
            orphans = [
                vid for did, vids in by_doc.items()
                if did not in busy and (did not in ready or ready[did].collection != namespace)
                for vid in vids
            ]
            if orphans:
                self._vectors.delete_ids(namespace, orphans)
                report.orphan_vectors_deleted += len(orphans)
            for did, doc in ready.items():
                if doc.collection == namespace and len(by_doc.get(did, [])) != doc.n_chunks:
                    if len(by_doc.get(did, [])) == self._indexable_count(doc):
                        continue  # passages refused by the embedding provider are never indexed
                    self._reindex_from_stored(doc)
                    report.documents_reindexed.append(did)
        report.consistent = not (
            report.interrupted_marked_failed or report.embedding_model_changed or report.deletions_completed
            or report.orphan_vectors_deleted or report.documents_reindexed
        )
        return report

    def _indexable_count(self, doc: DocumentRecord) -> int:
        _, vectors = self._repo.get_embeddings(doc.doc_id)
        return int(np.count_nonzero(np.any(vectors, axis=1))) if len(vectors) else 0

    def _reindex_from_stored(self, doc: DocumentRecord) -> None:
        """Re-upsert a document's vectors from embeddings stored in Postgres (no re-embedding cost)."""
        ids, vectors = self._repo.get_embeddings(doc.doc_id)
        chunks = self._repo.get_chunks(ids)
        self._remove_vectors(doc.collection, doc.doc_id)
        self._vectors.upsert(
            doc.collection,
            [
                VectorItem(cid, vec, {"doc_id": doc.doc_id, "page_start": chunks[cid].page_start,
                                      "page_end": chunks[cid].page_end, "ordinal": chunks[cid].ordinal})
                for cid, vec in zip(ids, vectors, strict=True)
                if cid in chunks and np.any(vec)
            ],
        )

    def reembed_outdated(self) -> list[tuple[str, str]]:
        """Re-embed every document that is stale (other embedding model) or failed for a fixable reason."""
        current = self._embedder.info.fingerprint
        results = []
        for doc in self._repo.list_documents():
            stale = doc.status == "ready" and doc.embedding_fingerprint != current
            fixable = doc.status == "failed" and doc.error_code in REEMBEDDABLE_ERRORS
            if stale or fixable:
                done = self.process(doc.doc_id)
                results.append((doc.doc_id, done.status if done.status == "ready" else f"failed: {done.error_code}"))
        return results

    def rebuild_index(self) -> list[str]:
        rebuilt = []
        for doc in self._repo.list_documents():
            if doc.status == "ready":
                if doc.embedding_fingerprint != self._embedder.info.fingerprint:
                    self.process(doc.doc_id)  # different embedder: must re-embed
                else:
                    self._reindex_from_stored(doc)
                rebuilt.append(doc.doc_id)
        return rebuilt
