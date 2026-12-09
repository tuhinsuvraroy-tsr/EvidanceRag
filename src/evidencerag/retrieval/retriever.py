"""Retrieval: query → ranked, source-linked chunks.

Data flow (dense):  question → embed (RETRIEVAL_QUERY) → vector store top-k, filtered to *ready*
documents in scope → hydrate chunk rows from Postgres by id → RetrievedChunk with doc/page provenance.

Scores are reported with their type. A cosine score is a similarity, not a probability that the
passage answers the question; the UI must not present it as confidence.
"""

from __future__ import annotations

import logging
import re
import threading
import time

from evidencerag.config import RetrievalChoice, Settings
from evidencerag.embeddings.base import Embedder
from evidencerag.errors import ValidationError
from evidencerag.models import ChunkRecord, DocumentRecord, RetrievalResult, RetrievedChunk
from evidencerag.retrieval.bm25 import BM25Index, reciprocal_rank_fusion
from evidencerag.retrieval.router import choose_retrieval_mode
from evidencerag.storage.repository import MetadataRepository
from evidencerag.storage.vector_store import VectorStore

log = logging.getLogger(__name__)
COLLECTION_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def validate_collection(name: str) -> str:
    if not COLLECTION_RE.match(name or ""):
        raise ValidationError(
            "Collection names use 1–40 lowercase letters, digits, '-' or '_' and start with a letter or digit.",
            code="invalid_collection",
        )
    return name


class Retriever:
    def __init__(
        self, repo: MetadataRepository, vectors: VectorStore, embedder: Embedder, settings: Settings
    ) -> None:
        self._repo = repo
        self._vectors = vectors
        self._embedder = embedder
        self._settings = settings
        self._bm25_cache: dict[tuple[str | None, str], tuple[str, BM25Index]] = {}
        self._bm25_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers

    def _bm25(self, collection: str, owner_id: str | None) -> BM25Index:
        # One index per (owner, collection): term statistics never mix different users' documents.
        key = (owner_id, collection)
        version = self._repo.data_version()
        with self._bm25_lock:
            cached = self._bm25_cache.get(key)
            if cached and cached[0] == version:
                return cached[1]
        chunks = self._repo.list_chunks(collection=collection, owner_id=owner_id)
        index = BM25Index([c.chunk_id for c in chunks], [c.text for c in chunks])
        with self._bm25_lock:
            self._bm25_cache[key] = (version, index)
        return index

    def _scope(self, collection: str, doc_ids: list[str] | None, owner_id: str | None) -> list[DocumentRecord]:
        docs = [d for d in self._repo.list_documents(collection, owner_id) if d.status == "ready"]
        if doc_ids is not None:
            wanted = set(doc_ids)
            docs = [d for d in docs if d.doc_id in wanted]
        return docs

    # ------------------------------------------------------------------ main entry point

    def retrieve(
        self,
        query: str,
        *,
        collection: str,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        mode: RetrievalChoice | None = None,
        owner_id: str | None = None,
    ) -> RetrievalResult:
        """``owner_id`` limits the search to one user's documents (always set by the API)."""
        query = (query or "").strip()
        if not query:
            raise ValidationError("The question is empty.", code="empty_question")
        if len(query) > self._settings.max_question_chars:
            raise ValidationError(
                f"The question is longer than {self._settings.max_question_chars} characters.",
                code="question_too_long",
            )
        validate_collection(collection)
        top_k = top_k or self._settings.top_k
        requested = mode or self._settings.retrieval_mode
        mode_reason = None
        if requested == "auto":
            route = choose_retrieval_mode(query)
            mode, mode_reason = route.mode, route.reason
        else:
            mode = requested
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        docs = self._scope(collection, doc_ids, owner_id)
        timings["scope_ms"] = (time.perf_counter() - t0) * 1000
        if not docs:
            return RetrievalResult(
                query=query, mode=mode, mode_requested=requested, mode_reason=mode_reason, top_k=top_k, chunks=[],
                searched_documents=0, latency_ms=timings,
            )
        docs_by_id = {d.doc_id: d for d in docs}
        scope_ids = list(docs_by_id)
        candidate_k = top_k if mode == "dense" else max(top_k * 4, 20)

        dense_scores: dict[str, float] = {}
        dense_ranking: list[str] = []
        if mode in ("dense", "hybrid"):
            t = time.perf_counter()
            qvec = self._embedder.embed_query(query)
            timings["embed_query_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            matches = self._vectors.query(collection, qvec, candidate_k, doc_ids=scope_ids)
            timings["vector_search_ms"] = (time.perf_counter() - t) * 1000
            dense_ranking = [m.id for m in matches]
            dense_scores = {m.id: m.score for m in matches}

        bm25_scores: dict[str, float] = {}
        bm25_ranking: list[str] = []
        if mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            index = self._bm25(collection, owner_id)
            allowed = {cid for cid in index.ids if cid.rsplit("-", 1)[0] in docs_by_id}
            hits = index.search(query, candidate_k, allowed=allowed)
            timings["bm25_ms"] = (time.perf_counter() - t) * 1000
            bm25_ranking = [cid for cid, _ in hits]
            bm25_scores = dict(hits)

        if mode == "dense":
            ranked = [(cid, dense_scores[cid], "cosine") for cid in dense_ranking]
        elif mode == "bm25":
            ranked = [(cid, bm25_scores[cid], "bm25") for cid in bm25_ranking]
        else:
            fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], k=self._settings.rrf_k)
            ranked = [(cid, score, "rrf") for cid, score in fused]

        t = time.perf_counter()
        ranked = ranked[: top_k * 2]  # a little slack in case some ids are orphans
        rows: dict[str, ChunkRecord] = self._repo.get_chunks([cid for cid, _, _ in ranked])
        timings["hydrate_ms"] = (time.perf_counter() - t) * 1000

        chunks: list[RetrievedChunk] = []
        orphans = 0
        for cid, score, score_type in ranked:
            row = rows.get(cid)
            if row is None or row.doc_id not in docs_by_id:
                orphans += 1
                continue
            doc = docs_by_id[row.doc_id]
            chunks.append(
                RetrievedChunk(
                    rank=len(chunks) + 1,
                    chunk_id=cid,
                    score=float(score),
                    score_type=score_type,  # type: ignore[arg-type]
                    dense_score=dense_scores.get(cid),
                    doc_id=row.doc_id,
                    filename=doc.filename,
                    collection=doc.collection,
                    page_start=row.page_start,
                    page_end=row.page_end,
                    section=row.section,
                    char_start=row.char_start,
                    char_end=row.char_end,
                    text=row.text,
                )
            )
            if len(chunks) == top_k:
                break
        if orphans:
            log.warning("Skipped %d vector hit(s) without a matching chunk row", orphans)
        timings["total_ms"] = sum(v for k, v in timings.items() if k != "total_ms")
        return RetrievalResult(
            query=query,
            mode=mode,
            mode_requested=requested,
            mode_reason=mode_reason,
            top_k=top_k,
            chunks=chunks,
            searched_documents=len(docs),
            max_dense_score=max(dense_scores.values()) if dense_scores else None,
            orphan_vectors_skipped=orphans,
            latency_ms=timings,
        )
