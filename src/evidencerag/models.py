"""Core data model shared by ingestion, storage, retrieval, generation and evaluation.

Provenance invariant: every chunk is an exact substring of its document's text
(``document_text[char_start:char_end] == chunk.text``) and every character offset maps to exactly
one page. That is what lets a citation be traced back to a page without trusting the LLM.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocumentStatus = Literal["pending", "processing", "ready", "failed", "deleting"]


# --------------------------------------------------------------------------- ingestion


class Paragraph(BaseModel):
    """A text block after layout ordering and cleaning, positioned in document coordinates."""

    page_index: int
    char_start: int
    char_end: int
    section: str | None = None
    is_heading: bool = False


class PageText(BaseModel):
    page_index: int  # 0-based physical index (PyMuPDF page.number)
    page_number: int  # 1-based physical page number shown to users
    page_label: str = ""  # printed label from the PDF (e.g. "vii"), if the PDF defines one
    char_start: int  # offsets into ExtractedDocument.text
    char_end: int
    has_text: bool
    layout: Literal["single_column", "two_column", "empty"] = "single_column"


class ExtractedDocument(BaseModel):
    text: str
    pages: list[PageText]
    paragraphs: list[Paragraph]
    title: str | None = None
    author: str | None = None
    pdf_metadata: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    removed_header_footer_blocks: int = 0

    def page_of_offset(self, offset: int) -> PageText:
        """Page that contains character ``offset``.

        Page separators ("\\n\\n") map to the following page; chunks never start or end on a
        separator, so chunk page ranges are exact.
        """
        for page in self.pages:
            if offset < page.char_end:
                return page
        return self.pages[-1]


# --------------------------------------------------------------------------- chunking


class ChunkDraft(BaseModel):
    """A chunk before it is persisted (no chunk_id yet)."""

    ordinal: int
    char_start: int
    char_end: int
    page_start: int  # 1-based page numbers (inclusive)
    page_end: int
    text: str
    n_tokens: int
    section: str | None = None


# --------------------------------------------------------------------------- storage


class DocumentRecord(BaseModel):
    doc_id: str
    collection: str
    owner_id: str | None = None  # user who uploaded it; None only for CLI/evaluation documents
    filename: str
    sha256: str
    size_bytes: int
    page_count: int | None = None
    title: str | None = None
    author: str | None = None
    status: DocumentStatus
    error_code: str | None = None
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    n_chunks: int = 0
    text_chars: int = 0
    chunk_config: dict | None = None
    embedding_fingerprint: str | None = None
    timings: dict[str, float] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class StoredPage(BaseModel):
    doc_id: str
    page_number: int
    page_label: str = ""
    char_start: int
    char_end: int
    has_text: bool
    layout: str
    text: str


def make_chunk_id(doc_id: str, ordinal: int) -> str:
    """Stable chunk id shared by Postgres and Pinecone; the doc prefix enables prefix listing/deletion."""
    return f"{doc_id}-{ordinal:05d}"


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    ordinal: int
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    text: str
    n_tokens: int
    section: str | None = None


# --------------------------------------------------------------------------- accounts / chats


class User(BaseModel):
    user_id: str
    username: str
    email: str | None = None  # None only for accounts created before e-mail sign-in existed
    created_at: str


class Conversation(BaseModel):
    conv_id: str
    title: str
    created_at: str
    updated_at: str
    n_messages: int = 0


class ChatMessage(BaseModel):
    message_id: int
    conv_id: str
    question: str
    result: dict  # the full AnswerResult as returned by /api/ask (answer, citations, evidence)
    created_at: str


# --------------------------------------------------------------------------- retrieval


ScoreType = Literal["cosine", "bm25", "rrf"]


class RetrievedChunk(BaseModel):
    rank: int  # 1-based
    chunk_id: str
    score: float
    score_type: ScoreType
    dense_score: float | None = None  # cosine similarity, when available (used by the abstention gate)
    doc_id: str
    filename: str
    collection: str
    page_start: int
    page_end: int
    section: str | None = None
    char_start: int
    char_end: int
    text: str


class RetrievalResult(BaseModel):
    query: str
    mode: str  # the method actually used
    mode_requested: str | None = None  # "auto" when the router chose ``mode``
    mode_reason: str | None = None  # the router's one-sentence explanation
    top_k: int
    chunks: list[RetrievedChunk]
    searched_documents: int
    searched_chunks: int | None = None
    # Highest cosine similarity among dense candidates (drives the optional abstention gate).
    max_dense_score: float | None = None
    orphan_vectors_skipped: int = 0  # vector hits with no matching chunk row (consistency signal)
    latency_ms: dict[str, float] = Field(default_factory=dict)
