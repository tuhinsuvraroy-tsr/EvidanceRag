"""Request/response schemas for the HTTP API (application logic lives in services/)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from evidencerag.config import RetrievalMode


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    collection: str = "default"
    doc_ids: list[str] | None = Field(None, max_length=200)
    top_k: int | None = Field(None, ge=1, le=20)
    mode: RetrievalMode | None = None


class UploadItemResult(BaseModel):
    filename: str
    accepted: bool
    doc_id: str | None = None
    status: str | None = None
    error_code: str | None = None
    error_message: str | None = None


class UploadResponse(BaseModel):
    collection: str
    results: list[UploadItemResult]


class PageResponse(BaseModel):
    doc_id: str
    page_number: int
    page_label: str
    has_text: bool
    layout: str
    text: str


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
