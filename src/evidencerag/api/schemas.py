"""Request/response schemas for the HTTP API (application logic lives in services/)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from evidencerag.config import RetrievalChoice
from evidencerag.services.qa import AnswerResult


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    collection: str = "default"
    doc_ids: list[str] | None = Field(None, max_length=200)
    top_k: int | None = Field(None, ge=1, le=20)
    mode: RetrievalChoice | None = None  # "auto" lets the router pick per question
    # /api/ask only: add the question to this chat; omit to start a new chat.
    conversation_id: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")
    # /api/ask only: "provider:model" to try first (see /api/models); omit for automatic choice.
    model: str | None = Field(None, max_length=120)


class AskResponse(AnswerResult):
    conversation_id: str
    message_id: int


class LoginRequest(BaseModel):
    login: str = Field(..., min_length=1, max_length=320, description="Username or e-mail address")
    password: str = Field(..., min_length=1, max_length=256)


class GoogleLoginRequest(BaseModel):
    credential: str = Field(..., min_length=20, max_length=8192, description="Google ID token (JWT)")


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    email: str = Field(..., min_length=1, max_length=320)
    password: str = Field(..., min_length=1, max_length=256)
    signup_code: str | None = Field(None, max_length=256)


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
