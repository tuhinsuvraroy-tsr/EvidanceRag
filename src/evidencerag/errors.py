"""Domain errors. Each carries a stable ``code`` so the API/UI can show precise, non-leaky messages."""

from __future__ import annotations


class EvidenceRAGError(Exception):
    code = "internal_error"
    http_status = 500

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class ValidationError(EvidenceRAGError):
    code = "invalid_input"
    http_status = 422


class UploadRejected(EvidenceRAGError):
    """The uploaded file failed validation before any parsing happened."""

    code = "upload_rejected"
    http_status = 422


class DuplicateDocument(EvidenceRAGError):
    code = "duplicate_document"
    http_status = 409


class ExtractionError(EvidenceRAGError):
    """The PDF could be opened (or not) but text could not be extracted reliably."""

    code = "extraction_failed"
    http_status = 422


class Unauthorized(EvidenceRAGError):
    code = "unauthorized"
    http_status = 401


class Forbidden(EvidenceRAGError):
    code = "forbidden"
    http_status = 403


class Conflict(EvidenceRAGError):
    code = "conflict"
    http_status = 409


class NotFound(EvidenceRAGError):
    code = "not_found"
    http_status = 404


class ServiceUnavailable(EvidenceRAGError):
    """The API is running but its services could not start (missing setting, unreachable dependency)."""

    code = "service_unavailable"
    http_status = 503


class ConfigurationError(EvidenceRAGError):
    code = "configuration_error"
    http_status = 500


class EmbeddingError(EvidenceRAGError):
    code = "embedding_failed"
    http_status = 503


class IndexInconsistent(EvidenceRAGError):
    code = "index_inconsistent"
    http_status = 503


class ProviderError(EvidenceRAGError):
    """The LLM provider failed (unavailable, timeout, malformed response, missing credentials)."""

    code = "llm_provider_error"
    http_status = 503
