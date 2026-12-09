"""Upload validation — runs before any PDF parser touches the bytes.

Threats handled here: unexpected file types, oversized files, empty files,
malicious filenames / path traversal. Content is checked by magic bytes, not by extension.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass

from evidencerag.errors import UploadRejected

PDF_MAGIC = b"%PDF-"
# The PDF spec lets the header appear within the first 1024 bytes.
MAGIC_SEARCH_WINDOW = 1024
MAX_FILENAME_CHARS = 120


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str  # sanitized display name — never used to build a filesystem path
    sha256: str
    size_bytes: int
    data: bytes

    @property
    def doc_id(self) -> str:
        return self.sha256[:16]


def sanitize_filename(raw: str | None) -> str:
    """Return a safe *display* name. Storage paths are derived from the content hash instead."""
    name = unicodedata.normalize("NFKC", raw or "")
    # Drop any directory components, for both separators ("../../etc/passwd", "C:\\x\\y.pdf").
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    name = re.sub(r"[^\w.\-() \[\]]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    stem = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)
    stem = stem.strip(" .")[: MAX_FILENAME_CHARS - 4].strip(" .") or "document"
    return f"{stem}.pdf"


def validate_upload(data: bytes, filename: str | None, *, max_bytes: int) -> ValidatedUpload:
    if not data:
        raise UploadRejected("The file is empty.", code="empty_file")
    if len(data) > max_bytes:
        raise UploadRejected(
            f"The file is {len(data) / 1_048_576:.1f} MB; the limit is {max_bytes / 1_048_576:.0f} MB.",
            code="file_too_large",
        )
    _, ext = os.path.splitext((filename or "").lower())
    if ext and ext != ".pdf":
        raise UploadRejected(f"Only PDF files are supported (got '{ext}').", code="unsupported_type")
    if data[:MAGIC_SEARCH_WINDOW].find(PDF_MAGIC) == -1:
        raise UploadRejected(
            "The file does not look like a PDF (missing %PDF header).", code="not_a_pdf"
        )
    return ValidatedUpload(
        filename=sanitize_filename(filename),
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        data=data,
    )
