"""PDF text extraction with page-level provenance (PyMuPDF).

Pipeline per document:
  open (bytes only — never a user-controlled path) → reject encrypted / empty / too many pages
  → text blocks per page → drop running headers/footers → column-aware reading order
  → clean each block → assemble one document string with page and paragraph offsets.

Successful extraction is NOT proof of faithful representation: equations, tables and figure text
are linearised imperfectly. Warnings are attached to the document so the UI can surface them.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import pymupdf

from evidencerag.errors import ExtractionError
from evidencerag.ingestion.layout import (
    Block,
    RawPage,
    detect_heading,
    order_blocks,
    remove_repeating_margin_blocks,
)
from evidencerag.models import ExtractedDocument, PageText, Paragraph

log = logging.getLogger(__name__)

# Text blocks, with hyphenated line-breaks re-joined ("retrie-\nval" -> "retrieval").
_TEXT_FLAGS = pymupdf.TEXTFLAGS_BLOCKS | pymupdf.TEXT_DEHYPHENATE
PAGE_SEPARATOR = "\n\n"
PARAGRAPH_SEPARATOR = "\n\n"
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f­￾￿]")
_SPACES_RE = re.compile(r"[ \t  -​　]+")


def clean_block_text(text: str) -> str:
    """Normalise one text block into a single paragraph string.

    NFKC folds ligatures (ﬁ→fi) and mathematical alphanumerics (𝑥→x) so they match query text.
    Line breaks inside a block are layout wrapping, not meaning, so they become spaces.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r", "\n")
    text = " ".join(line.strip() for line in text.split("\n"))
    return _SPACES_RE.sub(" ", text).strip()


def _open(data: bytes) -> pymupdf.Document:
    try:
        return pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types for corrupt input
        raise ExtractionError("The PDF is corrupt or could not be parsed.", code="corrupt_pdf") from exc


def _read_raw_pages(doc: pymupdf.Document) -> list[RawPage]:
    pages: list[RawPage] = []
    for page in doc:
        try:
            label = page.get_label() or ""
        except Exception:
            label = ""
        raw = RawPage(index=page.number, label=label, width=page.rect.width, height=page.rect.height)
        for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks", flags=_TEXT_FLAGS):
            if block_type == 0 and text.strip():
                raw.blocks.append(Block(x0, y0, x1, y1, text))
        pages.append(raw)
    return pages


def extract_pdf(data: bytes, *, max_pages: int) -> ExtractedDocument:
    doc = _open(data)
    try:
        if doc.needs_pass:
            raise ExtractionError(
                "The PDF is password-protected. Remove the password and upload it again.",
                code="encrypted_pdf",
            )
        if doc.page_count == 0:
            raise ExtractionError("The PDF has no pages.", code="empty_pdf")
        if doc.page_count > max_pages:
            raise ExtractionError(
                f"The PDF has {doc.page_count} pages; the limit is {max_pages}.", code="too_many_pages"
            )
        try:
            raw_pages = _read_raw_pages(doc)
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError("Text extraction failed inside the PDF parser.", code="corrupt_pdf") from exc
        metadata = {k: str(v) for k, v in (doc.metadata or {}).items() if v}
    finally:
        doc.close()

    removed = remove_repeating_margin_blocks(raw_pages)

    parts: list[str] = []
    cursor = 0
    pages: list[PageText] = []
    paragraphs: list[Paragraph] = []
    section: str | None = None
    for raw in raw_pages:
        ordered, layout = order_blocks(raw.blocks, raw.width)
        if pages:  # separator between pages
            parts.append(PAGE_SEPARATOR)
            cursor += len(PAGE_SEPARATOR)
        page_start = cursor
        first_on_page = True
        for block in ordered:
            text = clean_block_text(block.text)
            if not text:
                continue
            if not first_on_page:
                parts.append(PARAGRAPH_SEPARATOR)
                cursor += len(PARAGRAPH_SEPARATOR)
            first_on_page = False
            heading = detect_heading(text)
            if heading:
                section = heading
            paragraphs.append(
                Paragraph(
                    page_index=raw.index,
                    char_start=cursor,
                    char_end=cursor + len(text),
                    section=section,
                    is_heading=heading is not None,
                )
            )
            parts.append(text)
            cursor += len(text)
        has_text = cursor > page_start
        pages.append(
            PageText(
                page_index=raw.index,
                page_number=raw.index + 1,
                page_label=raw.label,
                char_start=page_start,
                char_end=cursor,
                has_text=has_text,
                layout=layout if has_text else "empty",
            )
        )

    full_text = "".join(parts)
    if not full_text.strip():
        raise ExtractionError(
            "No extractable text was found. The PDF is probably scanned images; OCR is not supported yet.",
            code="no_text_layer",
        )

    warnings: list[str] = []
    empty_pages = [p.page_number for p in pages if not p.has_text]
    if empty_pages:
        shown = ", ".join(map(str, empty_pages[:10])) + ("…" if len(empty_pages) > 10 else "")
        warnings.append(f"{len(empty_pages)} page(s) contain no extractable text (pages {shown}).")
    if any(p.layout == "two_column" for p in pages):
        warnings.append("Two-column layout detected; reading order was reconstructed heuristically.")

    title = metadata.get("title") or None
    if not title and paragraphs and paragraphs[0].page_index == 0:
        first = full_text[paragraphs[0].char_start : paragraphs[0].char_end]
        title = first if len(first) <= 200 else None

    return ExtractedDocument(
        text=full_text,
        pages=pages,
        paragraphs=paragraphs,
        title=title,
        author=metadata.get("author") or None,
        pdf_metadata=metadata,
        warnings=warnings,
        removed_header_footer_blocks=removed,
    )
