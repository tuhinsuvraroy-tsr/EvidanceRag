"""Builds small PDFs with known content on known pages (test fixtures, generated — nothing committed)."""

from __future__ import annotations

import pymupdf

A4 = (595, 842)


def _page(doc: pymupdf.Document) -> pymupdf.Page:
    return doc.new_page(width=A4[0], height=A4[1])


def _box(page: pymupdf.Page, rect: tuple[float, float, float, float], text: str, size: float = 10) -> None:
    overflow = page.insert_textbox(pymupdf.Rect(*rect), text, fontsize=size, fontname="helv")
    assert overflow >= 0, f"text did not fit in box (overflow {overflow})"


def single_column_pdf(pages: list[str], *, header: str | None = None, footer_numbers: bool = False,
                      title: str | None = None) -> bytes:
    doc = pymupdf.open()
    for i, text in enumerate(pages, start=1):
        page = _page(doc)
        if header:
            _box(page, (50, 20, 545, 45), header, 8)
        _box(page, (50, 80, 545, 780), text)
        if footer_numbers:
            _box(page, (280, 805, 320, 830), str(i), 8)
    if title:
        doc.set_metadata({"title": title, "author": "Test Author"})
    data = doc.tobytes()
    doc.close()
    return data


def two_column_pdf(title: str, left: str, right: str) -> bytes:
    """A page with a full-width title, then two columns. Reading order must be title, left, right."""
    doc = pymupdf.open()
    page = _page(doc)
    _box(page, (50, 40, 545, 70), title, 14)
    # Left column split into two blocks, right column into two blocks (realistic paragraph blocks).
    l1, l2 = left.split("\n\n")
    r1, r2 = right.split("\n\n")
    _box(page, (50, 100, 290, 300), l1)
    _box(page, (50, 320, 290, 520), l2)
    _box(page, (305, 100, 545, 300), r1)
    _box(page, (305, 320, 545, 520), r2)
    data = doc.tobytes()
    doc.close()
    return data


def encrypted_pdf(text: str = "secret content") -> bytes:
    doc = pymupdf.open()
    _box(_page(doc), (50, 80, 545, 780), text)
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user-pw", owner_pw="owner-pw")
    doc.close()
    return data


def image_only_pdf() -> bytes:
    """No text layer at all (stands in for a scanned document)."""
    doc = pymupdf.open()
    page = _page(doc)
    page.draw_rect(pymupdf.Rect(100, 100, 400, 400), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    data = doc.tobytes()
    doc.close()
    return data


PAPER_PAGES = [
    "Retrieval Benchmarks for Scientific QA\n\nAbstract\n\nWe study dense retrieval for scientific question "
    "answering. Our method, EviDense, improves Recall@5 on the SciQA-Lite benchmark.",
    "2 Method\n\nEviDense encodes passages with a bi-encoder and indexes them for exact inner-product search. "
    "Passages are split into chunks of 256 tokens with an overlap of 32 tokens. "
    "The encoder was fine-tuned for 3 epochs with a learning rate of 2e-5 on 4 GPUs.",
    "3 Experiments\n\nWe evaluate on SciQA-Lite, which contains 1,200 questions over 300 papers. "
    "EviDense reaches a Recall@5 of 0.81, compared with 0.64 for BM25. "
    "The main limitation is that tables and equations are linearised poorly.",
    "References\n\n[1] Robertson and Zaragoza. The probabilistic relevance framework: BM25 and beyond. 2009.\n"
    "[2] Karpukhin et al. Dense passage retrieval for open-domain question answering. 2020.",
]


def research_paper_pdf() -> bytes:
    return single_column_pdf(PAPER_PAGES, header="Preprint - Under review", footer_numbers=True,
                             title="Retrieval Benchmarks for Scientific QA")
