import pytest

from evidencerag.errors import ExtractionError, UploadRejected
from evidencerag.ingestion.layout import (
    Block,
    RawPage,
    detect_heading,
    order_blocks,
    remove_repeating_margin_blocks,
)
from evidencerag.ingestion.pdf_extractor import clean_block_text, extract_pdf
from evidencerag.ingestion.validation import sanitize_filename, validate_upload
from tests import pdf_factory as pf

# ----------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("paper.pdf", "paper.pdf"),
        ("../../etc/passwd", "passwd.pdf"),
        ("..\\..\\windows\\system32\\evil.pdf", "evil.pdf"),
        ("a\x00b\x1fc.pdf", "abc.pdf"),
        ("<script>alert(1)</script>.pdf", "script_.pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
        ("....pdf", "document.pdf"),
        ("x" * 500 + ".pdf", "x" * 116 + ".pdf"),
    ],
)
def test_sanitize_filename_strips_paths_and_unsafe_chars(raw, expected):
    assert sanitize_filename(raw) == expected


def test_validate_upload_accepts_pdf_and_hashes_content():
    data = pf.single_column_pdf(["hello world"])
    upload = validate_upload(data, "My Paper.pdf", max_bytes=10_000_000)
    assert upload.filename == "My Paper.pdf"
    assert len(upload.sha256) == 64 and upload.doc_id == upload.sha256[:16]


@pytest.mark.parametrize(
    "data, name, code",
    [
        (b"", "a.pdf", "empty_file"),
        (b"MZ\x90\x00 not a pdf", "a.pdf", "not_a_pdf"),
        (b"%PDF-1.7 ...", "malware.exe", "unsupported_type"),
        (b"%PDF-" + b"0" * 2000, "big.pdf", "file_too_large"),
    ],
)
def test_validate_upload_rejects(data, name, code):
    with pytest.raises(UploadRejected) as exc:
        validate_upload(data, name, max_bytes=1000)
    assert exc.value.code == code


# ----------------------------------------------------------------------------- layout


def test_two_column_blocks_are_read_left_column_first():
    w = 595
    title = Block(50, 40, 545, 70, "Title")
    l1, l2 = Block(50, 100, 290, 300, "L1"), Block(50, 320, 290, 520, "L2")
    r1, r2 = Block(305, 100, 545, 300, "R1"), Block(305, 320, 545, 520, "R2")
    ordered, layout = order_blocks([r2, l2, title, r1, l1], w)
    assert layout == "two_column"
    assert [b.text for b in ordered] == ["Title", "L1", "L2", "R1", "R2"]


def test_single_column_sorted_top_to_bottom():
    blocks = [Block(50, 300, 545, 320, "second"), Block(50, 100, 545, 120, "first")]
    ordered, layout = order_blocks(blocks, 595)
    assert layout == "single_column" and [b.text for b in ordered] == ["first", "second"]


def test_repeating_headers_and_page_numbers_removed():
    pages = []
    for i in range(4):
        pages.append(RawPage(i, "", 595, 842, [
            Block(50, 20, 545, 40, f"Journal of Tests, vol. {i}"),  # repeats (digits ignored)
            Block(50, 100, 545, 700, f"Body text {i}"),
            Block(280, 810, 320, 830, str(i + 1)),  # bare page number
        ]))
    removed = remove_repeating_margin_blocks(pages)
    assert removed == 8
    assert all(len(p.blocks) == 1 and p.blocks[0].text.startswith("Body") for p in pages)


@pytest.mark.parametrize(
    "text, is_heading",
    [("3 Experiments", True), ("2.1 Training Details", True), ("Abstract", True), ("References", True),
     ("IV. Results", True), ("We trained the model for 3 epochs.", False), ("1. We propose a method.", False),
     ("x" * 120, False)],
)
def test_detect_heading(text, is_heading):
    assert (detect_heading(text) is not None) == is_heading


def test_clean_block_text_normalises_ligatures_and_wrapping():
    assert clean_block_text("efﬁcient re-\ntrieval\nsystem  here") == "efficient re- trieval system here"


# ----------------------------------------------------------------------------- extraction


def test_extract_preserves_page_provenance():
    doc = extract_pdf(pf.single_column_pdf(["alpha page one", "beta page two", "gamma page three"]), max_pages=10)
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    for page, word in zip(doc.pages, ["alpha", "beta", "gamma"], strict=True):
        assert word in doc.text[page.char_start : page.char_end]
        assert doc.page_of_offset(page.char_start).page_number == page.page_number


def test_extract_two_column_reading_order():
    left = "Left column first paragraph about methods.\n\nLeft column second paragraph about data."
    right = "Right column first paragraph about results.\n\nRight column second paragraph about limits."
    doc = extract_pdf(pf.two_column_pdf("A Two Column Paper", left, right), max_pages=5)
    order = [doc.text.index(s) for s in ("A Two Column", "about methods", "about data", "about results", "about limits")]
    assert order == sorted(order)
    assert doc.pages[0].layout == "two_column"


def test_extract_removes_headers_and_detects_sections():
    doc = extract_pdf(pf.research_paper_pdf(), max_pages=10)
    assert "Preprint - Under review" not in doc.text
    assert doc.removed_header_footer_blocks >= 4
    assert doc.title == "Retrieval Benchmarks for Scientific QA"
    sections = {p.section for p in doc.paragraphs}
    assert {"2 Method", "3 Experiments", "References"} <= sections


def test_extract_rejects_encrypted():
    with pytest.raises(ExtractionError) as exc:
        extract_pdf(pf.encrypted_pdf(), max_pages=5)
    assert exc.value.code == "encrypted_pdf"


def test_extract_rejects_scanned_without_text():
    with pytest.raises(ExtractionError) as exc:
        extract_pdf(pf.image_only_pdf(), max_pages=5)
    assert exc.value.code == "no_text_layer"


def test_extract_rejects_corrupt_and_oversized():
    with pytest.raises(ExtractionError) as exc:
        extract_pdf(b"%PDF-1.7\n garbage that is not a pdf", max_pages=5)
    assert exc.value.code == "corrupt_pdf"
    with pytest.raises(ExtractionError) as exc:
        extract_pdf(pf.single_column_pdf(["a", "b", "c"]), max_pages=2)
    assert exc.value.code == "too_many_pages"


def test_extract_warns_about_empty_pages():
    doc = extract_pdf(pf.single_column_pdf(["has text", " ", "more text"]), max_pages=5)
    assert not doc.pages[1].has_text and doc.pages[1].layout == "empty"
    assert any("no extractable text" in w for w in doc.warnings)
