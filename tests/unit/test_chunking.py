import pytest

from evidencerag.chunking.chunker import chunk_document
from evidencerag.chunking.sentences import split_sentences
from evidencerag.chunking.tokenizer import RegexTokenCounter
from evidencerag.config import ChunkingConfig
from evidencerag.ingestion.pdf_extractor import extract_pdf
from tests import pdf_factory as pf

COUNTER = RegexTokenCounter()


@pytest.fixture(scope="module")
def paper():
    return extract_pdf(pf.research_paper_pdf(), max_pages=10)


def test_sentence_splitter_handles_abbreviations():
    text = "We follow Smith et al. in this setup. See Fig. 3 for details. Results improve by 3.5 points! Done."
    spans = split_sentences(text)
    sentences = [text[s:e] for s, e in spans]
    assert sentences == [
        "We follow Smith et al. in this setup.",
        "See Fig. 3 for details.",
        "Results improve by 3.5 points!",
        "Done.",
    ]


def test_sentence_splitter_offsets_are_shifted():
    spans = split_sentences("One. Two.", offset=100)
    assert spans == [(100, 104), (105, 109)]


@pytest.mark.parametrize("strategy", ["fixed_tokens", "sentence"])
@pytest.mark.parametrize("size, overlap", [(32, 0), (32, 8), (64, 16), (200, 20)])
def test_chunk_invariants(paper, strategy, size, overlap):
    config = ChunkingConfig(strategy=strategy, size_tokens=size, overlap_tokens=overlap)
    chunks = chunk_document(paper, config, COUNTER)
    assert chunks, "expected at least one chunk"
    for i, chunk in enumerate(chunks):
        # Provenance invariant: exact substring with correct page range.
        assert paper.text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.ordinal == i
        assert chunk.text.strip() and chunk.text == chunk.text.strip()
        assert chunk.n_tokens <= size
        assert paper.page_of_offset(chunk.char_start).page_number == chunk.page_start
        assert paper.page_of_offset(chunk.char_end - 1).page_number == chunk.page_end
        assert chunk.page_start <= chunk.page_end
    # Coverage: every token of the document appears in some chunk.
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.char_start, chunk.char_end))
    for start, end in COUNTER.offsets(paper.text):
        assert start in covered, f"token {paper.text[start:end]!r} not covered"
    # Progress: chunks move forward.
    assert all(a.char_start < b.char_start for a, b in zip(chunks, chunks[1:], strict=False))


def test_fixed_token_overlap_is_exact():
    doc = extract_pdf(pf.single_column_pdf([" ".join(f"w{i}" for i in range(100))]), max_pages=2)
    chunks = chunk_document(doc, ChunkingConfig(strategy="fixed_tokens", size_tokens=20, overlap_tokens=5), COUNTER)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert len(first) == 20 and first[-5:] == second[:5]


def test_sentence_chunks_respect_sections(paper):
    chunks = chunk_document(paper, ChunkingConfig(strategy="sentence", size_tokens=200, overlap_tokens=0), COUNTER)
    starts = [c.text.split("\n")[0] for c in chunks]
    assert any(s.startswith("3 Experiments") for s in starts)
    assert any(s.startswith("References") for s in starts)


def test_sentence_overlap_carries_trailing_sentences():
    text = " ".join(f"Sentence number {i} has five words." for i in range(30))
    doc = extract_pdf(pf.single_column_pdf([text]), max_pages=2)
    chunks = chunk_document(doc, ChunkingConfig(strategy="sentence", size_tokens=40, overlap_tokens=10), COUNTER)
    assert len(chunks) > 3
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.char_start < a.char_end, "consecutive chunks should overlap"


def test_config_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        ChunkingConfig(size_tokens=32, overlap_tokens=32)
