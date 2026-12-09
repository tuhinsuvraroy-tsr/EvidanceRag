"""Generate the SYNTHETIC evaluation corpus (three fictional research papers).

The papers, methods, datasets and numbers are invented, so (a) the LLM cannot answer from prior
knowledge and (b) the ground truth is known by construction. This corpus exists to test the
evaluation pipeline end to end; results on it are NOT research findings.

    python scripts/make_synthetic_corpus.py   # writes evaluation/corpus/synthetic/*.pdf
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

OUT = Path("evaluation/corpus/synthetic")
W, H = 595, 842

LEXIGRAPH = {
    "title": "LexiGraph: Graph-Augmented Lexical Retrieval for Technical Manuals",
    "pages": [
        [
            "LexiGraph: Graph-Augmented Lexical Retrieval for Technical Manuals",
            "Abstract",
            "We introduce LexiGraph, a retrieval method that expands lexical queries with neighbours from a "
            "term co-occurrence graph built over technical manuals. On the TechQA-Mini benchmark LexiGraph "
            "reaches a Recall@10 of 0.72, while plain BM25 reaches 0.61.",
            "1 Introduction",
            "Technical manuals use dense, domain-specific vocabulary. Users often describe a fault in everyday "
            "words, while the manual uses part numbers and formal terms. This vocabulary mismatch is the main "
            "reason lexical retrieval fails on manuals.",
        ],
        [
            "2 Method",
            "LexiGraph builds an undirected graph whose nodes are terms and whose edges connect terms that "
            "co-occur within a window of 8 tokens. At query time each query term is expanded with its 5 "
            "highest-weighted neighbours, and expansion terms receive a weight of 0.3 relative to original terms.",
            "The graph weights were learned for 5 epochs with a batch size of 64 using the Adam optimiser.",
        ],
        [
            "3 Experiments",
            "TechQA-Mini contains 850 questions written by field technicians over 120 equipment manuals. "
            "Each question has exactly one relevant manual section.",
            "LexiGraph improves Recall@10 from 0.61 (BM25) to 0.72, and MRR from 0.44 to 0.53. Query "
            "expansion adds 4 milliseconds of latency per query on a single CPU core.",
            "4 Limitations",
            "LexiGraph does not handle tables: specifications stored in tables are linearised and their "
            "row-column structure is lost. It was evaluated only on English manuals.",
        ],
        [
            "References",
            "[1] S. Robertson and H. Zaragoza. The probabilistic relevance framework: BM25 and beyond. 2009.",
            "[2] J. Lin. A proposed conceptual framework for a representational approach to IR. 2021.",
        ],
    ],
}

SPARSEFUSE_TITLE = "SparseFuse: Fusing Sparse and Dense Signals for Claim Verification"
SPARSEFUSE_P1_LEFT = [
    "Abstract. SparseFuse combines a sparse lexical retriever with a dense bi-encoder using reciprocal "
    "rank fusion. On BioClaims-2 it reaches an nDCG@10 of 0.611, compared with 0.574 for the dense "
    "retriever alone.",
    "1 Introduction. Claim verification needs evidence that matches exact entities such as gene names, "
    "which dense retrievers sometimes blur.",
]
SPARSEFUSE_P1_RIGHT = [
    "2 Method. SparseFuse runs BM25 and the dense retriever independently and merges their rankings "
    "with reciprocal rank fusion using a constant k of 60. Scores themselves are never compared.",
    "The dense encoder is a 110 million parameter model; it was trained for 11 hours on a single A100 GPU.",
]
SPARSEFUSE_P2 = [
    "3 Experiments",
    "BioClaims-2 contains 2,400 biomedical claims paired with abstracts from 9,000 papers. SparseFuse "
    "improves nDCG@10 from 0.574 to 0.611 and Recall@20 from 0.702 to 0.748.",
    "4 Limitations",
    "SparseFuse was evaluated on English claims only, and fusion doubles the retrieval latency because "
    "both retrievers must run for every query.",
    "References",
    "[1] G. Cormack, C. Clarke and S. Buettcher. Reciprocal rank fusion outperforms Condorcet. 2009.",
]

ABSTAIN = {
    "title": "Calibrated Abstention for Retrieval-Augmented Generation",
    "pages": [
        [
            "Calibrated Abstention for Retrieval-Augmented Generation",
            "Abstract",
            "Retrieval-augmented generation systems often answer even when the retrieved passages do not "
            "contain the answer. We study abstention: declining to answer when evidence is insufficient.",
            "1 Method",
            "Our method calibrates the maximum retrieval similarity with temperature scaling and abstains when "
            "the calibrated score falls below a threshold of 0.42. The threshold was chosen on a held-out "
            "development set of 150 questions.",
        ],
        [
            "2 Experiments",
            "We evaluate on NoAnswer-300, a set of 300 questions of which 120 have no answer in the corpus. "
            "Calibrated abstention reaches an abstention precision of 0.88 and an abstention recall of 0.79.",
            "Without calibration, a raw similarity threshold reaches an abstention precision of only 0.71.",
            "3 Limitations",
            "The threshold must be re-tuned whenever the embedding model changes, because similarity scores "
            "from different models are not comparable.",
        ],
    ],
}


def _write_blocks(page: pymupdf.Page, blocks: list[str], rect: pymupdf.Rect, size: float = 10.5) -> None:
    y = rect.y0
    for text in blocks:
        is_heading = len(text) < 80 and not text.endswith(".")
        box = pymupdf.Rect(rect.x0, y, rect.x1, rect.y1)
        rc = page.insert_textbox(box, text, fontsize=size + (1.5 if is_heading else 0), fontname="helv")
        if rc < 0:
            raise ValueError(f"text overflow on page {page.number + 1}: {text[:40]}")
        used = box.height - rc
        y += used + 10


def single_column(paper: dict) -> bytes:
    doc = pymupdf.open()
    for i, blocks in enumerate(paper["pages"], start=1):
        page = doc.new_page(width=W, height=H)
        page.insert_textbox(pymupdf.Rect(50, 20, 545, 40), "Synthetic preprint - EvidenceRAG test corpus",
                            fontsize=8, fontname="helv")
        _write_blocks(page, blocks, pymupdf.Rect(60, 70, 535, 790))
        page.insert_textbox(pymupdf.Rect(285, 805, 315, 825), str(i), fontsize=8, fontname="helv")
    doc.set_metadata({"title": paper["title"], "author": "Synthetic"})
    data = doc.tobytes()
    doc.close()
    return data


def two_column_sparsefuse() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.insert_textbox(pymupdf.Rect(50, 40, 545, 80), SPARSEFUSE_TITLE, fontsize=14, fontname="helv")
    _write_blocks(page, SPARSEFUSE_P1_LEFT, pymupdf.Rect(50, 100, 290, 780))
    _write_blocks(page, SPARSEFUSE_P1_RIGHT, pymupdf.Rect(305, 100, 545, 780))
    page2 = doc.new_page(width=W, height=H)
    _write_blocks(page2, SPARSEFUSE_P2, pymupdf.Rect(60, 70, 535, 790))
    doc.set_metadata({"title": SPARSEFUSE_TITLE, "author": "Synthetic"})
    data = doc.tobytes()
    doc.close()
    return data


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lexigraph.pdf").write_bytes(single_column(LEXIGRAPH))
    (OUT / "sparsefuse.pdf").write_bytes(two_column_sparsefuse())
    (OUT / "calibrated_abstention.pdf").write_bytes(single_column(ABSTAIN))
    print(f"Wrote 3 synthetic PDFs to {OUT}/")


if __name__ == "__main__":
    main()
