"""Automatic retrieval-method choice (retrieval/router.py)."""

import pytest

from evidencerag.retrieval.router import choose_retrieval_mode


@pytest.mark.parametrize(
    "question, mode",
    [
        ("Why does the proposed method generalise better to new domains?", "dense"),
        ("What are the main limitations the authors mention?", "dense"),
        ("Summarise the paper's contributions in plain terms", "dense"),
        ("What does the PDF say about privacy?", "dense"),
        ("What Recall@5 does EviDense reach compared with BM25?", "hybrid"),
        ("Which dataset is described in Table 3?", "hybrid"),
        ("How many questions does SciQA-Lite contain?", "hybrid"),
        ('Where do the authors define "evidence coverage"?', "hybrid"),
        ("Was the learning rate 2e-5 or 3e-5?", "hybrid"),
        ("BLEU-4 results", "bm25"),
        ("SciQA-Lite", "bm25"),
        ('"evidence coverage" definition', "bm25"),
    ],
)
def test_router_picks_a_method_for_the_question(question, mode):
    route = choose_retrieval_mode(question)
    assert route.mode == mode, route
    assert route.reason.endswith(".")


def test_router_names_the_exact_terms_it_saw():
    route = choose_retrieval_mode("What Recall@5 does EviDense reach compared with BM25?")
    assert {"Recall@5", "EviDense", "BM25"} <= set(route.exact_terms)
    assert "Recall@5" in route.reason
