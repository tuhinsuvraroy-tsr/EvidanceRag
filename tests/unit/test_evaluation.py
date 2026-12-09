import math

import httpx
import pytest

from evidencerag.retry import retry_delay_s
from evidencerag_eval import metrics as M
from evidencerag_eval.benchmark import BenchmarkQuestion, GoldEvidence, locate_quote


def cs(cid, start, end, doc="d"):
    return M.ChunkSpan(cid, doc, start, end)


SPANS = [M.Span("d", 100, 200, grade=2), M.Span("d", 500, 540, grade=1)]


def test_covers_rules():
    assert M.covers(cs("a", 90, 160), SPANS[0])  # 60% of span
    assert not M.covers(cs("a", 190, 400), SPANS[0])  # 10 chars overlap: <50% of span and of chunk
    assert M.covers(cs("a", 120, 140), SPANS[0])  # short chunk fully inside the span
    assert not M.covers(cs("a", 100, 200, doc="other"), SPANS[0])


def test_hand_computed_retrieval_metrics():
    ranked = [cs("x", 0, 50), cs("a", 100, 200), cs("y", 300, 350), cs("b", 500, 540)]
    rels = [M.relevance(c, SPANS) for c in ranked]
    assert rels == [0, 2, 0, 1]
    assert M.hit_at_k(rels, 1) == 0 and M.hit_at_k(rels, 2) == 1
    assert M.precision_at_k(rels, 4) == 0.5
    assert M.recall_at_k(ranked, SPANS, 2) == 0.5 and M.recall_at_k(ranked, SPANS, 4) == 1.0
    assert M.reciprocal_rank(rels) == 0.5
    # DCG@4 = (2^2-1)/log2(3) + (2^1-1)/log2(5); ideal = 3/log2(2) + 1/log2(3)
    expected = (3 / math.log2(3) + 1 / math.log2(5)) / (3 + 1 / math.log2(3))
    assert M.ndcg_at_k(rels, [2, 1], 4) == pytest.approx(expected)
    assert M.ndcg_at_k([0, 0], [2], 2) == 0.0 and M.ndcg_at_k([0], [], 1) == 0.0


def test_answer_token_f1():
    assert M.answer_token_f1("The answer is 0.72", "0.72") == pytest.approx(2 * (1 / 3) * 1 / (1 / 3 + 1))
    assert M.answer_token_f1("850 questions", "850 questions") == 1.0
    assert M.answer_token_f1("nothing", "0.72") == 0.0


def test_abstention_scores():
    scores = M.abstention_scores(abstained=[True, True, False, False], answerable=[False, True, False, True])
    assert (scores["tp"], scores["fp"], scores["fn"], scores["tn"]) == (1, 1, 1, 1)
    assert scores["precision"] == 0.5 and scores["recall"] == 0.5 and scores["f1"] == 0.5
    assert M.abstention_scores([False], [True])["precision"] is None


def test_bootstrap_ci_and_paired_diff():
    ci = M.bootstrap_ci([1.0] * 10)
    assert ci == {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0, "n": 10}
    diff = M.paired_bootstrap_diff([0.0] * 20, [1.0] * 20)
    assert diff["mean_diff"] == 1.0 and diff["ci_low"] == 1.0 and diff["p_b_not_better"] == 0.0
    with pytest.raises(ValueError):
        M.paired_bootstrap_diff([1.0], [1.0, 2.0])


def test_locate_quote_tolerates_whitespace_case_and_dashes():
    page = "The encoder was fine-tuned for 3\nepochs —  on 4 GPUs."
    start, end = locate_quote(page, "fine-tuned for 3 epochs - on 4 gpus")
    assert page[start:end] == "fine-tuned for 3\nepochs —  on 4 GPUs"
    assert locate_quote(page, "not present anywhere") is None


def test_benchmark_question_consistency_rules():
    ev = GoldEvidence(document="a.pdf", page=1, quote="some verbatim quote")
    BenchmarkQuestion(id="q", question="?", category="factual", difficulty="easy", answerable=True, evidence=[ev])
    with pytest.raises(ValueError):
        BenchmarkQuestion(id="q", question="?", category="factual", difficulty="easy", answerable=True)
    with pytest.raises(ValueError):
        BenchmarkQuestion(id="q", question="?", category="unanswerable", difficulty="easy", answerable=False,
                          evidence=[ev])
    with pytest.raises(ValueError):
        BenchmarkQuestion(id="q", question="?", category="factual", difficulty="easy", answerable=False)


def test_retry_delay_parsing():
    body = {"error": {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]}}
    assert retry_delay_s(httpx.Response(429, json=body), 1.0) == 37.5
    assert retry_delay_s(httpx.Response(429, json={"error": {"details": [{"retryDelay": "900s"}]}}), 1.0) == 60.0
    assert retry_delay_s(httpx.Response(429, headers={"retry-after": "5"}), 1.0) == 5.0
    assert retry_delay_s(httpx.Response(503, text="oops"), 2.0) == 2.0
    assert retry_delay_s(None, 3.0) == 3.0
