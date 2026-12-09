"""Evaluation metrics. Pure functions, unit-tested against hand-computed values.

Relevance model
---------------
A question has gold spans S = {s_1..s_m}, each with grade g ∈ {1, 2}. A retrieved chunk c *covers*
span s when their character ranges in the same document overlap by at least half of s, or by at least
half of c (so a short chunk lying inside a long gold passage still counts). rel(c) = max grade of the
spans c covers, else 0.

Retrieval (answerable questions only; ranks are 1-based):
  Hit@k        1 if any of the top-k chunks is relevant
  Recall@k     |{s ∈ S : s covered by a top-k chunk}| / |S|        (multi-passage aware)
  Precision@k  |{relevant chunks in top-k}| / k
  MRR          1 / rank of the first relevant chunk (0 if none retrieved)
  nDCG@k       Σ_{i≤k} (2^rel_i − 1)/log2(i+1)  ÷  the same sum for the ideal ordering of ALL
               relevant chunks in the corpus (graded relevance)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

MIN_COVER = 0.5


@dataclass(frozen=True)
class Span:
    doc_id: str
    start: int
    end: int
    grade: int = 2


@dataclass(frozen=True)
class ChunkSpan:
    chunk_id: str
    doc_id: str
    start: int
    end: int


def covers(chunk: ChunkSpan, span: Span, min_cover: float = MIN_COVER) -> bool:
    if chunk.doc_id != span.doc_id:
        return False
    overlap = min(chunk.end, span.end) - max(chunk.start, span.start)
    if overlap <= 0:
        return False
    return overlap / (span.end - span.start) >= min_cover or overlap / (chunk.end - chunk.start) >= min_cover


def relevance(chunk: ChunkSpan, spans: list[Span]) -> int:
    return max((s.grade for s in spans if covers(chunk, s)), default=0)


def hit_at_k(rels: list[int], k: int) -> float:
    return float(any(r > 0 for r in rels[:k]))


def precision_at_k(rels: list[int], k: int) -> float:
    return sum(1 for r in rels[:k] if r > 0) / k


def recall_at_k(ranked: list[ChunkSpan], spans: list[Span], k: int) -> float:
    if not spans:
        return 0.0
    top = ranked[:k]
    return sum(1 for s in spans if any(covers(c, s) for c in top)) / len(spans)


def reciprocal_rank(rels: list[int]) -> float:
    for i, r in enumerate(rels, start=1):
        if r > 0:
            return 1.0 / i
    return 0.0


def dcg(rels: list[int], k: int) -> float:
    return sum((2**r - 1) / math.log2(i + 1) for i, r in enumerate(rels[:k], start=1))


def ndcg_at_k(rels: list[int], ideal_rels: list[int], k: int) -> float:
    ideal = dcg(sorted(ideal_rels, reverse=True), k)
    return dcg(rels, k) / ideal if ideal > 0 else 0.0


# ----------------------------------------------------------------------------- generation (rule-based)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_ARTICLES = {"a", "an", "the"}


def answer_token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 — a *lexical proxy* for correctness, not a judgement of it."""
    pred = [t for t in _TOKEN_RE.findall(prediction.lower()) if t not in _ARTICLES]
    ref = [t for t in _TOKEN_RE.findall(reference.lower()) if t not in _ARTICLES]
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def abstention_scores(abstained: list[bool], answerable: list[bool]) -> dict[str, float | int | None]:
    """Positive class = 'the system abstained'. Truth positive = 'the question is unanswerable'."""
    tp = sum(a and not ans for a, ans in zip(abstained, answerable, strict=True))
    fp = sum(a and ans for a, ans in zip(abstained, answerable, strict=True))
    fn = sum((not a) and (not ans) for a, ans in zip(abstained, answerable, strict=True))
    tn = sum((not a) and ans for a, ans in zip(abstained, answerable, strict=True))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


# ----------------------------------------------------------------------------- statistics


def bootstrap_ci(values: list[float], *, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Mean with a percentile bootstrap confidence interval (resampling questions)."""
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_resamples, len(arr)))].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(arr.mean()), "ci_low": float(low), "ci_high": float(high), "n": len(arr)}


def paired_bootstrap_diff(a: list[float], b: list[float], *, n_resamples: int = 5000, seed: int = 0) -> dict:
    """Mean of (b − a) over the same questions, with a 95% CI and the share of resamples where b ≤ a."""
    if len(a) != len(b) or not a:
        raise ValueError("paired comparison needs two equally long, non-empty lists")
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"mean_diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
            "p_b_not_better": float((means <= 0).mean()), "n": len(diff)}
