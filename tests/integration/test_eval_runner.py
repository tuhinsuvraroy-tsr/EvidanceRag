"""The evaluation runner end to end, offline (hashing embedder + mock LLM) on the synthetic corpus."""

import json
import sys
from pathlib import Path

import pytest

from evidencerag_eval import cli
from evidencerag_eval.runner import ExperimentConfig, run_experiment
from tests.conftest import offline_settings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_synthetic_corpus  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    (out / "lexigraph.pdf").write_bytes(make_synthetic_corpus.single_column(make_synthetic_corpus.LEXIGRAPH))
    (out / "sparsefuse.pdf").write_bytes(make_synthetic_corpus.two_column_sparsefuse())
    (out / "calibrated_abstention.pdf").write_bytes(make_synthetic_corpus.single_column(make_synthetic_corpus.ABSTAIN))
    return out


def config(corpus: Path, **overrides) -> ExperimentConfig:
    base = {
        "name": "offline-test",
        "benchmark": str(ROOT / "evaluation/benchmarks/synthetic/questions.jsonl"),
        "corpus_dir": str(corpus),
        "chunking": {"strategy": "sentence", "size_tokens": 96, "overlap_tokens": 16},
        "embedding": {"backend": "hashing", "model": "hashing", "dim": 256},
        "retrieval": {"mode": "dense", "ks": [1, 3, 5]},
        "generation": {"enabled": True, "provider": "mock", "top_k": 4},
    }
    base.update(overrides)
    return ExperimentConfig(**base)


def test_run_writes_reproducible_artifacts(corpus, tmp_path):
    out = run_experiment(config(corpus), base_settings=offline_settings(), results_dir=tmp_path / "results",
                         cache_dir=tmp_path / "cache")
    assert {p.name for p in out.iterdir()} == {"config.yaml", "environment.json", "per_question.jsonl",
                                               "summary.json", "report.md"}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["result_kind"] == "pipeline self-test on SYNTHETIC data"
    assert summary["benchmark"]["n_questions"] == 14 and summary["benchmark"]["n_answerable"] == 11
    for metric in ("hit@1", "recall@5", "ndcg@3", "mrr"):
        ci = summary["retrieval"][metric]
        assert 0.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 1.0
    gen = summary["generation"]
    assert set(gen["abstention"]) >= {"precision", "recall", "tp", "fp", "fn"}
    rows = [json.loads(line) for line in (out / "per_question.jsonl").read_text().splitlines()]
    assert all("generation" in r for r in rows) and all("recall@5" in r for r in rows if r["answerable"])
    assert "SYNTHETIC" in (out / "report.md").read_text()


def test_cache_makes_second_run_free(corpus, tmp_path):
    kwargs = {"base_settings": offline_settings(), "results_dir": tmp_path / "r", "cache_dir": tmp_path / "c"}
    first = json.loads((run_experiment(config(corpus, name="a"), **kwargs) / "summary.json").read_text())
    second = json.loads((run_experiment(config(corpus, name="b"), **kwargs) / "summary.json").read_text())
    assert first["embedder"]["cache_misses"] > 0 and second["embedder"]["cache_misses"] == 0
    assert first["retrieval"] == second["retrieval"]  # deterministic


def test_bad_annotation_fails_loudly(corpus, tmp_path):
    bench = tmp_path / "bad.jsonl"
    bench.write_text(
        json.dumps({"_benchmark": {"name": "bad", "version": "0", "status": "draft"}}) + "\n"
        + json.dumps({"id": "B1", "question": "q?", "category": "factual", "difficulty": "easy", "answerable": True,
                      "evidence": [{"document": "lexigraph.pdf", "page": 1, "quote": "this quote does not exist anywhere"}]})
        + "\n")
    with pytest.raises(ValueError, match="quote not found"):
        run_experiment(config(corpus, benchmark=str(bench)), base_settings=offline_settings(),
                       results_dir=tmp_path / "r", cache_dir=tmp_path / "c")


def test_cli_validate_and_compare(corpus, tmp_path, monkeypatch, capsys):
    assert cli.main(["validate", str(ROOT / "evaluation/benchmarks/synthetic/questions.jsonl")]) == 0
    assert "14 questions" in capsys.readouterr().out
    results = tmp_path / "results"
    kwargs = {"base_settings": offline_settings(), "results_dir": results, "cache_dir": tmp_path / "c"}
    a = run_experiment(config(corpus, name="dense"), **kwargs)
    b = run_experiment(config(corpus, name="bm25", retrieval={"mode": "bm25", "ks": [1, 3, 5]}), **kwargs)
    monkeypatch.setattr(cli, "RESULTS_DIR", results)
    assert cli.main(["compare", a.name, b.name, "--metric", "mrr"]) == 0
    assert "95% CI" in capsys.readouterr().out
