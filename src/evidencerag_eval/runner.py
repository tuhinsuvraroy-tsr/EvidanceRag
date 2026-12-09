"""Experiment runner.

One experiment = one YAML config = one controlled set of variables (chunking, embedding, retrieval,
generation). The runner:
  1. builds an ISOLATED pipeline (in-memory metadata + exact in-memory vector search) using the
     product's own ingestion/retrieval/QA services — production data in Postgres/Pinecone is never
     touched, and many configurations can be compared cheaply;
  2. ingests the corpus PDFs, locates every gold quote in the extracted text (fails loudly if a quote
     cannot be found — that is an annotation error, not a system error);
  3. evaluates retrieval for every answerable question (no LLM involved);
  4. optionally evaluates generation (abstention, citations, lexical answer overlap);
  5. writes config, environment, per-question results and a summary with bootstrap CIs.

Exact search is used here; production uses Pinecone. At corpus sizes in the thousands of vectors
the rankings are expected to match, but this is an assumption that has not been measured yet.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field

from evidencerag.config import ChunkingConfig, Settings
from evidencerag.embeddings.base import Embedder
from evidencerag.embeddings.factory import create_embedder
from evidencerag.services.container import build_services, create_llm
from evidencerag.storage.repository import InMemoryRepository
from evidencerag.storage.vector_store import InMemoryVectorStore
from evidencerag_eval import metrics as M
from evidencerag_eval.benchmark import load_benchmark, locate_quote

RESULTS_DIR = Path("evaluation/results")
CACHE_DIR = Path("evaluation/workspaces/embedding_cache")
COLLECTION = "eval"


class EmbeddingSpec(BaseModel):
    backend: Literal["openrouter", "gemini", "hashing"] = "gemini"
    model: str = "gemini-embedding-001"
    dim: int = 768


class RetrievalSpec(BaseModel):
    mode: Literal["auto", "dense", "bm25", "hybrid"] = "dense"
    ks: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])


class GenerationSpec(BaseModel):
    enabled: bool = False
    provider: Literal["gemini", "groq", "openrouter", "mock"] = "gemini"
    model: str = "gemini-3.5-flash"
    top_k: int = 6
    min_evidence_score: float | None = None


class ExperimentConfig(BaseModel):
    name: str = Field(..., pattern=r"^[a-z0-9][a-z0-9_-]{0,60}$")
    description: str = ""
    benchmark: str
    corpus_dir: str
    split: Literal["all", "dev", "test"] = "all"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingSpec = Field(default_factory=EmbeddingSpec)
    retrieval: RetrievalSpec = Field(default_factory=RetrievalSpec)
    generation: GenerationSpec = Field(default_factory=GenerationSpec)


def load_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig(**yaml.safe_load(Path(path).read_text()))


# ----------------------------------------------------------------------------- embedding cache


class CachedEmbedder:
    """Disk cache for *document* embeddings (keyed by model fingerprint + text hash).

    Re-running an experiment, or varying only top-k / retrieval mode, then costs no embedding calls.
    Stored as .npy vectors + a JSON index — no pickle.
    """

    def __init__(self, inner: Embedder, cache_dir: Path = CACHE_DIR) -> None:
        self._inner = inner
        self.info = inner.info
        safe = hashlib.sha256(inner.info.fingerprint.encode()).hexdigest()[:16]
        self._dir = cache_dir / safe
        self._dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, text: str) -> Path:
        return self._dir / f"{hashlib.sha256(text.encode()).hexdigest()}.npy"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray | None] = []
        missing: list[int] = []
        for i, text in enumerate(texts):
            path = self._path(text)
            if path.exists():
                out.append(np.load(path, allow_pickle=False))
                self.hits += 1
            else:
                out.append(None)
                missing.append(i)
        if missing:
            self.misses += len(missing)
            fresh = self._inner.embed_documents([texts[i] for i in missing])
            for i, vector in zip(missing, fresh, strict=True):
                np.save(self._path(texts[i]), vector, allow_pickle=False)
                out[i] = vector
        if not texts:
            return np.zeros((0, self.info.dim), dtype=np.float32)
        return np.stack(out).astype(np.float32)  # type: ignore[arg-type]

    def embed_query(self, text: str) -> np.ndarray:
        return self._inner.embed_query(text)


# ----------------------------------------------------------------------------- environment record


def environment_record() -> dict:
    packages = {}
    for name in ("evidencerag", "pymupdf", "numpy", "httpx", "pydantic", "fastapi", "psycopg"):
        try:
            packages[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            packages[name] = None
    try:
        commit = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],  # noqa: S607 - fixed command, no user input
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
            or None
        )
    except OSError, subprocess.SubprocessError:
        commit = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "git_commit": commit,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# ----------------------------------------------------------------------------- the run


def run_experiment(
    config: ExperimentConfig,
    base_settings: Settings | None = None,
    results_dir: Path = RESULTS_DIR,
    cache_dir: Path = CACHE_DIR,
) -> Path:
    started = time.perf_counter()
    benchmark = load_benchmark(config.benchmark)
    questions = benchmark.select(config.split)
    base = base_settings or Settings()
    settings = base.model_copy(
        update={
            "metadata_backend": "memory",
            "vector_backend": "memory",
            "embedding_backend": config.embedding.backend,
            "embedding_model": config.embedding.model,
            "embedding_dim": config.embedding.dim,
            "chunk_strategy": config.chunking.strategy,
            "chunk_size_tokens": config.chunking.size_tokens,
            "chunk_overlap_tokens": config.chunking.overlap_tokens,
            "chunk_respect_sections": config.chunking.respect_sections,
            "retrieval_mode": config.retrieval.mode,
            "max_documents": 10_000,
            "llm_provider": config.generation.provider,
            "llm_max_retry_wait_s": 120.0,  # batch experiments may wait out per-minute quotas
            "llm_fallback_models": [],  # never mix models within one experiment
            "llm_model": config.generation.model,
        }
    )
    embedder = CachedEmbedder(create_embedder(settings), cache_dir)
    llm = (
        create_llm(settings)
        if config.generation.enabled
        else create_llm(settings.model_copy(update={"llm_provider": "mock"}))
    )
    services = build_services(
        settings, repo=InMemoryRepository(), vectors=InMemoryVectorStore(), embedder=embedder, llm=llm
    )
    services.documents._visibility_timeout_s = 0.0

    # 1) ingest corpus
    corpus = sorted(Path(config.corpus_dir).glob("*.pdf"))
    if not corpus:
        raise FileNotFoundError(f"No PDFs in {config.corpus_dir}")
    doc_by_name: dict[str, str] = {}
    ingest_ms: dict[str, float] = {}
    for pdf in corpus:
        t = time.perf_counter()
        record = services.documents.submit(pdf.name, pdf.read_bytes(), COLLECTION)
        doc = services.documents.process(record.doc_id, config.chunking)
        ingest_ms[pdf.name] = (time.perf_counter() - t) * 1000
        if doc.status != "ready":
            raise RuntimeError(f"{pdf.name} failed to ingest: {doc.error_code} {doc.error_message}")
        doc_by_name[pdf.name] = doc.doc_id

    # 2) locate gold spans + build the chunk universe for ideal nDCG
    all_chunks = [
        M.ChunkSpan(c.chunk_id, c.doc_id, c.char_start, c.char_end)
        for c in services.repo.list_chunks(collection=COLLECTION)
    ]
    spans_by_q: dict[str, list[M.Span]] = {}
    annotation_errors: list[str] = []
    for q in questions:
        spans = []
        for ev in q.evidence:
            doc_id = doc_by_name.get(ev.document)
            if doc_id is None:
                annotation_errors.append(f"{q.id}: document '{ev.document}' not in corpus")
                continue
            pages = services.repo.get_pages(doc_id)
            page = next((p for p in pages if p.page_number == ev.page), None)
            located = locate_quote(page.text, ev.quote) if page else None
            if located is None:
                annotation_errors.append(f"{q.id}: quote not found on {ev.document} p.{ev.page}: {ev.quote[:60]!r}")
                continue
            spans.append(M.Span(doc_id, page.char_start + located[0], page.char_start + located[1], ev.grade))
        spans_by_q[q.id] = spans
    if annotation_errors:
        raise ValueError("Benchmark annotation errors:\n  " + "\n  ".join(annotation_errors))

    # 3) retrieval + 4) generation, per question
    max_k = max(config.retrieval.ks)
    rows: list[dict] = []
    for q in questions:
        row: dict = {
            "id": q.id,
            "category": q.category,
            "difficulty": q.difficulty,
            "answerable": q.answerable,
            "split": q.split,
            "question": q.question,
        }
        result = services.retriever.retrieve(q.question, collection=COLLECTION, top_k=max_k, mode=config.retrieval.mode)
        ranked = [M.ChunkSpan(c.chunk_id, c.doc_id, c.char_start, c.char_end) for c in result.chunks]
        row["retrieved"] = [
            {"chunk_id": c.chunk_id, "score": round(c.score, 5), "pages": [c.page_start, c.page_end]}
            for c in result.chunks
        ]
        row["retrieval_latency_ms"] = round(result.latency_ms.get("total_ms", 0.0), 1)
        row["max_dense_score"] = result.max_dense_score
        if q.answerable:
            spans = spans_by_q[q.id]
            rels = [M.relevance(c, spans) for c in ranked]
            ideal = [r for r in (M.relevance(c, spans) for c in all_chunks) if r > 0]
            row["relevance"] = rels
            row["n_relevant_in_corpus"] = len(ideal)
            for k in config.retrieval.ks:
                row[f"hit@{k}"] = M.hit_at_k(rels, k)
                row[f"recall@{k}"] = M.recall_at_k(ranked, spans, k)
                row[f"precision@{k}"] = M.precision_at_k(rels, k)
                row[f"ndcg@{k}"] = M.ndcg_at_k(rels, ideal, k)
            row["mrr"] = M.reciprocal_rank(rels)

        if config.generation.enabled:
            answer = services.qa.answer(
                q.question,
                collection=COLLECTION,
                top_k=config.generation.top_k,
                mode=config.retrieval.mode,
                min_evidence_score=config.generation.min_evidence_score,
            )
            text = " ".join(s.text for s in answer.sentences)
            cited = [e.chunk for e in answer.evidence if e.cited]
            cited_spans = [M.ChunkSpan(c.chunk_id, c.doc_id, c.char_start, c.char_end) for c in cited]
            row["generation"] = {
                "status": answer.status,
                "status_reason": answer.status_reason,
                "answer": text,
                "message": answer.message,
                "abstained": answer.status in ("insufficient_evidence", "ambiguous"),
                "citations": [{"chunk_id": c.chunk_id, "pages": [c.page_start, c.page_end]} for c in cited],
                "fabricated_citations": answer.fabricated_citations,
                "uncited_sentences": answer.uncited_sentences,
                "weak_sentences": answer.weak_sentences,
                "model_version": answer.generation.model_version if answer.generation else None,
                "usage": answer.generation.usage.model_dump() if answer.generation else None,
                "latency_ms": {k: round(v, 1) for k, v in answer.latency_ms.items()},
            }
            if q.answerable and cited_spans:
                spans = spans_by_q[q.id]
                row["generation"]["citation_precision"] = sum(
                    1 for c in cited_spans if M.relevance(c, spans) > 0
                ) / len(cited_spans)
                row["generation"]["citation_recall"] = M.recall_at_k(cited_spans, spans, len(cited_spans))
            if q.answerable and q.expected_answer and text:
                row["generation"]["answer_token_f1"] = M.answer_token_f1(text, q.expected_answer)
        rows.append(row)

    summary = summarise(config, benchmark, rows, embedder, ingest_ms, services, time.perf_counter() - started)
    return write_run(config, summary, rows, results_dir)


def summarise(config, benchmark, rows, embedder, ingest_ms, services, elapsed_s) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    retrieval = {}
    for k in config.retrieval.ks:
        for name in ("hit", "recall", "precision", "ndcg"):
            retrieval[f"{name}@{k}"] = M.bootstrap_ci([r[f"{name}@{k}"] for r in answerable])
    retrieval["mrr"] = M.bootstrap_ci([r["mrr"] for r in answerable])
    by_category = {}
    k_ref = 5 if 5 in config.retrieval.ks else max(config.retrieval.ks)
    for cat in sorted({r["category"] for r in answerable}):
        subset = [r for r in answerable if r["category"] == cat]
        by_category[cat] = {
            "n": len(subset),
            f"recall@{k_ref}": float(np.mean([r[f"recall@{k_ref}"] for r in subset])),
            "mrr": float(np.mean([r["mrr"] for r in subset])),
        }
    generation = None
    if config.generation.enabled:
        gens = [r["generation"] for r in rows]
        generation = {
            "abstention": M.abstention_scores([g["abstained"] for g in gens], [r["answerable"] for r in rows]),
            "status_counts": {s: sum(1 for g in gens if g["status"] == s) for s in sorted({g["status"] for g in gens})},
            "citation_precision": M.bootstrap_ci([g["citation_precision"] for g in gens if "citation_precision" in g]),
            "citation_recall": M.bootstrap_ci([g["citation_recall"] for g in gens if "citation_recall" in g]),
            "answer_token_f1": M.bootstrap_ci([g["answer_token_f1"] for g in gens if "answer_token_f1" in g]),
            "fabricated_citation_answers": sum(1 for g in gens if g["fabricated_citations"]),
            "answers_with_uncited_sentences": sum(1 for g in gens if g["uncited_sentences"]),
            "model_versions": sorted({g["model_version"] for g in gens if g["model_version"]}),
            "tokens": {
                "prompt": sum((g["usage"] or {}).get("prompt_tokens") or 0 for g in gens),
                "output": sum((g["usage"] or {}).get("output_tokens") or 0 for g in gens),
                "thinking": sum((g["usage"] or {}).get("thinking_tokens") or 0 for g in gens),
            },
            "latency_ms_p50": float(np.median([g["latency_ms"].get("total_ms", 0) for g in gens])),
            "latency_ms_p95": float(np.percentile([g["latency_ms"].get("total_ms", 0) for g in gens], 95)),
        }
    latencies = [r["retrieval_latency_ms"] for r in rows]
    return {
        "run_id": None,  # filled by write_run
        "name": config.name,
        "description": config.description,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "benchmark": {
            **benchmark.header.model_dump(),
            "n_questions": len(rows),
            "n_answerable": len(answerable),
            "split": config.split,
            "verified_fraction": benchmark.verified_fraction,
        },
        "result_kind": "pipeline self-test on SYNTHETIC data"
        if benchmark.header.status == "synthetic"
        else ("PRELIMINARY — benchmark not fully human-verified" if benchmark.verified_fraction < 1 else "measured"),
        "config": config.model_dump(),
        "embedder": {
            **embedder.info.model_dump(),
            "fingerprint": embedder.info.fingerprint,
            "cache_hits": embedder.hits,
            "cache_misses": embedder.misses,
        },
        "corpus": {
            "documents": len(ingest_ms),
            "chunks": len(services.repo.list_chunks(collection=COLLECTION)),
            "ingest_ms": {k: round(v, 1) for k, v in ingest_ms.items()},
        },
        "retrieval": retrieval,
        "retrieval_by_category": by_category,
        "retrieval_latency_ms": {"p50": float(np.median(latencies)), "p95": float(np.percentile(latencies, 95))},
        "generation": generation,
        "elapsed_s": round(elapsed_s, 1),
    }


def write_run(config: ExperimentConfig, summary: dict, rows: list[dict], results_dir: Path) -> Path:
    run_id = f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}_{config.name}"
    out = results_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    summary["run_id"] = run_id
    (out / "config.yaml").write_text(yaml.safe_dump(config.model_dump(), sort_keys=False))
    (out / "environment.json").write_text(json.dumps(environment_record(), indent=2))
    (out / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(render_report(summary))
    return out


def _fmt(ci: dict | None) -> str:
    if not ci or ci.get("mean") is None:
        return "—"
    return f"{ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]"


def render_report(summary: dict) -> str:
    lines = [
        f"# Run `{summary['run_id']}`",
        "",
        f"**Result kind:** {summary['result_kind']}  ",
        f"**Benchmark:** {summary['benchmark']['name']} v{summary['benchmark']['version']} "
        f"({summary['benchmark']['status']}), split={summary['benchmark']['split']}, "
        f"{summary['benchmark']['n_questions']} questions ({summary['benchmark']['n_answerable']} answerable)  ",
        f"**Embedder:** {summary['embedder']['fingerprint']}  ",
        f"**Chunking:** {summary['config']['chunking']}  ",
        f"**Retrieval mode:** {summary['config']['retrieval']['mode']}",
        "",
        "## Retrieval (answerable questions; mean [95% bootstrap CI])",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    lines += [f"| {name} | {_fmt(ci)} |" for name, ci in summary["retrieval"].items()]
    lines += [
        "",
        f"Retrieval latency p50/p95: {summary['retrieval_latency_ms']['p50']:.0f} / "
        f"{summary['retrieval_latency_ms']['p95']:.0f} ms",
        "",
    ]
    gen = summary.get("generation")
    if gen:
        ab = gen["abstention"]
        lines += [
            "## Generation (rule-based metrics — not human judgements)",
            "",
            f"- Status counts: {gen['status_counts']}",
            f"- Abstention precision / recall: {ab['precision']} / {ab['recall']} (tp={ab['tp']} fp={ab['fp']} fn={ab['fn']})",
            f"- Citation precision: {_fmt(gen['citation_precision'])}",
            f"- Citation recall: {_fmt(gen['citation_recall'])}",
            f"- Answer token-F1 (lexical proxy): {_fmt(gen['answer_token_f1'])}",
            f"- Answers with fabricated citations: {gen['fabricated_citation_answers']}",
            f"- Model versions: {gen['model_versions']}; tokens {gen['tokens']}",
            "",
        ]
    lines += [
        "_Small benchmarks give wide intervals: do not claim a difference between runs unless a paired "
        "comparison (`evidencerag-eval compare`) excludes zero._"
    ]
    return "\n".join(lines) + "\n"
