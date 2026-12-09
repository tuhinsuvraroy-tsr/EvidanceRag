"""Question answering: retrieval → abstention gate → generation → citation validation.

Evidence situations and how the *runtime* can tell them apart:
  1. evidence exists and was retrieved        → status "answered"
  2. evidence exists but was not retrieved     → indistinguishable from (4) at runtime: the system only
                                                 sees what it retrieved. Reported as
                                                 "insufficient_evidence"; the evaluation framework
                                                 separates (2) from (4) using gold labels.
  3. evidence is incomplete                    → status "partial" + missing_information
  4. evidence does not exist                   → status "insufficient_evidence"
  5. question is ambiguous                     → status "ambiguous" + clarification_question
"""

from __future__ import annotations

import json
import logging
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from evidencerag.citations.validator import CitationReport, validate_answer
from evidencerag.config import RetrievalChoice, Settings
from evidencerag.errors import ProviderError
from evidencerag.errors import ValidationError as InputError
from evidencerag.generation.answer_schema import GEMINI_RESPONSE_SCHEMA, LLMAnswer
from evidencerag.generation.prompting import SYSTEM_PROMPT, build_context, build_user_prompt
from evidencerag.generation.providers.base import LLMProvider, LLMResponse, LLMUsage
from evidencerag.models import RetrievalResult, RetrievedChunk
from evidencerag.retrieval.retriever import Retriever

log = logging.getLogger(__name__)

ResultStatus = Literal["answered", "partial", "insufficient_evidence", "ambiguous", "error"]


class EvidenceItem(BaseModel):
    label: str | None  # E-label if the chunk was given to the model
    cited: bool
    chunk: RetrievedChunk


class AnswerSentence(BaseModel):
    text: str
    citations: list[str]
    verdict: str
    lexical_support: float | None = None
    numbers_not_in_evidence: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)


class GenerationInfo(BaseModel):
    provider: str
    model: str
    model_version: str | None = None
    finish_reason: str | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    attempts: int = 1
    primary_model: str | None = None  # the configured model; differs from ``model`` when a fallback answered
    fallback_used: bool = False


class AnswerResult(BaseModel):
    question: str
    collection: str
    status: ResultStatus
    status_reason: str
    message: str | None = None
    sentences: list[AnswerSentence] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    fabricated_citations: list[str] = Field(default_factory=list)
    uncited_sentences: int = 0
    weak_sentences: int = 0
    retrieval: dict = Field(default_factory=dict)
    generation: GenerationInfo | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)


def parse_llm_answer(text: str) -> LLMAnswer:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    return LLMAnswer.model_validate(json.loads(raw))


class QAService:
    def __init__(self, retriever: Retriever, llm: LLMProvider, settings: Settings) -> None:
        self._retriever = retriever
        self._llm = llm
        self._settings = settings

    def answer(
        self,
        question: str,
        *,
        collection: str = "default",
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        mode: RetrievalChoice | None = None,
        min_evidence_score: float | None = None,
        owner_id: str | None = None,
        model: str | None = None,
    ) -> AnswerResult:
        """``model`` ("provider:model") asks the answer chain to try that model first; it still falls back to the
        others when the chosen one is busy or out of quota."""
        if model is not None and model not in self.model_ids():
            raise InputError("That answer model is not available here.", code="unknown_model")
        started = time.perf_counter()
        retrieval = self._retriever.retrieve(question, collection=collection, doc_ids=doc_ids, top_k=top_k, mode=mode,
                                             owner_id=owner_id)
        latency = {"retrieval_ms": retrieval.latency_ms.get("total_ms", 0.0)}
        base = {
            "question": retrieval.query,
            "collection": collection,
            "retrieval": {
                "mode": retrieval.mode,
                "mode_requested": retrieval.mode_requested,
                "mode_reason": retrieval.mode_reason,
                "top_k": retrieval.top_k,
                "searched_documents": retrieval.searched_documents,
                "max_dense_score": retrieval.max_dense_score,
                "orphan_vectors_skipped": retrieval.orphan_vectors_skipped,
                "latency_ms": retrieval.latency_ms,
            },
        }
        evidence_all = [EvidenceItem(label=None, cited=False, chunk=c) for c in retrieval.chunks]

        def finish(**fields) -> AnswerResult:
            latency["total_ms"] = (time.perf_counter() - started) * 1000
            return AnswerResult(**base, latency_ms=latency, **fields)

        if retrieval.searched_documents == 0:
            return finish(status="insufficient_evidence", status_reason="no_documents",
                          message="No processed documents are available in this collection.")
        if not retrieval.chunks:
            return finish(status="insufficient_evidence", status_reason="no_retrieval_results",
                          message="Nothing relevant was retrieved from the selected documents.")
        threshold = min_evidence_score if min_evidence_score is not None else self._settings.min_evidence_score
        if threshold is not None and retrieval.max_dense_score is not None and retrieval.max_dense_score < threshold:
            return finish(
                status="insufficient_evidence", status_reason="below_evidence_threshold", evidence=evidence_all,
                message=(f"The closest passage has similarity {retrieval.max_dense_score:.3f}, below the configured "
                         f"threshold {threshold:.3f}, so no answer was generated."),
            )
        return self._generate(retrieval, finish, latency, model)

    def model_ids(self) -> list[str]:
        members = getattr(self._llm, "members", None)
        return list(members) if members is not None else [f"{self._llm.name}:{self._llm.model}"]

    def models_status(self) -> list[dict]:
        status = getattr(self._llm, "status", None)
        if status is not None:
            return status()
        return [{"id": f"{self._llm.name}:{self._llm.model}", "provider": self._llm.name, "model": self._llm.model,
                 "available": True, "rests_for_s": 0}]

    def _generate(self, retrieval: RetrievalResult, finish, latency: dict[str, float],
                  prefer: str | None = None) -> AnswerResult:
        context, labels = build_context(retrieval.chunks, self._settings.context_token_budget)
        user_prompt = build_user_prompt(retrieval.query, context)
        label_of = {chunk.chunk_id: label for label, chunk in labels.items()}

        def evidence(cited: set[str]) -> list[EvidenceItem]:
            return [
                EvidenceItem(label=label_of.get(c.chunk_id), cited=label_of.get(c.chunk_id) in cited, chunk=c)
                for c in retrieval.chunks
            ]

        t = time.perf_counter()
        response: LLMResponse | None = None
        answer: LLMAnswer | None = None
        attempts = 0
        try:
            prompt = user_prompt
            for attempts in (1, 2):
                extra = {"prefer": prefer} if prefer is not None and hasattr(self._llm, "members") else {}
                response = self._llm.generate(system=SYSTEM_PROMPT, user=prompt, response_schema=GEMINI_RESPONSE_SCHEMA,
                                              **extra)
                try:
                    answer = parse_llm_answer(response.text)
                    break
                except (json.JSONDecodeError, ValidationError):
                    log.warning("LLM returned output that does not match the answer schema (attempt %d)", attempts)
                    prompt = user_prompt + "\n\nYour previous reply was not valid JSON for the schema. Reply with JSON only."
        except ProviderError as exc:
            latency["generation_ms"] = (time.perf_counter() - t) * 1000
            return finish(status="error", status_reason=exc.code, message=exc.message, evidence=evidence(set()))
        latency["generation_ms"] = (time.perf_counter() - t) * 1000
        assert response is not None
        generation = GenerationInfo(
            provider=response.provider, model=response.model, model_version=response.model_version,
            finish_reason=response.finish_reason, usage=response.usage, attempts=attempts,
            primary_model=(prefer.partition(":")[2] if prefer else self._llm.model),
            fallback_used=response.model != (prefer.partition(":")[2] if prefer else self._llm.model),
        )
        if answer is None:
            return finish(status="error", status_reason="invalid_model_output", generation=generation,
                          message="The language model did not return a valid structured answer.",
                          evidence=evidence(set()))

        t = time.perf_counter()
        if answer.status in ("insufficient_evidence", "ambiguous"):
            latency["validation_ms"] = (time.perf_counter() - t) * 1000
            message = answer.clarification_question if answer.status == "ambiguous" else answer.missing_information
            return finish(status=answer.status, status_reason="model_reported_" + answer.status,
                          message=message or None, generation=generation, evidence=evidence(set()))

        report: CitationReport = validate_answer(answer, labels)
        latency["validation_ms"] = (time.perf_counter() - t) * 1000
        sentences = [AnswerSentence(**s.model_dump()) for s in report.sentences]
        cited = {label for s in report.sentences for label in s.citations}
        common = {
            "fabricated_citations": report.fabricated_labels,
            "uncited_sentences": report.uncited_sentences,
            "weak_sentences": report.weak_sentences,
            "generation": generation,
            "evidence": evidence(cited),
        }
        if not report.any_valid_citation:
            # An answer that cites nothing it was given is not evidence-grounded: do not present it.
            return finish(status="insufficient_evidence", status_reason="uncited_answer_rejected",
                          message="The model produced an answer without valid citations to the retrieved "
                                  "evidence, so it was withheld.", **common)
        return finish(status=answer.status, status_reason="model_" + answer.status,
                      message=answer.missing_information if answer.status == "partial" else None,
                      sentences=sentences, **common)
