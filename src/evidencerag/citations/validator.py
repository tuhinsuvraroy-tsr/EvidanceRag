"""Citation validation.

What is checked deterministically:
  * every cited label exists in the evidence actually given to the model (else: fabricated);
  * every answer sentence carries at least one valid citation;
  * every number in a sentence appears in its cited passages (catches invented figures);
  * lexical support — share of the sentence's content words found in its cited passages.

What is NOT proven: that a passage *semantically entails* the sentence. Lexical support is a
heuristic signal, so the UI labels sentences "cited", "weakly supported" or "uncited" — never
"verified". Entailment-level faithfulness is measured offline in the evaluation framework.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from evidencerag.generation.answer_schema import LLMAnswer
from evidencerag.models import RetrievedChunk

Verdict = Literal["supported", "weak", "uncited", "invalid"]
_LABEL_RE = re.compile(r"E\s*(\d+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z][a-z0-9-]+")
_STOP = frozenset(
    ["the", "and", "are", "was", "were", "that", "this", "with", "from", "for", "into", "than", "then", "have", "has", "had", "its", "their", "there", "these", "those", "which", "what", "when", "where", "while", "been", "being", "also", "such", "can", "may", "might", "will", "would", "could", "should", "not", "but", "all", "any", "each", "other", "more", "most", "some", "only", "very", "our", "they", "them", "his", "her", "she", "him", "you", "your", "about", "over", "under", "between", "both", "used", "using", "use", "uses", "based", "paper", "authors", "author", "study", "results", "show", "shows", "shown"]
)
SUPPORT_THRESHOLD = 0.5


class SentenceCheck(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)  # valid labels, normalised ("E2")
    invalid_citations: list[str] = Field(default_factory=list)
    lexical_support: float | None = None
    numbers_not_in_evidence: list[str] = Field(default_factory=list)
    verdict: Verdict


class CitationReport(BaseModel):
    sentences: list[SentenceCheck]
    fabricated_labels: list[str]
    uncited_sentences: int
    weak_sentences: int

    @property
    def any_valid_citation(self) -> bool:
        return any(s.citations for s in self.sentences)


def _normalise_number(token: str) -> str:
    return token.replace(",", "").rstrip("%").rstrip(".")


def numbers_in(text: str) -> set[str]:
    return {_normalise_number(m.group(0)) for m in _NUMBER_RE.finditer(text)}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2 and w not in _STOP}


def check_sentence(text: str, raw_citations: list[str], evidence: dict[str, RetrievedChunk]) -> SentenceCheck:
    valid: list[str] = []
    invalid: list[str] = []
    for raw in raw_citations:
        match = _LABEL_RE.fullmatch(raw.strip().strip("[]()"))
        label = f"E{int(match.group(1))}" if match else raw.strip()
        if label in evidence:
            if label not in valid:
                valid.append(label)
        else:
            invalid.append(raw)
    if not valid:
        return SentenceCheck(
            text=text, invalid_citations=invalid, verdict="invalid" if invalid else "uncited"
        )
    cited_text = " ".join(evidence[label].text for label in valid)
    words = _content_words(text)
    support = (len(words & _content_words(cited_text)) / len(words)) if words else 1.0
    missing_numbers = sorted(numbers_in(text) - numbers_in(cited_text))
    verdict: Verdict = "supported" if support >= SUPPORT_THRESHOLD and not missing_numbers else "weak"
    return SentenceCheck(
        text=text,
        citations=valid,
        invalid_citations=invalid,
        lexical_support=round(support, 3),
        numbers_not_in_evidence=missing_numbers,
        verdict=verdict,
    )


def validate_answer(answer: LLMAnswer, evidence: dict[str, RetrievedChunk]) -> CitationReport:
    checks = [check_sentence(s.text, s.citations, evidence) for s in answer.sentences if s.text.strip()]
    fabricated = sorted({c for s in checks for c in s.invalid_citations})
    return CitationReport(
        sentences=checks,
        fabricated_labels=fabricated,
        uncited_sentences=sum(1 for s in checks if s.verdict in ("uncited", "invalid")),
        weak_sentences=sum(1 for s in checks if s.verdict == "weak"),
    )
