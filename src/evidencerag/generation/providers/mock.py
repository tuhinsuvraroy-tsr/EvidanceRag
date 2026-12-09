"""Deterministic mock LLM for tests and offline development.

Behaviour: picks the evidence block with the largest word overlap with the question; if the overlap
is too small it reports insufficient evidence, otherwise it answers with that block's first sentence
and cites it. It can also replay scripted raw responses (to test malformed output, fabricated
citations, prompt injection, etc.).
"""

from __future__ import annotations

import json
import re
from collections import deque

from evidencerag.generation.providers.base import LLMResponse, LLMUsage

_EVIDENCE_RE = re.compile(r'<evidence id="(E\d+)"[^>]*>\n?(.*?)\n?</evidence>', re.S)
_QUESTION_RE = re.compile(r"<question>\n?(.*?)\n?</question>", re.S)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = set(["the", "a", "an", "of", "to", "in", "is", "are", "was", "were", "what", "which", "how", "why", "does", "do", "did", "for", "and", "or", "on", "by", "with"])


class MockProvider:
    name = "mock"
    model = "mock-extractive-v1"

    def __init__(self, scripted: list[str] | None = None, min_overlap: int = 2) -> None:
        self._scripted = deque(scripted or [])
        self._min_overlap = min_overlap
        self.calls: list[dict] = []

    def generate(self, *, system: str, user: str, response_schema: dict | None) -> LLMResponse:
        self.calls.append({"system": system, "user": user})
        text = self._scripted.popleft() if self._scripted else self._answer(user)
        return LLMResponse(
            text=text, provider=self.name, model=self.model, model_version=self.model,
            finish_reason="STOP", usage=LLMUsage(prompt_tokens=len(user) // 4, output_tokens=len(text) // 4),
        )

    def _answer(self, user: str) -> str:
        question_match = _QUESTION_RE.search(user)
        question = question_match.group(1) if question_match else ""
        q_words = {w for w in _WORD_RE.findall(question.lower()) if w not in _STOP}
        best: tuple[int, str, str] | None = None
        for label, body in _EVIDENCE_RE.findall(user):
            overlap = len(q_words & set(_WORD_RE.findall(body.lower())))
            if best is None or overlap > best[0]:
                best = (overlap, label, body)
        if best is None or best[0] < self._min_overlap:
            return json.dumps({"status": "insufficient_evidence", "sentences": [],
                               "missing_information": "No passage matches the question."})
        sentence = re.split(r"(?<=[.!?])\s+", best[2].strip())[0]
        return json.dumps({"status": "answered", "sentences": [{"text": sentence, "citations": [best[1]]}]})
