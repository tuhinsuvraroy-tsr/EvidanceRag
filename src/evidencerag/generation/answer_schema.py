"""Structured answer contract between the application and the LLM.

The model never writes document names or page numbers. It may only cite evidence labels (E1, E2, …)
that the context builder assigned; the application maps labels back to documents and pages.
That makes a fabricated reference *detectable* (unknown label) instead of plausible-looking.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AnswerStatus = Literal["answered", "partial", "insufficient_evidence", "ambiguous"]


class LLMSentence(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)


class LLMAnswer(BaseModel):
    status: AnswerStatus
    sentences: list[LLMSentence] = Field(default_factory=list)
    missing_information: str | None = None
    clarification_question: str | None = None


# Gemini responseSchema (OpenAPI-subset syntax, verified against the live API).
GEMINI_RESPONSE_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {
        "status": {"type": "STRING", "enum": ["answered", "partial", "insufficient_evidence", "ambiguous"]},
        "sentences": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "text": {"type": "STRING"},
                    "citations": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["text", "citations"],
            },
        },
        "missing_information": {"type": "STRING"},
        "clarification_question": {"type": "STRING"},
    },
    "required": ["status", "sentences"],
    "propertyOrdering": ["status", "sentences", "missing_information", "clarification_question"],
}


# Standard JSON Schema for OpenAI-compatible APIs (OpenRouter, Groq) with ``response_format: json_schema``.
# Strict mode needs every property listed in "required" and no extra properties; optional fields are nullable.
JSON_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "partial", "insufficient_evidence", "ambiguous"]},
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
        "missing_information": {"type": ["string", "null"]},
        "clarification_question": {"type": ["string", "null"]},
    },
    "required": ["status", "sentences", "missing_information", "clarification_question"],
    "additionalProperties": False,
}
