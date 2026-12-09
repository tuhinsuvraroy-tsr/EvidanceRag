"""Provider-independent generation interface."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class LLMUsage(BaseModel):
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str  # requested model id
    model_version: str | None = None  # the version that actually answered (aliases move over time)
    finish_reason: str | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = 0.0


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, *, system: str, user: str, response_schema: dict | None) -> LLMResponse:
        """Raise ProviderError (with a specific ``code``) on any failure."""
        ...
