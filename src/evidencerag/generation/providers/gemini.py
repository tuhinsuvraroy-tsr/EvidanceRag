"""Google Gemini ``generateContent`` over REST.

* The system prompt goes in ``systemInstruction``, separate from the user turn that carries the
  (untrusted) evidence — one layer of prompt-injection defence, not a guarantee.
* Structured output: ``responseMimeType=application/json`` + ``responseSchema``.
* Reproducibility: temperature 0 and a fixed seed reduce, but do not eliminate, run-to-run variation
  for hosted models; ``modelVersion`` from the response is recorded because aliases such as
  ``gemini-3.5-flash`` are re-pointed by Google over time (observed: served by gemini-3.6-flash).
"""

from __future__ import annotations

import logging
import time

import httpx

from evidencerag.errors import ProviderError
from evidencerag.generation.providers.base import LLMResponse, LLMUsage
from evidencerag.retry import retry_delay_s

log = logging.getLogger(__name__)
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_RETRY_STATUS = {429, 500, 502, 503, 504}


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_output_tokens: int = 2048,
        thinking_level: str | None = "low",
        timeout_s: float = 90.0,
        max_retries: int = 4,
        max_total_wait_s: float = 20.0,
        fallback_models: list[str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError("Missing Gemini API key (EVIDENCERAG_LLM_API_KEY).", code="missing_credentials")
        self.model = model
        # Tried in order only when the previous model is rate-limited / out of quota.
        self._fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self._key = api_key
        self._temperature = temperature
        self._seed = seed
        self._max_output_tokens = max_output_tokens
        self._thinking_level = thinking_level
        self._max_retries = max_retries
        self._max_total_wait_s = max_total_wait_s
        self._client = httpx.Client(base_url=GEMINI_BASE_URL, timeout=timeout_s, transport=transport)

    def _body(self, system: str, user: str, response_schema: dict | None) -> dict:
        config: dict = {"temperature": self._temperature, "maxOutputTokens": self._max_output_tokens}
        if self._seed is not None:
            config["seed"] = self._seed
        if response_schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseSchema"] = response_schema
        if self._thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self._thinking_level}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": config,
        }

    def generate(self, *, system: str, user: str, response_schema: dict | None) -> LLMResponse:
        """Call the primary model; on quota exhaustion fall back to the next configured model.

        The free Gemini tier has small *per-model daily* quotas (observed: 20 requests/day for
        gemini-3.5-flash). The model that actually answered is reported in ``LLMResponse.model``.
        """
        body = self._body(system, user, response_schema)
        last_error: ProviderError | None = None
        for model in [self.model, *self._fallback_models]:
            try:
                return self._generate_with(model, body)
            except ProviderError as exc:
                if exc.code != "llm_rate_limited":
                    raise
                log.warning("Gemini model %s is rate-limited/out of quota; trying fallback", model)
                last_error = exc
        assert last_error is not None
        raise last_error

    def _generate_with(self, model: str, body: dict) -> LLMResponse:
        started = time.perf_counter()
        delay = 1.0
        response: httpx.Response | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post(
                    f"/models/{model}:generateContent", json=body, headers={"x-goog-api-key": self._key}
                )
            except httpx.TimeoutException as exc:
                if attempt == self._max_retries:
                    raise ProviderError("The Gemini API timed out.", code="llm_timeout") from exc
            except httpx.HTTPError as exc:
                if attempt == self._max_retries:
                    raise ProviderError("Could not reach the Gemini API.", code="llm_unavailable") from exc
            else:
                if response.status_code not in _RETRY_STATUS or attempt == self._max_retries:
                    break
            wait = retry_delay_s(response, delay) if response is not None else delay
            if time.perf_counter() - started + wait > self._max_total_wait_s:
                break  # interactive budget exhausted: report the last error instead of hanging
            log.warning("Gemini generation retry %d in %.1fs (HTTP %s)", attempt + 1, wait,
                        response.status_code if response is not None else "network")
            time.sleep(wait)
            delay *= 2
        if response is None:
            raise ProviderError("Could not reach the Gemini API.", code="llm_unavailable")
        assert response is not None
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code in (401, 403):
            raise ProviderError("The Gemini API rejected the API key.", code="llm_auth_failed")
        if response.status_code == 429:
            raise ProviderError("Gemini rate limit or quota exceeded. Try again shortly.", code="llm_rate_limited")
        if response.status_code >= 400:
            try:
                message = response.json().get("error", {}).get("message", "")
            except ValueError:
                message = response.text
            raise ProviderError(f"Gemini API error (HTTP {response.status_code}): {message[:200]}",
                                code="llm_bad_request")

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError(f"Gemini returned no answer ({reason}).", code="llm_blocked")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        meta = data.get("usageMetadata") or {}
        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            model_version=data.get("modelVersion"),
            finish_reason=candidate.get("finishReason"),
            usage=LLMUsage(
                prompt_tokens=meta.get("promptTokenCount"),
                output_tokens=meta.get("candidatesTokenCount"),
                thinking_tokens=meta.get("thoughtsTokenCount"),
                total_tokens=meta.get("totalTokenCount"),
            ),
            latency_ms=latency_ms,
        )
