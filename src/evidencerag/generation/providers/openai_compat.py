"""Chat models behind OpenAI-compatible APIs: Groq and OpenRouter (``POST /chat/completions``).

* The system prompt and the (untrusted) evidence stay in separate messages, as with Gemini.
* Structured output: ``response_format`` with a strict JSON Schema converted from the Gemini schema. If a model or
  provider rejects JSON Schema, the call is repeated once in JSON mode with the schema written into the prompt;
  ``QAService`` validates the result either way.
* Errors map to ``ProviderError`` codes; rate limits, overload and outages are what ``FallbackChain`` moves past.
"""

from __future__ import annotations

import copy
import json
import logging
import time

import httpx

from evidencerag.errors import ProviderError
from evidencerag.generation.providers.base import LLMResponse, LLMUsage
from evidencerag.retry import retry_delay_s

log = logging.getLogger(__name__)
BASE_URLS = {"groq": "https://api.groq.com/openai/v1", "openrouter": "https://openrouter.ai/api/v1"}
_RETRY_STATUS = {500, 502, 503, 504}


def to_json_schema(schema: dict) -> dict:
    """Gemini's OpenAPI-style schema → strict JSON Schema (lower-case types, nullable optional fields)."""

    def convert(node: dict) -> dict:
        out = {k: copy.deepcopy(v) for k, v in node.items() if k not in ("propertyOrdering", "properties", "items")}
        if "type" in out:
            out["type"] = str(out["type"]).lower()
        if "items" in node:
            out["items"] = convert(node["items"])
        if "properties" in node:
            required = set(node.get("required", []))
            props = {}
            for name, child in node["properties"].items():
                converted = convert(child)
                if name not in required:
                    converted["type"] = [converted["type"], "null"]
                props[name] = converted
            out["properties"] = props
            out["required"] = list(node["properties"])
            out["additionalProperties"] = False
        return out

    return convert(schema)


class OpenAICompatibleProvider:
    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_output_tokens: int = 2048,
        timeout_s: float = 90.0,
        max_total_wait_s: float = 20.0,
        app_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if provider not in BASE_URLS:
            raise ProviderError(f"Unknown provider {provider!r}.", code="llm_bad_request")
        if not api_key:
            raise ProviderError(f"Missing API key for {provider}.", code="missing_credentials")
        self.name = provider
        self.model = model
        self._temperature = temperature
        self._seed = seed
        self._max_output_tokens = max_output_tokens
        self._max_total_wait_s = max_total_wait_s
        headers = {"Authorization": f"Bearer {api_key}"}
        if provider == "openrouter":
            headers["X-OpenRouter-Title"] = "EvidenceRAG"
            if app_url:
                headers["HTTP-Referer"] = app_url
        self._client = httpx.Client(base_url=BASE_URLS[provider], timeout=timeout_s, headers=headers,
                                    transport=transport)
        self._json_schema_ok = True  # flips off for the session if the model rejects JSON Schema

    def _body(self, system: str, user: str, response_schema: dict | None) -> dict:
        body: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self._temperature,
            "max_tokens": self._max_output_tokens,
        }
        if self._seed is not None:
            body["seed"] = self._seed
        if "gpt-oss" in self.model:  # reasoning models: keep the hidden reasoning short (latency, daily token caps)
            body["reasoning_effort" if self.name == "groq" else "reasoning"] = (
                "low" if self.name == "groq" else {"effort": "low"})
        if response_schema is not None:
            schema = to_json_schema(response_schema)
            if self._json_schema_ok:
                body["response_format"] = {"type": "json_schema",
                                           "json_schema": {"name": "answer", "strict": True, "schema": schema}}
            else:
                body["response_format"] = {"type": "json_object"}
                body["messages"][0]["content"] = (system + "\n\nReply with one JSON object that matches this JSON "
                                                  "Schema exactly, and nothing else:\n" + json.dumps(schema))
        return body

    def generate(self, *, system: str, user: str, response_schema: dict | None) -> LLMResponse:
        try:
            return self._generate(self._body(system, user, response_schema))
        except ProviderError as exc:
            if exc.code == "llm_schema_unsupported" and response_schema is not None and self._json_schema_ok:
                log.warning("%s/%s rejected JSON Schema output; retrying in JSON mode", self.name, self.model)
                self._json_schema_ok = False
                return self._generate(self._body(system, user, response_schema))
            raise

    def _generate(self, body: dict) -> LLMResponse:
        started = time.perf_counter()
        delay = 1.0
        while True:
            response = None
            try:
                response = self._client.post("/chat/completions", json=body)
            except httpx.TimeoutException as exc:
                raise ProviderError(f"{self.name} timed out.", code="llm_timeout") from exc
            except httpx.HTTPError as exc:
                raise ProviderError(f"Could not reach {self.name}.", code="llm_unavailable") from exc
            if response.status_code not in _RETRY_STATUS:
                break
            wait = retry_delay_s(response, delay)
            if time.perf_counter() - started + wait > self._max_total_wait_s:
                break
            log.warning("%s generation retry in %.1fs (HTTP %s)", self.name, wait, response.status_code)
            time.sleep(wait)
            delay *= 2
        latency_ms = (time.perf_counter() - started) * 1000
        status = response.status_code
        text = response.text[:300]
        if status in (401, 403):
            raise ProviderError(f"{self.name} rejected the API key.", code="llm_auth_failed")
        if status == 402:
            raise ProviderError(f"{self.name}: no credit for this model.", code="llm_rate_limited")
        if status == 429:
            raise ProviderError(f"{self.name} rate limit or daily quota reached.", code="llm_rate_limited")
        if status in _RETRY_STATUS:
            raise ProviderError(f"{self.name} is overloaded right now (HTTP {status}).", code="llm_unavailable")
        if status == 400 and ("response_format" in text or "json_schema" in text or "schema" in text.lower()):
            raise ProviderError(f"{self.model} does not support JSON Schema output.", code="llm_schema_unsupported")
        if status >= 400:
            raise ProviderError(f"{self.name} error (HTTP {status}): {text[:200]}", code="llm_bad_request")

        data = response.json()
        if data.get("error"):  # OpenRouter can report upstream failures inside a 200 response
            message = str(data["error"].get("message", "upstream error"))[:200]
            raise ProviderError(f"{self.name}: {message}", code="llm_unavailable")
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.name} returned no answer.", code="llm_blocked")
        choice = choices[0]
        content = (choice.get("message") or {}).get("content") or ""
        if not content.strip():
            raise ProviderError(f"{self.name} returned an empty answer.", code="llm_unavailable")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=content,
            provider=self.name,
            model=self.model,
            model_version=data.get("model"),
            finish_reason=choice.get("finish_reason"),
            usage=LLMUsage(prompt_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                           total_tokens=usage.get("total_tokens")),
            latency_ms=latency_ms,
        )
