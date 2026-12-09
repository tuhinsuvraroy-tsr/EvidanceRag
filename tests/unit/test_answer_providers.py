"""OpenAI-compatible answer provider (Groq, OpenRouter) and the fallback chain, against simulated HTTP."""

import json

import httpx
import pytest

from evidencerag.errors import ProviderError
from evidencerag.generation.answer_schema import GEMINI_RESPONSE_SCHEMA, JSON_RESPONSE_SCHEMA
from evidencerag.generation.providers.chain import FallbackChain
from evidencerag.generation.providers.mock import MockProvider
from evidencerag.generation.providers.openai_compat import OpenAICompatibleProvider, to_json_schema

ANSWER = {"status": "answered", "sentences": [{"text": "Three epochs.", "citations": ["E1"]}],
          "missing_information": None, "clarification_question": None}


def provider(handler, name="groq", model="openai/gpt-oss-120b"):
    return OpenAICompatibleProvider(name, "k", model, transport=httpx.MockTransport(handler), max_total_wait_s=0)


def ok(content=ANSWER, model="openai/gpt-oss-120b"):
    return httpx.Response(200, json={"model": model, "choices": [{"message": {"content": json.dumps(content)},
                                                                   "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def test_converted_schema_matches_the_strict_json_schema():
    assert to_json_schema(GEMINI_RESPONSE_SCHEMA) == JSON_RESPONSE_SCHEMA


def test_requests_strict_json_schema_and_parses_answer():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        assert request.url.path.endswith("/chat/completions") and request.headers["authorization"] == "Bearer k"
        return ok()

    response = provider(handler).generate(system="rules", user="evidence", response_schema=GEMINI_RESPONSE_SCHEMA)
    body = seen[0]
    assert body["response_format"]["type"] == "json_schema" and body["response_format"]["json_schema"]["strict"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"] and body["temperature"] == 0.0
    assert body["reasoning_effort"] == "low"  # gpt-oss on Groq: short hidden reasoning
    assert json.loads(response.text) == ANSWER and response.provider == "groq" and response.usage.total_tokens == 15


def test_falls_back_to_json_mode_when_schema_is_rejected():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body["response_format"]["type"])
        if body["response_format"]["type"] == "json_schema":
            return httpx.Response(400, json={"error": {"message": "response_format json_schema is not supported"}})
        assert "JSON Schema" in body["messages"][0]["content"]
        return ok()

    p = provider(handler, name="openrouter", model="google/gemma-4-31b-it:free")
    assert json.loads(p.generate(system="s", user="u", response_schema=GEMINI_RESPONSE_SCHEMA).text) == ANSWER
    p.generate(system="s", user="u", response_schema=GEMINI_RESPONSE_SCHEMA)
    assert seen == ["json_schema", "json_object", "json_object"]  # remembered for the session


@pytest.mark.parametrize("status, code", [(429, "llm_rate_limited"), (503, "llm_unavailable"),
                                          (401, "llm_auth_failed"), (400, "llm_bad_request")])
def test_errors_map_to_provider_codes(status, code):
    with pytest.raises(ProviderError) as exc:
        provider(lambda r: httpx.Response(status, json={"error": {"message": "nope"}})).generate(
            system="s", user="u", response_schema=None)
    assert exc.value.code == code


def test_error_inside_a_200_response_and_empty_answers():
    with pytest.raises(ProviderError) as exc:
        provider(lambda r: httpx.Response(200, json={"error": {"message": "Provider returned error"}})).generate(
            system="s", user="u", response_schema=None)
    assert exc.value.code == "llm_unavailable"
    with pytest.raises(ProviderError):
        provider(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})).generate(
            system="s", user="u", response_schema=None)


class Failing:
    def __init__(self, name, model, code):
        self.name, self.model, self.code, self.calls = name, model, code, 0

    def generate(self, **kwargs):
        self.calls += 1
        raise ProviderError("down", code=self.code)


def test_chain_moves_on_and_rests_rate_limited_models():
    busy = Failing("groq", "openai/gpt-oss-120b", "llm_rate_limited")
    overloaded = Failing("gemini", "gemini-3.5-flash", "llm_unavailable")
    backup = MockProvider()
    chain = FallbackChain([busy, overloaded, backup])
    assert chain.model == "openai/gpt-oss-120b" and chain.members[0] == "groq:openai/gpt-oss-120b"
    first = chain.generate(system="s", user="u", response_schema=None)
    assert first.provider == backup.name and busy.calls == 1 and overloaded.calls == 1
    chain.generate(system="s", user="u", response_schema=None)
    assert busy.calls == 1 and overloaded.calls == 2  # the rate-limited model rests; the overloaded one is retried


def test_chain_reports_when_everything_is_down():
    chain = FallbackChain([Failing("groq", "a", "llm_rate_limited"), Failing("gemini", "b", "llm_unavailable")])
    with pytest.raises(ProviderError) as exc:
        chain.generate(system="s", user="u", response_schema=None)
    assert exc.value.code == "llm_rate_limited" and "busy" in exc.value.message
    with pytest.raises(ProviderError):
        FallbackChain([])


def test_settings_skip_chain_entries_without_keys():
    from pydantic import SecretStr

    from tests.conftest import offline_settings

    s = offline_settings(llm_provider="chain", groq_api_key=None, llm_api_key=SecretStr("g"), openrouter_api_key=None)
    assert [p for p, _ in s.usable_chain()] == ["gemini", "gemini"]
    s = s.model_copy(update={"groq_api_key": SecretStr("q")})
    assert s.usable_chain()[0] == ("groq", "openai/gpt-oss-120b")
    assert offline_settings(llm_provider="chain", llm_api_key=None).missing_credentials()


class Answering(MockProvider):
    def __init__(self, name, model):
        super().__init__()
        self.name, self.model, self.answered = name, model, 0

    def generate(self, **kwargs):
        self.answered += 1
        response = super().generate(**kwargs)
        return response.model_copy(update={"provider": self.name, "model": self.model})


def test_chain_starts_from_a_chosen_model_and_falls_back_when_it_is_resting():
    first = Answering("groq", "openai/gpt-oss-120b")
    chosen = Failing("gemini", "gemini-3.5-flash", "llm_rate_limited")
    chain = FallbackChain([first, chosen, Answering("openrouter", "google/gemma-4-31b-it:free")])
    answer = chain.generate(system="s", user="u", response_schema=None, prefer="gemini:gemini-3.5-flash")
    assert chosen.calls == 1 and answer.model == "openai/gpt-oss-120b"  # chosen was tried first, then the chain
    assert [s["available"] for s in chain.status()] == [True, False, True]  # chosen now rests (limit reached)
    chain.generate(system="s", user="u", response_schema=None, prefer="gemini:gemini-3.5-flash")
    assert chosen.calls == 1  # resting: skipped without a wasted call
    second = Answering("groq", "openai/gpt-oss-20b")
    chain = FallbackChain([first, second])
    assert chain.generate(system="s", user="u", response_schema=None, prefer="groq:openai/gpt-oss-20b").model == \
        "openai/gpt-oss-20b"
