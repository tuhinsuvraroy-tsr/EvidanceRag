"""A chain of answer models: try each in order and move on when one is busy, out of quota or failing.

Free tiers have small *per-model* daily quotas and occasional overload ("high demand"); chaining several free
models from different providers keeps the app answering. The model that answered is reported in the response, and
``QAService`` records whether it was the first in the chain.

A model that returns HTTP 429 is skipped for a cool-down period, so later questions don't each pay for a refused
call to a model whose daily quota is gone.
"""

from __future__ import annotations

import logging
import threading
import time

from evidencerag.errors import ProviderError
from evidencerag.generation.providers.base import LLMProvider, LLMResponse

log = logging.getLogger(__name__)
COOL_DOWN_S = 300.0


class FallbackChain:
    name = "chain"

    def __init__(self, providers: list[LLMProvider], *, cool_down_s: float = COOL_DOWN_S) -> None:
        if not providers:
            raise ProviderError("No answer model is configured (add a Groq, Gemini or OpenRouter key).",
                                code="missing_credentials")
        self._providers = providers
        self._cool_down_s = cool_down_s
        self._resting_until: dict[int, float] = {}
        self._lock = threading.Lock()
        self.model = providers[0].model

    @property
    def members(self) -> list[str]:
        return [f"{p.name}:{p.model}" for p in self._providers]

    def status(self) -> list[dict]:
        """Each model in order, and whether it is resting after hitting its rate limit or daily quota."""
        now = time.monotonic()
        with self._lock:
            return [{"id": f"{p.name}:{p.model}", "provider": p.name, "model": p.model,
                     "available": self._resting_until.get(i, 0) <= now,
                     "rests_for_s": max(0, round(self._resting_until.get(i, 0) - now))}
                    for i, p in enumerate(self._providers)]

    def generate(
        self, *, system: str, user: str, response_schema: dict | None, prefer: str | None = None
    ) -> LLMResponse:
        """Try ``prefer`` ("provider:model") first when given and not resting, then the others in order."""
        now = time.monotonic()
        with self._lock:
            ready = [i for i in range(len(self._providers)) if self._resting_until.get(i, 0) <= now]
        order = ready or list(range(len(self._providers)))  # everything resting: try them all anyway
        if prefer is not None:
            chosen = [i for i in order if f"{self._providers[i].name}:{self._providers[i].model}" == prefer]
            order = chosen + [i for i in order if i not in chosen]
        last_error: ProviderError | None = None
        for i in order:
            provider = self._providers[i]
            try:
                return provider.generate(system=system, user=user, response_schema=response_schema)
            except ProviderError as exc:
                last_error = exc
                if exc.code == "llm_rate_limited":
                    with self._lock:
                        self._resting_until[i] = time.monotonic() + self._cool_down_s
                log.warning("Answer model %s:%s failed (%s); trying the next one", provider.name, provider.model,
                            exc.code)
        assert last_error is not None
        raise ProviderError("All answer models are busy or out of free quota right now. Please try again later.",
                            code="llm_rate_limited") from last_error
