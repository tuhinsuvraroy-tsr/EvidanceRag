"""Embeddings through OpenRouter's OpenAI-compatible API (``POST /api/v1/embeddings``).

Default model: ``nvidia/nemotron-3.5-embed-1b:free`` (free on OpenRouter; 2048-d, unit-length vectors).
Measured on 2026-12-10 before adopting it:
  * The vectors are Matryoshka-style: keeping the first 768 values (then re-normalising) preserved, and slightly
    widened, the gap between a relevant and an unrelated passage. That keeps the 768-d index and Postgres storage.
  * ``query:`` / ``passage:`` prefixes did not help (smaller gap), so text is sent as is.
  * One request can carry a batch of texts.

Content screening: NVIDIA's free endpoint can reject an input ("content safety screening", HTTP 422). A rejected
batch is split in halves until the rejected texts are isolated; they come back as all-zero rows, which the document
service leaves out of the vector index (those passages stay searchable by keyword).

Rate limits: free models are limited per account (20/minute; a daily cap). Ingestion runs in the background,
so document batches wait out per-minute limits for up to ``document_wait_s``; interactive question embeddings
give up after ``query_wait_s``. A daily cap is reported immediately, since waiting cannot help.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict

import httpx
import numpy as np

from evidencerag.config import EmbeddingConfig
from evidencerag.embeddings.base import EmbedderInfo, l2_normalise
from evidencerag.errors import EmbeddingError
from evidencerag.retry import retry_delay_s

log = logging.getLogger(__name__)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_BATCH = 64
# Input limits (tokens) as listed by OpenRouter's model catalogue.
MAX_INPUT_TOKENS = {"nvidia/nemotron-3.5-embed-1b:free": 32768, "nvidia/nemotron-3.5-embed-8b:free": 32768}


class ContentRejected(EmbeddingError):
    code = "embedding_content_rejected"


def _is_daily_cap(response: httpx.Response) -> bool:
    text = response.text.lower()
    return "per-day" in text or "per day" in text or "daily" in text


class OpenRouterEmbedder:
    def __init__(
        self,
        config: EmbeddingConfig,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        document_wait_s: float = 600.0,
        query_wait_s: float = 15.0,
        app_url: str | None = None,
    ) -> None:
        if not api_key:
            raise EmbeddingError("Missing OpenRouter API key (EVIDENCERAG_OPENROUTER_API_KEY).",
                                 code="missing_credentials")
        headers = {"Authorization": f"Bearer {api_key}", "X-OpenRouter-Title": "EvidenceRAG"}
        if app_url:
            headers["HTTP-Referer"] = app_url
        self._config = config
        self._client = client or httpx.Client(base_url=OPENROUTER_BASE_URL, timeout=90)
        self._headers = headers
        self._document_wait_s = document_wait_s
        self._query_wait_s = query_wait_s
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.info = EmbedderInfo(
            backend="openrouter",
            model=config.model,
            dim=config.dim,
            max_input_tokens=MAX_INPUT_TOKENS.get(config.model, 8192),
            document_task="plain",  # no query/passage prefixes (they measured worse)
            query_task="plain",
        )

    # ------------------------------------------------------------------ HTTP

    def _post(self, texts: list[str], budget_s: float) -> list[list[float]]:
        body = {"model": self._config.model, "input": texts, "encoding_format": "float"}
        started = time.perf_counter()
        delay = 2.0
        attempt = 0
        while True:
            attempt += 1
            response = None
            try:
                response = self._client.post("/embeddings", json=body, headers=self._headers)
            except httpx.HTTPError as exc:
                error: EmbeddingError = EmbeddingError("Could not reach the OpenRouter embedding API.")
                cause: Exception | None = exc
            else:
                if response.status_code == 200:
                    data = response.json()
                    items = data.get("data")
                    if not isinstance(items, list):  # OpenRouter can report errors inside a 200 response
                        message = str((data.get("error") or {}).get("message", "no embeddings returned"))[:200]
                        raise EmbeddingError(f"OpenRouter embedding error: {message}")
                    if len(items) != len(texts):
                        raise EmbeddingError("OpenRouter returned a different number of embeddings than requested.")
                    return [item["embedding"] for item in sorted(items, key=lambda item: item.get("index", 0))]
                if response.status_code in (401, 403):
                    raise EmbeddingError("OpenRouter rejected the API key (check EVIDENCERAG_OPENROUTER_API_KEY).",
                                         code="embedding_auth_failed")
                if response.status_code == 402:
                    raise EmbeddingError("OpenRouter account balance is negative; free models are blocked until "
                                         "it is topped up.", code="embedding_quota_exhausted")
                if response.status_code == 429 and _is_daily_cap(response):
                    raise EmbeddingError("Today's free embedding allowance is used up. It resets at midnight UTC; "
                                         "reprocess the document after that.", code="embedding_quota_exhausted")
                if response.status_code == 422 and "safety" in response.text.lower():
                    raise ContentRejected("The embedding provider's content filter rejected this text.")
                if response.status_code not in _RETRY_STATUS:
                    message = response.text[:200]
                    raise EmbeddingError(f"OpenRouter embedding API returned HTTP {response.status_code}: {message}")
                error = EmbeddingError("The embedding service is busy (rate limited); please try again shortly.",
                                       code="embedding_rate_limited")
                cause = None
            wait = retry_delay_s(response, delay)
            if time.perf_counter() - started + wait > budget_s:
                raise error from cause
            log.warning("OpenRouter embedding retry %d in %.0fs", attempt, wait)
            time.sleep(wait)
            delay = min(delay * 2, 60.0)

    # ------------------------------------------------------------------ embedding

    def _post_screened(self, texts: list[str], budget_s: float) -> list[list[float] | None]:
        """Embed a batch; texts the content filter rejects come back as None (found by bisection)."""
        try:
            return list(self._post(texts, budget_s))
        except ContentRejected:
            if len(texts) == 1:
                log.warning("Embedding provider rejected one passage (content screening); it is left unindexed")
                return [None]
            middle = len(texts) // 2
            return self._post_screened(texts[:middle], budget_s) + self._post_screened(texts[middle:], budget_s)

    def _embed(self, texts: list[str], budget_s: float) -> np.ndarray:
        rows: list[list[float] | None] = []
        batch = min(self._config.batch_size, _MAX_BATCH)
        for i in range(0, len(texts), batch):
            rows.extend(self._post_screened(texts[i : i + batch], budget_s))
        width = next((len(r) for r in rows if r is not None), None)
        if width is None:
            raise ContentRejected("The embedding provider's content filter rejected all of this text.")
        vectors = [r if r is not None else [0.0] * width for r in rows]
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < self.info.dim:
            raise EmbeddingError(f"Expected at least {self.info.dim}-d embeddings, got shape {array.shape}.")
        # Matryoshka truncation, then re-normalise so inner product is cosine similarity again.
        return l2_normalise(array[:, : self.info.dim])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.info.dim), dtype=np.float32)
        return self._embed(texts, self._document_wait_s)

    def embed_query(self, text: str) -> np.ndarray:
        # Repeated questions (e.g. re-asked in a chat) cost no extra request.
        with self._cache_lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                self._query_cache.move_to_end(text)
                return cached.copy()
        vector = self._embed([text], self._query_wait_s)[0]
        with self._cache_lock:
            self._query_cache[text] = vector
            while len(self._query_cache) > 256:
                self._query_cache.popitem(last=False)
        return vector.copy()
