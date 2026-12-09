"""Google Gemini embeddings over REST (``batchEmbedContents``).

* Asymmetric retrieval: documents use ``taskType=RETRIEVAL_DOCUMENT``, questions use
  ``RETRIEVAL_QUERY``. The model was trained to place a question near the passages that answer it.
* ``outputDimensionality=768``: gemini-embedding-001 is Matryoshka-trained, so its 3072-d vectors can
  be truncated. Truncated vectors are NOT unit-length (measured norm ≈ 0.59), so we L2-normalise —
  otherwise inner product would not equal cosine similarity.
* Batches of ≤100 texts per request (API limit); transient errors (429/5xx) are retried with backoff.
"""

from __future__ import annotations

import logging
import time

import httpx
import numpy as np

from evidencerag.config import EmbeddingConfig
from evidencerag.embeddings.base import EmbedderInfo, l2_normalise
from evidencerag.errors import EmbeddingError
from evidencerag.retry import retry_delay_s

log = logging.getLogger(__name__)
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_MAX_BATCH = 100
_RETRY_STATUS = {429, 500, 502, 503, 504}
# Documented input limit of gemini-embedding-001 (tokens).
MAX_INPUT_TOKENS = {"gemini-embedding-001": 2048, "gemini-embedding-2": 8192}


class GeminiEmbedder:
    def __init__(
        self,
        config: EmbeddingConfig,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        max_retries: int = 12,
        document_wait_s: float = 600.0,
        query_wait_s: float = 20.0,
    ) -> None:
        if not api_key:
            raise EmbeddingError("Missing Gemini API key (EVIDENCERAG_LLM_API_KEY).", code="missing_credentials")
        self._config = config
        self._key = api_key
        self._client = client or httpx.Client(base_url=GEMINI_BASE_URL, timeout=60)
        self._max_retries = max_retries
        # Ingestion runs in the background, so document batches may wait out per-minute quotas;
        # an interactive question must not hang.
        self._document_wait_s = document_wait_s
        self._query_wait_s = query_wait_s
        self.info = EmbedderInfo(
            backend="gemini",
            model=config.model,
            dim=config.dim,
            max_input_tokens=MAX_INPUT_TOKENS.get(config.model, 2048),
            document_task="RETRIEVAL_DOCUMENT",
            query_task="RETRIEVAL_QUERY",
        )

    def _post(self, path: str, body: dict, budget_s: float) -> dict:
        delay = 1.0
        started = time.perf_counter()
        for attempt in range(self._max_retries + 1):
            response = None
            try:
                response = self._client.post(path, json=body, headers={"x-goog-api-key": self._key})
            except httpx.HTTPError as exc:
                if attempt == self._max_retries:
                    raise EmbeddingError("Could not reach the Gemini embedding API.") from exc
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in _RETRY_STATUS or attempt == self._max_retries:
                    message = response.json().get("error", {}).get("message", "") if response.content else ""
                    raise EmbeddingError(
                        f"Gemini embedding API returned HTTP {response.status_code}: {message[:200]}"
                    )
            wait = retry_delay_s(response, delay)
            if time.perf_counter() - started + wait > budget_s:
                raise EmbeddingError("Gemini embedding API is rate limited; try again shortly.", code="embedding_rate_limited")
            log.warning("Gemini embedding retry %d in %.1fs after transient failure", attempt + 1, wait)
            time.sleep(wait)
            delay *= 2
        raise EmbeddingError("Gemini embedding API failed after retries.")  # pragma: no cover

    def _embed(self, texts: list[str], task: str, budget_s: float) -> np.ndarray:
        model = f"models/{self._config.model}"
        vectors: list[list[float]] = []
        batch = min(self._config.batch_size, _MAX_BATCH)
        for i in range(0, len(texts), batch):
            requests = [
                {
                    "model": model,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task,
                    "outputDimensionality": self._config.dim,
                }
                for text in texts[i : i + batch]
            ]
            data = self._post(f"/{model}:batchEmbedContents", {"requests": requests}, budget_s)
            embeddings = data.get("embeddings", [])
            if len(embeddings) != len(requests):
                raise EmbeddingError("Gemini returned a different number of embeddings than requested.")
            vectors.extend(e["values"] for e in embeddings)
        array = np.asarray(vectors, dtype=np.float32)
        if array.shape[1] != self.info.dim:
            raise EmbeddingError(f"Expected {self.info.dim}-d embeddings, got {array.shape[1]}-d.")
        return l2_normalise(array)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.info.dim), dtype=np.float32)
        return self._embed(texts, self.info.document_task, self._document_wait_s)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], self.info.query_task, self._query_wait_s)[0]
