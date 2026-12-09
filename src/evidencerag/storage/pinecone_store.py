"""Pinecone serverless vector store over the REST API (httpx).

Why REST instead of the SDK: one HTTP client for every external service, explicit timeouts/retries,
and the same ``httpx.MockTransport`` testing approach as the Gemini clients.

Index identity: the embedder fingerprint is stored as an index *tag*. If the configured embedder
changes (model or dimension), start-up fails with ``IndexInconsistent`` instead of silently mixing
vector spaces. Metric is cosine, so query scores are cosine similarities.

Consistency caveat: Pinecone serverless is eventually consistent — vectors become searchable a few
seconds after upsert. Ingestion waits until the document's vectors are listable (bounded wait).
"""

from __future__ import annotations

import logging
import re
import time

import httpx
import numpy as np

from evidencerag.errors import IndexInconsistent, ProviderError
from evidencerag.storage.vector_store import VectorItem, VectorMatch

log = logging.getLogger(__name__)
CONTROL_PLANE = "https://api.pinecone.io"
API_VERSION = "2025-10"
_UPSERT_BATCH = 100
_DELETE_BATCH = 1000
_RETRY_STATUS = {429, 500, 502, 503, 504}


def _tag_value(fingerprint: str) -> str:
    # Pinecone tag values: letters, digits, '_' and '-' only (max 120 chars).
    return re.sub(r"[^A-Za-z0-9_-]", "_", fingerprint)[:120]


class PineconeVectorStore:
    name = "pinecone"

    def __init__(
        self,
        api_key: str,
        index_name: str,
        *,
        cloud: str = "aws",
        region: str = "us-east-1",
        transport: httpx.BaseTransport | None = None,
        ready_timeout_s: float = 120.0,
    ) -> None:
        if not api_key:
            raise ProviderError("Missing Pinecone API key (EVIDENCERAG_PINECONE_API_KEY).", code="missing_credentials")
        self._headers = {"Api-Key": api_key, "X-Pinecone-Api-Version": API_VERSION}
        self._index = index_name
        self._cloud, self._region = cloud, region
        self._transport = transport
        self._ready_timeout_s = ready_timeout_s
        self._control = httpx.Client(base_url=CONTROL_PLANE, headers=self._headers, timeout=30, transport=transport)
        self._data: httpx.Client | None = None

    # ------------------------------------------------------------------ http helpers

    def _request(self, client: httpx.Client, method: str, path: str, **kwargs) -> httpx.Response:
        delay = 1.0
        for attempt in range(5):
            try:
                response = client.request(method, path, **kwargs)
            except httpx.HTTPError as exc:
                if attempt == 4:
                    raise ProviderError("Could not reach Pinecone.", code="vector_store_unavailable") from exc
            else:
                if response.status_code not in _RETRY_STATUS or attempt == 4:
                    return response
            time.sleep(delay)
            delay *= 2
        raise ProviderError("Pinecone request failed.", code="vector_store_unavailable")  # pragma: no cover

    def _check(self, response: httpx.Response, what: str) -> dict:
        if response.status_code >= 400:
            detail = response.text[:200]
            raise ProviderError(f"Pinecone {what} failed (HTTP {response.status_code}): {detail}",
                                code="vector_store_error")
        return response.json() if response.content else {}

    @property
    def data(self) -> httpx.Client:
        if self._data is None:
            raise ProviderError("Pinecone index not initialised; call ensure_ready() first.")
        return self._data

    # ------------------------------------------------------------------ lifecycle

    def ensure_ready(self, dim: int, fingerprint: str) -> None:
        response = self._request(self._control, "GET", f"/indexes/{self._index}")
        if response.status_code == 404:
            log.info("Creating Pinecone index %s (dim=%d, cosine)", self._index, dim)
            body = {
                "name": self._index,
                "dimension": dim,
                "metric": "cosine",
                "spec": {"serverless": {"cloud": self._cloud, "region": self._region}},
                "deletion_protection": "disabled",
                "tags": {"embedding_fingerprint": _tag_value(fingerprint), "app": "evidencerag"},
            }
            self._check(self._request(self._control, "POST", "/indexes", json=body), "create index")
            response = self._request(self._control, "GET", f"/indexes/{self._index}")
        description = self._check(response, "describe index")

        if description.get("dimension") != dim or description.get("metric") != "cosine":
            raise IndexInconsistent(
                f"Pinecone index '{self._index}' has dimension={description.get('dimension')} "
                f"metric={description.get('metric')}; expected {dim}/cosine. Use a new index name or rebuild."
            )
        deadline = time.monotonic() + self._ready_timeout_s
        while not description.get("status", {}).get("ready"):
            if time.monotonic() > deadline:
                raise ProviderError("Pinecone index did not become ready in time.", code="vector_store_unavailable")
            time.sleep(2)
            description = self._check(self._request(self._control, "GET", f"/indexes/{self._index}"), "describe")
        host = description["host"]
        self._data = httpx.Client(
            base_url=f"https://{host}", headers=self._headers, timeout=30, transport=self._transport
        )

        tags = description.get("tags") or {}
        tag = tags.get("embedding_fingerprint")
        expected = _tag_value(fingerprint)
        if tag != expected:
            if sum(self.namespace_counts().values()) == 0:
                # An empty index can safely be (re)labelled for the current embedder.
                body = {"tags": {**tags, "embedding_fingerprint": expected, "app": "evidencerag"}}
                self._check(self._request(self._control, "PATCH", f"/indexes/{self._index}", json=body), "tag")
            else:
                raise IndexInconsistent(
                    f"Pinecone index '{self._index}' holds vectors from embedder '{tag}', but the current "
                    f"embedder is '{expected}'. Vectors from different models are not comparable — use a new "
                    "index name (EVIDENCERAG_PINECONE_INDEX) or run `evidencerag rebuild-index`."
                )

    # ------------------------------------------------------------------ data plane

    def upsert(self, namespace: str, items: list[VectorItem]) -> None:
        for i in range(0, len(items), _UPSERT_BATCH):
            batch = items[i : i + _UPSERT_BATCH]
            body = {
                "namespace": namespace,
                "vectors": [
                    {"id": it.id, "values": np.asarray(it.vector, dtype=np.float32).tolist(), "metadata": it.metadata}
                    for it in batch
                ],
            }
            result = self._check(self._request(self.data, "POST", "/vectors/upsert", json=body), "upsert")
            if result.get("upsertedCount", len(batch)) != len(batch):
                raise ProviderError("Pinecone upserted fewer vectors than sent.", code="vector_store_error")

    def query(
        self, namespace: str, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorMatch]:
        body: dict = {
            "namespace": namespace,
            "vector": np.asarray(vector, dtype=np.float32).tolist(),
            "topK": top_k,
            "includeMetadata": False,
            "includeValues": False,
        }
        if doc_ids is not None:
            body["filter"] = {"doc_id": {"$in": list(doc_ids)}}
        result = self._check(self._request(self.data, "POST", "/query", json=body), "query")
        return [VectorMatch(m["id"], float(m["score"])) for m in result.get("matches", [])]

    def list_ids(self, namespace: str, prefix: str = "") -> list[str]:
        ids: list[str] = []
        token: str | None = None
        while True:
            params = {"namespace": namespace, "limit": 100}
            if prefix:
                params["prefix"] = prefix
            if token:
                params["paginationToken"] = token
            result = self._check(self._request(self.data, "GET", "/vectors/list", params=params), "list")
            ids.extend(v["id"] for v in result.get("vectors", []))
            token = (result.get("pagination") or {}).get("next")
            if not token:
                return ids

    def delete_ids(self, namespace: str, ids: list[str]) -> None:
        for i in range(0, len(ids), _DELETE_BATCH):
            body = {"namespace": namespace, "ids": ids[i : i + _DELETE_BATCH]}
            response = self._request(self.data, "POST", "/vectors/delete", json=body)
            if response.status_code == 404:  # namespace already gone
                continue
            self._check(response, "delete")

    def namespace_counts(self) -> dict[str, int]:
        result = self._check(self._request(self.data, "POST", "/describe_index_stats", json={}), "stats")
        return {ns: info.get("vectorCount", 0) for ns, info in (result.get("namespaces") or {}).items()}
