"""Pinecone and Gemini-embedding clients against simulated HTTP (httpx.MockTransport)."""

import json

import httpx
import numpy as np
import pytest

from evidencerag.config import EmbeddingConfig
from evidencerag.embeddings.gemini import GEMINI_BASE_URL, GeminiEmbedder
from evidencerag.errors import EmbeddingError, IndexInconsistent
from evidencerag.storage.pinecone_store import PineconeVectorStore, _tag_value
from evidencerag.storage.vector_store import VectorItem


class FakePinecone:
    """Minimal in-memory imitation of the Pinecone control + data plane REST API."""

    def __init__(self, exists=False, dim=4, tag=None, vectors=None):
        self.index = {"name": "idx", "dimension": dim, "metric": "cosine", "host": "idx-abc.svc.pinecone.io",
                      "status": {"ready": True}, "tags": {"embedding_fingerprint": tag} if tag else {}} if exists else None
        self.vectors: dict[str, dict] = vectors or {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["Api-Key"] == "pc-key"
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else {}
        if request.url.host == "api.pinecone.io":
            if method == "GET":
                return httpx.Response(200, json=self.index) if self.index else httpx.Response(404, json={})
            if method == "POST":
                self.index = {"name": body["name"], "dimension": body["dimension"], "metric": body["metric"],
                              "host": "idx-abc.svc.pinecone.io", "status": {"ready": True}, "tags": body["tags"]}
                return httpx.Response(201, json=self.index)
            if method == "PATCH":
                self.index["tags"] = body["tags"]
                return httpx.Response(200, json=self.index)
        if path == "/vectors/upsert":
            for v in body["vectors"]:
                self.vectors[v["id"]] = v
            return httpx.Response(200, json={"upsertedCount": len(body["vectors"])})
        if path == "/query":
            q = np.array(body["vector"])
            allowed = body.get("filter", {}).get("doc_id", {}).get("$in")
            scored = [(vid, float(np.dot(q, v["values"]))) for vid, v in self.vectors.items()
                      if allowed is None or v["metadata"]["doc_id"] in allowed]
            scored.sort(key=lambda s: -s[1])
            return httpx.Response(200, json={"matches": [{"id": i, "score": s} for i, s in scored[: body["topK"]]]})
        if path == "/vectors/list":
            prefix = request.url.params.get("prefix", "")
            ids = sorted(i for i in self.vectors if i.startswith(prefix))
            token = request.url.params.get("paginationToken")
            start = int(token) if token else 0
            page = ids[start : start + 2]  # tiny pages to exercise pagination
            nxt = str(start + 2) if start + 2 < len(ids) else None
            return httpx.Response(200, json={"vectors": [{"id": i} for i in page], "pagination": {"next": nxt} if nxt else {}})
        if path == "/vectors/delete":
            for i in body["ids"]:
                self.vectors.pop(i, None)
            return httpx.Response(200, json={})
        if path == "/describe_index_stats":
            return httpx.Response(200, json={"namespaces": {"ns": {"vectorCount": len(self.vectors)}} if self.vectors else {}})
        return httpx.Response(404, json={"error": "unexpected"})


def store(fake: FakePinecone) -> PineconeVectorStore:
    return PineconeVectorStore("pc-key", "idx", transport=httpx.MockTransport(fake))


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_pinecone_creates_index_and_round_trips():
    fake = FakePinecone(exists=False)
    vs = store(fake)
    vs.ensure_ready(4, "gemini:m:4:abc")
    assert fake.index["dimension"] == 4 and fake.index["tags"]["embedding_fingerprint"] == _tag_value("gemini:m:4:abc")
    vs.upsert("ns", [VectorItem(f"d1-{i:05d}", unit(1, i, 0, 0), {"doc_id": "d1"}) for i in range(3)]
              + [VectorItem("d2-00000", unit(0, 0, 1, 0), {"doc_id": "d2"})])
    assert [m.id for m in vs.query("ns", unit(1, 0, 0, 0), 2)] == ["d1-00000", "d1-00001"]
    assert [m.id for m in vs.query("ns", unit(1, 0, 0, 0), 5, doc_ids=["d2"])] == ["d2-00000"]
    assert vs.list_ids("ns", prefix="d1-") == ["d1-00000", "d1-00001", "d1-00002"]  # paginated
    vs.delete_ids("ns", ["d1-00000"])
    assert vs.namespace_counts() == {"ns": 3}


def test_pinecone_refuses_wrong_dimension_or_foreign_embedder():
    with pytest.raises(IndexInconsistent):
        store(FakePinecone(exists=True, dim=8)).ensure_ready(4, "fp")
    occupied = FakePinecone(exists=True, dim=4, tag="other_model", vectors={"x-00000": {"values": [1, 0, 0, 0], "metadata": {"doc_id": "x"}}})
    with pytest.raises(IndexInconsistent):
        store(occupied).ensure_ready(4, "fp")


def test_pinecone_relabels_empty_index():
    fake = FakePinecone(exists=True, dim=4, tag="stale_test_tag")
    store(fake).ensure_ready(4, "gemini:m:4:abc")
    assert fake.index["tags"]["embedding_fingerprint"] == _tag_value("gemini:m:4:abc")


# ----------------------------------------------------------------------------- Gemini embedder


def embedder(handler, **kw) -> GeminiEmbedder:
    client = httpx.Client(base_url=GEMINI_BASE_URL, transport=httpx.MockTransport(handler))
    return GeminiEmbedder(EmbeddingConfig(model="gemini-embedding-001", dim=8, batch_size=2), "g-key", client=client, **kw)


def test_gemini_embedder_batches_task_types_and_normalises():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["x-goog-api-key"] == "g-key"
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0] + [0.0] * 6} for _ in body["requests"]]})

    emb = embedder(handler)
    docs = emb.embed_documents(["a", "b", "c"])
    assert docs.shape == (3, 8) and len(seen) == 2  # batch_size=2 → two requests
    np.testing.assert_allclose(docs[0], [0.6, 0.8] + [0.0] * 6, rtol=1e-6)  # unit length after normalisation
    assert {r["taskType"] for r in seen[0]["requests"]} == {"RETRIEVAL_DOCUMENT"}
    assert seen[0]["requests"][0]["outputDimensionality"] == 8
    emb.embed_query("q")
    assert seen[-1]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_gemini_embedder_retries_429_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "quota", "details": [{"retryDelay": "2s"}]}})
        return httpx.Response(200, json={"embeddings": [{"values": [1.0] + [0.0] * 7}]})

    assert embedder(handler).embed_query("q").shape == (8,)
    assert sleeps == [2.5]


def test_gemini_embedder_errors():
    with pytest.raises(EmbeddingError):
        embedder(lambda r: httpx.Response(400, json={"error": {"message": "bad"}})).embed_query("q")
    with pytest.raises(EmbeddingError):  # wrong dimensionality from the API
        embedder(lambda r: httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0]}]})).embed_query("q")
    with pytest.raises(EmbeddingError) as exc:
        GeminiEmbedder(EmbeddingConfig(), "")
    assert exc.value.code == "missing_credentials"


# ----------------------------------------------------------------------------- OpenRouter embedder


def or_embedder(handler, **kw):
    from evidencerag.embeddings.openrouter import OPENROUTER_BASE_URL, OpenRouterEmbedder

    client = httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(handler))
    config = EmbeddingConfig(backend="openrouter", model="nvidia/nemotron-3.5-embed-1b:free", dim=8, batch_size=2)
    return OpenRouterEmbedder(config, "or-key", client=client, **kw)


def _or_ok(body, width=16):
    # Out-of-order items on purpose: the client must sort by "index".
    items = [{"object": "embedding", "index": i, "embedding": [3.0, 4.0] + [0.0] * 6 + [9.0] * (width - 8)}
             for i, _ in enumerate(body["input"])]
    return httpx.Response(200, json={"object": "list", "data": list(reversed(items))})


def test_openrouter_embedder_batches_truncates_and_normalises():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path.endswith("/embeddings") and request.headers["authorization"] == "Bearer or-key"
        return _or_ok(body)

    emb = or_embedder(handler)
    docs = emb.embed_documents(["a", "b", "c"])
    assert docs.shape == (3, 8) and [len(b["input"]) for b in seen] == [2, 1]  # batch_size=2
    np.testing.assert_allclose(docs[0], [0.6, 0.8] + [0.0] * 6, rtol=1e-6)  # first 8 values, re-normalised
    assert seen[0]["model"] == "nvidia/nemotron-3.5-embed-1b:free" and seen[0]["input"] == ["a", "b"]  # no prefixes
    assert emb.info.backend == "openrouter" and emb.info.fingerprint.startswith("openrouter:")


def test_openrouter_embedder_waits_out_rate_limits_and_caches_queries(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "Rate limit exceeded"}})
        return _or_ok(json.loads(request.content))

    emb = or_embedder(handler)
    first = emb.embed_query("same question")
    assert sleeps == [7.0]
    assert np.array_equal(emb.embed_query("same question"), first) and calls["n"] == 2  # second call from cache


def test_openrouter_embedder_errors(monkeypatch):
    from evidencerag.embeddings.openrouter import OpenRouterEmbedder

    monkeypatch.setattr("time.sleep", lambda s: None)
    daily = or_embedder(lambda r: httpx.Response(429, json={"error": {"message": "Rate limit exceeded: free-models-per-day"}}))
    with pytest.raises(EmbeddingError) as exc:
        daily.embed_documents(["a"])
    assert exc.value.code == "embedding_quota_exhausted"
    with pytest.raises(EmbeddingError) as exc:
        or_embedder(lambda r: httpx.Response(401, json={"error": {"message": "No auth"}})).embed_query("q")
    assert exc.value.code == "embedding_auth_failed"
    with pytest.raises(EmbeddingError):  # an error reported inside a 200 response
        or_embedder(lambda r: httpx.Response(200, json={"error": {"message": "provider down"}})).embed_query("q")
    with pytest.raises(EmbeddingError):  # vectors smaller than the configured dimension
        or_embedder(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})).embed_query("q")
    busy = or_embedder(lambda r: httpx.Response(503, text="busy"), query_wait_s=0.0)
    with pytest.raises(EmbeddingError) as exc:
        busy.embed_query("q")
    assert exc.value.code == "embedding_rate_limited"
    with pytest.raises(EmbeddingError) as exc:
        OpenRouterEmbedder(EmbeddingConfig(), "")
    assert exc.value.code == "missing_credentials"


def test_openrouter_embedder_isolates_content_filter_rejections():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(list(body["input"]))
        if "flagged" in body["input"]:
            return httpx.Response(422, json={"error": {"message": "HTTP 422: input rejected by content safety screening"}})
        return _or_ok(body)

    emb = or_embedder(handler)
    emb._config = emb._config.model_copy(update={"batch_size": 64})
    docs = emb.embed_documents(["a", "b", "flagged", "c"])
    assert docs.shape == (4, 8)
    assert not docs[2].any() and all(docs[i].any() for i in (0, 1, 3))  # only the rejected text is a zero row
    assert seen[0] == ["a", "b", "flagged", "c"] and ["flagged"] in seen  # bisected down to the rejected text
    with pytest.raises(EmbeddingError) as exc:
        emb.embed_query("flagged")
    assert exc.value.code == "embedding_content_rejected"
