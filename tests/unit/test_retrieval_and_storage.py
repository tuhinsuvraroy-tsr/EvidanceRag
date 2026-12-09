import numpy as np
import pytest

from evidencerag.chunking.tokenizer import RegexTokenCounter
from evidencerag.config import ChunkingConfig
from evidencerag.embeddings.base import EmbedderInfo, l2_normalise
from evidencerag.embeddings.factory import check_chunk_fits_model
from evidencerag.embeddings.hashing import HashingEmbedder
from evidencerag.errors import ConfigurationError, IndexInconsistent
from evidencerag.retrieval.bm25 import BM25Index, reciprocal_rank_fusion, tokenize
from evidencerag.storage.vector_store import InMemoryVectorStore, VectorItem


def test_hashing_embedder_is_normalised_deterministic_and_lexical():
    emb = HashingEmbedder(dim=128)
    a, b = emb.embed_documents(["dense retrieval with embeddings", "dense retrieval with embeddings"])
    np.testing.assert_allclose(np.linalg.norm(a), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(a, b)
    q = emb.embed_query("dense retrieval")
    near = emb.embed_documents(["dense retrieval is useful"])[0]
    far = emb.embed_documents(["the weather is sunny today"])[0]
    assert q @ near > q @ far


def test_l2_normalise_handles_zero_vectors():
    out = l2_normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def test_chunk_size_guard():
    info = EmbedderInfo(backend="x", model="m", dim=8, max_input_tokens=512)
    check_chunk_fits_model(ChunkingConfig(size_tokens=256, overlap_tokens=0), info, RegexTokenCounter())
    with pytest.raises(ConfigurationError):
        check_chunk_fits_model(ChunkingConfig(size_tokens=400, overlap_tokens=0), info, RegexTokenCounter())


def test_fingerprint_changes_with_model_or_dim():
    base = EmbedderInfo(backend="gemini", model="gemini-embedding-001", dim=768, max_input_tokens=2048)
    assert base.fingerprint != base.model_copy(update={"dim": 512}).fingerprint
    assert base.fingerprint != base.model_copy(update={"model": "other"}).fingerprint


# ----------------------------------------------------------------------------- vector store


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_in_memory_vector_store_exact_cosine_and_filters():
    vs = InMemoryVectorStore()
    vs.ensure_ready(3, "fp")
    vs.upsert("c", [
        VectorItem("d1-00000", _unit([1, 0, 0]), {"doc_id": "d1"}),
        VectorItem("d1-00001", _unit([0.9, 0.1, 0]), {"doc_id": "d1"}),
        VectorItem("d2-00000", _unit([0, 1, 0]), {"doc_id": "d2"}),
    ])
    hits = vs.query("c", _unit([1, 0, 0]), 2)
    assert [h.id for h in hits] == ["d1-00000", "d1-00001"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert [h.id for h in vs.query("c", _unit([1, 0, 0]), 5, doc_ids=["d2"])] == ["d2-00000"]
    assert vs.query("other-namespace", _unit([1, 0, 0]), 5) == []
    assert vs.list_ids("c", "d1-") == ["d1-00000", "d1-00001"]
    vs.delete_ids("c", ["d1-00000"])
    assert vs.namespace_counts() == {"c": 2}


def test_vector_store_rejects_different_embedder():
    vs = InMemoryVectorStore()
    vs.ensure_ready(3, "fp-a")
    with pytest.raises(IndexInconsistent):
        vs.ensure_ready(3, "fp-b")


def test_vector_store_matches_numpy_oracle():
    rng = np.random.default_rng(7)
    vectors = l2_normalise(rng.normal(size=(200, 32)))
    vs = InMemoryVectorStore()
    vs.ensure_ready(32, "fp")
    vs.upsert("ns", [VectorItem(f"d-{i:05d}", v, {"doc_id": "d"}) for i, v in enumerate(vectors)])
    query = l2_normalise(rng.normal(size=(1, 32)))[0]
    expected = np.argsort(-(vectors @ query))[:10]
    assert [h.id for h in vs.query("ns", query, 10)] == [f"d-{i:05d}" for i in expected]


# ----------------------------------------------------------------------------- BM25 / RRF


def test_bm25_hand_computed_ranking():
    index = BM25Index(["a", "b", "c"], ["dense retrieval model", "bm25 lexical retrieval", "cooking pasta recipes"])
    hits = index.search("lexical retrieval", top_k=3)
    assert [h[0] for h in hits] == ["b", "a"]  # "c" shares no terms → not returned
    assert hits[0][1] > hits[1][1] > 0


def test_bm25_idf_formula():
    index = BM25Index(["a", "b"], ["alpha beta", "alpha gamma"])
    # df(alpha)=2, N=2 → ln(1 + 0.5/2.5); df(beta)=1 → ln(1 + 1.5/1.5)
    assert index._idf["alpha"] == pytest.approx(np.log(1.2))
    assert index._idf["beta"] == pytest.approx(np.log(2.0))


def test_bm25_respects_allowed_set_and_tokenizes_identifiers():
    assert "bleu-4" in tokenize("We report BLEU-4 and Recall@5.")
    index = BM25Index(["a", "b"], ["bleu-4 score", "bleu-4 metric"])
    assert [h[0] for h in index.search("bleu-4", 5, allowed={"b"})] == ["b"]


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "z"]], k=60)
    assert [f[0] for f in fused] == ["y", "z", "x"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
