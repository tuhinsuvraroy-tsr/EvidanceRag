"""Service-level integration tests (in-memory backends, hashing embedder, mock LLM)."""

import json

import pytest

from evidencerag.errors import DuplicateDocument, UploadRejected, ValidationError
from evidencerag.generation.providers.mock import MockProvider
from evidencerag.storage.vector_store import VectorItem
from tests import pdf_factory as pf


def ingest(services, data, name="paper.pdf", collection="default"):
    record = services.documents.submit(name, data, collection)
    return services.documents.process(record.doc_id)


def test_ingest_pipeline_persists_pages_chunks_and_vectors(services):
    doc = ingest(services, pf.research_paper_pdf())
    assert doc.status == "ready" and doc.page_count == 4 and doc.n_chunks > 0
    assert doc.title == "Retrieval Benchmarks for Scientific QA"
    assert set(doc.timings) >= {"extract_ms", "chunk_ms", "embed_ms", "index_ms"}
    pages = services.documents.pages(doc.doc_id)
    assert [p.page_number for p in pages] == [1, 2, 3, 4]
    vector_ids = services.vectors.list_ids("default", prefix=f"{doc.doc_id}-")
    chunk_ids = [c.chunk_id for c in services.repo.list_chunks(doc_ids=[doc.doc_id])]
    assert sorted(vector_ids) == sorted(chunk_ids) and len(chunk_ids) == doc.n_chunks


def test_question_is_answered_with_traceable_citation(services):
    doc = ingest(services, pf.research_paper_pdf())
    result = services.qa.answer("How many epochs was the encoder fine-tuned for?")
    assert result.status == "answered", result
    sentence = result.sentences[0]
    assert sentence.citations and sentence.verdict in ("supported", "weak")
    cited = [e for e in result.evidence if e.cited]
    assert cited and cited[0].chunk.doc_id == doc.doc_id
    assert cited[0].chunk.page_start == 2  # the epochs sentence is on page 2
    page_text = services.documents.pages(doc.doc_id)[1].text
    assert "3 epochs" in page_text and "3 epochs" in cited[0].chunk.text


def test_insufficient_evidence_when_nothing_matches(services):
    ingest(services, pf.research_paper_pdf())
    result = services.qa.answer("What is the capital city of Australia?")
    assert result.status == "insufficient_evidence"
    assert not result.sentences


def test_no_documents(services):
    result = services.qa.answer("anything at all?")
    assert result.status == "insufficient_evidence" and result.status_reason == "no_documents"


def test_evidence_threshold_abstains_before_llm(services, mock_llm):
    ingest(services, pf.research_paper_pdf())
    result = services.qa.answer("How many epochs?", min_evidence_score=0.99)
    assert result.status_reason == "below_evidence_threshold"
    assert mock_llm.calls == []


def test_document_scope_and_collections(services):
    a = ingest(services, pf.research_paper_pdf(), "a.pdf", collection="papers")
    b = ingest(services, pf.single_column_pdf(["Pasta should be cooked for 9 minutes in salted water."]),
               "b.pdf", collection="papers")
    other = ingest(services, pf.single_column_pdf(["Pasta in another collection boils for 12 minutes."]),
                   "c.pdf", collection="kitchen")
    scoped = services.retriever.retrieve("pasta minutes", collection="papers", doc_ids=[a.doc_id])
    assert {c.doc_id for c in scoped.chunks} <= {a.doc_id}
    both = services.retriever.retrieve("pasta minutes", collection="papers")
    assert b.doc_id in {c.doc_id for c in both.chunks}
    assert other.doc_id not in {c.doc_id for c in both.chunks}
    assert services.documents.collections() == {"papers": 2, "kitchen": 1}


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retrieval_modes_return_ranked_source_linked_chunks(services, mode):
    ingest(services, pf.research_paper_pdf())
    result = services.retriever.retrieve("Recall@5 of BM25 on SciQA-Lite", collection="default", mode=mode, top_k=3)
    assert 0 < len(result.chunks) <= 3
    assert [c.rank for c in result.chunks] == list(range(1, len(result.chunks) + 1))
    assert all(c.score_type == {"dense": "cosine", "bm25": "bm25", "hybrid": "rrf"}[mode] for c in result.chunks)
    assert any("0.64" in c.text for c in result.chunks)


def test_delete_removes_everything_and_is_not_retrievable(services):
    doc = ingest(services, pf.research_paper_pdf())
    assert services.retriever.retrieve("epochs", collection="default").chunks
    services.documents.delete(doc.doc_id)
    assert services.repo.get_document(doc.doc_id) is None
    assert services.repo.get_pdf(doc.doc_id) is None
    assert services.repo.get_pages(doc.doc_id) == []
    assert services.repo.list_chunks(doc_ids=[doc.doc_id]) == []
    assert services.vectors.list_ids("default", prefix=doc.doc_id) == []
    assert services.retriever.retrieve("epochs", collection="default").chunks == []


def test_duplicate_and_limits(services):
    data = pf.research_paper_pdf()
    ingest(services, data)
    with pytest.raises(DuplicateDocument):
        services.documents.submit("again.pdf", data, "default")
    services.settings.max_documents = 1
    with pytest.raises(UploadRejected) as exc:
        services.documents.submit("new.pdf", pf.single_column_pdf(["other"]), "default")
    assert exc.value.code == "document_limit"
    with pytest.raises(ValidationError):
        services.documents.submit("x.pdf", data, "Bad Collection!")


def test_failed_documents_record_reason_and_leave_no_vectors(services):
    for data, code in [(pf.encrypted_pdf(), "encrypted_pdf"), (pf.image_only_pdf(), "no_text_layer")]:
        record = services.documents.submit("bad.pdf", data, "default")
        doc = services.documents.process(record.doc_id)
        assert doc.status == "failed" and doc.error_code == code and doc.error_message
        assert services.vectors.list_ids("default", prefix=doc.doc_id) == []


def test_reprocess_with_new_chunking_replaces_chunks(services):
    doc = ingest(services, pf.research_paper_pdf())
    before = doc.n_chunks
    services.settings.chunk_size_tokens = 32
    services.settings.chunk_overlap_tokens = 0
    again = services.documents.reprocess(doc.doc_id)
    assert again.status == "ready" and again.n_chunks > before
    assert len(services.vectors.list_ids("default", prefix=doc.doc_id)) == again.n_chunks


# ----------------------------------------------------------------------------- consistency / recovery


def test_reconcile_repairs_interrupted_and_inconsistent_state(services):
    ok = ingest(services, pf.research_paper_pdf())
    # 1) a process that died mid-ingestion
    stuck = services.documents.submit("stuck.pdf", pf.single_column_pdf(["stuck document text"]), "default")
    services.repo.update_document(stuck.doc_id, status="processing")
    services.vectors.upsert("default", [VectorItem(f"{stuck.doc_id}-00000", services.embedder.embed_query("x"),
                                                    {"doc_id": stuck.doc_id})])
    # 2) orphan vectors of a document that no longer exists
    services.vectors.upsert("default", [VectorItem("ffffffffffffffff-00000", services.embedder.embed_query("y"),
                                                    {"doc_id": "ffffffffffffffff"})])
    # 3) a ready document that lost some vectors
    lost = services.vectors.list_ids("default", prefix=f"{ok.doc_id}-")[:2]
    services.vectors.delete_ids("default", lost)

    report = services.documents.reconcile(startup=True)
    assert report.interrupted_marked_failed == [stuck.doc_id]
    # The interrupted doc's vector is removed when it is marked failed; the unknown doc's is an orphan.
    assert report.orphan_vectors_deleted == 1
    assert services.vectors.list_ids("default", prefix=stuck.doc_id) == []
    assert services.vectors.list_ids("default", prefix="ffffffffffffffff") == []
    assert report.documents_reindexed == [ok.doc_id]
    assert services.repo.get_document(stuck.doc_id).error_code == "interrupted"
    assert len(services.vectors.list_ids("default", prefix=f"{ok.doc_id}-")) == ok.n_chunks
    assert services.documents.reconcile().consistent


def test_reconcile_completes_interrupted_deletion(services):
    doc = ingest(services, pf.research_paper_pdf())
    services.repo.update_document(doc.doc_id, status="deleting")
    assert services.retriever.retrieve("epochs", collection="default").chunks == []  # invisible while deleting
    report = services.documents.reconcile()
    assert report.deletions_completed == [doc.doc_id] and services.repo.get_document(doc.doc_id) is None


# ----------------------------------------------------------------------------- generation edge cases


def _answer_with(services, scripted):
    services.qa._llm = MockProvider(scripted=scripted)
    ingest(services, pf.research_paper_pdf())
    return services.qa.answer("How many epochs was the encoder fine-tuned for?")


def test_fabricated_citations_are_reported(services):
    result = _answer_with(services, [json.dumps({"status": "answered", "sentences": [
        {"text": "The encoder was fine-tuned for 3 epochs.", "citations": ["E1", "E42"]}]})])
    assert result.status == "answered" and result.fabricated_citations == ["E42"]


def test_answer_without_valid_citations_is_withheld(services):
    result = _answer_with(services, [json.dumps({"status": "answered", "sentences": [
        {"text": "It was trained for 100 epochs.", "citations": ["page 7"]}]})])
    assert result.status == "insufficient_evidence" and result.status_reason == "uncited_answer_rejected"
    assert result.sentences == []


def test_malformed_output_is_retried_then_reported(services):
    good = json.dumps({"status": "answered", "sentences": [{"text": "Fine-tuned for 3 epochs.", "citations": ["E1"]}]})
    assert _answer_with(services, ["not json", good]).status == "answered"


def test_persistently_malformed_output_is_an_error(services):
    result = _answer_with(services, ["nope", "still nope"])
    assert result.status == "error" and result.status_reason == "invalid_model_output"


def test_partial_and_ambiguous_statuses(services):
    partial = _answer_with(services, [json.dumps({"status": "partial", "missing_information": "learning-rate schedule",
                                                  "sentences": [{"text": "3 epochs.", "citations": ["E1"]}]})])
    assert partial.status == "partial" and partial.message == "learning-rate schedule"
    services.qa._llm = MockProvider(scripted=[json.dumps({"status": "ambiguous", "sentences": [],
                                                           "clarification_question": "Which model?"})])
    ambiguous = services.qa.answer("How long was it trained?")
    assert ambiguous.status == "ambiguous" and ambiguous.message == "Which model?"


def test_model_change_never_mixes_vector_spaces_and_can_be_reembedded(services):
    from evidencerag.embeddings.hashing import HashingEmbedder
    from evidencerag.services.documents import DocumentService

    doc = services.documents.submit("paper.pdf", pf.research_paper_pdf(), "default")
    assert services.documents.process(doc.doc_id).status == "ready"
    # Same dimension, different model: stored vectors must not be copied into the index.
    other = HashingEmbedder(dim=services.settings.embedding_dim)
    other.info = other.info.model_copy(update={"model": "another-model"})
    swapped = DocumentService(services.repo, services.vectors, other, services.counter, services.settings,
                              visibility_timeout_s=0.0)
    report = swapped.reconcile(startup=True)
    assert report.embedding_model_changed == [doc.doc_id] and not report.consistent
    stale = swapped.get(doc.doc_id)
    assert stale.status == "failed" and stale.error_code == "embedding_model_changed"
    assert services.vectors.list_ids("default", prefix=f"{doc.doc_id}-") == []
    assert swapped.reembed_outdated() == [(doc.doc_id, "ready")]
    assert swapped.get(doc.doc_id).embedding_fingerprint == other.info.fingerprint


def test_passages_refused_by_the_embedder_are_left_out_of_the_index(services):
    real = services.embedder.embed_documents

    def refuse_second(texts):
        vectors = real(texts)
        vectors[1] = 0.0  # what OpenRouterEmbedder returns for a passage its content filter rejected
        return vectors

    services.documents._embedder.embed_documents = refuse_second
    doc = services.documents.process(services.documents.submit("paper.pdf", pf.research_paper_pdf(), "default").doc_id)
    assert doc.status == "ready" and any("content filter" in w for w in doc.warnings)
    indexed = services.vectors.list_ids("default", prefix=f"{doc.doc_id}-")
    assert len(indexed) == doc.n_chunks - 1
    report = services.documents.reconcile()
    assert report.consistent and report.documents_reindexed == []  # no endless re-index of the refused passage
