"""End-to-end test against the REAL services (Supabase Postgres, Pinecone, Gemini).

Run explicitly:  set -a; . ./.env; set +a; pytest -m slow tests/e2e -s
Uses an isolated collection ("e2e-test") and deletes everything it creates. Costs: a few thousand
embedding tokens and one or two generation calls.
"""

import time

import pytest

from evidencerag.config import Settings
from evidencerag.services.container import build_services
from tests import pdf_factory as pf
from tests.conftest import live_env_available

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not live_env_available(), reason="live credentials not in environment (source .env)"),
]
COLLECTION = "e2e-test"


@pytest.fixture(scope="module")
def live():
    services = build_services(Settings())
    for doc in services.documents.list(COLLECTION):  # clean up leftovers from an aborted run
        services.documents.delete(doc.doc_id)
    yield services
    for doc in services.documents.list(COLLECTION):
        services.documents.delete(doc.doc_id)
    services.close()


def test_upload_ask_cite_delete(live):
    data = pf.research_paper_pdf() + b"\n%e2e-" + str(time.time_ns()).encode()  # unique hash per run
    record = live.documents.submit("e2e-paper.pdf", data, COLLECTION)
    doc = live.documents.process(record.doc_id)
    print("\ningest:", doc.status, doc.n_chunks, "chunks", doc.timings, doc.warnings)
    assert doc.status == "ready", doc.error_message

    result = live.qa.answer("What Recall@5 does EviDense reach, and how does it compare with BM25?",
                            collection=COLLECTION)
    print("status:", result.status, result.status_reason, "| model:", result.generation and result.generation.model_version)
    for s in result.sentences:
        print("  -", s.text, s.citations, s.verdict, s.numbers_not_in_evidence)
    print("latency:", {k: round(v) for k, v in result.latency_ms.items()})
    assert result.status == "answered"
    cited = [e.chunk for e in result.evidence if e.cited]
    assert cited and all(c.doc_id == doc.doc_id for c in cited)
    assert any(c.page_start <= 3 <= c.page_end for c in cited)  # the Recall@5 numbers are on page 3
    assert not result.fabricated_citations

    unanswerable = live.qa.answer("What GPU memory did the authors' baseline require?", collection=COLLECTION)
    print("unanswerable:", unanswerable.status, unanswerable.status_reason, unanswerable.message)
    assert unanswerable.status in ("insufficient_evidence", "partial")

    live.documents.delete(doc.doc_id)
    assert live.repo.get_document(doc.doc_id) is None
    deadline = time.monotonic() + 30
    while live.vectors.list_ids(COLLECTION, prefix=doc.doc_id) and time.monotonic() < deadline:
        time.sleep(1)
    assert live.vectors.list_ids(COLLECTION, prefix=doc.doc_id) == []
    assert live.retriever.retrieve("EviDense Recall@5", collection=COLLECTION).chunks == []
