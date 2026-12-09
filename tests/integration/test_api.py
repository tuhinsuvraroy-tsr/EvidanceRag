"""HTTP API tests (FastAPI TestClient over in-memory services)."""

import time

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from evidencerag.api.main import create_app
from tests import pdf_factory as pf
from tests.conftest import TEST_PASSWORD, api_client


@pytest.fixture
def client(services):
    with api_client(services) as c:
        yield c


def _wait_ready(client, doc_id, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] in ("ready", "failed"):
            return doc
        time.sleep(0.05)
    raise AssertionError("document did not finish processing")


def test_health_and_system(client):
    assert client.get("/api/health").json()["status"] == "ok"
    system = client.get("/api/system").json()
    assert system["config"]["storage"] == {"metadata": "memory", "vectors": "memory", "pinecone_index": None}
    assert "llm_api_key" not in str(system) and system["counts"]["documents"] == 0


def test_upload_multiple_ask_inspect_delete(client):
    files = [
        ("files", ("paper.pdf", pf.research_paper_pdf(), "application/pdf")),
        ("files", ("notes.pdf", pf.single_column_pdf(["Notes about cooking pasta for 9 minutes."]), "application/pdf")),
        ("files", ("fake.pdf", b"MZ not a pdf", "application/pdf")),
    ]
    response = client.post("/api/documents", files=files, data={"collection": "default"})
    assert response.status_code == 202
    results = response.json()["results"]
    assert [r["accepted"] for r in results] == [True, True, False]
    assert results[2]["error_code"] == "not_a_pdf"
    paper = _wait_ready(client, results[0]["doc_id"])
    assert paper["status"] == "ready" and paper["page_count"] == 4
    assert len(client.get("/api/documents").json()) == 2

    answer = client.post("/api/ask", json={"question": "How many epochs was the encoder fine-tuned for?"}).json()
    assert answer["status"] == "answered"
    cited = [e for e in answer["evidence"] if e["cited"]][0]["chunk"]
    page = client.get(f"/api/documents/{cited['doc_id']}/pages/{cited['page_start']}").json()
    assert "epochs" in page["text"]
    image = client.get(f"/api/documents/{cited['doc_id']}/pages/{cited['page_start']}/image")
    assert image.status_code == 200 and image.content[:8] == b"\x89PNG\r\n\x1a\n"

    scoped = client.post("/api/retrieve", json={"question": "pasta", "doc_ids": [results[1]["doc_id"]]}).json()
    assert {c["doc_id"] for c in scoped["chunks"]} == {results[1]["doc_id"]}

    assert client.delete(f"/api/documents/{paper['doc_id']}").status_code == 204
    assert client.get(f"/api/documents/{paper['doc_id']}").status_code == 404
    after = client.post("/api/retrieve", json={"question": "epochs encoder fine-tuned"}).json()
    assert paper["doc_id"] not in {c["doc_id"] for c in after["chunks"]}


def test_failed_upload_status_is_visible(client):
    doc_id = client.post("/api/documents", files=[("files", ("locked.pdf", pf.encrypted_pdf(), "application/pdf"))]
                         ).json()["results"][0]["doc_id"]
    doc = _wait_ready(client, doc_id)
    assert doc["status"] == "failed" and doc["error_code"] == "encrypted_pdf"


def test_validation_errors(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "x", "collection": "../etc"}).json()["error"]["code"] == "invalid_collection"
    assert client.get("/api/documents/../../etc/passwd").status_code == 404
    assert client.get("/api/documents/not-a-hex-id").status_code == 422
    assert client.get("/api/evaluation/runs/..%2F..%2Fetc").status_code == 404


def test_token_required_when_configured(services):
    services.settings.api_token = SecretStr("s3cret-token")
    with TestClient(create_app(services=services)) as c:
        assert c.get("/api/health").status_code == 200  # health stays public
        register = {"username": "alice", "email": "alice@example.com", "password": TEST_PASSWORD}
        assert c.post("/api/auth/register", json=register).status_code == 401  # service token comes first
        bearer = {"Authorization": "Bearer s3cret-token"}
        session = c.post("/api/auth/register", json=register, headers=bearer).json()["token"]
        assert c.get("/api/documents", headers={"x-evidencerag-session": session}).status_code == 401
        assert c.get("/api/documents", headers={"Authorization": "Bearer wrong",
                                                "x-evidencerag-session": session}).status_code == 401
        assert c.get("/api/documents", headers=bearer).status_code == 401  # no user session
        assert c.get("/api/documents", headers={**bearer, "x-evidencerag-session": session}).status_code == 200


def test_rate_limit(client):
    codes = [client.post("/api/retrieve", json={"question": "q"}, headers={"x-evidencerag-client": "abuser"}).status_code
             for _ in range(22)]
    assert codes.count(429) == 2


def test_auto_retrieval_reports_the_chosen_method_and_model(client):
    doc_id = client.post("/api/documents", files=[("files", ("paper.pdf", pf.research_paper_pdf(), "application/pdf"))]
                         ).json()["results"][0]["doc_id"]
    _wait_ready(client, doc_id)
    exact = client.post("/api/ask", json={"question": "What Recall@5 does EviDense reach?", "mode": "auto"}).json()
    assert exact["retrieval"]["mode_requested"] == "auto" and exact["retrieval"]["mode"] == "hybrid"
    assert "Recall@5" in exact["retrieval"]["mode_reason"]
    plain = client.post("/api/ask", json={"question": "How was the encoder trained?", "mode": "auto"}).json()
    assert plain["retrieval"]["mode"] == "dense"
    assert plain["generation"]["model"] and plain["generation"]["fallback_used"] is False
    explicit = client.post("/api/retrieve", json={"question": "epochs", "mode": "bm25"}).json()
    assert explicit["mode"] == "bm25" and explicit["mode_reason"] is None


def test_missing_setting_keeps_the_site_up_with_a_clear_503():
    from tests.conftest import offline_settings

    settings = offline_settings(embedding_backend="openrouter", openrouter_api_key=None)
    with TestClient(create_app(settings=settings)) as c:
        health = c.get("/api/health").json()
        assert health["status"] == "degraded" and "EVIDENCERAG_OPENROUTER_API_KEY" in health["problem"]
        assert c.get("/api/auth/options").status_code == 200  # the sign-in page still renders
        response = c.post("/api/auth/login", json={"login": "a", "password": "b"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "service_unavailable"
        assert "EVIDENCERAG_OPENROUTER_API_KEY" in response.json()["error"]["message"]


def test_answer_model_choice_is_optional_and_validated(client):
    models = client.get("/api/models").json()
    assert models and {"id", "provider", "model", "available"} <= set(models[0])
    assert client.post("/api/ask", json={"question": "anything?", "model": models[0]["id"]}).status_code == 200
    bad = client.post("/api/ask", json={"question": "anything?", "model": "groq:not-a-model"})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "unknown_model"
