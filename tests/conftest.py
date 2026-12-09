"""Shared fixtures. Unit/integration tests run fully offline:

* InMemoryRepository   instead of Postgres
* InMemoryVectorStore  instead of Pinecone (exact cosine search)
* HashingEmbedder      instead of the Gemini embedding API
* MockProvider         instead of the Gemini LLM

Tests marked ``slow`` talk to the real services and are skipped (with a printed reason) unless the
credentials are present in the environment.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from evidencerag.config import Settings
from evidencerag.embeddings.hashing import HashingEmbedder
from evidencerag.generation.providers.mock import MockProvider
from evidencerag.services.container import AppServices, build_services
from evidencerag.storage.repository import InMemoryRepository
from evidencerag.storage.vector_store import InMemoryVectorStore

# Keep real credentials out of offline tests even if a developer's .env is present.
_OFFLINE_ENV = {
    "EVIDENCERAG_METADATA_BACKEND": "memory",
    "EVIDENCERAG_VECTOR_BACKEND": "memory",
    "EVIDENCERAG_EMBEDDING_BACKEND": "hashing",
    "EVIDENCERAG_LLM_PROVIDER": "mock",
}


def offline_settings(**overrides) -> Settings:
    base = dict(
        metadata_backend="memory", vector_backend="memory", embedding_backend="hashing", embedding_dim=256,
        llm_provider="mock", chunk_size_tokens=64, chunk_overlap_tokens=8, top_k=4,
        database_url=None, pinecone_api_key=None, llm_api_key=None, api_token=None,
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def settings() -> Settings:
    return offline_settings()


@pytest.fixture
def mock_llm() -> MockProvider:
    return MockProvider()


@pytest.fixture
def services(settings: Settings, mock_llm: MockProvider) -> AppServices:
    svc = build_services(
        settings,
        repo=InMemoryRepository(),
        vectors=InMemoryVectorStore(),
        embedder=HashingEmbedder(dim=settings.embedding_dim),
        llm=mock_llm,
    )
    svc.documents._visibility_timeout_s = 0.0
    return svc


def live_env_available() -> bool:
    return all(os.environ.get(k) for k in (
        "EVIDENCERAG_DATABASE_URL", "EVIDENCERAG_PINECONE_API_KEY", "EVIDENCERAG_LLM_API_KEY"))


TEST_PASSWORD = "correct horse battery"


def sign_up(client: TestClient, username: str, password: str = TEST_PASSWORD) -> str:
    """Create an account through the API and make ``client`` send its session token from now on."""
    body = {"username": username, "email": f"{username}@example.com", "password": password}
    response = client.post("/api/auth/register", json=body)
    assert response.status_code == 201, response.text
    token = response.json()["token"]
    client.headers["x-evidencerag-session"] = token
    return token


@contextmanager
def api_client(services: AppServices, username: str = "alice") -> Iterator[TestClient]:
    """A TestClient over in-memory services, already signed in as ``username``."""
    from evidencerag.api.main import create_app

    with TestClient(create_app(services=services)) as client:
        sign_up(client, username)
        yield client
