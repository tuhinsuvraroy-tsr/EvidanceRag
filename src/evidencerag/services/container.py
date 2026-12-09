"""Wires configured backends into services (the only place that knows about concrete classes)."""

from __future__ import annotations

from dataclasses import dataclass

from evidencerag.chunking.tokenizer import RegexTokenCounter, TokenCounter
from evidencerag.config import Settings
from evidencerag.embeddings.base import Embedder
from evidencerag.embeddings.factory import check_chunk_fits_model, create_embedder
from evidencerag.errors import ConfigurationError
from evidencerag.generation.providers.base import LLMProvider
from evidencerag.generation.providers.mock import MockProvider
from evidencerag.retrieval.retriever import Retriever
from evidencerag.services.accounts import AccountService
from evidencerag.services.documents import DocumentService
from evidencerag.services.qa import QAService
from evidencerag.storage.repository import InMemoryRepository, MetadataRepository
from evidencerag.storage.vector_store import InMemoryVectorStore, VectorStore


@dataclass
class AppServices:
    settings: Settings
    repo: MetadataRepository
    vectors: VectorStore
    embedder: Embedder
    counter: TokenCounter
    llm: LLMProvider
    documents: DocumentService
    retriever: Retriever
    qa: QAService
    accounts: AccountService

    def close(self) -> None:
        close = getattr(self.repo, "close", None)
        if close:
            close()


def _secret(value) -> str:
    return value.get_secret_value() if value is not None else ""


def _one_llm(settings: Settings, provider: str, model: str, *, fallbacks: list[str] | None = None) -> LLMProvider:
    if provider == "gemini":
        from evidencerag.generation.providers.gemini import GeminiProvider

        return GeminiProvider(
            _secret(settings.llm_api_key), model, temperature=settings.llm_temperature, seed=settings.llm_seed,
            max_output_tokens=settings.llm_max_output_tokens, thinking_level=settings.llm_thinking_level,
            timeout_s=settings.llm_timeout_s, max_total_wait_s=settings.llm_max_retry_wait_s,
            fallback_models=fallbacks or [],
        )
    from evidencerag.generation.providers.openai_compat import OpenAICompatibleProvider

    return OpenAICompatibleProvider(
        provider, _secret(settings.provider_key(provider)), model, temperature=settings.llm_temperature,
        seed=settings.llm_seed, max_output_tokens=settings.llm_max_output_tokens, timeout_s=settings.llm_timeout_s,
        max_total_wait_s=settings.llm_max_retry_wait_s, app_url=settings.source_url,
    )


def create_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        return MockProvider()
    if settings.llm_provider == "chain":
        from evidencerag.generation.providers.chain import FallbackChain

        return FallbackChain([_one_llm(settings, provider, model) for provider, model in settings.usable_chain()])
    if settings.llm_provider in ("groq", "openrouter"):
        return _one_llm(settings, settings.llm_provider, settings.llm_model)
    from evidencerag.generation.providers.gemini import GeminiProvider

    return GeminiProvider(
        _secret(settings.llm_api_key),
        settings.llm_model,
        temperature=settings.llm_temperature,
        seed=settings.llm_seed,
        max_output_tokens=settings.llm_max_output_tokens,
        thinking_level=settings.llm_thinking_level,
        timeout_s=settings.llm_timeout_s,
        max_total_wait_s=settings.llm_max_retry_wait_s,
        fallback_models=settings.llm_fallback_models,
    )


def build_services(
    settings: Settings,
    *,
    repo: MetadataRepository | None = None,
    vectors: VectorStore | None = None,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
) -> AppServices:
    missing = [
        m for m in settings.missing_credentials()
        if not (
            (m == "EVIDENCERAG_DATABASE_URL" and repo is not None)
            or (m == "EVIDENCERAG_PINECONE_API_KEY" and vectors is not None)
            or (m == "EVIDENCERAG_LLM_API_KEY" and embedder is not None and llm is not None)
        )
    ]
    if missing:
        raise ConfigurationError(f"Missing required configuration: {', '.join(missing)}", code="missing_credentials")

    if repo is None:
        if settings.metadata_backend == "memory":
            repo = InMemoryRepository()
        else:
            from evidencerag.storage.postgres import PostgresRepository

            url = _secret(settings.database_url)
            if not url.startswith(("postgresql://", "postgres://")):
                # Never echo the value: it contains the database password.
                raise ConfigurationError(
                    "EVIDENCERAG_DATABASE_URL must be a connection string starting with postgresql:// "
                    "(Neon → Connect → pooled connection). The value is not shown because it contains a password.",
                    code="invalid_database_url",
                )
            repo = PostgresRepository(url)
    repo.init_schema()

    embedder = embedder or create_embedder(settings)
    counter = RegexTokenCounter()
    check_chunk_fits_model(settings.chunking, embedder.info, counter)

    if vectors is None:
        if settings.vector_backend == "memory":
            vectors = InMemoryVectorStore()
        else:
            from evidencerag.storage.pinecone_store import PineconeVectorStore

            vectors = PineconeVectorStore(
                _secret(settings.pinecone_api_key), settings.pinecone_index,
                cloud=settings.pinecone_cloud, region=settings.pinecone_region,
            )
    vectors.ensure_ready(embedder.info.dim, embedder.info.fingerprint)

    llm = llm or create_llm(settings)
    retriever = Retriever(repo, vectors, embedder, settings)
    documents = DocumentService(repo, vectors, embedder, counter, settings)
    qa = QAService(retriever, llm, settings)
    accounts = AccountService(repo.account_store(), settings)
    return AppServices(settings, repo, vectors, embedder, counter, llm, documents, retriever, qa, accounts)
