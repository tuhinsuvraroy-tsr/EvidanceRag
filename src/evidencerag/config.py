"""Application configuration.

All settings come from environment variables prefixed ``EVIDENCERAG_`` (or a local ``.env`` file;
on Render, from the service's environment variables). Validated once at start-up so misconfiguration fails
loudly instead of mid-request. Secrets are ``SecretStr`` and never appear in ``public_summary``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ChunkStrategy = Literal["fixed_tokens", "sentence"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]
# "auto": pick one of the above per question (retrieval/router.py).
RetrievalChoice = Literal["auto", "dense", "bm25", "hybrid"]
EmbeddingBackend = Literal["openrouter", "gemini", "hashing"]
LLMProviderName = Literal["chain", "gemini", "groq", "openrouter", "mock"]
VectorBackend = Literal["pinecone", "memory"]
MetadataBackend = Literal["postgres", "memory"]


class ChunkingConfig(BaseModel):
    """Parameters that determine chunk boundaries. Stored with every document for reproducibility."""

    strategy: ChunkStrategy = "sentence"
    size_tokens: int = Field(256, ge=16, le=2048)
    overlap_tokens: int = Field(32, ge=0)
    respect_sections: bool = True

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.size_tokens:
            raise ValueError("overlap_tokens must be smaller than size_tokens")
        return self


class EmbeddingConfig(BaseModel):
    backend: EmbeddingBackend = "openrouter"
    model: str = "nvidia/nemotron-3.5-embed-1b:free"
    dim: int = Field(768, ge=8, le=3072)
    batch_size: int = Field(64, ge=1, le=100)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EVIDENCERAG_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    # --- Storage backends ("memory" backends exist for tests and offline development only)
    metadata_backend: MetadataBackend = "postgres"
    database_url: SecretStr | None = None
    vector_backend: VectorBackend = "pinecone"
    pinecone_api_key: SecretStr | None = None
    # One index per embedding model: vectors from different models must never share an index.
    pinecone_index: str = "evidencerag-nemotron"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- Upload / resource limits (security: resource exhaustion)
    max_upload_mb: int = Field(20, ge=1, le=200)
    max_pages: int = Field(300, ge=1)
    max_files_per_request: int = Field(10, ge=1, le=50)
    max_question_chars: int = Field(2000, ge=10)
    max_documents: int = Field(200, ge=1)
    max_documents_per_user: int = Field(50, ge=1)
    # Neon Free includes 1 GB per project; keep headroom for indexes and WAL.
    max_total_storage_mb: int = Field(800, ge=1)

    # --- Embeddings
    # Free NVIDIA Nemotron model through OpenRouter (see embeddings/openrouter.py); "gemini" is still supported.
    embedding_backend: EmbeddingBackend = "openrouter"
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b:free"
    openrouter_api_key: SecretStr | None = None
    embedding_dim: int = Field(768, ge=8, le=3072)
    embedding_batch_size: int = Field(64, ge=1, le=100)

    # --- Chunking
    chunk_strategy: ChunkStrategy = "sentence"
    chunk_size_tokens: int = Field(256, ge=16, le=2048)
    chunk_overlap_tokens: int = Field(32, ge=0)
    chunk_respect_sections: bool = True

    # --- Retrieval
    retrieval_mode: RetrievalChoice = "dense"
    top_k: int = Field(6, ge=1, le=50)
    min_evidence_score: float | None = Field(None, ge=-1.0, le=1.0)
    rrf_k: int = Field(60, ge=1)

    # --- Generation
    # "chain": try the models in ``llm_chain`` in order (free tiers; see generation/providers/chain.py).
    # "gemini" / "groq" / "openrouter": one provider with ``llm_model`` (used to pin a model in experiments).
    llm_provider: LLMProviderName = "chain"
    llm_api_key: SecretStr | None = None  # Google Gemini API key
    groq_api_key: SecretStr | None = None
    # "provider:model" entries; entries whose provider has no key are skipped. Env format: JSON list.
    llm_chain: list[str] = Field(default_factory=lambda: [
        "groq:openai/gpt-oss-120b",
        "groq:qwen/qwen3.8-27b",
        "groq:openai/gpt-oss-20b",
        "gemini:gemini-3.5-flash",
        "gemini:gemini-3.5-flash-lite",
        "openrouter:google/gemma-4-31b-it:free",
    ])
    llm_model: str = "gemini-3.5-flash"
    # Used only when the primary model is rate-limited / out of daily quota. Env format: JSON list.
    llm_fallback_models: list[str] = Field(default_factory=lambda: ["gemini-3.5-flash-lite"])
    llm_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "low"
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    llm_seed: int = 42
    llm_max_output_tokens: int = Field(2048, ge=64)
    llm_timeout_s: float = Field(90.0, gt=0)
    # Max time spent waiting on rate-limit retries per call (interactive default; experiments use more).
    llm_max_retry_wait_s: float = Field(20.0, ge=0)
    context_token_budget: int = Field(6000, ge=256)

    # --- API / UI
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_token: SecretStr | None = None  # shared secret between UI and API

    # --- User accounts
    allow_signup: bool = True
    # When set, creating an account requires this code (keeps a public demo invite-only).
    signup_code: SecretStr | None = None
    max_users: int = Field(100, ge=1)
    session_ttl_hours: int = Field(720, ge=1, le=24 * 90)  # how long a sign-in stays valid (default 30 days)
    # OAuth 2.0 Web client ID from Google Cloud (public, not a secret). Enables "Continue with Google".
    google_client_id: str | None = None

    # Public URL of this app's source code. AGPL-3.0 §13 requires offering the source to network users.
    source_url: str | None = None

    log_level: str = "INFO"

    @property
    def chunking(self) -> ChunkingConfig:
        return ChunkingConfig(
            strategy=self.chunk_strategy,
            size_tokens=self.chunk_size_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
            respect_sections=self.chunk_respect_sections,
        )

    @property
    def embedding(self) -> EmbeddingConfig:
        return EmbeddingConfig(
            backend=self.embedding_backend,
            model=self.embedding_model,
            dim=self.embedding_dim,
            batch_size=self.embedding_batch_size,
        )

    @field_validator("database_url", "pinecone_api_key", "llm_api_key", "api_token", "signup_code", mode="before")
    @classmethod
    def _strip_quotes(cls, value):
        # Dashboards store values literally: a value pasted with the quotes from a .env file would
        # otherwise include them (a quoted database URL is rejected by the driver).
        if isinstance(value, str):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1].strip()
        return value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        _ = self.chunking  # re-validates overlap < size
        return self

    def missing_credentials(self) -> list[str]:
        """Credentials required by the configured backends but not provided."""
        missing = []
        if self.metadata_backend == "postgres" and self.database_url is None:
            missing.append("EVIDENCERAG_DATABASE_URL")
        if self.vector_backend == "pinecone" and self.pinecone_api_key is None:
            missing.append("EVIDENCERAG_PINECONE_API_KEY")
        if self.embedding_backend == "openrouter" and self.openrouter_api_key is None:
            missing.append("EVIDENCERAG_OPENROUTER_API_KEY")
        if self.llm_provider == "chain" and not self.usable_chain():
            missing.append("EVIDENCERAG_GROQ_API_KEY or EVIDENCERAG_LLM_API_KEY (no answer model has a key)")
        if self.llm_provider == "groq" and self.groq_api_key is None:
            missing.append("EVIDENCERAG_GROQ_API_KEY")
        if self.llm_provider == "openrouter" and self.openrouter_api_key is None:
            missing.append("EVIDENCERAG_OPENROUTER_API_KEY")
        if (self.embedding_backend == "gemini" or self.llm_provider == "gemini") and self.llm_api_key is None:
            missing.append("EVIDENCERAG_LLM_API_KEY")
        return missing

    def provider_key(self, provider: str) -> SecretStr | None:
        return {"gemini": self.llm_api_key, "groq": self.groq_api_key, "openrouter": self.openrouter_api_key}.get(provider)

    def usable_chain(self) -> list[tuple[str, str]]:
        """(provider, model) pairs from ``llm_chain`` that have a key, in order."""
        pairs = []
        for entry in self.llm_chain:
            provider, _, model = entry.partition(":")
            if model and self.provider_key(provider) is not None:
                pairs.append((provider, model))
        return pairs

    def external_data_flows(self) -> list[str]:
        """Human-readable list of what leaves the server (shown on the System & privacy page)."""
        flows = []
        if self.embedding_backend == "gemini":
            flows.append("Chunk text and questions → Google Gemini embedding API")
        if self.embedding_backend == "openrouter":
            flows.append(f"Chunk text and questions → OpenRouter ({self.embedding_model}); NVIDIA's free endpoint "
                         "may log and use inputs under its trial terms")
        answer_providers = ({p for p, _ in self.usable_chain()} if self.llm_provider == "chain"
                            else {self.llm_provider} - {"mock"})
        names = {"gemini": "Google Gemini", "groq": "Groq", "openrouter": "OpenRouter"}
        if answer_providers:
            flows.append("Questions and retrieved passages → answer models: "
                         + ", ".join(names[p] for p in sorted(answer_providers)))
        if self.vector_backend == "pinecone":
            flows.append("Embedding vectors and chunk location metadata (no text) → Pinecone")
        if self.metadata_backend == "postgres":
            flows.append("Original PDFs, extracted text, chunks, accounts (username, e-mail, password hash) and chat history "
                         "→ your Postgres database (Neon)")
        return flows

    def public_summary(self) -> dict:
        """Configuration safe to show in the UI/logs (no secrets)."""
        return {
            "embedding": self.embedding.model_dump(),
            "chunking": self.chunking.model_dump(),
            "retrieval": {
                "mode": self.retrieval_mode,
                "top_k": self.top_k,
                "min_evidence_score": self.min_evidence_score,
            },
            "generation": {
                "provider": self.llm_provider,
                "model": self.llm_model,
                "thinking_level": self.llm_thinking_level,
                "temperature": self.llm_temperature,
                "seed": self.llm_seed,
            },
            "storage": {
                "metadata": self.metadata_backend,
                "vectors": self.vector_backend,
                "pinecone_index": self.pinecone_index if self.vector_backend == "pinecone" else None,
            },
            "limits": {
                "max_upload_mb": self.max_upload_mb,
                "max_pages": self.max_pages,
                "max_files_per_request": self.max_files_per_request,
                "max_documents": self.max_documents,
                "max_documents_per_user": self.max_documents_per_user,
                "max_total_storage_mb": self.max_total_storage_mb,
            },
            "source_url": self.source_url,
            "external_data_flows": self.external_data_flows(),
            "api_auth_enabled": self.api_token is not None,
            "accounts": {"signup_open": self.allow_signup, "signup_code_required": self.signup_code is not None,
                         "session_ttl_hours": self.session_ttl_hours, "google_sign_in": bool(self.google_client_id)},
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
