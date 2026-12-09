"""Builds the configured embedder and validates chunk sizes against it."""

from __future__ import annotations

import math

from evidencerag.chunking.tokenizer import TokenCounter
from evidencerag.config import ChunkingConfig, Settings
from evidencerag.embeddings.base import Embedder, EmbedderInfo
from evidencerag.embeddings.hashing import HashingEmbedder
from evidencerag.errors import ConfigurationError

# Approximate tokens (words + punctuation) → model sub-word tokens. See chunking/tokenizer.py.
SUBWORD_SAFETY_FACTOR = 1.6


def create_embedder(settings: Settings) -> Embedder:
    config = settings.embedding
    if config.backend == "hashing":
        return HashingEmbedder(dim=config.dim)
    if config.backend == "openrouter":
        from evidencerag.embeddings.openrouter import OpenRouterEmbedder

        key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
        return OpenRouterEmbedder(config, key, app_url=settings.source_url)
    from evidencerag.embeddings.gemini import GeminiEmbedder

    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
    return GeminiEmbedder(config, key)


def check_chunk_fits_model(chunking: ChunkingConfig, info: EmbedderInfo, counter: TokenCounter) -> None:
    """Fail fast if chunks could be silently truncated by the embedding model."""
    needed = math.ceil(chunking.size_tokens * SUBWORD_SAFETY_FACTOR)
    if needed > info.max_input_tokens:
        raise ConfigurationError(
            f"chunk_size_tokens={chunking.size_tokens} (≈{needed} model tokens with a "
            f"{SUBWORD_SAFETY_FACTOR}× safety margin) exceeds {info.model}'s input limit of "
            f"{info.max_input_tokens} tokens; long chunks would be silently truncated."
        )
