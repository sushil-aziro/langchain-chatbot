"""Unit tests for `EmbeddingProvider` in `chatbot.storage.embeddings`."""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings, FakeEmbeddings

from chatbot.config import AppConfig
from chatbot.exceptions import ConfigurationError
from chatbot.storage.embeddings import EmbeddingProvider


def test_embedding_provider_lazy_initialization(sample_config: AppConfig) -> None:
    """UC-EMB-01: Factory is not invoked in `__init__`; invoked on first `get_embeddings()`."""
    calls: list[tuple[str, str]] = []

    def fake_factory(provider: str, model_name: str) -> Embeddings:
        calls.append((provider, model_name))
        return FakeEmbeddings(size=8)

    provider = EmbeddingProvider(sample_config, embedding_factory=fake_factory)
    assert calls == []

    model = provider.get_embeddings()
    assert isinstance(model, FakeEmbeddings)
    assert calls == [(sample_config.embeddings_provider, sample_config.embeddings_model_name)]


def test_embedding_provider_reuses_singleton_instance(sample_config: AppConfig) -> None:
    """UC-EMB-02: Repeated `get_embeddings()` calls return the exact same cached instance."""
    call_count = 0

    def fake_factory(_provider: str, _model_name: str) -> Embeddings:
        nonlocal call_count
        call_count += 1
        return FakeEmbeddings(size=8)

    provider = EmbeddingProvider(sample_config, embedding_factory=fake_factory)
    first = provider.get_embeddings()
    second = provider.get_embeddings()

    assert first is second
    assert call_count == 1


def test_embedding_provider_rejects_unsupported_provider(sample_config: AppConfig) -> None:
    """UC-EMB-03: Unsupported `embeddings.provider` raises `ConfigurationError`."""
    bad_config = sample_config.model_copy(update={"embeddings_provider": "unknown_backend"})
    provider = EmbeddingProvider(bad_config)

    with pytest.raises(ConfigurationError, match="fastembed, sentence_transformers"):
        provider.get_embeddings()
