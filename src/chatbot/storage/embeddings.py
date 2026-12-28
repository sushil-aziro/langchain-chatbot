"""Shared in-process embedding model provider for ingestion and inference."""

from __future__ import annotations

import logging
from collections.abc import Callable

from langchain_core.embeddings import Embeddings

from chatbot.config import AppConfig
from chatbot.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

SUPPORTED_EMBEDDING_PROVIDERS: tuple[str, ...] = ("fastembed", "sentence_transformers")

EmbeddingFactory = Callable[[str, str], Embeddings]


class EmbeddingProvider:
    """Lazily instantiates and caches a local LangChain `Embeddings` model.

    Attributes:
        config: Application configuration containing embedding provider and model name.
    """

    def __init__(
        self,
        config: AppConfig,
        embedding_factory: EmbeddingFactory | None = None,
    ) -> None:
        """Initialize the embedding provider without loading model weights yet.

        Args:
            config: Validated application configuration.
            embedding_factory: Optional factory `(provider, model_name) -> Embeddings`
                used to inject lightweight doubles in unit tests.
        """
        self._config = config
        self._embedding_factory = embedding_factory
        self._model: Embeddings | None = None

    def get_embeddings(self) -> Embeddings:
        """Return the cached `Embeddings` instance, initializing it on first call.

        Returns:
            Configured LangChain `Embeddings` instance.

        Raises:
            ConfigurationError: If `embeddings_provider` is not supported.
        """
        if self._model is not None:
            return self._model

        provider = self._config.embeddings_provider
        model_name = self._config.embeddings_model_name

        if provider not in SUPPORTED_EMBEDDING_PROVIDERS:
            supported = ", ".join(SUPPORTED_EMBEDDING_PROVIDERS)
            raise ConfigurationError(
                f"Unsupported embeddings.provider '{provider}'. Supported: {supported}."
            )

        logger.info("Initializing embedding model '%s' via '%s'", model_name, provider)
        if self._embedding_factory is not None:
            self._model = self._embedding_factory(provider, model_name)
        else:
            self._model = _build_default_embeddings(provider, model_name)

        return self._model


def _build_default_embeddings(provider: str, model_name: str) -> Embeddings:
    """Instantiate the production LangChain embedding backend."""
    if provider == "fastembed":
        return _FastEmbedAdapter(model_name=model_name)

    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)


class _FastEmbedAdapter(Embeddings):
    """LangChain `Embeddings` adapter wrapping `fastembed.TextEmbedding` directly.

    Avoids `langchain_community`'s lexicographical version check (`"0.10.0" < "0.2.0"`).
    """

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of document texts."""
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single query string."""
        vec = next(iter(self._model.query_embed(text)))
        return [float(x) for x in vec.tolist()]
