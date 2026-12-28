"""Local ChromaDB vector store manager with deterministic deduplication."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from typing import Any, Protocol

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from chatbot.config import AppConfig
from chatbot.exceptions import EmptyVectorStoreError

logger = logging.getLogger(__name__)


class EmbeddingsSource(Protocol):
    """Protocol for objects providing a LangChain `Embeddings` instance."""

    def get_embeddings(self) -> Embeddings:
        """Return the configured `Embeddings` instance."""


class VectorStoreBackend(Protocol):
    """Minimal vector store interface required by `VectorStoreManager`."""

    def get(
        self,
        *,
        ids: list[str] | None = None,
        limit: int | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch stored records or IDs from the collection."""

    def add_documents(
        self,
        documents: list[Document],
        **kwargs: Any,
    ) -> list[str]:
        """Add or upsert documents with optional keyword arguments such as `ids`."""

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """Return top-k documents most similar to the query."""


VectorStoreFactory = Callable[[AppConfig, Embeddings], VectorStoreBackend]


def compute_chunk_id(document: Document) -> str:
    """Compute a deterministic SHA-256 ID from a document's source and content.

    Args:
        document: LangChain `Document` chunk.

    Returns:
        Hexadecimal SHA-256 digest uniquely identifying `(source, page_content)`.
    """
    source = str(document.metadata.get("source", ""))
    payload = f"{source}\0{document.page_content}".encode()
    return hashlib.sha256(payload).hexdigest()


class VectorStoreManager:
    """Manages local ChromaDB persistence, deduplication, and similarity search."""

    def __init__(
        self,
        config: AppConfig,
        embedding_provider: EmbeddingsSource,
        vector_store_factory: VectorStoreFactory | None = None,
    ) -> None:
        """Initialize the vector store manager.

        Args:
            config: Validated application configuration.
            embedding_provider: Shared embedding provider.
            vector_store_factory: Optional factory `(config, embeddings) -> backend`
                used to inject in-memory doubles in unit tests.
        """
        self._config = config
        self._embedding_provider = embedding_provider
        self._vector_store_factory = vector_store_factory
        self._store: VectorStoreBackend | None = None

    def _get_store(self) -> VectorStoreBackend:
        """Lazily initialize and cache the underlying vector store backend."""
        if self._store is not None:
            return self._store

        embeddings = self._embedding_provider.get_embeddings()
        if self._vector_store_factory is not None:
            self._store = self._vector_store_factory(self._config, embeddings)
        else:
            self._store = _build_default_chroma_store(self._config, embeddings)
        return self._store

    def is_empty(self) -> bool:
        """Return `True` if the vector store contains zero documents."""
        store = self._get_store()
        result = store.get(limit=1, include=[])
        return len(result.get("ids", [])) == 0

    def upsert_documents(self, chunks: list[Document], force: bool = False) -> int:
        """Persist document chunks in batches, skipping existing IDs unless forced.

        Args:
            chunks: List of `Document` chunks to store.
            force: When `True`, re-upsert chunks even if their IDs already exist.

        Returns:
            Number of chunks written to the vector store.
        """
        if not chunks:
            return 0

        # Deduplicate identical chunks within the same batch before querying Chroma.
        unique_pairs: list[tuple[Document, str]] = []
        seen_ids: set[str] = set()
        for chunk in chunks:
            chunk_id = compute_chunk_id(chunk)
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                unique_pairs.append((chunk, chunk_id))

        store = self._get_store()
        if not force:
            existing = store.get(ids=[cid for _, cid in unique_pairs], include=[])
            existing_ids = set(existing.get("ids", []))
            unique_pairs = [(doc, cid) for doc, cid in unique_pairs if cid not in existing_ids]

        if not unique_pairs:
            logger.info("All %d chunks already exist in vector store; skipping.", len(chunks))
            return 0

        batch_size = self._config.batch_size
        written = 0
        for start in range(0, len(unique_pairs), batch_size):
            batch = unique_pairs[start : start + batch_size]
            batch_docs = [doc for doc, _ in batch]
            batch_ids = [cid for _, cid in batch]
            store.add_documents(documents=batch_docs, ids=batch_ids)
            written += len(batch)

        logger.info(
            "Upserted %d chunks into collection '%s'.",
            written,
            self._config.collection_name,
        )
        return written

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        """Search the vector store for the top-k chunks matching `query`.

        Args:
            query: User query text.
            k: Optional override for number of chunks to return. Defaults to
                `config.top_k`.

        Returns:
            List of matching `Document` objects.

        Raises:
            EmptyVectorStoreError: If the vector store has no ingested documents.
        """
        if self.is_empty():
            raise EmptyVectorStoreError("No documents ingested yet. Run ingestor first.")

        store = self._get_store()
        top_k = k if k is not None else self._config.top_k
        return store.similarity_search(query, k=top_k)


def _build_default_chroma_store(
    config: AppConfig,
    embeddings: Embeddings,
) -> VectorStoreBackend:
    """Instantiate a persistent local `Chroma` vector store."""
    from langchain_chroma import Chroma

    config.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.collection_name,
        embedding_function=embeddings,
        persist_directory=str(config.chroma_dir),
    )
