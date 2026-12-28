"""Orchestration pipeline for loading, chunking, and storing documents."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentLoaderProtocol(Protocol):
    """Protocol for document discovery and loading."""

    def discover_files(self) -> list[Path]:
        """Discover supported document paths in the configured input directory."""

    def load(self, file_path: Path) -> list[Document]:
        """Load a single document file into `Document` objects."""


class TextChunkerProtocol(Protocol):
    """Protocol for splitting documents into chunks."""

    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents into overlapping chunks."""


class VectorStoreProtocol(Protocol):
    """Protocol for persisting document chunks to storage."""

    def upsert_documents(self, chunks: list[Document], force: bool = False) -> int:
        """Persist chunks and return the number of chunks written."""


class IngestionPipeline:
    """Coordinates `DocumentLoader` -> `TextChunker` -> `VectorStoreManager`."""

    def __init__(
        self,
        loader: DocumentLoaderProtocol,
        chunker: TextChunkerProtocol,
        vector_store: VectorStoreProtocol,
    ) -> None:
        """Initialize the ingestion pipeline with injected components.

        Args:
            loader: Component that discovers and loads files.
            chunker: Component that splits loaded documents into chunks.
            vector_store: Component that deduplicates and persists chunks.
        """
        self._loader = loader
        self._chunker = chunker
        self._vector_store = vector_store

    def ingest(self, force: bool = False) -> int:
        """Run the full ingestion pipeline on all discovered files.

        Args:
            force: When `True`, re-upserts chunks even if identical IDs already exist.

        Returns:
            Number of newly written (or force-upserted) chunks.
        """
        files = self._loader.discover_files()
        if not files:
            logger.info("No documents found to ingest.")
            return 0

        documents: list[Document] = []
        for file_path in files:
            documents.extend(self._loader.load(file_path))

        chunks = self._chunker.split(documents)
        if not chunks:
            logger.info("No non-empty chunks produced from %d file(s).", len(files))
            return 0

        written = self._vector_store.upsert_documents(chunks, force=force)
        logger.info("Ingestion complete: %d chunk(s) written.", written)
        return written
