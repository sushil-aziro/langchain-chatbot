"""Document ingestion package for loading, chunking, and persisting files."""

from chatbot.ingestion.chunker import TextChunker
from chatbot.ingestion.loader import DocumentLoader, FileLoaderFn
from chatbot.ingestion.pipeline import (
    DocumentLoaderProtocol,
    IngestionPipeline,
    TextChunkerProtocol,
    VectorStoreProtocol,
)

__all__ = [
    "DocumentLoader",
    "DocumentLoaderProtocol",
    "FileLoaderFn",
    "IngestionPipeline",
    "TextChunker",
    "TextChunkerProtocol",
    "VectorStoreProtocol",
]
