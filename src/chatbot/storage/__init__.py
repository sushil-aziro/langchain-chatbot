"""Storage layer package for embeddings and local vector persistence."""

from chatbot.storage.embeddings import EmbeddingProvider
from chatbot.storage.vector_store import VectorStoreManager, compute_chunk_id

__all__ = ["EmbeddingProvider", "VectorStoreManager", "compute_chunk_id"]
