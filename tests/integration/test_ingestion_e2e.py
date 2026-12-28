"""End-to-end integration tests for document ingestion (Scenarios T1 & T2)."""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_core.embeddings import FakeEmbeddings

from chatbot.config import AppConfig
from chatbot.ingestion.chunker import TextChunker
from chatbot.ingestion.loader import DocumentLoader
from chatbot.ingestion.pipeline import IngestionPipeline
from chatbot.storage.embeddings import EmbeddingProvider
from chatbot.storage.vector_store import VectorStoreManager


def _copy_fixtures(fixtures_dir: Path, target_dir: Path) -> None:
    for item in fixtures_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, target_dir / item.name)


def test_t1_and_t2_ingestion_e2e_populates_and_deduplicates(
    sample_config: AppConfig, fixtures_dir: Path
) -> None:
    """T1 & T2: Ingest `.pdf` + `.md` fixtures into ChromaDB and deduplicate re-runs."""
    _copy_fixtures(fixtures_dir, sample_config.input_dir)

    emb_provider = EmbeddingProvider(
        sample_config,
        embedding_factory=lambda _p, _m: FakeEmbeddings(size=16),
    )
    vector_store = VectorStoreManager(sample_config, emb_provider)
    pipeline = IngestionPipeline(
        loader=DocumentLoader(sample_config),
        chunker=TextChunker(sample_config),
        vector_store=vector_store,
    )

    # T1: First run populates the vector store with chunks from both PDF and MD.
    first_count = pipeline.ingest()
    assert first_count > 0
    assert vector_store.is_empty() is False

    results = vector_store.similarity_search("Interactive Commands", k=4)
    assert len(results) > 0
    assert all("source" in doc.metadata for doc in results)

    # T2: Re-running on identical fixtures creates zero duplicate chunks.
    second_count = pipeline.ingest()
    assert second_count == 0

    # T2 (force=True): Force re-ingest re-upserts all chunks.
    forced_count = pipeline.ingest(force=True)
    assert forced_count == first_count
