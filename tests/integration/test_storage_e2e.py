"""End-to-end integration tests for local ChromaDB storage and CLI guard (Scenario T6)."""

from __future__ import annotations

import pytest
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from chatbot.cli import ChatbotCLI
from chatbot.config import AppConfig
from chatbot.exceptions import EmptyVectorStoreError
from chatbot.inference.engine import ChatEngine
from chatbot.inference.llm import LLMProvider
from chatbot.ingestion.chunker import TextChunker
from chatbot.ingestion.loader import DocumentLoader
from chatbot.ingestion.pipeline import IngestionPipeline
from chatbot.storage.embeddings import EmbeddingProvider
from chatbot.storage.vector_store import VectorStoreManager


def test_t6_empty_storage_raises_empty_vector_store_error(sample_config: AppConfig) -> None:
    """T6: Querying a fresh local ChromaDB directory raises `EmptyVectorStoreError`."""
    emb_provider = EmbeddingProvider(
        sample_config,
        embedding_factory=lambda _p, _m: FakeEmbeddings(size=16),
    )
    manager = VectorStoreManager(sample_config, emb_provider)

    assert manager.is_empty() is True
    with pytest.raises(
        EmptyVectorStoreError,
        match="No documents ingested yet. Run ingestor first.",
    ):
        manager.similarity_search("Any question")


def test_t6_cli_reports_empty_storage_message(sample_config: AppConfig) -> None:
    """T6: Starting `ChatbotCLI` with empty ChromaDB prints the expected guidance."""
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
    llm_provider = LLMProvider(
        sample_config,
        factories={"gemini": lambda *_args: FakeListChatModel(responses=["unused"])},
    )
    engine = ChatEngine(sample_config, vector_store, llm_provider)

    inputs = iter(["What is in the docs?", "/exit"])
    outputs: list[str] = []
    cli = ChatbotCLI(
        pipeline=pipeline,
        engine=engine,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    cli.run()

    assert "No documents ingested yet. Run ingestor first." in outputs
