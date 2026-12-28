"""End-to-end integration tests for grounded RAG chat (Scenarios T3 & T4)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from chatbot.config import AppConfig
from chatbot.inference.engine import ChatEngine
from chatbot.ingestion.chunker import TextChunker
from chatbot.ingestion.loader import DocumentLoader
from chatbot.ingestion.pipeline import IngestionPipeline
from chatbot.storage.embeddings import EmbeddingProvider
from chatbot.storage.vector_store import VectorStoreManager


class _ContextCheckingStubLLM(BaseChatModel):
    """Deterministic stub LLM that answers from retrieved context or returns fallback."""

    @property
    def _llm_type(self) -> str:
        return "context-checking-stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        human_text = str(messages[-1].content)
        context_part, _, question_part = human_text.partition("\n\nQuestion:")
        if "file size" in question_part.lower() and "25 MB" in context_part:
            reply = "According to the policy document, the maximum file size is 25 MB."
        else:
            reply = "I don't know"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


class _StubLLMProvider:
    def get_chat_model(self) -> BaseChatModel:
        return _ContextCheckingStubLLM()


def _copy_fixtures(fixtures_dir: Path, target_dir: Path) -> None:
    for item in fixtures_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, target_dir / item.name)


def test_t3_and_t4_chat_e2e_grounded_answer_and_idk_fallback(
    sample_config: AppConfig, fixtures_dir: Path
) -> None:
    """T3 & T4: Populated ChromaDB returns grounded answer and 'I don't know' fallback."""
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
    assert pipeline.ingest() > 0

    engine = ChatEngine(sample_config, vector_store, _StubLLMProvider())

    # T3: Question covered by ingested sample_policy.pdf
    grounded = engine.ask("What is the maximum file size?")
    assert "25 MB" in grounded

    # T4: Unrelated question not covered by ingested documents
    unrelated = engine.ask("Who won the 1998 World Cup?")
    assert unrelated == "I don't know"
