"""Unit tests for `ChatEngine` (UC-ENG-01 through UC-ENG-06)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from chatbot.config import AppConfig
from chatbot.exceptions import EmptyVectorStoreError, LLMInvocationError
from chatbot.inference.engine import ChatEngine


class _FakeVectorStore:
    def __init__(self, docs: list[Document] | None = None) -> None:
        self._docs = docs or []
        self.search_calls: list[tuple[str, int | None]] = []

    def is_empty(self) -> bool:
        return len(self._docs) == 0

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        self.search_calls.append((query, k))
        return self._docs[: k or len(self._docs)]


class _FakeLLMProvider:
    def __init__(self, model: BaseChatModel) -> None:
        self._model = model
        self.called = False

    def get_chat_model(self) -> BaseChatModel:
        self.called = True
        return self._model


class _RecordingChatModel(BaseChatModel):
    """Test double that records incoming messages and returns a fixed response."""

    response_text: str = "recorded"
    recorded_batches: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_batches.append(list(messages))
        from langchain_core.messages import AIMessage

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.response_text))]
        )


class _FailingChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "failing-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise RuntimeError("API timeout")


def test_ask_raises_when_vector_store_is_empty_without_calling_llm(
    sample_config: AppConfig,
) -> None:
    """UC-ENG-01: Empty vector store raises `EmptyVectorStoreError` before LLM call."""
    store = _FakeVectorStore([])
    llm_provider = _FakeLLMProvider(FakeListChatModel(responses=["unused"]))
    engine = ChatEngine(sample_config, store, llm_provider)

    with pytest.raises(EmptyVectorStoreError, match="No documents ingested yet"):
        engine.ask("What is this?")

    assert llm_provider.called is False


def test_ask_formats_prompt_with_context_and_returns_llm_answer(
    sample_config: AppConfig,
) -> None:
    """UC-ENG-02: Retrieved chunks and question are passed to the LLM chain."""
    docs = [Document(page_content="Max file size is 25 MB.", metadata={"source": "policy.pdf"})]
    store = _FakeVectorStore(docs)
    model = _RecordingChatModel(response_text="The maximum file size is 25 MB.")
    engine = ChatEngine(sample_config, store, _FakeLLMProvider(model))

    answer = engine.ask("What is the max file size?")

    assert answer == "The maximum file size is 25 MB."
    assert store.search_calls == [("What is the max file size?", sample_config.top_k)]
    last_messages = model.recorded_batches[-1]
    assert "Max file size is 25 MB." in str(last_messages[-1].content)
    assert "I don't know" in str(last_messages[0].content)


def test_ask_returns_idk_fallback_when_model_outputs_fallback(
    sample_config: AppConfig,
) -> None:
    """UC-ENG-03: Grounded fallback returns `I don't know` when unsupported."""
    docs = [Document(page_content="Use /exit to quit.", metadata={"source": "guide.md"})]
    store = _FakeVectorStore(docs)
    model = FakeListChatModel(responses=["I don't know"])
    engine = ChatEngine(sample_config, store, _FakeLLMProvider(model))

    assert engine.ask("What is the capital of Mars?") == "I don't know"


def test_ask_rejects_whitespace_question_without_querying_store_or_llm(
    sample_config: AppConfig,
) -> None:
    """UC-ENG-04: Blank questions return prompt without hitting store or LLM."""
    store = _FakeVectorStore([])
    llm_provider = _FakeLLMProvider(FakeListChatModel(responses=["unused"]))
    engine = ChatEngine(sample_config, store, llm_provider)

    result = engine.ask("   \n\t ")

    assert result == "Please enter a question."
    assert store.search_calls == []
    assert llm_provider.called is False


def test_ask_wraps_llm_failure_in_llm_invocation_error(sample_config: AppConfig) -> None:
    """UC-ENG-05: Underlying LLM exceptions are wrapped in `LLMInvocationError`."""
    docs = [Document(page_content="Some context.", metadata={"source": "a.md"})]
    store = _FakeVectorStore(docs)
    engine = ChatEngine(sample_config, store, _FakeLLMProvider(_FailingChatModel()))

    with pytest.raises(LLMInvocationError, match="Failed to invoke LLM") as exc_info:
        engine.ask("Tell me something")
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_clear_history_resets_conversation_state(sample_config: AppConfig) -> None:
    """UC-ENG-06: `clear_history()` removes prior turns from subsequent prompts."""
    docs = [Document(page_content="Commands: /exit, /clear, /ingest", metadata={"source": "g.md"})]
    store = _FakeVectorStore(docs)
    model = _RecordingChatModel(response_text="answer")
    engine = ChatEngine(sample_config, store, _FakeLLMProvider(model))

    engine.ask("First question")
    engine.ask("Second question")
    # Second call includes system + 2 history messages + human = 4 messages.
    assert len(model.recorded_batches[1]) == 4

    engine.clear_history()
    engine.ask("Third question")
    # After clear_history, only system + human = 2 messages.
    assert len(model.recorded_batches[2]) == 2
