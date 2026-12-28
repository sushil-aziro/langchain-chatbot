"""Unit tests for domain exceptions in `chatbot.exceptions`."""

from __future__ import annotations

import pytest

from chatbot.exceptions import (
    ChatbotError,
    ConfigurationError,
    EmptyVectorStoreError,
    IngestionError,
    LLMInvocationError,
)


@pytest.mark.parametrize(
    "exc_cls",
    [
        ConfigurationError,
        IngestionError,
        EmptyVectorStoreError,
        LLMInvocationError,
    ],
)
def test_domain_exceptions_inherit_from_chatbot_error(exc_cls: type[ChatbotError]) -> None:
    """UC-EXC-01: All domain exceptions inherit from `ChatbotError`."""
    err = exc_cls("sample failure")
    assert isinstance(err, ChatbotError)
    assert isinstance(err, Exception)


def test_exception_preserves_message_and_cause_chain() -> None:
    """UC-EXC-02: Exception preserves human-readable message and `__cause__`."""
    root = ValueError("low-level parse error")
    try:
        raise IngestionError("Failed to parse sample.pdf") from root
    except IngestionError as caught:
        assert str(caught) == "Failed to parse sample.pdf"
        assert caught.__cause__ is root
