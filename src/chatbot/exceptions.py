"""Domain-specific exception hierarchy for the LangChain CLI chatbot."""


class ChatbotError(Exception):
    """Base exception for all chatbot domain errors."""


class ConfigurationError(ChatbotError):
    """Raised when configuration loading, parsing, or validation fails."""


class IngestionError(ChatbotError):
    """Raised when document discovery, validation, loading, or chunking fails."""


class EmptyVectorStoreError(ChatbotError):
    """Raised when querying or searching an empty vector store."""


class LLMInvocationError(ChatbotError):
    """Raised when invoking the configured LLM provider fails."""
