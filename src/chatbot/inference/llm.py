"""Configurable LLM provider factory supporting Gemini and Groq."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from langchain_core.language_models.chat_models import BaseChatModel

from chatbot.config import AppConfig
from chatbot.exceptions import ConfigurationError

ChatModelFactory = Callable[[str, float, int, str], BaseChatModel]


def _build_gemini_model(
    model_name: str,
    temperature: float,
    timeout_seconds: int,
    api_key: str,
) -> BaseChatModel:
    """Instantiate a Google Gemini chat model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        timeout=timeout_seconds,
        google_api_key=api_key,
    )


def _build_groq_model(
    model_name: str,
    temperature: float,
    timeout_seconds: int,
    api_key: str,
) -> BaseChatModel:
    """Instantiate a Groq chat model."""
    from langchain_groq import ChatGroq
    from pydantic import SecretStr

    return ChatGroq(
        model=model_name,
        temperature=temperature,
        timeout=timeout_seconds,
        api_key=SecretStr(api_key),
    )


class LLMProvider:
    """Factory and lazy cache for the configured LangChain chat model."""

    def __init__(
        self,
        config: AppConfig,
        factories: Mapping[str, ChatModelFactory] | None = None,
    ) -> None:
        """Initialize the LLM provider.

        Args:
            config: Validated application configuration.
            factories: Optional mapping of provider names (`gemini`, `groq`) to
                factory callables `(model_name, temperature, timeout, api_key) -> BaseChatModel`.
        """
        self._config = config
        self._factories: dict[str, ChatModelFactory] = (
            dict(factories)
            if factories is not None
            else {
                "gemini": _build_gemini_model,
                "groq": _build_groq_model,
            }
        )
        self._model: BaseChatModel | None = None

    def get_chat_model(self) -> BaseChatModel:
        """Return the cached chat model, instantiating it on first call.

        Returns:
            A configured `BaseChatModel` instance.

        Raises:
            ConfigurationError: If `llm_provider` is unsupported or the API key is empty.
        """
        if self._model is not None:
            return self._model

        provider = self._config.llm_provider.strip().lower()
        factory = self._factories.get(provider)
        if factory is None:
            supported = ", ".join(sorted(self._factories))
            raise ConfigurationError(
                f"Unsupported LLM provider '{provider}'. Supported: {supported}."
            )

        api_key = self._config.api_key.get_secret_value().strip()
        if not api_key:
            raise ConfigurationError(f"Missing API key for LLM provider '{provider}'.")

        self._model = factory(
            self._config.llm_model_name,
            self._config.llm_temperature,
            self._config.llm_timeout_seconds,
            api_key,
        )
        return self._model
