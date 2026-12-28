"""Unit tests for `LLMProvider` (UC-LLM-01 through UC-LLM-04)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import SecretStr

from chatbot.config import AppConfig
from chatbot.exceptions import ConfigurationError
from chatbot.inference.llm import LLMProvider


def _make_config(
    tmp_path: Path,
    provider: str = "gemini",
    model_name: str = "gemini-helium",
    api_key: str = "secret-key-value",
) -> AppConfig:
    return AppConfig(
        input_dir=tmp_path.resolve(),
        chroma_dir=(tmp_path / "chroma").resolve(),
        llm_provider=provider,  # type: ignore[arg-type]
        llm_model_name=model_name,
        llm_temperature=0.2,
        llm_timeout_seconds=15,
        api_key=SecretStr(api_key),
    )


def test_llm_provider_selects_gemini_and_forwards_config(tmp_path: Path) -> None:
    """UC-LLM-01: Provider `gemini` invokes the Gemini factory with expected args."""
    captured: list[tuple[str, float, int, str]] = []
    stub_model = FakeListChatModel(responses=["ok"])

    def gemini_factory(
        model_name: str, temperature: float, timeout: int, api_key: str
    ) -> BaseChatModel:
        captured.append((model_name, temperature, timeout, api_key))
        return stub_model

    cfg = _make_config(tmp_path, provider="gemini", model_name="gemini-helium", api_key="gem-key")
    provider = LLMProvider(cfg, factories={"gemini": gemini_factory, "groq": gemini_factory})

    model = provider.get_chat_model()
    assert model is stub_model
    assert provider.get_chat_model() is stub_model
    assert captured == [("gemini-helium", 0.2, 15, "gem-key")]


def test_llm_provider_selects_groq_and_forwards_config(tmp_path: Path) -> None:
    """UC-LLM-02: Provider `groq` invokes the Groq factory with expected args."""
    captured: list[tuple[str, float, int, str]] = []
    stub_model = FakeListChatModel(responses=["ok"])

    def groq_factory(
        model_name: str, temperature: float, timeout: int, api_key: str
    ) -> BaseChatModel:
        captured.append((model_name, temperature, timeout, api_key))
        return stub_model

    dummy_value = "test-groq"
    cfg = _make_config(
        tmp_path,
        provider="groq",
        model_name="openai/gpt-oss-120b",
        api_key=dummy_value,
    )
    provider = LLMProvider(cfg, factories={"groq": groq_factory})

    model = provider.get_chat_model()
    assert model is stub_model
    assert captured == [("openai/gpt-oss-120b", 0.2, 15, dummy_value)]


def test_llm_provider_rejects_unknown_provider(tmp_path: Path) -> None:
    """UC-LLM-03: Unknown `llm_provider` raises `ConfigurationError`."""
    cfg = _make_config(tmp_path, provider="gemini")
    provider = LLMProvider(cfg, factories={"groq": lambda *_args: FakeListChatModel(responses=[])})

    with pytest.raises(ConfigurationError, match="Unsupported LLM provider"):
        provider.get_chat_model()


def test_llm_provider_rejects_empty_api_key_without_leaking_secrets(tmp_path: Path) -> None:
    """UC-LLM-04: Empty API key raises `ConfigurationError` without exposing secrets."""
    cfg = _make_config(tmp_path, provider="gemini", api_key="   ")
    provider = LLMProvider(cfg)

    with pytest.raises(ConfigurationError, match="Missing API key"):
        provider.get_chat_model()
