"""Unit tests for `AppConfig` loading, validation, and environment overrides."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from chatbot.config import AppConfig
from chatbot.exceptions import ConfigurationError


def _write_yaml(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_load_valid_config_returns_immutable_app_config(tmp_path: Path) -> None:
    """UC-CFG-01: Valid YAML and env var produce an immutable `AppConfig`."""
    cfg_file = _write_yaml(
        tmp_path / "settings.yaml",
        """
paths:
  input_dir: data/docs
  chroma_dir: data/chroma_db
ingestion:
  chunk_size: 500
  chunk_overlap: 50
llm:
  provider: gemini
  model_name: gemini-helium
""",
    )
    cfg = AppConfig.load(config_path=cfg_file, env={"GEMINI_API_KEY": "secret-123"})

    assert cfg.input_dir == Path("data/docs").resolve()
    assert cfg.chroma_dir == Path("data/chroma_db").resolve()
    assert cfg.chunk_size == 500
    assert cfg.chunk_overlap == 50
    assert cfg.llm_provider == "gemini"
    assert cfg.llm_model_name == "gemini-helium"
    assert cfg.api_key.get_secret_value() == "secret-123"

    with pytest.raises(ValidationError):
        cfg.chunk_size = 999  # type: ignore[misc]


def test_load_missing_config_file_raises_configuration_error(tmp_path: Path) -> None:
    """UC-CFG-02: Missing config file raises `ConfigurationError` with path context."""
    missing = tmp_path / "nonexistent.yaml"
    with pytest.raises(ConfigurationError, match="nonexistent.yaml"):
        AppConfig.load(config_path=missing, env={"GEMINI_API_KEY": "secret-123"})


def test_load_malformed_yaml_or_invalid_fields_raises_configuration_error(
    tmp_path: Path,
) -> None:
    """UC-CFG-03: Malformed YAML or invalid field bounds raise `ConfigurationError`."""
    bad_yaml = _write_yaml(tmp_path / "bad.yaml", "ingestion: [unclosed")
    with pytest.raises(ConfigurationError, match="Malformed YAML"):
        AppConfig.load(config_path=bad_yaml, env={"GEMINI_API_KEY": "secret-123"})

    invalid_bounds = _write_yaml(
        tmp_path / "invalid.yaml",
        """
ingestion:
  chunk_size: 0
  chunk_overlap: 10
""",
    )
    with pytest.raises(ConfigurationError, match="Invalid configuration values"):
        AppConfig.load(config_path=invalid_bounds, env={"GEMINI_API_KEY": "secret-123"})


def test_missing_api_key_for_active_provider_raises_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    """UC-CFG-04: Missing provider API key raises `ConfigurationError` safely."""
    cfg_file = _write_yaml(
        tmp_path / "groq.yaml",
        """
llm:
  provider: groq
  model_name: openai/gpt-oss-20b
""",
    )
    with pytest.raises(ConfigurationError) as exc_info:
        AppConfig.load(config_path=cfg_file, env={"GEMINI_API_KEY": "super-secret-gemini"})

    msg = str(exc_info.value)
    assert "GROQ_API_KEY" in msg
    assert "super-secret-gemini" not in msg


def test_env_overrides_config_path_and_log_level(tmp_path: Path) -> None:
    """UC-CFG-05: Env vars override config path, log level, and LLM selection."""
    cfg_file = _write_yaml(
        tmp_path / "custom.yaml",
        """
logging:
  level: WARNING
llm:
  provider: gemini
  model_name: gemini-helium
""",
    )
    cfg = AppConfig.load(
        config_path=None,
        env={
            "CHATBOT_CONFIG_PATH": str(cfg_file),
            "LOG_LEVEL": "debug",
            "LLM_PROVIDER": "groq",
            "LLM_MODEL_NAME": "openai/gpt-oss-120b",
            "GROQ_API_KEY": "key-abc",
        },
    )
    assert cfg.log_level == "DEBUG"
    assert cfg.llm_provider == "groq"
    assert cfg.llm_model_name == "openai/gpt-oss-120b"
    assert cfg.api_key.get_secret_value() == "key-abc"


def test_langsmith_observability_config_and_validation(tmp_path: Path) -> None:
    """UC-CFG-06: LangSmith tracing loads key/project and rejects missing key when enabled."""
    cfg_file = _write_yaml(
        tmp_path / "settings.yaml",
        """
llm:
  provider: gemini
  model_name: gemini-helium
""",
    )
    cfg = AppConfig.load(
        config_path=cfg_file,
        env={
            "GEMINI_API_KEY": "gem-secret",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "ls-secret-123",
            "LANGSMITH_PROJECT": "chatbot-eval",
        },
    )
    assert cfg.langsmith_tracing is True
    assert cfg.langsmith_api_key is not None
    assert cfg.langsmith_api_key.get_secret_value() == "ls-secret-123"
    assert cfg.langsmith_project == "chatbot-eval"

    with pytest.raises(ConfigurationError, match="LANGSMITH_API_KEY"):
        AppConfig.load(
            config_path=cfg_file,
            env={
                "GEMINI_API_KEY": "gem-secret",
                "LANGSMITH_TRACING": "true",
            },
        )


def test_env_overrides_embeddings_chunking_retrieval_and_llm_params(tmp_path: Path) -> None:
    """UC-CFG-07: Env vars override embeddings, chunking, retrieval, and LLM params."""
    cfg_file = _write_yaml(
        tmp_path / "settings.yaml",
        """
llm:
  provider: gemini
  model_name: gemini-helium
""",
    )
    cfg = AppConfig.load(
        config_path=cfg_file,
        env={
            "GEMINI_API_KEY": "gem-secret",
            "EMBEDDINGS_PROVIDER": "sentence_transformers",
            "EMBEDDINGS_MODEL_NAME": "all-MiniLM-L6-v2",
            "CHUNK_SIZE": "1000",
            "CHUNK_OVERLAP": "150",
            "BATCH_SIZE": "32",
            "MAX_FILE_SIZE_MB": "50",
            "RETRIEVAL_TOP_K": "6",
            "LLM_TEMPERATURE": "0.2",
            "LLM_TIMEOUT_SECONDS": "45",
            "COLLECTION_NAME": "custom_collection",
        },
    )
    assert cfg.embeddings_provider == "sentence_transformers"
    assert cfg.embeddings_model_name == "all-MiniLM-L6-v2"
    assert cfg.chunk_size == 1000
    assert cfg.chunk_overlap == 150
    assert cfg.batch_size == 32
    assert cfg.max_file_size_mb == 50
    assert cfg.top_k == 6
    assert cfg.llm_temperature == 0.2
    assert cfg.llm_timeout_seconds == 45
    assert cfg.collection_name == "custom_collection"
