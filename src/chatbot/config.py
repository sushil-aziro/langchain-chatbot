"""Typed configuration loader combining YAML defaults and environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from chatbot.exceptions import ConfigurationError

DEFAULT_CONFIG_PATH = Path("config/settings.yaml")

_PROVIDER_KEY_MAP: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}


class AppConfig(BaseModel):
    """Validated, immutable application configuration.

    Attributes:
        input_dir: Resolved directory scanned for `.pdf` and `.md` files.
        chroma_dir: Resolved directory for local ChromaDB persistence.
        allowed_extensions: Permitted file extensions for ingestion.
        max_file_size_mb: Maximum allowed file size per document in megabytes.
        chunk_size: Target character length per text chunk.
        chunk_overlap: Character overlap between adjacent chunks.
        batch_size: Number of chunks embedded and upserted per batch.
        embeddings_provider: Local embedding backend (`fastembed` or `sentence_transformers`).
        embeddings_model_name: Local embedding model identifier.
        collection_name: ChromaDB collection name.
        top_k: Number of top matching chunks passed to the LLM.
        llm_provider: Active LLM provider (`gemini` or `groq`).
        llm_model_name: Model identifier for the active LLM provider.
        llm_temperature: Sampling temperature for generation.
        llm_timeout_seconds: HTTP/API request timeout for LLM calls.
        log_level: Application log level.
        api_key: Secret API key for the active LLM provider.
        langsmith_tracing: Whether LangSmith tracing is enabled.
        langsmith_api_key: Optional secret API key for LangSmith observability.
        langsmith_project: LangSmith project name for grouping traces.
        langsmith_endpoint: LangSmith API endpoint URL.
    """

    model_config = ConfigDict(frozen=True)

    input_dir: Path
    chroma_dir: Path
    allowed_extensions: tuple[str, ...] = (".pdf", ".md")
    max_file_size_mb: int = Field(default=25, gt=0)
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    batch_size: int = Field(default=64, gt=0)
    embeddings_provider: Literal["fastembed", "sentence_transformers"] = "fastembed"
    embeddings_model_name: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    collection_name: str = Field(default="langchain_chatbot_v1", min_length=1)
    top_k: int = Field(default=4, gt=0)
    llm_provider: Literal["gemini", "groq"] = "gemini"
    llm_model_name: str = Field(default="gemini-helium", min_length=1)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=30, gt=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_key: SecretStr
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = Field(default="langchain-chatbot", min_length=1)
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com", min_length=1)

    @model_validator(mode="after")
    def _validate_invariants(self) -> AppConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        if self.langsmith_tracing and (
            self.langsmith_api_key is None or not self.langsmith_api_key.get_secret_value().strip()
        ):
            raise ValueError("LANGSMITH_API_KEY is required when LangSmith tracing is enabled")
        return self

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> AppConfig:
        """Load and validate application configuration from YAML and environment variables.

        Args:
            config_path: Optional explicit path to the YAML configuration file. When
                omitted, uses `CHATBOT_CONFIG_PATH` from the environment or
                `config/settings.yaml`.
            env: Optional environment mapping. When omitted, loads `.env` (if present)
                and reads `os.environ`.

        Returns:
            A validated, immutable `AppConfig` instance.

        Raises:
            ConfigurationError: If the config file cannot be read, YAML is malformed,
                field validation fails, or the required provider API key is missing.
        """
        if env is None:
            load_dotenv()
            resolved_env: Mapping[str, str] = os.environ
        else:
            resolved_env = env

        raw_path = config_path or Path(resolved_env.get("CHATBOT_CONFIG_PATH", DEFAULT_CONFIG_PATH))
        resolved_path = raw_path.resolve()

        if not resolved_path.is_file():
            raise ConfigurationError(f"Configuration file not found: {resolved_path}")

        try:
            raw_text = resolved_path.read_text(encoding="utf-8")
            parsed = yaml.safe_load(raw_text)
        except OSError as err:
            raise ConfigurationError(
                f"Unable to read configuration file {resolved_path}: {err}"
            ) from err
        except yaml.YAMLError as err:
            raise ConfigurationError(
                f"Malformed YAML in configuration file {resolved_path}: {err}"
            ) from err

        if parsed is None:
            parsed = {}
        if not isinstance(parsed, dict):
            raise ConfigurationError(
                f"Configuration root in {resolved_path} must be a YAML mapping."
            )

        paths_cfg = _section(parsed, "paths", resolved_path)
        ingestion_cfg = _section(parsed, "ingestion", resolved_path)
        embeddings_cfg = _section(parsed, "embeddings", resolved_path)
        storage_cfg = _section(parsed, "storage", resolved_path)
        retrieval_cfg = _section(parsed, "retrieval", resolved_path)
        llm_cfg = _section(parsed, "llm", resolved_path)
        logging_cfg = _section(parsed, "logging", resolved_path)
        observability_cfg = _section(parsed, "observability", resolved_path)

        llm_provider = (
            str(resolved_env.get("LLM_PROVIDER") or llm_cfg.get("provider", "gemini"))
            .strip()
            .lower()
        )
        required_key_name = _PROVIDER_KEY_MAP.get(llm_provider)
        if required_key_name is None:
            raise ConfigurationError(
                f"Unsupported llm.provider '{llm_provider}'. Supported: gemini, groq."
            )

        raw_api_key = resolved_env.get(required_key_name, "").strip()
        if not raw_api_key:
            raise ConfigurationError(
                f"Missing required API key environment variable '{required_key_name}' "
                f"for llm.provider '{llm_provider}'."
            )

        llm_model_name = str(
            resolved_env.get("LLM_MODEL_NAME") or llm_cfg.get("model_name", "gemini-helium")
        ).strip()
        log_level = (
            str(resolved_env.get("LOG_LEVEL", logging_cfg.get("level", "INFO"))).strip().upper()
        )

        raw_tracing = (
            resolved_env.get("LANGSMITH_TRACING")
            or resolved_env.get("LANGCHAIN_TRACING_V2")
            or str(observability_cfg.get("langsmith_tracing", False))
        )
        langsmith_tracing = _parse_bool(raw_tracing)
        raw_langsmith_key = (
            resolved_env.get("LANGSMITH_API_KEY") or resolved_env.get("LANGCHAIN_API_KEY") or ""
        ).strip()
        langsmith_api_key = SecretStr(raw_langsmith_key) if raw_langsmith_key else None
        langsmith_project = str(
            resolved_env.get("LANGSMITH_PROJECT")
            or resolved_env.get("LANGCHAIN_PROJECT")
            or observability_cfg.get("langsmith_project", "langchain-chatbot")
        ).strip()
        langsmith_endpoint = str(
            resolved_env.get("LANGSMITH_ENDPOINT")
            or resolved_env.get("LANGCHAIN_ENDPOINT")
            or observability_cfg.get("langsmith_endpoint", "https://api.smith.langchain.com")
        ).strip()

        input_dir = Path(
            str(resolved_env.get("INPUT_DIR") or paths_cfg.get("input_dir", "data/docs"))
        ).resolve()
        chroma_dir = Path(
            str(resolved_env.get("CHROMA_DIR") or paths_cfg.get("chroma_dir", "data/chroma_db"))
        ).resolve()

        allowed_exts = ingestion_cfg.get("allowed_extensions", [".pdf", ".md"])
        if not isinstance(allowed_exts, list) or not all(
            isinstance(ext, str) for ext in allowed_exts
        ):
            raise ConfigurationError("ingestion.allowed_extensions must be a list of strings.")

        try:
            max_file_size_mb = int(
                resolved_env.get("MAX_FILE_SIZE_MB") or ingestion_cfg.get("max_file_size_mb", 25)
            )
            chunk_size = int(resolved_env.get("CHUNK_SIZE") or ingestion_cfg.get("chunk_size", 800))
            chunk_overlap = int(
                resolved_env.get("CHUNK_OVERLAP") or ingestion_cfg.get("chunk_overlap", 120)
            )
            batch_size = int(resolved_env.get("BATCH_SIZE") or ingestion_cfg.get("batch_size", 64))
            embeddings_provider = str(
                resolved_env.get("EMBEDDINGS_PROVIDER")
                or embeddings_cfg.get("provider", "fastembed")
            ).strip()
            embeddings_model_name = str(
                resolved_env.get("EMBEDDINGS_MODEL_NAME")
                or embeddings_cfg.get("model_name", "BAAI/bge-small-en-v1.5")
            ).strip()
            collection_name = str(
                resolved_env.get("COLLECTION_NAME")
                or storage_cfg.get("collection_name", "langchain_chatbot_v1")
            ).strip()
            top_k = int(
                resolved_env.get("RETRIEVAL_TOP_K")
                or resolved_env.get("TOP_K")
                or retrieval_cfg.get("top_k", 4)
            )
            raw_temp = resolved_env.get("LLM_TEMPERATURE")
            llm_temperature = float(
                raw_temp if raw_temp is not None else llm_cfg.get("temperature", 0.0)
            )
            llm_timeout_seconds = int(
                resolved_env.get("LLM_TIMEOUT_SECONDS") or llm_cfg.get("timeout_seconds", 30)
            )

            return cls(
                input_dir=input_dir,
                chroma_dir=chroma_dir,
                allowed_extensions=tuple(ext.lower() for ext in allowed_exts),
                max_file_size_mb=max_file_size_mb,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                batch_size=batch_size,
                embeddings_provider=embeddings_provider,  # type: ignore[arg-type]
                embeddings_model_name=embeddings_model_name,
                collection_name=collection_name,
                top_k=top_k,
                llm_provider=llm_provider,  # type: ignore[arg-type]
                llm_model_name=llm_model_name,
                llm_temperature=llm_temperature,
                llm_timeout_seconds=llm_timeout_seconds,
                log_level=log_level,  # type: ignore[arg-type]
                api_key=SecretStr(raw_api_key),
                langsmith_tracing=langsmith_tracing,
                langsmith_api_key=langsmith_api_key,
                langsmith_project=langsmith_project,
                langsmith_endpoint=langsmith_endpoint,
            )
        except (ValidationError, ValueError, TypeError) as err:
            raise ConfigurationError(f"Invalid configuration values: {err}") from err


def _section(root: Mapping[str, Any], key: str, path: Path) -> Mapping[str, Any]:
    """Extract an optional mapping section from parsed YAML."""
    value = root.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"Section '{key}' in {path} must be a YAML mapping.")
    return value


def _parse_bool(value: object) -> bool:
    """Parse common boolean strings or literals safely."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
