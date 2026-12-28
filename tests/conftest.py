"""Shared pytest fixtures and helpers for unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from chatbot.config import AppConfig

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to the shared sample document fixtures directory."""
    return FIXTURES_DIR


@pytest.fixture
def sample_config(tmp_path: Path) -> AppConfig:
    """Return an isolated, immutable `AppConfig` backed by `tmp_path`."""
    input_dir = tmp_path / "docs"
    chroma_dir = tmp_path / "chroma_db"
    input_dir.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        input_dir=input_dir.resolve(),
        chroma_dir=chroma_dir.resolve(),
        api_key=SecretStr("test-dummy-key"),
    )
