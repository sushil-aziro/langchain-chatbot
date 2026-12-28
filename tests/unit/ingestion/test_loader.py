"""Unit tests for `DocumentLoader` (UC-LDR-01 through UC-LDR-06)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document
from pydantic import SecretStr

from chatbot.config import AppConfig
from chatbot.exceptions import IngestionError
from chatbot.ingestion.loader import DocumentLoader


def test_discover_files_filters_extensions_and_sorts(sample_config: AppConfig) -> None:
    """UC-LDR-01: Only allowed `.pdf` and `.md` files are returned, sorted."""
    (sample_config.input_dir / "b_notes.md").write_text("# Notes", encoding="utf-8")
    (sample_config.input_dir / "a_doc.pdf").write_bytes(b"%PDF-1.4")
    (sample_config.input_dir / "ignore.txt").write_text("ignored", encoding="utf-8")

    loader = DocumentLoader(sample_config)
    files = loader.discover_files()

    assert [f.name for f in files] == ["a_doc.pdf", "b_notes.md"]


def test_discover_files_handles_missing_and_empty_directory(
    sample_config: AppConfig, tmp_path: Path
) -> None:
    """UC-LDR-02: Missing dir raises `IngestionError`; empty dir returns `[]`."""
    loader = DocumentLoader(sample_config)
    assert loader.discover_files() == []

    missing_cfg = AppConfig(
        input_dir=(tmp_path / "does_not_exist").resolve(),
        chroma_dir=sample_config.chroma_dir,
        api_key=SecretStr("dummy"),
    )
    missing_loader = DocumentLoader(missing_cfg)
    with pytest.raises(IngestionError, match="Input directory does not exist"):
        missing_loader.discover_files()


def test_load_rejects_path_traversal_outside_input_dir(
    sample_config: AppConfig, tmp_path: Path
) -> None:
    """UC-LDR-03: Paths escaping `input_dir` are rejected via `Path.resolve()`."""
    outside_file = tmp_path / "secret.md"
    outside_file.write_text("# Secret", encoding="utf-8")

    loader = DocumentLoader(sample_config)
    traversal_path = sample_config.input_dir / ".." / "secret.md"

    with pytest.raises(IngestionError, match="Path traversal rejected"):
        loader.load(traversal_path)


def test_load_rejects_file_exceeding_max_size(tmp_path: Path) -> None:
    """UC-LDR-04: Oversized files are rejected before invoking the parser."""
    input_dir = tmp_path / "docs"
    input_dir.mkdir()
    big_file = input_dir / "huge.md"
    big_file.write_bytes(b"x" * (1024 * 1024 + 1))

    cfg = AppConfig(
        input_dir=input_dir.resolve(),
        chroma_dir=(tmp_path / "chroma").resolve(),
        max_file_size_mb=1,
        api_key=SecretStr("dummy"),
    )
    called = False

    def fake_loader(_path: Path) -> list[Document]:
        nonlocal called
        called = True
        return []

    loader = DocumentLoader(cfg, loaders={".md": fake_loader})
    with pytest.raises(IngestionError, match="exceeds maximum allowed size"):
        loader.load(big_file)
    assert called is False


def test_load_delegates_to_injected_loader_factories(sample_config: AppConfig) -> None:
    """UC-LDR-05: `.pdf` and `.md` delegate to injected loader factories."""
    md_path = sample_config.input_dir / "guide.md"
    pdf_path = sample_config.input_dir / "policy.pdf"
    md_path.write_text("# Guide", encoding="utf-8")
    pdf_path.write_bytes(b"%PDF-1.4")

    loader = DocumentLoader(
        sample_config,
        loaders={
            ".md": lambda p: [Document(page_content="md content", metadata={})],
            ".pdf": lambda p: [
                Document(page_content="pdf content", metadata={"source": str(p), "page": 0})
            ],
        },
    )

    md_docs = loader.load(md_path)
    pdf_docs = loader.load(pdf_path)

    assert len(md_docs) == 1
    assert md_docs[0].page_content == "md content"
    assert md_docs[0].metadata["source"] == str(md_path.resolve())
    assert len(pdf_docs) == 1
    assert pdf_docs[0].metadata["page"] == 0


def test_load_wraps_underlying_parser_error_in_ingestion_error(
    sample_config: AppConfig,
) -> None:
    """UC-LDR-06: Underlying parser failures are wrapped in `IngestionError`."""
    bad_pdf = sample_config.input_dir / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a pdf")

    def failing_loader(_path: Path) -> list[Document]:
        raise ValueError("corrupt xref table")

    loader = DocumentLoader(sample_config, loaders={".pdf": failing_loader})
    with pytest.raises(IngestionError, match="corrupt.pdf") as exc_info:
        loader.load(bad_pdf)
    assert isinstance(exc_info.value.__cause__, ValueError)
