"""Unit tests for `TextChunker` (UC-CHK-01 through UC-CHK-04)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pydantic import SecretStr

from chatbot.config import AppConfig
from chatbot.ingestion.chunker import TextChunker


def _make_config(tmp_path: Path, chunk_size: int = 80, chunk_overlap: int = 10) -> AppConfig:
    return AppConfig(
        input_dir=tmp_path.resolve(),
        chroma_dir=(tmp_path / "chroma").resolve(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        api_key=SecretStr("dummy"),
    )


def test_split_markdown_preserves_headers_and_respects_size(tmp_path: Path) -> None:
    """UC-CHK-01: Markdown splitting captures header hierarchy and respects chunk_size."""
    cfg = _make_config(tmp_path, chunk_size=120, chunk_overlap=20)
    chunker = TextChunker(cfg)
    md_text = (
        "# Product Guide\n\n"
        "## Overview\n\n"
        "This is a detailed overview paragraph. " * 6 + "\n\n### Commands\n\n"
        "Use /exit to quit."
    )
    doc = Document(page_content=md_text, metadata={"source": "/docs/guide.md"})

    chunks = chunker.split([doc])

    assert len(chunks) >= 2
    assert any(c.metadata.get("h1") == "Product Guide" for c in chunks)
    assert any(c.metadata.get("h2") == "Overview" for c in chunks)
    assert any(c.metadata.get("h3") == "Commands" for c in chunks)
    assert all(len(c.page_content) <= 120 for c in chunks)


def test_split_plain_pdf_document_exceeding_chunk_size(tmp_path: Path) -> None:
    """UC-CHK-02: Non-markdown documents exceeding `chunk_size` produce multiple chunks."""
    cfg = _make_config(tmp_path, chunk_size=50, chunk_overlap=10)
    chunker = TextChunker(cfg)
    long_text = "Sentence number one is here. " * 10
    doc = Document(page_content=long_text, metadata={"source": "/docs/policy.pdf", "page": 2})

    chunks = chunker.split([doc])

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 50 for c in chunks)


def test_split_empty_or_whitespace_documents_returns_empty(tmp_path: Path) -> None:
    """UC-CHK-03: Empty input list or whitespace-only documents return `[]`."""
    cfg = _make_config(tmp_path)
    chunker = TextChunker(cfg)

    assert chunker.split([]) == []
    assert chunker.split([Document(page_content="   \n\t  ", metadata={"source": "a.md"})]) == []


def test_split_preserves_source_and_page_metadata(tmp_path: Path) -> None:
    """UC-CHK-04: Original `source` and `page` metadata are retained on every chunk."""
    cfg = _make_config(tmp_path, chunk_size=40, chunk_overlap=5)
    chunker = TextChunker(cfg)
    doc = Document(
        page_content="Alpha beta gamma delta epsilon zeta eta theta iota kappa.",
        metadata={"source": "/docs/policy.pdf", "page": 4},
    )

    chunks = chunker.split([doc])

    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.metadata["source"] == "/docs/policy.pdf"
        assert chunk.metadata["page"] == 4
