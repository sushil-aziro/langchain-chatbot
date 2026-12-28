"""Unit tests for `IngestionPipeline` (UC-ING-01 through UC-ING-04)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from chatbot.exceptions import IngestionError
from chatbot.ingestion.pipeline import IngestionPipeline


class _FakeLoader:
    def __init__(self, files: list[Path], fail_on: Path | None = None) -> None:
        self._files = files
        self._fail_on = fail_on
        self.loaded: list[Path] = []

    def discover_files(self) -> list[Path]:
        return list(self._files)

    def load(self, file_path: Path) -> list[Document]:
        if self._fail_on is not None and file_path == self._fail_on:
            raise IngestionError(f"Corrupt file: {file_path.name}")
        self.loaded.append(file_path)
        return [
            Document(
                page_content=f"content of {file_path.name}",
                metadata={"source": str(file_path)},
            )
        ]


class _FakeChunker:
    def __init__(self) -> None:
        self.called = False

    def split(self, documents: list[Document]) -> list[Document]:
        self.called = True
        return documents


class _FakeVectorStore:
    def __init__(self) -> None:
        self.called = False
        self.last_force: bool | None = None
        self.stored: list[Document] = []

    def upsert_documents(self, chunks: list[Document], force: bool = False) -> int:
        self.called = True
        self.last_force = force
        self.stored.extend(chunks)
        return len(chunks)


def test_pipeline_happy_path_returns_stored_chunk_count(tmp_path: Path) -> None:
    """UC-ING-01: Pipeline discovers, loads, splits, and upserts chunks."""
    files = [tmp_path / "a.md", tmp_path / "b.pdf"]
    loader = _FakeLoader(files)
    chunker = _FakeChunker()
    store = _FakeVectorStore()
    pipeline = IngestionPipeline(loader, chunker, store)

    count = pipeline.ingest()

    assert count == 2
    assert loader.loaded == files
    assert chunker.called is True
    assert store.called is True
    assert store.last_force is False


def test_pipeline_returns_zero_when_no_files_discovered() -> None:
    """UC-ING-02: Empty discovery returns `0` without calling chunker or store."""
    loader = _FakeLoader([])
    chunker = _FakeChunker()
    store = _FakeVectorStore()
    pipeline = IngestionPipeline(loader, chunker, store)

    count = pipeline.ingest()

    assert count == 0
    assert chunker.called is False
    assert store.called is False


def test_pipeline_forwards_force_flag_to_vector_store(tmp_path: Path) -> None:
    """UC-ING-03: `ingest(force=True)` forwards `force=True` to vector store."""
    loader = _FakeLoader([tmp_path / "a.md"])
    chunker = _FakeChunker()
    store = _FakeVectorStore()
    pipeline = IngestionPipeline(loader, chunker, store)

    count = pipeline.ingest(force=True)

    assert count == 1
    assert store.last_force is True


def test_pipeline_propagates_ingestion_error_without_partial_writes(tmp_path: Path) -> None:
    """UC-ING-04: Corrupt file raises `IngestionError` before any vector store write."""
    good = tmp_path / "good.md"
    bad = tmp_path / "bad.pdf"
    loader = _FakeLoader([good, bad], fail_on=bad)
    chunker = _FakeChunker()
    store = _FakeVectorStore()
    pipeline = IngestionPipeline(loader, chunker, store)

    with pytest.raises(IngestionError, match="Corrupt file"):
        pipeline.ingest()

    assert store.called is False
    assert store.stored == []
