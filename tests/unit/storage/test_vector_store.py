"""Unit tests for `VectorStoreManager` in `chatbot.storage.vector_store`."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings, FakeEmbeddings

from chatbot.config import AppConfig
from chatbot.exceptions import EmptyVectorStoreError
from chatbot.storage.embeddings import EmbeddingProvider
from chatbot.storage.vector_store import VectorStoreManager, compute_chunk_id


class _InMemoryVectorStore:
    """Lightweight in-memory `VectorStoreBackend` double for unit tests."""

    def __init__(self) -> None:
        self.records: dict[str, Document] = {}
        self.add_calls: list[list[str]] = []

    def get(
        self,
        ids: list[str] | None = None,
        limit: int | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        del include
        if ids is not None:
            found = [doc_id for doc_id in ids if doc_id in self.records]
            return {"ids": found}
        all_ids = list(self.records.keys())
        if limit is not None:
            all_ids = all_ids[:limit]
        return {"ids": all_ids}

    def add_documents(
        self,
        documents: list[Document],
        ids: list[str] | None = None,
    ) -> list[str]:
        doc_ids = ids or [str(i) for i in range(len(documents))]
        self.add_calls.append(doc_ids)
        for doc_id, doc in zip(doc_ids, documents, strict=True):
            self.records[doc_id] = doc
        return doc_ids

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        del query
        return list(self.records.values())[:k]


def _make_manager(
    config: AppConfig,
    backend: _InMemoryVectorStore | None = None,
) -> tuple[VectorStoreManager, _InMemoryVectorStore]:
    store = backend or _InMemoryVectorStore()
    emb_provider = EmbeddingProvider(
        config,
        embedding_factory=lambda _p, _m: FakeEmbeddings(size=8),
    )

    def store_factory(_cfg: AppConfig, _emb: Embeddings) -> _InMemoryVectorStore:
        return store

    return VectorStoreManager(config, emb_provider, vector_store_factory=store_factory), store


def test_is_empty_reflects_collection_state(sample_config: AppConfig) -> None:
    """UC-VSM-01: `is_empty()` returns `True` when empty and `False` after upsert."""
    manager, _ = _make_manager(sample_config)
    assert manager.is_empty() is True

    manager.upsert_documents([Document(page_content="hello", metadata={"source": "a.md"})])
    assert manager.is_empty() is False


def test_compute_chunk_id_is_deterministic() -> None:
    """UC-VSM-02: Identical `(source, page_content)` produces identical SHA-256 ID."""
    doc_a1 = Document(page_content="same text", metadata={"source": "guide.md"})
    doc_a2 = Document(page_content="same text", metadata={"source": "guide.md"})
    doc_b = Document(page_content="different text", metadata={"source": "guide.md"})

    assert compute_chunk_id(doc_a1) == compute_chunk_id(doc_a2)
    assert compute_chunk_id(doc_a1) != compute_chunk_id(doc_b)


def test_upsert_skips_existing_ids_when_not_forced(sample_config: AppConfig) -> None:
    """UC-VSM-03: `upsert_documents(..., force=False)` skips already-stored chunk IDs."""
    manager, store = _make_manager(sample_config)
    docs = [
        Document(page_content="chunk 1", metadata={"source": "doc.md"}),
        Document(page_content="chunk 2", metadata={"source": "doc.md"}),
    ]

    assert manager.upsert_documents(docs, force=False) == 2
    assert manager.upsert_documents(docs, force=False) == 0
    assert len(store.records) == 2


def test_upsert_overwrites_when_forced(sample_config: AppConfig) -> None:
    """UC-VSM-04: `upsert_documents(..., force=True)` re-upserts existing IDs."""
    manager, store = _make_manager(sample_config)
    docs = [Document(page_content="chunk 1", metadata={"source": "doc.md"})]

    assert manager.upsert_documents(docs, force=False) == 1
    assert manager.upsert_documents(docs, force=True) == 1
    assert len(store.add_calls) == 2


def test_upsert_splits_writes_into_configured_batches(sample_config: AppConfig) -> None:
    """UC-VSM-05: Writes exceeding `batch_size` are split into `ceil(N / batch_size)` batches."""
    batched_cfg = sample_config.model_copy(update={"batch_size": 2})
    manager, store = _make_manager(batched_cfg)
    docs = [Document(page_content=f"chunk {i}", metadata={"source": "doc.md"}) for i in range(5)]

    written = manager.upsert_documents(docs)
    assert written == 5
    assert [len(batch) for batch in store.add_calls] == [2, 2, 1]


def test_similarity_search_raises_when_empty_and_returns_top_k_when_populated(
    sample_config: AppConfig,
) -> None:
    """UC-VSM-06: Empty store raises `EmptyVectorStoreError`; populated store returns top-k."""
    manager, _ = _make_manager(sample_config)
    with pytest.raises(EmptyVectorStoreError, match="No documents ingested yet"):
        manager.similarity_search("what is this?", k=2)

    docs = [Document(page_content=f"fact {i}", metadata={"source": "doc.md"}) for i in range(4)]
    manager.upsert_documents(docs)

    results = manager.similarity_search("fact", k=2)
    assert len(results) == 2
