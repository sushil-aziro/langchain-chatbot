"""Markdown-aware and recursive text chunking for ingested documents."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from chatbot.config import AppConfig

_MARKDOWN_HEADERS: list[tuple[str, str]] = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


class TextChunker:
    """Splits `Document` objects using Markdown header and recursive character splitters."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize the text chunker from application configuration.

        Args:
            config: Validated application configuration providing `chunk_size` and
                `chunk_overlap`.
        """
        self._config = config
        self._md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_MARKDOWN_HEADERS,
            strip_headers=False,
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents into overlapping chunks while preserving metadata.

        Args:
            documents: Loaded `Document` objects.

        Returns:
            List of non-empty `Document` chunks with original metadata preserved.
        """
        if not documents:
            return []

        chunks: list[Document] = []
        for doc in documents:
            if not doc.page_content or not doc.page_content.strip():
                continue

            source = str(doc.metadata.get("source", ""))
            if source.lower().endswith(".md"):
                header_docs = self._md_splitter.split_text(doc.page_content)
                merged_docs = [
                    Document(
                        page_content=hdoc.page_content,
                        metadata={**doc.metadata, **hdoc.metadata},
                    )
                    for hdoc in header_docs
                    if hdoc.page_content.strip()
                ]
                split_docs = self._text_splitter.split_documents(merged_docs)
            else:
                split_docs = self._text_splitter.split_documents([doc])

            for chunk in split_docs:
                if chunk.page_content and chunk.page_content.strip():
                    chunks.append(chunk)

        return chunks
