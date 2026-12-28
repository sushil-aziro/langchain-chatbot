"""Safe discovery and loading of PDF and Markdown documents."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path

from langchain_core.documents import Document

from chatbot.config import AppConfig
from chatbot.exceptions import IngestionError

logger = logging.getLogger(__name__)

FileLoaderFn = Callable[[Path], list[Document]]


def _default_pdf_loader(path: Path) -> list[Document]:
    """Load a PDF file into LangChain `Document` objects using `PyPDFLoader`."""
    from langchain_community.document_loaders import PyPDFLoader

    return PyPDFLoader(str(path)).load()


def _default_markdown_loader(path: Path) -> list[Document]:
    """Load a Markdown file using `UnstructuredMarkdownLoader` with `TextLoader` fallback."""
    from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader

    try:
        return UnstructuredMarkdownLoader(str(path)).load()
    except ImportError:
        # Fall back to raw UTF-8 text loading when optional `markdown` extra is absent,
        # which also preserves Markdown `#` headings for `MarkdownHeaderTextSplitter`.
        return TextLoader(str(path), encoding="utf-8").load()


class DocumentLoader:
    """Discovers `.pdf` and `.md` files safely and loads them as `Document` objects."""

    def __init__(
        self,
        config: AppConfig,
        loaders: Mapping[str, FileLoaderFn] | None = None,
    ) -> None:
        """Initialize the document loader.

        Args:
            config: Validated application configuration.
            loaders: Optional mapping of lowercase file extensions (e.g. `.pdf`, `.md`)
                to loader callables `(Path) -> list[Document]`.
        """
        self._config = config
        self._loaders: dict[str, FileLoaderFn] = (
            dict(loaders)
            if loaders is not None
            else {
                ".pdf": _default_pdf_loader,
                ".md": _default_markdown_loader,
            }
        )

    def discover_files(self) -> list[Path]:
        """Discover allowed document files inside `config.input_dir`.

        Returns:
            Sorted list of resolved file paths matching `config.allowed_extensions`.

        Raises:
            IngestionError: If `config.input_dir` does not exist or is not a directory.
        """
        input_dir = self._config.input_dir.resolve()
        if not input_dir.exists() or not input_dir.is_dir():
            raise IngestionError(f"Input directory does not exist: {input_dir}")

        allowed = {ext.lower() for ext in self._config.allowed_extensions}
        discovered: list[Path] = []
        for candidate in input_dir.rglob("*"):
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if not resolved.is_relative_to(input_dir):
                logger.warning("Skipping path outside input directory: %s", candidate)
                continue
            if resolved.suffix.lower() in allowed:
                discovered.append(resolved)

        discovered.sort()
        logger.info("Discovered %d document(s) in %s.", len(discovered), input_dir)
        return discovered

    def load(self, file_path: Path) -> list[Document]:
        """Validate and load a single document file into LangChain `Document` objects.

        Args:
            file_path: Path to the file to load. Must resolve within `config.input_dir`.

        Returns:
            List of loaded `Document` objects with `source` metadata populated.

        Raises:
            IngestionError: If the path escapes `input_dir`, does not exist, has an
                unsupported extension, exceeds `max_file_size_mb`, or fails to parse.
        """
        input_dir = self._config.input_dir.resolve()
        resolved = file_path.resolve()

        if not resolved.is_relative_to(input_dir):
            raise IngestionError(
                f"Path traversal rejected: '{file_path}' is outside '{input_dir}'."
            )

        if not resolved.is_file():
            raise IngestionError(f"Document file not found: {resolved}")

        ext = resolved.suffix.lower()
        allowed = {item.lower() for item in self._config.allowed_extensions}
        if ext not in allowed or ext not in self._loaders:
            raise IngestionError(f"Unsupported file extension '{ext}' for file '{resolved.name}'.")

        max_bytes = self._config.max_file_size_mb * 1024 * 1024
        size_bytes = resolved.stat().st_size
        if size_bytes > max_bytes:
            raise IngestionError(
                f"File '{resolved.name}' ({size_bytes} bytes) exceeds maximum allowed "
                f"size of {self._config.max_file_size_mb} MB."
            )

        loader_fn = self._loaders[ext]
        try:
            docs = loader_fn(resolved)
        except IngestionError:
            raise
        except Exception as err:
            raise IngestionError(f"Failed to load document '{resolved.name}': {err}") from err

        for doc in docs:
            if "source" not in doc.metadata:
                doc.metadata["source"] = str(resolved)

        return docs
