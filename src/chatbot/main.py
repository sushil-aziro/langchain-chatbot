"""Application entrypoint, CLI argument parsing, and dependency wiring."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from chatbot.cli import ChatbotCLI
from chatbot.config import AppConfig
from chatbot.exceptions import ChatbotError
from chatbot.inference.engine import ChatEngine
from chatbot.inference.llm import LLMProvider
from chatbot.ingestion.chunker import TextChunker
from chatbot.ingestion.loader import DocumentLoader
from chatbot.ingestion.pipeline import IngestionPipeline
from chatbot.storage.embeddings import EmbeddingProvider
from chatbot.storage.vector_store import VectorStoreManager


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the LangChain chatbot CLI.

    Args:
        argv: Optional argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Parsed `argparse.Namespace` containing `ingest`, `force`, and `config`.
    """
    parser = argparse.ArgumentParser(
        prog="chatbot",
        description="Document-grounded CLI chatbot powered by LangChain and ChromaDB.",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Run the document ingestion pipeline and exit.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion of existing chunks (applies with --ingest).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to YAML configuration file (defaults to config/settings.yaml).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def configure_logging(level: str) -> None:
    """Configure root Python logging with the given level name."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def configure_observability(config: AppConfig) -> None:
    """Export LangSmith environment variables when tracing is enabled."""
    logger = logging.getLogger(__name__)
    if not config.langsmith_tracing:
        return

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    if config.langsmith_api_key is not None:
        secret = config.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_API_KEY"] = secret
        os.environ["LANGCHAIN_API_KEY"] = secret
    os.environ["LANGSMITH_PROJECT"] = config.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = config.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = config.langsmith_endpoint
    os.environ["LANGCHAIN_ENDPOINT"] = config.langsmith_endpoint
    logger.info("LangSmith tracing enabled for project '%s'.", config.langsmith_project)


def build_app(config: AppConfig) -> tuple[IngestionPipeline, ChatEngine, ChatbotCLI]:
    """Wire together storage, ingestion, inference, and CLI components.

    Args:
        config: Validated application configuration.

    Returns:
        Tuple of `(IngestionPipeline, ChatEngine, ChatbotCLI)`.
    """
    embedding_provider = EmbeddingProvider(config)
    vector_store = VectorStoreManager(config, embedding_provider)

    loader = DocumentLoader(config)
    chunker = TextChunker(config)
    pipeline = IngestionPipeline(loader=loader, chunker=chunker, vector_store=vector_store)

    llm_provider = LLMProvider(config)
    engine = ChatEngine(config=config, vector_store=vector_store, llm_provider=llm_provider)

    cli = ChatbotCLI(pipeline=pipeline, engine=engine)
    return pipeline, engine, cli


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a POSIX exit status code."""
    args = parse_args(argv)
    try:
        config = AppConfig.load(config_path=args.config)
        configure_logging(config.log_level)
        configure_observability(config)
        pipeline, _engine, cli = build_app(config)

        if args.ingest:
            written = pipeline.ingest(force=args.force)
            print(f"Ingested {written} chunk(s).")
            return 0

        cli.run()
        return 0
    except ChatbotError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
