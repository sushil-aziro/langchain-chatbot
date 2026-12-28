"""Interactive CLI REPL for the LangChain document-grounded chatbot."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from chatbot.exceptions import ChatbotError, EmptyVectorStoreError


class IngestionPipelineProtocol(Protocol):
    """Protocol for triggering document ingestion from the CLI."""

    def ingest(self, force: bool = False) -> int:
        """Ingest documents and return the number of chunks written."""


class ChatEngineProtocol(Protocol):
    """Protocol for asking questions and clearing conversation history."""

    def ask(self, question: str) -> str:
        """Return a grounded answer for `question`."""

    def clear_history(self) -> None:
        """Clear accumulated conversation history."""


class ChatbotCLI:
    """Interactive terminal REPL supporting Q&A and `/exit`, `/clear`, `/ingest` commands."""

    def __init__(
        self,
        pipeline: IngestionPipelineProtocol,
        engine: ChatEngineProtocol,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        """Initialize the CLI loop with injectable I/O streams.

        Args:
            pipeline: Document ingestion pipeline.
            engine: Grounded RAG chat engine.
            input_fn: Callable accepting a prompt string and returning user input.
            output_fn: Callable accepting a line of text to display to the user.
        """
        self._pipeline = pipeline
        self._engine = engine
        self._input_fn = input_fn
        self._output_fn = output_fn

    def handle_command(self, cmd: str) -> bool:
        """Handle a slash command.

        Args:
            cmd: Trimmed command string starting with `/`.

        Returns:
            `True` to continue the REPL loop, `False` to exit.
        """
        normalized = cmd.strip().lower()
        if normalized == "/exit":
            self._output_fn("Goodbye!")
            return False

        if normalized == "/clear":
            self._engine.clear_history()
            self._output_fn("Conversation history cleared.")
            return True

        if normalized == "/ingest":
            try:
                count = self._pipeline.ingest()
                self._output_fn(f"Ingested {count} chunk(s).")
            except ChatbotError as err:
                self._output_fn(f"Ingestion failed: {err}")
            return True

        self._output_fn("Unknown command. Available commands: /exit, /clear, /ingest")
        return True

    def run(self) -> None:
        """Run the interactive Q&A REPL until `/exit` or EOF."""
        self._output_fn("LangChain Chatbot CLI ready. Commands: /exit, /clear, /ingest")
        while True:
            try:
                raw_input = self._input_fn("You: ")
            except (EOFError, KeyboardInterrupt):
                self._output_fn("Goodbye!")
                break

            user_input = raw_input.strip()
            if not user_input:
                continue

            if user_input.startswith("/"):
                if not self.handle_command(user_input):
                    break
                continue

            try:
                answer = self._engine.ask(user_input)
                self._output_fn(f"Bot: {answer}")
            except EmptyVectorStoreError:
                self._output_fn("No documents ingested yet. Run ingestor first.")
            except ChatbotError as err:
                self._output_fn(f"Error: {err}")
