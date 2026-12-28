"""Unit tests for `ChatbotCLI` and `main.parse_args` (UC-CLI-01 through UC-CLI-06)."""

from __future__ import annotations

from pathlib import Path

from chatbot.cli import ChatbotCLI
from chatbot.exceptions import EmptyVectorStoreError
from chatbot.main import parse_args


class _FakePipeline:
    def __init__(self, count: int = 3) -> None:
        self.count = count
        self.calls: list[bool] = []

    def ingest(self, force: bool = False) -> int:
        self.calls.append(force)
        return self.count


class _FakeEngine:
    def __init__(self, reply: str = "Grounded answer", empty: bool = False) -> None:
        self.reply = reply
        self.empty = empty
        self.asked: list[str] = []
        self.cleared = 0

    def ask(self, question: str) -> str:
        self.asked.append(question)
        if self.empty:
            raise EmptyVectorStoreError("No documents ingested yet. Run ingestor first.")
        return self.reply

    def clear_history(self) -> None:
        self.cleared += 1


def _make_io(inputs: list[str]) -> tuple[list[str], object, object]:
    iterator = iter(inputs)
    outputs: list[str] = []

    def fake_input(_prompt: str) -> str:
        return next(iterator)

    def fake_output(line: str) -> None:
        outputs.append(line)

    return outputs, fake_input, fake_output


def test_cli_exit_command_quits_without_invoking_engine() -> None:
    """UC-CLI-01: `/exit` terminates the loop without calling `ChatEngine.ask()`."""
    pipeline = _FakePipeline()
    engine = _FakeEngine()
    outputs, fake_in, fake_out = _make_io(["/exit"])

    cli = ChatbotCLI(pipeline, engine, input_fn=fake_in, output_fn=fake_out)  # type: ignore[arg-type]
    cli.run()

    assert engine.asked == []
    assert any("Goodbye!" in line for line in outputs)


def test_cli_clear_command_resets_history() -> None:
    """UC-CLI-02: `/clear` invokes `ChatEngine.clear_history()` and prints confirmation."""
    pipeline = _FakePipeline()
    engine = _FakeEngine()
    outputs, fake_in, fake_out = _make_io(["/clear", "/exit"])

    cli = ChatbotCLI(pipeline, engine, input_fn=fake_in, output_fn=fake_out)  # type: ignore[arg-type]
    cli.run()

    assert engine.cleared == 1
    assert any("Conversation history cleared." in line for line in outputs)


def test_cli_ingest_command_runs_pipeline() -> None:
    """UC-CLI-03: `/ingest` runs `IngestionPipeline.ingest()` and prints chunk count."""
    pipeline = _FakePipeline(count=7)
    engine = _FakeEngine()
    outputs, fake_in, fake_out = _make_io(["/ingest", "/exit"])

    cli = ChatbotCLI(pipeline, engine, input_fn=fake_in, output_fn=fake_out)  # type: ignore[arg-type]
    cli.run()

    assert pipeline.calls == [False]
    assert any("Ingested 7 chunk(s)." in line for line in outputs)


def test_cli_empty_vector_store_prints_guidance_and_continues() -> None:
    """UC-CLI-04: `EmptyVectorStoreError` prints expected message and stays in loop."""
    pipeline = _FakePipeline()
    engine = _FakeEngine(empty=True)
    outputs, fake_in, fake_out = _make_io(["What is this?", "/exit"])

    cli = ChatbotCLI(pipeline, engine, input_fn=fake_in, output_fn=fake_out)  # type: ignore[arg-type]
    cli.run()

    assert engine.asked == ["What is this?"]
    assert "No documents ingested yet. Run ingestor first." in outputs
    assert any("Goodbye!" in line for line in outputs)


def test_cli_normal_question_prints_bot_answer() -> None:
    """UC-CLI-05: Valid question invokes `ChatEngine.ask()` and prints `Bot: <answer>`."""
    pipeline = _FakePipeline()
    engine = _FakeEngine(reply="Max file size is 25 MB.")
    outputs, fake_in, fake_out = _make_io(["What is the max file size?", "/exit"])

    cli = ChatbotCLI(pipeline, engine, input_fn=fake_in, output_fn=fake_out)  # type: ignore[arg-type]
    cli.run()

    assert engine.asked == ["What is the max file size?"]
    assert "Bot: Max file size is 25 MB." in outputs


def test_main_parse_args_flags() -> None:
    """UC-CLI-06: `parse_args` parses `--ingest`, `--force`, and `--config`."""
    default_args = parse_args([])
    assert default_args.ingest is False
    assert default_args.force is False
    assert default_args.config is None

    custom_args = parse_args(["--ingest", "--force", "--config", "custom/settings.yaml"])
    assert custom_args.ingest is True
    assert custom_args.force is True
    assert custom_args.config == Path("custom/settings.yaml")
