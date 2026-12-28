# LangChain CLI Chatbot (v1)

A document-grounded CLI Q&A assistant built with **LangChain**, **ChromaDB**, and local in-process embeddings (**FastEmbed** / **SentenceTransformers**). It ingests `.pdf` and `.md` files from a local folder and answers questions strictly from the ingested documents, responding `"I don't know"` when the answer is not present.

## Features

- **Document Ingestion**: Discovers `.pdf` and `.md` files in `data/docs/`, splits Markdown by headers and recursive character chunks, and persists embeddings to local ChromaDB (`data/chroma_db/`) with SHA-256 deduplication.
- **Grounded RAG Chat**: Uses LangChain LCEL with strict context-only prompting and empty-store protection.
- **Configurable Providers**: Supports **Google Gemini** (`gemini-helium`) and **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) via `config/settings.yaml` and `.env`.
- **Interactive CLI**: Supports `/exit`, `/clear`, and `/ingest` commands, plus `--ingest` and `--force` flags.

## Setup

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add the API key for your active LLM provider (`gemini` or `groq`):

```bash
cp .env.example .env
```

- `GEMINI_API_KEY` — required when `LLM_PROVIDER` / `llm.provider` is `gemini` (default).
- `GROQ_API_KEY` — required when `LLM_PROVIDER` / `llm.provider` is `groq`.
- `LLM_PROVIDER` & `LLM_MODEL_NAME` *(optional)* — override `llm.provider` and `llm.model_name` from `config/settings.yaml` without editing tracked config files (for example, `LLM_PROVIDER=groq` and `LLM_MODEL_NAME=openai/gpt-oss-120b`).
- `EMBEDDINGS_PROVIDER`, `EMBEDDINGS_MODEL_NAME`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_TOP_K`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS` *(optional)* — override the corresponding `config/settings.yaml` defaults from `.env` (see `.env.example`).
- `LANGSMITH_TRACING` & `LANGSMITH_API_KEY` *(optional)* — set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to enable LangSmith tracing (optionally set `LANGSMITH_PROJECT` and `LANGSMITH_ENDPOINT`).

### 3. Configuration (`config/settings.yaml`)

Non-secret defaults live in `config/settings.yaml`:

- `paths.input_dir`: Folder scanned for `.pdf` and `.md` files (default: `data/docs`).
- `paths.chroma_dir`: Local ChromaDB persistence directory (default: `data/chroma_db`).
- `ingestion.chunk_size` / `ingestion.chunk_overlap`: Splitter sizing (default: `800` / `120`).
- `embeddings.provider` / `embeddings.model_name`: Local embedding backend (default: `fastembed`, `BAAI/bge-small-en-v1.5`).
- `retrieval.top_k`: Number of chunks retrieved per query (default: `4`).
- `llm.provider` / `llm.model_name`: Active LLM provider and model (default: `gemini` / `gemini-helium`).
- `observability.langsmith_tracing` / `observability.langsmith_project`: LangSmith tracing toggle and project name (default: `false` / `langchain-chatbot`).

## Usage

### Ingest Documents

Place `.pdf` or `.md` files into `data/docs/` and run:

```bash
python -m chatbot.main --ingest
```

To force re-indexing of already ingested chunks:

```bash
python -m chatbot.main --ingest --force
```

### Start Interactive Chat

```bash
python -m chatbot.main
```

Inside the chat loop:
- Type a question at the `You:` prompt.
- `/ingest` — run ingestion from inside the CLI.
- `/clear` — clear conversation history.
- `/exit` — quit the CLI.

## Verification & Quality Checks

Run the automated test suite, linter, formatter check, and type checker:

```bash
pytest -v
ruff check .
ruff format --check .
mypy src
```
