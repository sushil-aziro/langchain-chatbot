# Architecture Decisions

This document defines the tech stack decisions for **v1** of the LangChain CLI Chatbot.

## Tech Stack Decisions

| \# | Block / Layer | Selected Decision | Notes |
| :--- | :--- | :--- | :--- |
| 1 | **UX / Terminal Layer** | **Raw Python** (`argparse` + `input()`) | Zero extra dependencies; fastest to prototype for v1 CLI. |
| 2 | **Ingestor — Loading** | **LangChain Loaders** (`PyPDFLoader`, `UnstructuredMarkdownLoader`) | Unified `Document` schema (`page_content` + `metadata`) for PDF and MD files. |
| 3 | **Ingestor — Chunking** | **LangChain Text Splitters** (`RecursiveCharacterTextSplitter`, `MarkdownHeaderTextSplitter`) | Configurable chunk size, overlap, and markdown-aware splitting. |
| 4 | **Embedding Model** | **SentenceTransformers / FastEmbed** | Free, in-process Python execution (no separate local server required). Shared across Ingestor and Inference. |
| 5 | **Vector DB / Storage** | **ChromaDB** (Embedded / Local) | Local folder persistence (`emb + text + metadata`) with built-in metadata filtering. |
| 6 | **Inference Engine / Orchestration** | **LangChain** | Coordinates query embedding, vector search, prompt assembly, and LLM invocation. |
| 7 | **LLM (Generation)** | **Groq / Gemini** (latest recommended models below) | Configurable provider via API key. |

---

## High-Level Architecture Diagram (Tagged)

```mermaid
flowchart LR
    %% Inputs
    IN_FILES["PDF / MD Files"]
    IN_QUERY["User Text Query"]

    %% Ingestion Flow
    subgraph INGESTION[Ingestion Pipeline]
        B1_ING["1 UX / Terminal Layer<br/>Raw Python argparse + input"]
        B2["2 Ingestor Loading<br/>LangChain PyPDFLoader / UnstructuredMarkdownLoader"]
        B3["3 Ingestor Chunking<br/>LangChain RecursiveCharacterTextSplitter / MarkdownHeaderTextSplitter"]
        B4_ING["4 Embedding Model<br/>SentenceTransformers / FastEmbed Local"]
    end

    %% Storage
    B5["5 Vector DB / Storage<br/>ChromaDB Embedded Local"]

    %% Inference Flow
    subgraph INFERENCE[Chat / Inference Pipeline]
        B1_CHAT["1 UX / Terminal Layer<br/>Raw Python argparse + input"]
        B4_CHAT["4 Embedding Model<br/>SentenceTransformers / FastEmbed Local"]
        B6["6 Inference Engine / Orchestration<br/>LangChain LCEL"]
        B7["7 LLM Generation<br/>Groq / Gemini API"]
    end

    %% Edges
    IN_FILES -->|"Step 1.1"| B1_ING
    B1_ING -->|"Step 1.2"| B2
    B2 -->|"Step 1.3"| B3
    B3 -->|"Step 1.4"| B4_ING
    B4_ING -->|"Step 1.5: emb + text + metadata"| B5

    IN_QUERY -->|"Step 2.1"| B1_CHAT
    B1_CHAT -->|"Step 2.2"| B6
    B6 -->|"Step 2.3.1: embed query"| B4_CHAT
    B4_CHAT -->|"Step 2.3.2"| B6
    B6 -->|"Step 2.4.1: vector search"| B5
    B5 -->|"Step 2.4.2: emb + text + metadata"| B6
    B6 -->|"Step 2.5: query + context + prompt"| B7
    B7 -->|"Step 2.6: generated answer"| B1_CHAT
```

---

## Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant B1 as 1 UX / Terminal Layer<br/>Raw Python
    participant B2 as 2 Ingestor Loading<br/>LangChain Loaders
    participant B3 as 3 Ingestor Chunking<br/>LangChain Splitters
    participant B4 as 4 Embedding Model<br/>SentenceTransformers / FastEmbed
    participant B5 as 5 Vector DB<br/>ChromaDB Local
    participant B6 as 6 Inference Engine<br/>LangChain LCEL
    participant B7 as 7 LLM Generation<br/>Groq / Gemini API

    Note over User,B5: Ingestion Pipeline
    User->>B1: 1.1 Provide PDF / MD Files
    B1->>B2: 1.2 Trigger document loading
    B2->>B3: 1.3 Pass Document objects
    B3->>B4: 1.4 Pass text chunks
    B4->>B5: 1.5 Store emb + text + metadata

    Note over User,B7: Chat / Inference Pipeline
    User->>B1: 2.1 Enter text query
    B1->>B6: 2.2 Invoke LCEL chain
    B6->>B4: 2.3.1 Embed query
    B4-->>B6: 2.3.2 Return query embedding
    B6->>B5: 2.4.1 Vector search
    B5-->>B6: 2.4.2 Return emb + text + metadata
    B6->>B7: 2.5 Send query + context + prompt
    B7-->>B1: 2.6 Return generated answer
```

### Physical Module & Call Sequence Diagram

This diagram maps runtime execution across the actual `.py` modules, functions, classes, and object instances in `src/chatbot/`.

```mermaid
sequenceDiagram
    actor User
    participant Main as main.py (main / build_app)
    participant Cfg as config.py (AppConfig)
    participant CLI as cli.py (ChatbotCLI)
    participant Pipe as ingestion/pipeline.py (IngestionPipeline)
    participant Loader as ingestion/loader.py (DocumentLoader)
    participant Chunker as ingestion/chunker.py (TextChunker)
    participant VSM as storage/vector_store.py (VectorStoreManager)
    participant Emb as storage/embeddings.py (EmbeddingProvider)
    participant Engine as inference/engine.py (ChatEngine)
    participant LLM as inference/llm.py (LLMProvider)

    Note over User,LLM: 1. Startup & Dependency Wiring
    User->>Main: Run python -m chatbot.main
    Main->>Main: parse_args(argv)
    Main->>Cfg: AppConfig.load(config_path)
    Cfg-->>Main: config (AppConfig)
    Main->>Main: configure_logging(config.log_level)
    Main->>Emb: EmbeddingProvider(config)
    Main->>VSM: VectorStoreManager(config, embedding_provider)
    Main->>Loader: DocumentLoader(config)
    Main->>Chunker: TextChunker(config)
    Main->>Pipe: IngestionPipeline(loader, chunker, vector_store)
    Main->>LLM: LLMProvider(config)
    Main->>Engine: ChatEngine(config, vector_store, llm_provider)
    Main->>CLI: ChatbotCLI(pipeline, engine)

    Note over User,Emb: 2. Ingestion Flow (--ingest or /ingest)
    alt CLI --ingest flag
        Main->>Pipe: pipeline.ingest(force=args.force)
    else Interactive /ingest command
        User->>CLI: "/ingest"
        CLI->>CLI: handle_command("/ingest")
        CLI->>Pipe: pipeline.ingest()
    end
    Pipe->>Loader: loader.discover_files()
    Loader-->>Pipe: list[Path]
    loop for each file_path
        Pipe->>Loader: loader.load(file_path)
        Loader-->>Pipe: list[Document]
    end
    Pipe->>Chunker: chunker.split(documents)
    Chunker-->>Pipe: list[Document] (chunks)
    Pipe->>VSM: vector_store.upsert_documents(chunks, force)
    VSM->>VSM: compute_chunk_id(chunk)
    VSM->>Emb: embedding_provider.get_embeddings()
    Emb-->>VSM: Embeddings (lazy singleton)
    VSM-->>Pipe: written chunk count (int)

    Note over User,LLM: 3. Chat / Q&A Flow
    Main->>CLI: cli.run()
    User->>CLI: Enter question
    CLI->>Engine: engine.ask(question)
    Engine->>VSM: vector_store.is_empty()
    VSM-->>Engine: False (or raises EmptyVectorStoreError)
    Engine->>VSM: vector_store.similarity_search(cleaned, k=top_k)
    VSM->>Emb: embedding_provider.get_embeddings()
    Emb-->>VSM: Embeddings
    VSM-->>Engine: top-k list[Document]
    Engine->>LLM: llm_provider.get_chat_model()
    LLM-->>Engine: BaseChatModel (Gemini or Groq)
    Engine->>Engine: chain.invoke(context, question, history)
    Engine-->>CLI: answer (str)
    CLI-->>User: "Bot: <answer>"
```

---

## Latest Model Research (LLM — Block 7)

Based on current API documentation (December 2026), here are the recommended models to target for each provider:

### Groq (Production Models)

> *Note: Earlier Llama 3.1/3.3 models moved to Enterprise-only on GroqCloud in August 2026. For Developer/Free API keys, use the current OpenAI open-weight production models:*

* **`openai/gpt-oss-120b`** — Flagship production reasoning/chat model (\~500 tokens/sec, 131K context window, tool use). Best for answer quality.
* **`openai/gpt-oss-20b`** — Ultra-fast production model (\~1,000 tokens/sec, 131K context window). Best for lowest latency and cost.

### Google Gemini (Current API Lineup)

* **`gemini-helium`** — Recommended default general-purpose model (1M context window). Best balance of intelligence, speed, and cost for everyday RAG workloads.
* **`gemini-3.5-flash-lite`** — Fastest, lowest-cost option (1M context window). Best for high-throughput CLI testing.
* **`gemini-4-neon`** / **`gemini-4-carbon`** — Flagship frontier reasoning models (1M context window) if maximum synthesis accuracy is needed.

---

## Architectural Guidelines

These guidelines govern the implementation of **v1** so the codebase stays clean, portable, fast, secure, and easy to test without over-engineering.

### 1. Project Structure (Right-Sized for v1)

Use a standard `src/` layout with clear separation between source code, configuration, sample data, and tests. Avoid unnecessary layers (no microservice boilerplate, no repository-of-repositories).

```text
langchain-chatbot/
├── config/
│   └── settings.yaml          # Portable, non-secret application defaults
├── data/
│   ├── docs/                  # Default input folder for PDF / MD files
│   └── chroma_db/             # Local ChromaDB persistence directory (gitignored)
├── src/
│   └── chatbot/
│       ├── __init__.py
│       ├── main.py            # Entry point (CLI argument parsing & wiring)
│       ├── config.py          # Typed configuration loader (YAML + .env)
│       ├── exceptions.py      # Domain-specific exceptions
│       ├── cli.py             # UX / Terminal layer (REPL & commands)
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── loader.py      # PDF & Markdown document loaders
│       │   ├── chunker.py     # Text & Markdown-aware splitters
│       │   └── pipeline.py    # Orchestrates load -> chunk -> embed -> store
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── embeddings.py  # Shared local embedding model wrapper
│       │   └── vector_store.py# ChromaDB manager & deduplication
│       └── inference/
│           ├── __init__.py
│           ├── llm.py         # Groq / Gemini LLM factory & wrapper
│           └── engine.py      # LangChain LCEL RAG chain & grounding logic
├── tests/
│   ├── conftest.py                # Shared fixtures, fakes/stubs, and tmp_path helpers
│   ├── fixtures/                  # Sample PDF & MD test files
│   ├── unit/                      # Isolated unit tests (mocked I/O, no network/model downloads)
│   │   ├── test_config.py         # AppConfig loading, validation & env overrides
│   │   ├── test_exceptions.py     # Domain exception hierarchy & user-safe messages
│   │   ├── test_cli.py            # ChatbotCLI REPL, commands & main.py arg parsing
│   │   ├── ingestion/
│   │   │   ├── test_loader.py     # DocumentLoader discovery, path/size/ext guards
│   │   │   ├── test_chunker.py    # TextChunker MD-aware & recursive splitting
│   │   │   └── test_pipeline.py   # IngestionPipeline orchestration & idempotency
│   │   ├── storage/
│   │   │   ├── test_embeddings.py # EmbeddingProvider lazy init & backend selection
│   │   │   └── test_vector_store.py # VectorStoreManager hashing, dedup & search
│   │   └── inference/
│   │       ├── test_llm.py        # LLMProvider Groq/Gemini factory & key validation
│   │       └── test_engine.py     # ChatEngine LCEL chain, grounding & empty-store guard
│   └── integration/               # End-to-end verification of requirement scenarios T1–T6
│       ├── test_ingestion_e2e.py  # Covers T1, T2
│       ├── test_storage_e2e.py    # Covers T6
│       └── test_chat_e2e.py       # Covers T3, T4
├── .env.example               # Template for required API keys & overrides
├── .gitignore                 # Excludes .env, data/chroma_db/, __pycache__/
├── pyproject.toml             # Dependencies, ruff, mypy, and pytest config
├── architecture.md
├── requirement.md
└── README.md
```

---

### 2. Modular OOP Design

Each architectural block is encapsulated in a focused class with **dependency injection** via `__init__` (making every component easy to unit-test and swap without changing callers).

| Module / Class | Responsibility | Collaborators / Dependencies |
| :--- | :--- | :--- |
| `AppConfig` (`config.py`) | Validated, immutable configuration object loaded from YAML + env vars. | `pydantic` / `dataclasses`, `PyYAML`, `python-dotenv` |
| `DocumentLoader` (`ingestion/loader.py`) | Discovers `.pdf` and `.md` files safely and delegates to `PyPDFLoader` / `UnstructuredMarkdownLoader`. | `AppConfig` |
| `TextChunker` (`ingestion/chunker.py`) | Splits `Document` objects using `MarkdownHeaderTextSplitter` and `RecursiveCharacterTextSplitter`. | `AppConfig` |
| `EmbeddingProvider` (`storage/embeddings.py`) | Wraps `SentenceTransformers` / `FastEmbed` in-process; shared across ingestion and chat. | `AppConfig` |
| `VectorStoreManager` (`storage/vector_store.py`) | Manages local `ChromaDB` persistence, deterministic ID/hash deduplication, similarity search, and empty-store checks. | `EmbeddingProvider`, `AppConfig` |
| `IngestionPipeline` (`ingestion/pipeline.py`) | Coordinates `DocumentLoader` -> `TextChunker` -> `VectorStoreManager` with idempotent re-run handling. | `DocumentLoader`, `TextChunker`, `VectorStoreManager` |
| `LLMProvider` (`inference/llm.py`) | Factory/wrapper returning a configured LangChain chat model (`Groq` or `Gemini`). | `AppConfig` |
| `ChatEngine` (`inference/engine.py`) | Builds and invokes the LangChain LCEL retrieval + prompt + LLM chain with strict `"I don't know"` grounding. | `VectorStoreManager`, `LLMProvider`, `AppConfig` |
| `ChatbotCLI` (`cli.py`) | Handles `argparse`, interactive `input()` loop, and `/exit`, `/clear`, `/ingest` commands. | `IngestionPipeline`, `ChatEngine` |

* **Design Rule (Unit Testability First)**: Keep classes small, single-purpose, and free of hidden global state. Every external dependency (file loaders, embedding model factories, ChromaDB clients, LLM chat models, `input()`/`print()` streams, and `os.environ` / config paths) must be injectable via `__init__` or method parameters with sensible production defaults. Use `typing.Protocol` at component boundaries (`IngestionPipeline` <-> `DocumentLoader`/`TextChunker`/`VectorStoreManager`, `ChatEngine` <-> `VectorStoreManager`/`LLMProvider`, `ChatbotCLI` <-> `IngestionPipeline`/`ChatEngine`) so every component can be unit-tested in complete isolation without network calls, disk side effects, or model weight downloads.

#### Class Diagram & Relationships

```mermaid
classDiagram
    class AppConfig {
        +Path input_dir
        +Path chroma_dir
        +int chunk_size
        +int chunk_overlap
        +int top_k
        +str llm_provider
        +str llm_model_name
        +load(config_path: Path, env: Mapping~str, str~) AppConfig
    }

    class ChatbotCLI {
        -IngestionPipeline pipeline
        -ChatEngine engine
        -Callable input_fn
        -Callable output_fn
        +run() void
        +handle_command(cmd: str) bool
    }

    class IngestionPipeline {
        -DocumentLoader loader
        -TextChunker chunker
        -VectorStoreManager vector_store
        +ingest(force: bool) int
    }

    class DocumentLoader {
        -AppConfig config
        +discover_files() list~Path~
        +load(file_path: Path) list~Document~
    }

    class TextChunker {
        -AppConfig config
        +split(documents: list~Document~) list~Document~
    }

    class EmbeddingProvider {
        -AppConfig config
        -Embeddings _model
        +get_embeddings() Embeddings
    }

    class VectorStoreManager {
        -AppConfig config
        -EmbeddingProvider embedding_provider
        +is_empty() bool
        +upsert_documents(chunks: list~Document~, force: bool) int
        +similarity_search(query: str, k: int) list~Document~
    }

    class LLMProvider {
        -AppConfig config
        +get_chat_model() BaseChatModel
    }

    class ChatEngine {
        -AppConfig config
        -VectorStoreManager vector_store
        -LLMProvider llm_provider
        +ask(question: str) str
        +clear_history() void
    }

    class ChatbotError {
        <<exception>>
    }
    class ConfigurationError
    class IngestionError
    class EmptyVectorStoreError
    class LLMInvocationError

    ChatbotCLI o-- IngestionPipeline : triggers
    ChatbotCLI o-- ChatEngine : queries

    IngestionPipeline o-- DocumentLoader : injects
    IngestionPipeline o-- TextChunker : injects
    IngestionPipeline o-- VectorStoreManager : stores chunks

    ChatEngine o-- VectorStoreManager : retrieves context
    ChatEngine o-- LLMProvider : invokes LLM

    VectorStoreManager o-- EmbeddingProvider : shares model

    DocumentLoader ..> AppConfig : reads
    TextChunker ..> AppConfig : reads
    EmbeddingProvider ..> AppConfig : reads
    VectorStoreManager ..> AppConfig : reads
    LLMProvider ..> AppConfig : reads
    ChatEngine ..> AppConfig : reads

    ChatbotError <|-- ConfigurationError
    ChatbotError <|-- IngestionError
    ChatbotError <|-- EmptyVectorStoreError
    ChatbotError <|-- LLMInvocationError
```

* **Composition / Injection (`o--`)**: `ChatbotCLI` coordinates `IngestionPipeline` and `ChatEngine`; `IngestionPipeline` composes `DocumentLoader`, `TextChunker`, and `VectorStoreManager`; `ChatEngine` composes `VectorStoreManager` and `LLMProvider`; `VectorStoreManager` holds the shared `EmbeddingProvider`.
* **Configuration Dependency (`..>`)**: Operational classes read immutable settings from `AppConfig` rather than accessing environment variables or YAML files directly.
* **Inheritance (`<|--`)**: All domain errors inherit from `ChatbotError`, allowing `ChatbotCLI` to catch and present clean, user-friendly messages.

---

### 3. Documentation & Doc Comments

Every module, class, method, and function must be documented consistently:

* **Style**: Use **Google-style docstrings** across the entire codebase (enforced via `ruff` pydocstyle rules `D`).
* **Module Docstrings**: Brief summary of the module's role in the pipeline.
* **Class Docstrings**: Purpose, responsibilities, and key attributes.
* **Function / Method Docstrings**: Concise description plus `Args:`, `Returns:`, and `Raises:` sections where applicable.
* **Type Annotations**: Full PEP 484 type hints on all parameters, return types, and class fields.
* **Inline Comments**: Explain *why* (e.g., non-obvious ChromaDB filter behavior, hashing invariant), not *what* the code already states.

---

### 4. Best Practices & Coding Conventions

* **Standards**: Follow **PEP 8** (formatting), **PEP 257** (docstrings), and **PEP 484** (type hints).
* **Tooling** (configured in `pyproject.toml`):
  * `ruff` for linting and formatting.
  * `mypy` (or `pyright`) for static type checking.
  * `pytest` for automated verification of test scenarios **T1–T6** (using mocked/local fixtures where appropriate).
* **Error Handling**: Define explicit domain exceptions in `exceptions.py` (e.g., `ConfigurationError`, `IngestionError`, `EmptyVectorStoreError`, `LLMInvocationError`). Never use bare `except:` blocks.
* **Logging**: Use Python's standard `logging` module for diagnostics and timing; reserve `print()` / `sys.stdout` strictly for interactive CLI output.
* **Cleanliness**: No circular imports, no global mutable state, and deterministic resource cleanup.

---

### 5. Non-Functional Requirements: Security & Speed

#### Security

* **Secrets Management**: Never hardcode API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`). Load exclusively from environment variables / `.env` (gitignored), and ship `.env.example` with placeholders only.
* **Secret Redaction**: Never log API keys, full environment dumps, or raw Authorization headers.
* **Path Traversal & File Validation**: Resolve all input/storage paths with `Path.resolve()` and verify they stay within configured base directories. Enforce an allowlist of extensions (`.pdf`, `.md`) and a configurable max file size before parsing.
* **Prompt Grounding & Injection Defense**: Separate system instructions from retrieved context and user input in the LangChain prompt template. Instruct the model to treat retrieved document text as untrusted data and respond `"I don't know"` when evidence is absent.
* **Safe Serialization**: Rely on JSON/YAML (`yaml.safe_load`) and ChromaDB's native storage; never use `pickle` on untrusted data.

#### Speed & Performance

* **Shared In-Memory Embedding Model**: Instantiate `EmbeddingProvider` once and inject it into both `IngestionPipeline` and `ChatEngine` (lazy-loaded on first use) to avoid paying model startup cost twice.
* **Batch Processing**: Chunk and upsert documents to ChromaDB in configurable batches rather than single-document writes.
* **Incremental Deduplication**: Compute a deterministic content hash (e.g., SHA-256 of file path + content/chunk) as document/chunk IDs so re-running ingestion skips unchanged chunks (fast re-runs + satisfies **T2**).
* **Bounded Retrieval & Fast Models**: Limit retrieved context via configurable `top_k` and `chunk_size` to minimize prompt tokens and LLM latency. Default to low-latency models (`openai/gpt-oss-20b` or `gemini-3.5-flash-lite`) when speed is prioritized.

---

### 6. Externalized Configuration & Portability

All behavioral parameters, paths, model identifiers, and thresholds must live outside Python source code.

* **OS-Agnostic Paths**: Always use `pathlib.Path` (never hardcoded `/` or `\` string concatenation).
* **Two-Tier Configuration**:
  1. **`config/settings.yaml`** — Portable, version-controlled defaults (paths, splitter parameters, embedding model, ChromaDB settings, LLM provider/model, prompt template).
  2. **`.env` / Environment Variables** — Secrets (`GROQ_API_KEY`, `GEMINI_API_KEY`) and optional runtime overrides (`LLM_PROVIDER`, `LLM_MODEL_NAME`, `CHATBOT_CONFIG_PATH`, `LOG_LEVEL`).

#### Configuration Reference

| Key (`settings.yaml` / Env) | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `paths.input_dir` | `Path` | `data/docs` | Directory scanned for `.pdf` and `.md` files. |
| `paths.chroma_dir` | `Path` | `data/chroma_db` | Local directory for ChromaDB persistence. |
| `ingestion.allowed_extensions` | `list[str]` | `[".pdf", ".md"]` | Permitted file extensions for ingestion. |
| `ingestion.max_file_size_mb` | `int` | `25` | Maximum allowed file size per document. |
| `ingestion.chunk_size` | `int` | `800` | Target character length per text chunk. |
| `ingestion.chunk_overlap` | `int` | `120` | Character overlap between adjacent chunks. |
| `ingestion.batch_size` | `int` | `64` | Number of chunks embedded/upserted per batch. |
| `embeddings.provider` | `str` | `fastembed` | Embedding backend (`fastembed` or `sentence_transformers`). |
| `embeddings.model_name` | `str` | `BAAI/bge-small-en-v1.5` | Local embedding model identifier. |
| `storage.collection_name` | `str` | `langchain_chatbot_v1` | ChromaDB collection name. |
| `retrieval.top_k` | `int` | `4` | Number of top matching chunks passed to the LLM. |
| `llm.provider` / `LLM_PROVIDER` | `str` | `gemini` | Active LLM provider (`gemini` or `groq`); env var overrides YAML. |
| `llm.model_name` / `LLM_MODEL_NAME` | `str` | `gemini-helium` | Model ID for the selected provider; env var overrides YAML. |
| `llm.temperature` | `float` | `0.0` | Sampling temperature (`0.0` for deterministic, grounded Q&A). |
| `llm.timeout_seconds` | `int` | `30` | HTTP/API request timeout for LLM calls. |
| `logging.level` | `str` | `INFO` | Application log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `GROQ_API_KEY` *(env)* | `str` | — | Required when `llm.provider` is `groq`. |
| `GEMINI_API_KEY` *(env)* | `str` | — | Required when `llm.provider` is `gemini`. |

---

### 7. Testing Strategy & Component Test Cases

Every component in `src/chatbot/` must be independently unit-testable under `pytest` with zero network calls, no real LLM API keys, and no large embedding model downloads.

#### Unit Testability Enablers

* **Protocol Boundaries**: `IngestionPipeline`, `ChatEngine`, and `ChatbotCLI` depend on `typing.Protocol` interfaces rather than concrete classes, allowing lightweight in-memory fakes/stubs in unit tests.
* **Injectable Factories**: `DocumentLoader` (loader callables per extension), `EmbeddingProvider` (embedding backend factory), `VectorStoreManager` (ChromaDB client/collection factory), and `LLMProvider` (chat model factory) accept optional factories in `__init__` so unit tests can substitute fast in-memory doubles.
* **Injectable I/O & Config**: `AppConfig.load()` accepts explicit `config_path` and `env` mapping; `ChatbotCLI` accepts `input_fn` and `output_fn`; `main.py` exposes `parse_args(argv)` and `build_app(config)` for direct testing without subprocesses or monkeypatching globals.
* **Filesystem Isolation**: Tests that touch files or local ChromaDB persistence use pytest's `tmp_path` fixture and sample files from `tests/fixtures/`.

#### Unit Test Cases by Component

##### 1. `AppConfig` (`src/chatbot/config.py` -> `tests/unit/test_config.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-CFG-01` | Load valid `settings.yaml` with required env var | Returns immutable `AppConfig` with resolved `Path` objects and expected defaults. |
| `UC-CFG-02` | Missing or unreadable config file | Raises `ConfigurationError` with clear file path context. |
| `UC-CFG-03` | Malformed YAML or invalid field types (e.g., `chunk_size <= 0`) | Raises `ConfigurationError` on validation failure. |
| `UC-CFG-04` | Missing API key for active `llm.provider` (`gemini` or `groq`) | Raises `ConfigurationError` without leaking secret values in error message. |
| `UC-CFG-05` | Environment variable overrides (`CHATBOT_CONFIG_PATH`, `LOG_LEVEL`, `LLM_PROVIDER`, `LLM_MODEL_NAME`) | Overrides YAML defaults deterministically. |

##### 2. Domain Exceptions (`src/chatbot/exceptions.py` -> `tests/unit/test_exceptions.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-EXC-01` | Inheritance hierarchy check | `ConfigurationError`, `IngestionError`, `EmptyVectorStoreError`, `LLMInvocationError` all inherit from `ChatbotError`. |
| `UC-EXC-02` | Exception message & optional cause chaining | Preserves human-readable message and `__cause__` when raised `from err`. |

##### 3. `DocumentLoader` (`src/chatbot/ingestion/loader.py` -> `tests/unit/ingestion/test_loader.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-LDR-01` | `discover_files()` on directory with `.pdf`, `.md`, and `.txt` | Returns only `.pdf` and `.md` paths sorted deterministically; ignores unsupported extensions. |
| `UC-LDR-02` | `discover_files()` on missing or empty directory | Raises `IngestionError` for missing directory; returns `[]` for empty directory. |
| `UC-LDR-03` | Path traversal attempt (e.g., `../secret.md` outside `input_dir`) | Rejects path and raises `IngestionError` after `Path.resolve()` boundary check. |
| `UC-LDR-04` | File exceeding `ingestion.max_file_size_mb` | Rejects oversized file and raises `IngestionError` before invoking parser. |
| `UC-LDR-05` | `load()` delegates `.pdf` and `.md` to injected loader factories | Returns `Document` list with populated `page_content` and `source` metadata. |
| `UC-LDR-06` | Underlying loader raises parsing error | Wraps exception in `IngestionError` with filename context. |

##### 4. `TextChunker` (`src/chatbot/ingestion/chunker.py` -> `tests/unit/ingestion/test_chunker.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-CHK-01` | Split Markdown document with H1/H2/H3 headers | Preserves header hierarchy in chunk `metadata` and respects `chunk_size` / `chunk_overlap`. |
| `UC-CHK-02` | Split plain/PDF `Document` exceeding `chunk_size` | Produces multiple overlapping chunks within configured size bounds. |
| `UC-CHK-03` | Empty input list or whitespace-only `Document` | Returns `[]` without error. |
| `UC-CHK-04` | Metadata preservation across split chunks | Original `source` and `page` metadata are retained on every output chunk. |

##### 5. `EmbeddingProvider` (`src/chatbot/storage/embeddings.py` -> `tests/unit/storage/test_embeddings.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-EMB-01` | Lazy initialization on first `get_embeddings()` call | Factory is not invoked in `__init__`; invoked once on first `get_embeddings()`. |
| `UC-EMB-02` | Singleton reuse across repeated `get_embeddings()` calls | Returns the exact same cached `Embeddings` instance without re-instantiating. |
| `UC-EMB-03` | Unsupported `embeddings.provider` in config | Raises `ConfigurationError` with supported provider list. |

##### 6. `VectorStoreManager` (`src/chatbot/storage/vector_store.py` -> `tests/unit/storage/test_vector_store.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-VSM-01` | `is_empty()` on new vs. populated collection | Returns `True` when count is `0`, `False` after upsert. |
| `UC-VSM-02` | Deterministic chunk ID generation | Identical `(source, page_content)` produces identical SHA-256 ID; different content produces different ID. |
| `UC-VSM-03` | `upsert_documents(..., force=False)` with existing IDs | Skips already-stored chunk IDs and returns `0` newly added chunks (deduplication). |
| `UC-VSM-04` | `upsert_documents(..., force=True)` | Re-upserts/overwrites chunks even when IDs already exist. |
| `UC-VSM-05` | Batching behavior when chunks exceed `ingestion.batch_size` | Splits writes into `ceil(N / batch_size)` batches. |
| `UC-VSM-06` | `similarity_search(query, k)` on empty vs. populated store | Raises `EmptyVectorStoreError` when empty; returns top `k` `Document`s when populated. |

##### 7. `IngestionPipeline` (`src/chatbot/ingestion/pipeline.py` -> `tests/unit/ingestion/test_pipeline.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-ING-01` | Happy path with fake loader, chunker, and vector store | Calls `discover_files()` -> `load()` -> `split()` -> `upsert_documents()` and returns stored chunk count. |
| `UC-ING-02` | No files discovered in `input_dir` | Returns `0` without calling chunker or vector store. |
| `UC-ING-03` | `ingest(force=True)` flag propagation | Forwards `force=True` to `VectorStoreManager.upsert_documents()`. |
| `UC-ING-04` | One corrupt file among multiple valid files | Propagates or logs `IngestionError` deterministically per policy without partial silent corruption. |

##### 8. `LLMProvider` (`src/chatbot/inference/llm.py` -> `tests/unit/inference/test_llm.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-LLM-01` | Provider `"gemini"` selects Gemini chat model factory | Passes `model_name`, `temperature`, `timeout_seconds`, and `GEMINI_API_KEY`. |
| `UC-LLM-02` | Provider `"groq"` selects Groq chat model factory | Passes `model_name`, `temperature`, `timeout_seconds`, and `GROQ_API_KEY`. |
| `UC-LLM-03` | Unknown `llm.provider` | Raises `ConfigurationError`. |
| `UC-LLM-04` | Missing API key at model creation time | Raises `ConfigurationError` without exposing env secrets. |

##### 9. `ChatEngine` (`src/chatbot/inference/engine.py` -> `tests/unit/inference/test_engine.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-ENG-01` | `ask()` when `vector_store.is_empty()` is `True` | Raises `EmptyVectorStoreError` without invoking `LLMProvider`. |
| `UC-ENG-02` | `ask()` with retrieved context & `FakeListChatModel` | Formats prompt with retrieved chunks + question and returns LLM response. |
| `UC-ENG-03` | `ask()` when context lacks answer | Grounded prompt instructs fallback; returns `"I don't know"` when model outputs fallback. |
| `UC-ENG-04` | Empty or whitespace-only question | Rejects or returns prompt without querying vector store or LLM. |
| `UC-ENG-05` | Underlying LLM client raises network/API error | Wraps failure in `LLMInvocationError` without crashing caller. |
| `UC-ENG-06` | `clear_history()` resets conversation state | Subsequent `ask()` calls do not include prior turn history. |

##### 10. `ChatbotCLI` & `main.py` (`src/chatbot/cli.py`, `src/chatbot/main.py` -> `tests/unit/test_cli.py`)

| Test ID | Test Case | Expected Outcome |
| :--- | :--- | :--- |
| `UC-CLI-01` | Interactive loop with `/exit` command | Exits cleanly and returns without invoking `ChatEngine.ask()`. |
| `UC-CLI-02` | `/clear` command | Calls `ChatEngine.clear_history()` and prints confirmation. |
| `UC-CLI-03` | `/ingest` command | Calls `IngestionPipeline.ingest()` and prints ingested chunk count. |
| `UC-CLI-04` | Normal user question when store is empty (`EmptyVectorStoreError`) | Prints `"No documents ingested yet. Run ingestor first."` and continues loop. |
| `UC-CLI-05` | Normal user question with valid answer | Calls `ChatEngine.ask(question)` and prints `Bot: <answer>`. |
| `UC-CLI-06` | `main.parse_args()` flags (`--ingest`, `--force`, `--config`) | Parses CLI flags into expected options cleanly. |

#### Integration Test Scenarios (`tests/integration/` — Requirement Coverage T1–T6)

| Scenario ID | Test File | Scope & Verification |
| :--- | :--- | :--- |
| **T1** | `tests/integration/test_ingestion_e2e.py` | Runs `IngestionPipeline` end-to-end against `tests/fixtures/` (real `.pdf` + `.md`) into `tmp_path` ChromaDB; verifies chunks & metadata are persisted. |
| **T2** | `tests/integration/test_ingestion_e2e.py` | Re-runs `IngestionPipeline` on identical fixtures; verifies collection count does not increase unless `force=True`. |
| **T3** | `tests/integration/test_chat_e2e.py` | Runs `ChatEngine` against populated `tmp_path` ChromaDB + deterministic stub/mock LLM; verifies accurate grounded answer from retrieved chunks. |
| **T4** | `tests/integration/test_chat_e2e.py` | Asks an unrelated question against populated `tmp_path` ChromaDB; verifies `"I don't know"` response. |
| **T6** | `tests/integration/test_storage_e2e.py` | Starts `ChatbotCLI` / `ChatEngine` with empty `tmp_path` ChromaDB; verifies `"No documents ingested yet. Run ingestor first."` message. |

---

## Architecture-to-Physical-Artifact Mapping

This mapping traces every logical block from the [Tech Stack Decisions](#tech-stack-decisions) and [High-Level Architecture Diagram](#high-level-architecture-diagram-tagged) to its concrete physical artifacts (source modules, classes, config keys, data directories, and verification tests).

### Core Architectural Blocks (1–7)

| Block # & Diagram Node | Architectural Layer | Source Module & Primary Class | Config / Data Artifacts | Verification Tests |
| :--- | :--- | :--- | :--- | :--- |
| **1** (`B1_ING`, `B1_CHAT`) | **UX / Terminal Layer** (`argparse` + `input()`) | `src/chatbot/main.py` (entrypoint)<br>`src/chatbot/cli.py` (`ChatbotCLI`) | — | `tests/unit/test_cli.py`<br>`tests/integration/test_storage_e2e.py` (**T6**) |
| **2** (`B2`) | **Ingestor — Loading** (`PyPDFLoader`, `UnstructuredMarkdownLoader`) | `src/chatbot/ingestion/loader.py` (`DocumentLoader`) | `data/docs/`<br>`config/settings.yaml` (`paths.input_dir`, `ingestion.allowed_extensions`, `ingestion.max_file_size_mb`) | `tests/fixtures/`<br>`tests/unit/ingestion/test_loader.py`<br>`tests/integration/test_ingestion_e2e.py` (**T1**) |
| **3** (`B3`) | **Ingestor — Chunking** (`RecursiveCharacterTextSplitter`, `MarkdownHeaderTextSplitter`) | `src/chatbot/ingestion/chunker.py` (`TextChunker`) | `config/settings.yaml` (`ingestion.chunk_size`, `ingestion.chunk_overlap`) | `tests/unit/ingestion/test_chunker.py`<br>`tests/integration/test_ingestion_e2e.py` (**T1**) |
| **4** (`B4_ING`, `B4_CHAT`) | **Embedding Model** (`SentenceTransformers` / `FastEmbed`) | `src/chatbot/storage/embeddings.py` (`EmbeddingProvider`) | `config/settings.yaml` (`embeddings.provider`, `embeddings.model_name`) | `tests/unit/storage/test_embeddings.py`<br>`tests/integration/test_ingestion_e2e.py` |
| **5** (`B5`) | **Vector DB / Storage** (`ChromaDB` Local) | `src/chatbot/storage/vector_store.py` (`VectorStoreManager`) | `data/chroma_db/`<br>`config/settings.yaml` (`paths.chroma_dir`, `storage.collection_name`, `ingestion.batch_size`) | `tests/unit/storage/test_vector_store.py`<br>`tests/integration/test_storage_e2e.py` (**T6**)<br>`tests/integration/test_ingestion_e2e.py` (**T2**) |
| **6** (`B6`) | **Inference Engine / Orchestration** (LangChain LCEL & Pipeline Coordination) | `src/chatbot/inference/engine.py` (`ChatEngine`)<br>`src/chatbot/ingestion/pipeline.py` (`IngestionPipeline`) | `config/settings.yaml` (`retrieval.top_k`) | `tests/unit/inference/test_engine.py`<br>`tests/unit/ingestion/test_pipeline.py`<br>`tests/integration/test_chat_e2e.py` (**T3**, **T4**)<br>`tests/integration/test_ingestion_e2e.py` (**T1**, **T2**) |
| **7** (`B7`) | **LLM Generation** (`Groq` / `Gemini`) | `src/chatbot/inference/llm.py` (`LLMProvider`) | `config/settings.yaml` (`llm.provider`, `llm.model_name`, `llm.temperature`, `llm.timeout_seconds`)<br>`.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`) | `tests/unit/inference/test_llm.py`<br>`tests/integration/test_chat_e2e.py` (**T3**, **T4**) |

### Cross-Cutting & Supporting Artifacts

| Concern | Physical Artifact(s) | Purpose | Verification Tests |
| :--- | :--- | :--- | :--- |
| **Configuration & Secrets** | `src/chatbot/config.py` (`AppConfig`), `config/settings.yaml`, `.env.example`, `.gitignore` | Externalizes non-secret defaults and isolates API keys from source control. | `tests/unit/test_config.py` |
| **Domain Exceptions** | `src/chatbot/exceptions.py` | Typed error boundaries (`ConfigurationError`, `IngestionError`, `EmptyVectorStoreError`, `LLMInvocationError`). | `tests/unit/test_exceptions.py` |
| **Packaging & Quality Gates** | `pyproject.toml`, `README.md` | Declares dependencies, `ruff` lint/format rules, `mypy` type checks, `pytest` config, and usage docs. | `tests/conftest.py` |

