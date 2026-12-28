# Implementation Plan — LangChain CLI Chatbot (v1)

This plan breaks down the implementation of the **LangChain CLI Chatbot (v1)** from [`requirement.md`](requirement.md) and [`architecture.md`](architecture.md) into **5 independently testable phases (Phase 0 – Phase 4)**.

Each phase produces working, linted, type-checked, and unit/integration-tested code before moving to the next phase.

---

## Overall Phase Tracking Table

| Phase | Name | Milestone / Req Coverage | Architectural Blocks | Primary Deliverables | Verification Command | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | Project Scaffolding, Config & Exceptions | Foundation | Cross-cutting | `pyproject.toml`, `config/settings.yaml`, `.env.example`, `.gitignore`, `exceptions.py`, `config.py`, `tests/conftest.py`, `tests/fixtures/` | `pytest tests/unit/test_exceptions.py tests/unit/test_config.py` | ✅ Done |
| **Phase 1** | Storage Layer (Embeddings & Vector Store) | **M1** (**T6** storage guard) | Block 4, Block 5 | `storage/embeddings.py`, `storage/vector_store.py`, storage unit & E2E tests | `pytest tests/unit/storage/ tests/integration/test_storage_e2e.py` | ✅ Done |
| **Phase 2** | Ingestion Pipeline (Load, Chunk, Orchestrate) | **M2** (**T1**, **T2**) | Block 2, Block 3, Block 6 | `ingestion/loader.py`, `ingestion/chunker.py`, `ingestion/pipeline.py`, ingestion unit & E2E tests | `pytest tests/unit/ingestion/ tests/integration/test_ingestion_e2e.py` | ✅ Done |
| **Phase 3** | Inference Layer (LLM & Grounded Chat Engine) | **M3** (**T3**, **T4**) | Block 6, Block 7 | `inference/llm.py`, `inference/engine.py`, inference unit & E2E tests | `pytest tests/unit/inference/ tests/integration/test_chat_e2e.py` | ✅ Done |
| **Phase 4** | CLI UX Layer, App Wiring & Docs | Full v1 (**T1–T4, T6**, `/exit`, `/clear`, `/ingest`) | Block 1 | `cli.py`, `main.py`, `README.md`, CLI unit tests & full suite | `pytest && ruff check . && mypy src` | ✅ Done |

> **Status Legend:** `⬜ Not Started` | `🔄 In Progress` | `✅ Done` | `❌ Blocked`

---

## Phase 0: Project Scaffolding, Config & Domain Exceptions

**Goal:** Establish the Python `src/` layout, dependency/tooling configuration, test fixtures, typed domain exception hierarchy, and immutable YAML + `.env` configuration loader.

### Phase 0 Tracking Table

| Task ID | Deliverable / File | Description | Test Coverage | Status |
| :--- | :--- | :--- | :--- | :--- |
| `P0-01` | `pyproject.toml`, `.gitignore`, `.env.example` | Configure `src/` package, dependencies (`langchain`, `langchain-community`, `langchain-chroma`, `langchain-groq`, `langchain-google-genai`, `chromadb`, `fastembed`, `pypdf`, `unstructured`, `pydantic`, `pyyaml`, `python-dotenv`), `ruff`, `mypy`, `pytest`; ignore `.env`, `data/chroma_db/`, `__pycache__/`. | Tooling smoke check | ✅ Done |
| `P0-02` | `config/settings.yaml`, `data/docs/.gitkeep` | Add portable non-secret defaults matching the Configuration Reference in `architecture.md`. | `UC-CFG-01`, `UC-CFG-05` | ✅ Done |
| `P0-03` | `src/chatbot/__init__.py`, `src/chatbot/exceptions.py` | Define `ChatbotError`, `ConfigurationError`, `IngestionError`, `EmptyVectorStoreError`, `LLMInvocationError`. | `UC-EXC-01`, `UC-EXC-02` | ✅ Done |
| `P0-04` | `src/chatbot/config.py` | Implement immutable `AppConfig.load(config_path, env)` with validation, path resolution, and provider API key checks. | `UC-CFG-01` .. `UC-CFG-05` | ✅ Done |
| `P0-05` | `tests/conftest.py`, `tests/fixtures/` | Create shared pytest fixtures (`tmp_path` helpers, fake config) and sample `.md` and `.pdf` fixture files for later phases. | Shared test infra | ✅ Done |
| `P0-06` | `tests/unit/test_exceptions.py`, `tests/unit/test_config.py` | Write isolated unit tests for exceptions and config loading/validation/env overrides. | `UC-EXC-01..02`, `UC-CFG-01..05` | ✅ Done |

### Phase 0 Independent Verification & Exit Criteria

```bash
pytest tests/unit/test_exceptions.py tests/unit/test_config.py -v
ruff check src tests
mypy src
```

- All `UC-EXC-*` and `UC-CFG-*` tests pass without network calls or real API keys.
- `ruff check` and `mypy src` pass with zero errors.

---

## Phase 1: Storage Layer — Embeddings & Vector Store (Milestone M1)

**Goal:** Implement the shared in-process embedding provider and local ChromaDB vector store manager with deterministic SHA-256 deduplication, batched upserts, and empty-store detection (**M1**, **T6**).

**Depends on:** Phase 0 (`AppConfig`, `ConfigurationError`, `EmptyVectorStoreError`).

### Phase 1 Tracking Table

| Task ID | Deliverable / File | Description | Test Coverage | Status |
| :--- | :--- | :--- | :--- | :--- |
| `P1-01` | `src/chatbot/storage/__init__.py` | Export storage package interfaces. | — | ✅ Done |
| `P1-02` | `src/chatbot/storage/embeddings.py` | Implement `EmbeddingProvider` with lazy initialization, singleton reuse, `fastembed` / `sentence_transformers` selection, and injectable backend factory. | `UC-EMB-01` .. `UC-EMB-03` | ✅ Done |
| `P1-03` | `src/chatbot/storage/vector_store.py` | Implement `VectorStoreManager` with `is_empty()`, deterministic SHA-256 chunk IDs, `upsert_documents(chunks, force)`, batched writes, and `similarity_search(query, k)` raising `EmptyVectorStoreError` when empty. | `UC-VSM-01` .. `UC-VSM-06` | ✅ Done |
| `P1-04` | `tests/unit/storage/test_embeddings.py` | Unit tests using fake embedding factories (no model downloads). | `UC-EMB-01` .. `UC-EMB-03` | ✅ Done |
| `P1-05` | `tests/unit/storage/test_vector_store.py` | Unit tests using in-memory/fake Chroma collection or `tmp_path` with fake embeddings. | `UC-VSM-01` .. `UC-VSM-06` | ✅ Done |
| `P1-06` | `tests/integration/test_storage_e2e.py` | Integration test verifying empty ChromaDB persistence in `tmp_path` triggers `EmptyVectorStoreError` (**T6**). | **T6** (storage layer) | ✅ Done |

### Phase 1 Independent Verification & Exit Criteria

```bash
pytest tests/unit/storage/ tests/integration/test_storage_e2e.py -v
ruff check src tests
mypy src
```

- All `UC-EMB-*`, `UC-VSM-*`, and `T6` (storage) tests pass with zero network calls or model weight downloads.
- `ruff check` and `mypy src` pass with zero errors.

---

## Phase 2: Ingestion Pipeline — Loading, Chunking & Orchestration (Milestone M2)

**Goal:** Implement safe PDF/Markdown discovery and loading, Markdown-aware and recursive text splitting, and idempotent ingestion orchestration (**M2**, **T1**, **T2**).

**Depends on:** Phase 0 (`AppConfig`, `IngestionError`, `tests/fixtures/`), Phase 1 (`VectorStoreManager`).

### Phase 2 Tracking Table

| Task ID | Deliverable / File | Description | Test Coverage | Status |
| :--- | :--- | :--- | :--- | :--- |
| `P2-01` | `src/chatbot/ingestion/__init__.py` | Export ingestion package interfaces and `typing.Protocol` boundaries. | — | ✅ Done |
| `P2-02` | `src/chatbot/ingestion/loader.py` | Implement `DocumentLoader` with `discover_files()`, `Path.resolve()` traversal guard, extension allowlist (`.pdf`, `.md`), max file size check, and injectable `PyPDFLoader` / `UnstructuredMarkdownLoader` factories. | `UC-LDR-01` .. `UC-LDR-06` | ✅ Done |
| `P2-03` | `src/chatbot/ingestion/chunker.py` | Implement `TextChunker` using `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`, preserving `source` / `page` metadata and handling empty inputs. | `UC-CHK-01` .. `UC-CHK-04` | ✅ Done |
| `P2-04` | `src/chatbot/ingestion/pipeline.py` | Implement `IngestionPipeline.ingest(force: bool = False) -> int` coordinating loader → chunker → vector store via `Protocol` interfaces. | `UC-ING-01` .. `UC-ING-04` | ✅ Done |
| `P2-05` | `tests/unit/ingestion/test_loader.py` | Unit tests for discovery, path traversal, size limit, and loader error wrapping. | `UC-LDR-01` .. `UC-LDR-06` | ✅ Done |
| `P2-06` | `tests/unit/ingestion/test_chunker.py` | Unit tests for Markdown header splitting, recursive splitting, empty docs, and metadata preservation. | `UC-CHK-01` .. `UC-CHK-04` | ✅ Done |
| `P2-07` | `tests/unit/ingestion/test_pipeline.py` | Unit tests with fake loader, chunker, and vector store. | `UC-ING-01` .. `UC-ING-04` | ✅ Done |
| `P2-08` | `tests/integration/test_ingestion_e2e.py` | End-to-end test ingesting `tests/fixtures/` (`.pdf` + `.md`) into `tmp_path` ChromaDB and verifying re-run deduplication (**T1**, **T2**). | **T1**, **T2** | ✅ Done |

### Phase 2 Independent Verification & Exit Criteria

```bash
pytest tests/unit/ingestion/ tests/integration/test_ingestion_e2e.py -v
ruff check src tests
mypy src
```

- All `UC-LDR-*`, `UC-CHK-*`, `UC-ING-*`, **T1**, and **T2** tests pass.
- Re-running ingestion on identical fixtures produces `0` duplicate chunks unless `force=True`.

---

## Phase 3: Inference Layer — LLM Provider & Grounded Chat Engine (Milestone M3)

**Goal:** Implement the configurable Groq/Gemini LLM factory and the LangChain LCEL RAG `ChatEngine` with strict `"I don't know"` grounding and empty-store protection (**M3**, **T3**, **T4**).

**Depends on:** Phase 0 (`AppConfig`, `ConfigurationError`, `EmptyVectorStoreError`, `LLMInvocationError`), Phase 1 (`VectorStoreManager`), Phase 2 (for E2E fixture ingestion in `test_chat_e2e.py`).

### Phase 3 Tracking Table

| Task ID | Deliverable / File | Description | Test Coverage | Status |
| :--- | :--- | :--- | :--- | :--- |
| `P3-01` | `src/chatbot/inference/__init__.py` | Export inference package interfaces and `typing.Protocol` boundaries. | — | ✅ Done |
| `P3-02` | `src/chatbot/inference/llm.py` | Implement `LLMProvider` supporting `gemini` (`gemini-helium`, etc.) and `groq` (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) with injectable chat model factories and key validation. | `UC-LLM-01` .. `UC-LLM-04` | ✅ Done |
| `P3-03` | `src/chatbot/inference/engine.py` | Implement `ChatEngine` with LCEL retrieval + grounded prompt template (prompt-injection defense + `"I don't know"` fallback), `ask(question)`, `clear_history()`, and `EmptyVectorStoreError` / `LLMInvocationError` handling. | `UC-ENG-01` .. `UC-ENG-06` | ✅ Done |
| `P3-04` | `tests/unit/inference/test_llm.py` | Unit tests for provider selection, config forwarding, and missing API key errors. | `UC-LLM-01` .. `UC-LLM-04` | ✅ Done |
| `P3-05` | `tests/unit/inference/test_engine.py` | Unit tests using `FakeListChatModel` and fake vector store. | `UC-ENG-01` .. `UC-ENG-06` | ✅ Done |
| `P3-06` | `tests/integration/test_chat_e2e.py` | End-to-end RAG test against populated `tmp_path` ChromaDB + deterministic fake/stub LLM verifying grounded answers (**T3**) and `"I don't know"` fallback (**T4**). | **T3**, **T4** | ✅ Done |

### Phase 3 Independent Verification & Exit Criteria

```bash
pytest tests/unit/inference/ tests/integration/test_chat_e2e.py -v
ruff check src tests
mypy src
```

- All `UC-LLM-*`, `UC-ENG-*`, **T3**, and **T4** tests pass with zero live LLM API calls.
- `ruff check` and `mypy src` pass with zero errors.

---

## Phase 4: CLI UX Layer, App Wiring & Documentation

**Goal:** Implement the interactive CLI REPL (`/exit`, `/clear`, `/ingest`), `argparse` entrypoint, full dependency wiring, and `README.md`, then verify the entire v1 system end-to-end.

**Depends on:** Phases 0–3.

### Phase 4 Tracking Table

| Task ID | Deliverable / File | Description | Test Coverage | Status |
| :--- | :--- | :--- | :--- | :--- |
| `P4-01` | `src/chatbot/cli.py` | Implement `ChatbotCLI` with injectable `input_fn` / `output_fn`, `You:` / `Bot:` prompt loop, `/exit`, `/clear`, `/ingest`, and `"No documents ingested yet. Run ingestor first."` handling for `EmptyVectorStoreError`. | `UC-CLI-01` .. `UC-CLI-05`, **T6** | ✅ Done |
| `P4-02` | `src/chatbot/main.py` | Implement `parse_args(argv)` (`--ingest`, `--force`, `--config`), `build_app(config)`, logging setup, and `main()` entrypoint. | `UC-CLI-06` | ✅ Done |
| `P4-03` | `tests/unit/test_cli.py` | Unit tests for REPL commands, empty-store message, Q&A flow, and `parse_args()`. | `UC-CLI-01` .. `UC-CLI-06` | ✅ Done |
| `P4-04` | `tests/integration/test_storage_e2e.py` | Extend E2E storage test to verify `ChatbotCLI` outputs `"No documents ingested yet. Run ingestor first."` when storage is empty (**T6**). | **T6** (full CLI) | ✅ Done |
| `P4-05` | `README.md` | Document installation, `.env` setup, `settings.yaml` options, ingestion/chat CLI commands, and running tests. | — | ✅ Done |

### Phase 4 Independent Verification & Exit Criteria

```bash
pytest -v
ruff check .
ruff format --check .
mypy src
python -m chatbot.main --help
```

- **100% of unit tests (`UC-*`) and integration tests (`T1`, `T2`, `T3`, `T4`, `T6`) pass.**
- `ruff check .`, `ruff format --check .`, and `mypy src` pass cleanly.
- `python -m chatbot.main --help` prints CLI flags cleanly.

---

## How to Run This Plan Phase by Phase

When you are ready to execute a phase, ask to run it by phase number (for example: *"Run Phase 0"* or *"Implement Phase 1"*). Each phase will:

1. Implement only the deliverables listed in that phase's tracking table.
2. Write and run the phase's unit and integration tests plus `ruff` and `mypy`.
3. Update the tracking tables in this file (`plan.md`) upon completion before moving to the next phase.
