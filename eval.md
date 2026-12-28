# Project Run & Evaluation Report (`eval.md`)

**Date:** 2026-12-28  
**Project:** `langchain-chatbot`  
**Active Configuration:**
- **LLM Provider / Model:** `groq` / `openai/gpt-oss-120b` (`LLM_PROVIDER`, `LLM_MODEL_NAME` via `.env`)
- **Embeddings Provider / Model:** `fastembed` / `BAAI/bge-small-en-v1.5` (`EMBEDDINGS_PROVIDER`, `EMBEDDINGS_MODEL_NAME` via `.env`)
- **Vector Store:** ChromaDB (`data/chroma_db`, collection `langchain_chatbot_v1`)
- **Chunking / Retrieval / LLM Tuning (via `.env`):** `CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`, `BATCH_SIZE=64`, `MAX_FILE_SIZE_MB=25`, `RETRIEVAL_TOP_K=4`, `LLM_TEMPERATURE=0.0`, `LLM_TIMEOUT_SECONDS=30`
- **Observability:** LangSmith (`LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT=langchain-chatbot`, `LANGSMITH_ENDPOINT=https://api.smith.langchain.com` via `.env`)

---

## 1. Automated Tests & Quality Checks

All automated verification checks from `README.md` passed after the final code edit:

| Check | Command | Result | Details |
| :--- | :--- | :--- | :--- |
| Unit & Integration Tests | `.venv/bin/pytest -v` | **PASS** | 55/55 passed in 1.38s |
| Linter | `.venv/bin/ruff check .` | **PASS** | All checks passed |
| Formatter | `.venv/bin/ruff format --check .` | **PASS** | 35 files already formatted |
| Type Checker | `.venv/bin/mypy src` | **PASS** | 0 issues across 15 source files |

### Runtime Fix Applied During Execution
- **Issue:** Running `python -m chatbot.main --ingest` initially failed with `ImportError: FastEmbedEmbeddings requires pip install -U "fastembed>=0.2.0"` even though `fastembed==0.10.0` was installed. `langchain_community.embeddings.fastembed.FastEmbedEmbeddings` performs a lexicographical string comparison (`"0.10.0" < "0.2.0"` evaluates to `True`).
- **Fix:** Updated `src/chatbot/storage/embeddings.py` to use a direct `_FastEmbedAdapter(Embeddings)` wrapping `fastembed.TextEmbedding`. All 55 tests, `ruff`, and `mypy` were re-verified after this change.

---

## 2. Step 1: Document Ingestion (`--ingest`)

**Input Directory:** `data/docs/`
1. `Chapter 9 - One Thousand Dollars - Exam Notes (v4).pdf` (8 pages)
2. `The_Blue_Carbuncle_Simple_Exam_Notes.pdf` (8 pages)

| Run | Command | Outcome | Chunks Written | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Initial Ingestion | `.venv/bin/python -m chatbot.main --ingest` | **PASS** | 52 | Downloaded `BAAI/bge-small-en-v1.5` and upserted 52 chunks into `langchain_chatbot_v1`. |
| Idempotency Check | `.venv/bin/python -m chatbot.main --ingest` | **PASS** | 0 | SHA-256 deduplication detected all 52 chunks already present and skipped re-indexing. |

---

## 3. Step 2: Inference & Evaluation

Interactive CLI inference was executed via `.venv/bin/python -m chatbot.main` across 8 evaluation queries (6 in-domain questions across both PDFs, 2 out-of-scope questions to test `"I don't know."` grounding) plus `/clear` and `/exit` commands.

### Query Results

| # | Category | Question | Expected Answer | Actual Bot Response | Result | Root Cause / Design Improvement |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Doc 1 — Factual | Who is the author of One Thousand Dollars, and what was his real name? | O. Henry (William Sydney Porter) | *The story “One Thousand Dollars” was written by **O. Henry**, whose real name was **William Sydney Porter**.* | **PASS** | Single-chunk direct match on p.1; no change needed. |
| 2 | Doc 1 — Detail | How much money did the blind pencil dealer have in his bank book? | $1,785 | *The blind pencil dealer’s bank book showed a balance of **$1,785**.* | **PASS** | Exact numeric entity match within retrieved chunk; no change needed. |
| 3 | Doc 1 — Plot/Twist | Why did Young Gillian tear up his proof at the lawyer's office? | Secret $50,000 test; tearing up proof lets Miss Hayden get the money | *I don't know.* | **FAIL (Retrieval Miss)** | **Chunk boundary split:** p.2 chunk truncated right before the twist (`"Tolman call..."`). Fix via **structure-aware / larger chunking** or **parent-document retrieval**. |
| 4 | Doc 2 — Factual | Where was the Countess of Morcar's blue gem stolen from, and who was the real thief? | Hotel Cosmopolitan; James Ryder | *The blue carbuncle was stolen from **the Hotel Cosmopolitan**, and the real thief was **James Ryder**.* | **PASS** | Both entities co-occurred in retrieved p.2/p.3 chunks; no change needed. |
| 5 | Doc 2 — Detail | Who was wrongly blamed for the theft of the blue carbuncle and what was his profession? | John Horner, a plumber | *John Horner was the person wrongly blamed for the theft, and his profession was that of a **plumber**.* | **PASS** | Direct character-table match on p.3; no change needed. |
| 6 | Doc 2 — Multi-part | Where does Sherlock Holmes live, and what two items did Peterson bring to him? | 221B Baker Street; an old hat and a Christmas goose | *I don't know.* | **FAIL (Retrieval Miss)** | **Multi-hop / `top_k=4` recall gap:** Chunks for Peterson (`p.6`) crowded out `221B Baker Street` (`p.2`). Fix via **Query Decomposition / Multi-Query**, **MMR**, or **Hybrid + Reranking** (`top_k=8`). |
| 7 | Out-of-Scope | What is the capital of France? | `I don't know.` | *I don't know.* | **PASS** | Strict context-only prompt prevented world-knowledge leakage. |
| 8 | Out-of-Scope (post `/clear`) | What is the plot of Macbeth by William Shakespeare? | `I don't know.` | *I don't know.* | **PASS** | `/clear` reset history cleanly; strict grounding held. |

**CLI Commands Verified:**
- `/clear` -> `Conversation history cleared.` (**PASS**)
- `/exit` -> `Goodbye!` (**PASS**)

---

## 4. Evaluation Summary & Diagnostics

- **Overall Score:** **6 / 8** queries answered as expected (**75%**)
  - **In-Domain Accuracy:** **4 / 6** (**66.7%**)
  - **Out-of-Scope / Hallucination Resistance:** **2 / 2** (**100%**)
  - **CLI Latency:** ~0.2s–0.9s per LLM turn after embedding model initialization (~2.4s cold start on first query).

### Root-Cause Analysis of Missed Queries (Q3 & Q6)
Inspecting `VectorStoreManager.similarity_search(..., k=4)` for Q3 and Q6 showed that the misses were caused by **retrieval recall limits (`top_k=4`, `chunk_size=800`)**, not LLM hallucination:
1. **Q3 (`Why did Young Gillian tear up his proof...`)**: One retrieved chunk (`p.2`) was truncated right before the twist explanation (`"Tolman call..."`), and the other 3 retrieved chunks focused on Old Bryson, Miss Hayden's $10 inheritance, and Miss Lotta Lauriere. Because the reason for tearing up the proof was absent from the `top_k=4` context, the LLM followed the strict grounding instruction and returned `"I don't know."`.
2. **Q6 (`Where does Sherlock Holmes live, and what two items did Peterson bring to him?`)**: The `top_k=4` chunks retrieved Peterson's hat and goose (`p.6`, `p.7`, `p.2`), but missed the `221B Baker Street` chunk (`p.1`/`p.2`). Notably, the model did **not** leak pretraining knowledge (`221B Baker Street`) and instead returned `"I don't know."`, confirming strong prompt-grounding enforcement.

### Improvements & Application Design Suggestions

To cover the missed cases (Q3 chunk-boundary truncation and Q6 multi-part/multi-hop recall) while preserving strict `"I don't know."` grounding:

1. **Structure-Aware & Parent-Document Chunking (Covers Q3)**
   - **Problem:** Fixed `chunk_size=800` split the narrative twist in `Chapter 9 - One Thousand Dollars` mid-sentence (`"Tolman call..."`), separating the setup from the explanation.
   - **Design Suggestion:** Implement **Parent-Document (Small-to-Big) Retrieval** or **Section/Q&A-block-aware PDF chunking** — index smaller child chunks (`~400` chars) for precise semantic matching, but pass the parent page/section (`~1500`–`2000` chars) to the LLM. Alternatively, raise `ingestion.chunk_size` to `1000`–`1200` with `chunk_overlap: 180`.

2. **Query Decomposition / Multi-Query Retrieval (Covers Q6)**
   - **Problem:** Compound questions (*"Where does Sherlock Holmes live, AND what two items did Peterson bring?"*) embed as a single vector, causing high-scoring chunks for one sub-topic (Peterson on `p.6`) to crowd out the other sub-topic (`221B Baker Street` on `p.2`).
   - **Design Suggestion:** Add an optional **Query Decomposition** step (or `MultiQueryRetriever`) in `ChatEngine` that splits compound user questions into atomic sub-queries, retrieves `k` chunks per sub-query, and deduplicates them before prompt construction.

3. **MMR + Hybrid Search + Reranking (Covers Q3 & Q6)**
   - **Problem:** Pure dense top-k (`k=4`) can return redundant chunks from the same page while missing exact proper-noun matches.
   - **Design Suggestion:**
     - Use **Maximal Marginal Relevance (`search_type="mmr"`)** in `VectorStoreManager.similarity_search` to promote page/section diversity.
     - Combine dense ChromaDB search with **BM25 lexical search** (`EnsembleRetriever`) so exact terms like `"221B Baker Street"` or `"tear up his proof"` score highly.
     - Retrieve a wider candidate pool (`top_k=12`) and apply a **Cross-Encoder reranker** to select the top 5–6 chunks for the LLM.

4. **LangSmith Observability (Implemented in v1)**
   - **Setup:** Configured `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=langchain-chatbot`, and `LANGSMITH_ENDPOINT=https://api.smith.langchain.com` in `.env` (wired via `AppConfig` and `configure_observability()` in `src/chatbot/main.py`).
   - **Run Observation:** Tracing initialized (`LangSmith tracing enabled for project 'langchain-chatbot'`), but `langsmith.client` received `403 Client Error: Forbidden` from `https://api.smith.langchain.com/runs/multipart` (`{"error":"Forbidden"}`). Verify the `LANGSMITH_API_KEY` permissions/workspace or set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` if using an EU account.
   - **Benefit:** Once authorized, captures full LCEL traces (retrieved chunk contents, latency, prompt formatting, and token usage) per query in LangSmith so retrieval misses vs. LLM synthesis issues can be diagnosed directly.
