# PS: Create Chatbot using LangChain

## Goal / Intention

1. Learn and apply **LangChain** capabilities to build a document-grounded Q&A assistant.
2. Build a working **chatbot as a CLI app** that answers user questions from ingested documents.

## v1: Scope

1. **Test Cases** — automated verification for document ingestion and chat responses.
2. **Ingestor** — read PDF and Markdown files and persist their content to storage.
3. **Chat App** — interactive CLI that answers questions using stored document content.

> Out of scope for v1: web UI, authentication, external databases (file-based storage only), deployment.

## Overview

### Components

| Component | Input | Purpose | Output |
|---|---|---|---|
| **Ingestor** | PDF, MD files | Extract and index document content | Persisted document data in Storage |
| **Chat** | User text question | Find relevant document content and generate an answer | Grounded text answer |
| **Storage** | Processed documents | Persist and serve document lookups | Relevant content for Chat |

### High-Level Flow

```text
+------------+      +------------+
|  PDF / MD  | ---> |  Ingestor  | ---+
+------------+      +------------+    |
                                      v
                               +-------------+
                               |   Storage   |
                               +-------------+
                                      ^
+------------+      +------------+    |
| Text Query | ---> |  Chat App  | <--+  (Read / Write)
+------------+      +------------+
```

## Functional Requirements

### 1. Ingestor

1. Read PDF and Markdown files from the input folder.
2. Extract and prepare document content for search.
3. Persist the processed content to storage without duplicating existing data on re-runs.

### 2. Chat App

1. Load persisted document data from storage.
2. Answer user questions strictly using the ingested document content.
3. Respond with `"I don't know"` when the answer is not present in the ingested documents.
4. Provide an interactive CLI loop:

```text
You: <question>
Bot: <answer>
Commands: /exit, /clear, /ingest
```

### 3. Test Scenarios

| ID | Scenario | Expected Outcome |
|---|---|---|
| T1 | Ingest sample PDF and MD files | Storage is populated with ingested document data |
| T2 | Re-run ingestion on the same files | No duplicate entries are created (unless force re-ingest is requested) |
| T3 | Ask a question covered by the documents | Answer accurately reflects facts from the documents |
| T4 | Ask an unrelated question | App responds `"I don't know"` without fabricating an answer |
| T6 | Start chat with empty storage | App shows a clear message: `"No documents ingested yet. Run ingestor first."` |

## Milestones

1. **M1:** Storage ready (covers T6)
2. **M2:** Ingestor end-to-end (covers T1, T2)
3. **M3:** Chat Q&A end-to-end (covers T3, T4)
