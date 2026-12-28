# LangChain Chatbot Product Guide

## Overview

The LangChain Chatbot CLI is a document-grounded question answering assistant.
It supports ingesting PDF and Markdown files into a local ChromaDB vector store.

## Commands

### Interactive Commands

- `/exit`: Quit the CLI session.
- `/clear`: Clear the current conversation history.
- `/ingest`: Run the document ingestion pipeline on the configured input directory.

## Grounding Policy

When a question cannot be answered from the ingested documents, the assistant must respond with "I don't know".
