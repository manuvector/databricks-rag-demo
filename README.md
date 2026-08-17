# Azure + Databricks RAG Pipeline

A hands-on retrieval-augmented generation (RAG) pipeline built on **Databricks
Free Edition (serverless)** and **Azure Blob Storage**. It reads a document
corpus from blob storage, chunks and embeds it with PySpark, stores chunks and
vectors in a Delta table, retrieves the most relevant passages by vector
similarity, and has an LLM answer questions using only those passages, with
inline citations.

This is a portfolio project on a small corpus. The architecture and code are
real and runnable. There are no benchmark numbers or production-scale claims
here, by design.

Live write-up: https://manuvector.net/databricks-demo

## Architecture

```
Azure Blob Storage          Databricks (Free Edition, serverless)            LLM
+-----------------+     +------------------------------------------+   +-------------+
|  .txt / .pdf    | --> |  PySpark chunking  -->  Embeddings        |   |  grounded   |
|  document corpus|     |  (split + overlap)      (MiniLM)          |   |  answer +   |
+-----------------+     |        |                    |             |   |  citations  |
                        |        v                    v             |   +-------------+
                        |   Delta table  <--  chunks + vectors      |         ^
                        |        |                                  |         |
                        |        v                                  |         |
                        |   Vector search (cosine top-k) -----------+---------+
                        +------------------------------------------+
```

Query path: a question is embedded, matched against the Delta table by cosine
similarity (top-k), and the retrieved chunks are passed to the LLM, which
answers using only those chunks and cites them.

## Stack

| Layer        | Choice                              |
|--------------|-------------------------------------|
| Storage      | Azure Blob Storage                  |
| Compute      | Databricks Free Edition (serverless)|
| Processing   | PySpark                             |
| Table        | Delta Lake                          |
| Embeddings   | sentence-transformers (all-MiniLM-L6-v2, 384-dim) |
| Retrieval    | Cosine top-k (Free-Edition-safe fallback) |
| Generation   | OpenAI API (gpt-4o-mini)            |
| Secrets      | Env vars / Databricks secret scope (Key Vault style) |

## What this demonstrates

- **Cloud ingestion** from Azure Blob Storage, with the connection secret read
  from an environment variable or a Databricks secret scope, never hardcoded in
  source. This mirrors an Azure Key Vault pattern.
- **Distributed preprocessing**: chunking with overlap runs as a PySpark job, so
  the same code handles 5 files or 5 million.
- **Delta Lake storage** for chunks and their embedding vectors: versioned,
  queryable, re-runnable state.
- **Vector retrieval** implemented as cosine top-k so it runs on Free Edition
  with no paid vector service, plus a documented upgrade path to managed
  Databricks Vector Search.
- **Grounded, cited generation**: the LLM is constrained to answer only from the
  retrieved context and to attach inline `[n]` citations, or to say it does not
  know.

## Repository layout

```
rag_pipeline.py        Databricks notebook (source format). The whole pipeline.
sample_corpus/         Five short synthetic German policy documents to run on.
requirements.txt       Python deps (Spark/Delta come from the Databricks runtime).
README.md              This file.
```

`rag_pipeline.py` is a Databricks notebook exported in source format (the
`# COMMAND ----------` separators are cell boundaries). Import it directly into a
Databricks workspace.

## Sample corpus

Five short, synthetic German-language company policy documents (home office,
vacation, travel expenses, IT security, onboarding). They are invented for this
demo and describe no real company. German is used because the target audience is
the German-speaking market, but the pipeline is language-agnostic.

## Setup on Databricks Free Edition

1. **Sign up** for Databricks Free Edition and open a workspace.
2. **Import the notebook**: Workspace -> Import -> pick `rag_pipeline.py`
   (source format). It appears as a notebook with cells.
3. **Upload the sample corpus** (optional, for a run before Azure is wired up):
   upload the `sample_corpus/` folder into the workspace next to the notebook, or
   into a Volume, and make sure the `sample_dir` path in the notebook points at
   it. If an Azure connection string is set, the notebook reads from blob storage
   instead and ignores the local samples.
4. **Set secrets.** Two options:
   - Environment variables `AZURE_STORAGE_CONNECTION_STRING` and
     `OPENAI_API_KEY`, or
   - a Databricks secret scope named `rag-demo` with keys
     `azure-blob-conn-string` and `openai-api-key`:
     ```
     databricks secrets create-scope rag-demo
     databricks secrets put-secret rag-demo azure-blob-conn-string
     databricks secrets put-secret rag-demo openai-api-key
     ```
5. **Run all cells.** The first cell installs dependencies and restarts Python.
   The rest ingest, chunk, embed, write the Delta table, retrieve, and answer the
   sample questions.

## Pointing it at your own Azure blob container

1. Create a storage account and a container (for example `rag-corpus`).
2. Upload your `.txt`, `.md`, or `.pdf` documents into the container (optionally
   under a prefix / folder).
3. Put the storage account **connection string** in
   `AZURE_STORAGE_CONNECTION_STRING` (or the `rag-demo` secret scope).
4. In the notebook config cell, set `BLOB_CONTAINER` and, if used, `BLOB_PREFIX`.
5. Run all cells. The notebook downloads the blobs with the
   `azure-storage-blob` SDK, so it works even where serverless restricts the
   Spark filesystem. A Spark-native `abfss://` alternative is shown in comments
   for workspaces configured for it.

## Free Edition constraints and choices

- **Serverless compute**: dependencies install per-notebook via `%pip`, followed
  by `dbutils.library.restartPython()`.
- **No paid vector service**: retrieval is a numpy cosine top-k over vectors
  collected to the driver, which is fine for a small corpus. For large corpora,
  swap in managed Databricks Vector Search (a Delta Sync index on the chunk
  table). The swap point is marked in the notebook.
- **Embedding model**: `all-MiniLM-L6-v2` runs on CPU and is small, so it does
  not need a GPU tier.
- **Unity Catalog**: the Delta table defaults to `workspace.default.rag_chunks`.
  Adjust `CATALOG` / `SCHEMA` in the config cell if your workspace differs.

## What you need

- A Databricks Free Edition account.
- An Azure Storage account + container (or just run on the bundled sample corpus
  first).
- An OpenAI API key in `OPENAI_API_KEY`.
