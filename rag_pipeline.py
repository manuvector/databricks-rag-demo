# Databricks notebook source
# MAGIC %md
# MAGIC # Azure + Databricks RAG Pipeline
# MAGIC
# MAGIC A hands-on retrieval-augmented generation pipeline that runs on **Databricks
# MAGIC Free Edition (serverless)** plus **Azure Blob Storage**.
# MAGIC
# MAGIC Pipeline stages:
# MAGIC 1. Read a small document corpus from Azure Blob Storage
# MAGIC 2. Chunk the documents with PySpark (split with overlap)
# MAGIC 3. Compute embeddings with a sentence-transformers model
# MAGIC 4. Write chunks and vectors to a Delta table
# MAGIC 5. Vector similarity search (cosine top-k, Free-Edition-safe fallback)
# MAGIC 6. Answer a question with an LLM, grounded and cited
# MAGIC
# MAGIC This is a portfolio exercise on a small corpus, not a production system. The
# MAGIC architecture and code are real and runnable. There are no benchmark numbers here.
# MAGIC
# MAGIC ## Free Edition notes
# MAGIC - Runs on serverless notebook compute. `%pip install` works per-notebook.
# MAGIC - We avoid paid-only features. Vector Search is replaced by an in-notebook
# MAGIC   cosine-similarity fallback that works on any tier. A comment shows where the
# MAGIC   managed Databricks Vector Search index would slot in if you are on a paid tier.
# MAGIC - Azure Blob is read with the `azure-storage-blob` Python SDK, which works
# MAGIC   regardless of serverless Spark filesystem restrictions. An `abfss://`
# MAGIC   Spark-native alternative is shown in comments.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Install dependencies
# MAGIC On serverless these install into the notebook session. Restart of the Python
# MAGIC process happens automatically after the pip install cell.

# COMMAND ----------

# MAGIC %pip install -q azure-storage-blob==12.* sentence-transformers==3.* openai==1.* numpy
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration
# MAGIC
# MAGIC Secrets are read from environment / Databricks secret scopes, never hardcoded.
# MAGIC This mirrors an Azure Key Vault pattern: the notebook only ever sees a reference,
# MAGIC not the literal secret in source control.
# MAGIC
# MAGIC Set these before running. Two supported ways:
# MAGIC
# MAGIC **A) Databricks secret scope (recommended)**
# MAGIC ```
# MAGIC databricks secrets create-scope rag-demo
# MAGIC databricks secrets put-secret rag-demo azure-blob-conn-string
# MAGIC databricks secrets put-secret rag-demo openai-api-key
# MAGIC ```
# MAGIC
# MAGIC **B) Environment variables** (fine for a quick local/Free-Edition run):
# MAGIC `AZURE_STORAGE_CONNECTION_STRING`, `OPENAI_API_KEY`.

# COMMAND ----------

import os

# --- Azure Blob Storage ---
# Container holding the .txt / .pdf corpus.
BLOB_CONTAINER = "rag-corpus"
# Optional prefix ("folder") inside the container. Empty means container root.
BLOB_PREFIX = ""

# --- Delta output ---
# On Free Edition the default Unity Catalog catalog is usually "workspace".
CATALOG = "workspace"
SCHEMA = "default"
CHUNK_TABLE = f"{CATALOG}.{SCHEMA}.rag_chunks"

# --- Chunking ---
CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # characters shared between neighbouring chunks

# --- Embeddings ---
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, CPU-friendly
EMBED_DIM = 384

# --- Retrieval / generation ---
TOP_K = 4
OPENAI_MODEL = "gpt-4o-mini"


def get_secret(env_name, scope="rag-demo", key=None):
    """Read a secret from env first, then fall back to a Databricks secret scope.

    Keeping secrets out of the notebook body is the whole point of this helper.
    """
    val = os.environ.get(env_name)
    if val:
        return val
    try:
        return dbutils.secrets.get(scope=scope, key=key or env_name)
    except Exception:
        return None


AZURE_CONN_STRING = get_secret("AZURE_STORAGE_CONNECTION_STRING", key="azure-blob-conn-string")
OPENAI_API_KEY = get_secret("OPENAI_API_KEY", key="openai-api-key")

print("Azure connection string present:", AZURE_CONN_STRING is not None)
print("OpenAI API key present:", OPENAI_API_KEY is not None)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read the corpus from Azure Blob Storage
# MAGIC
# MAGIC Primary path uses the `azure-storage-blob` SDK, which is robust across tiers.
# MAGIC For .txt we decode directly. For .pdf we extract text with `pypdf` if present.
# MAGIC
# MAGIC Spark-native alternative (paid or configured workspaces), for reference:
# MAGIC ```python
# MAGIC spark.conf.set(
# MAGIC     "fs.azure.account.key.<account>.dfs.core.windows.net", "<key>")
# MAGIC raw = (spark.read.text("abfss://rag-corpus@<account>.dfs.core.windows.net/")
# MAGIC             .withColumn("path", input_file_name()))
# MAGIC ```

# COMMAND ----------

from azure.storage.blob import ContainerClient


def read_pdf_bytes(data: bytes) -> str:
    try:
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        print("PDF extraction skipped (install pypdf to enable):", e)
        return ""


def load_corpus_from_blob(conn_string, container, prefix=""):
    """Return a list of (doc_id, text) tuples pulled from Azure Blob Storage."""
    cc = ContainerClient.from_connection_string(conn_string, container_name=container)
    docs = []
    for blob in cc.list_blobs(name_starts_with=prefix or None):
        name = blob.name
        lower = name.lower()
        if not (lower.endswith(".txt") or lower.endswith(".md") or lower.endswith(".pdf")):
            continue
        data = cc.download_blob(name).readall()
        if lower.endswith(".pdf"):
            text = read_pdf_bytes(data)
        else:
            text = data.decode("utf-8", errors="replace")
        if text.strip():
            docs.append((name, text))
    return docs


if AZURE_CONN_STRING:
    corpus = load_corpus_from_blob(AZURE_CONN_STRING, BLOB_CONTAINER, BLOB_PREFIX)
else:
    # Fallback so the notebook is runnable before Azure is wired up: read the
    # sample corpus bundled with the repo (upload the sample_corpus folder to
    # the workspace, or to /Volumes, and point this path at it).
    print("No Azure connection string set. Falling back to bundled sample corpus.")
    import glob
    sample_dir = "./sample_corpus"  # adjust to where you uploaded the samples
    corpus = []
    for p in sorted(glob.glob(os.path.join(sample_dir, "*.txt"))):
        with open(p, "r", encoding="utf-8") as f:
            corpus.append((os.path.basename(p), f.read()))

print(f"Loaded {len(corpus)} documents")
for doc_id, text in corpus:
    print(f"  {doc_id}: {len(text)} chars")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Chunk the documents with PySpark
# MAGIC
# MAGIC Chunking runs as a Spark job via a UDF that returns an array of
# MAGIC overlapping windows. This is the same code path whether the corpus is
# MAGIC five files or five million.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType

docs_df = spark.createDataFrame(corpus, schema=["doc_id", "text"])


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text:
        return []
    text = " ".join(text.split())  # normalise whitespace
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start:start + size]
        if piece.strip():
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


chunk_udf = F.udf(chunk_text, ArrayType(StringType()))

chunks_df = (
    docs_df
    .withColumn("chunk", F.explode(chunk_udf(F.col("text"))))
    .withColumn("chunk_id", F.monotonically_increasing_id())
    .select("chunk_id", "doc_id", "chunk")
)

n_chunks = chunks_df.count()
print(f"Produced {n_chunks} chunks")
chunks_df.show(5, truncate=80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Compute embeddings
# MAGIC
# MAGIC A pandas UDF runs the sentence-transformers model on each partition. The
# MAGIC model is loaded once per worker and cached in a module global to avoid
# MAGIC reloading it for every batch.

# COMMAND ----------

import pandas as pd
from pyspark.sql.types import ArrayType, FloatType
from pyspark.sql.functions import pandas_udf

_MODEL = {}


def _get_model():
    if "m" not in _MODEL:
        from sentence_transformers import SentenceTransformer
        _MODEL["m"] = SentenceTransformer(EMBED_MODEL)
    return _MODEL["m"]


@pandas_udf(ArrayType(FloatType()))
def embed_udf(texts: pd.Series) -> pd.Series:
    model = _get_model()
    vectors = model.encode(
        texts.tolist(), normalize_embeddings=True, show_progress_bar=False
    )
    return pd.Series([v.tolist() for v in vectors])


embedded_df = chunks_df.withColumn("embedding", embed_udf(F.col("chunk")))
embedded_df.select("chunk_id", "doc_id", "embedding").show(3, truncate=60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write chunks and vectors to a Delta table
# MAGIC
# MAGIC Delta gives versioned, queryable, re-runnable state. Re-running the
# MAGIC notebook overwrites the table so the index always matches the corpus.

# COMMAND ----------

(
    embedded_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(CHUNK_TABLE)
)

print(f"Wrote {embedded_df.count()} rows to {CHUNK_TABLE}")
spark.table(CHUNK_TABLE).select("chunk_id", "doc_id").show(5, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Vector similarity search (Free-Edition-safe fallback)
# MAGIC
# MAGIC For a small corpus we load the vectors to the driver and rank them with a
# MAGIC numpy cosine similarity. Embeddings are already L2-normalised, so cosine
# MAGIC similarity is just a dot product.
# MAGIC
# MAGIC **Paid-tier upgrade path:** replace this cell with a Databricks Vector
# MAGIC Search Delta Sync index on `CHUNK_TABLE` and call
# MAGIC `index.similarity_search(query_vector=..., num_results=TOP_K)`. The rest of
# MAGIC the notebook is unchanged. The fallback below keeps the demo running with
# MAGIC zero paid features.

# COMMAND ----------

import numpy as np

# Load the index into driver memory once. Fine for a small corpus. For large
# corpora, switch to managed Vector Search rather than collecting to the driver.
_index = spark.table(CHUNK_TABLE).select("chunk_id", "doc_id", "chunk", "embedding").collect()
_ids = [r["chunk_id"] for r in _index]
_docs = [r["doc_id"] for r in _index]
_texts = [r["chunk"] for r in _index]
_matrix = np.array([r["embedding"] for r in _index], dtype=np.float32)
print("Index shape:", _matrix.shape)


def embed_query(text):
    model = _get_model()
    return model.encode([text], normalize_embeddings=True)[0].astype(np.float32)


def search(query, k=TOP_K):
    q = embed_query(query)
    scores = _matrix @ q  # cosine similarity, vectors are normalised
    order = np.argsort(-scores)[:k]
    return [
        {
            "rank": i + 1,
            "score": float(scores[j]),
            "doc_id": _docs[j],
            "chunk": _texts[j],
        }
        for i, j in enumerate(order)
    ]


# Quick smoke test.
for hit in search("Wie viele Tage Homeoffice sind erlaubt?"):
    print(f"[{hit['rank']}] {hit['score']:.3f}  {hit['doc_id']}")
    print("    ", hit["chunk"][:120], "...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Grounded answer with citations
# MAGIC
# MAGIC Retrieved chunks are numbered and passed to the LLM as the only allowed
# MAGIC source of truth. The prompt forces the model to answer from context and to
# MAGIC cite the numbered sources inline, or to say it does not know.

# COMMAND ----------

from openai import OpenAI

_openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

SYSTEM_PROMPT = (
    "You are a precise assistant that answers strictly from the provided context. "
    "Cite the sources you use with inline markers like [1], [2] that refer to the "
    "numbered context passages. If the answer is not in the context, say you do not "
    "have that information. Do not invent facts. Answer in the language of the question."
)


def build_context(hits):
    blocks = []
    for h in hits:
        blocks.append(f"[{h['rank']}] (source: {h['doc_id']})\n{h['chunk']}")
    return "\n\n".join(blocks)


def answer(query, k=TOP_K):
    hits = search(query, k=k)
    context = build_context(hits)
    if _openai_client is None:
        # No key set: return the retrieval result so the pipeline is still
        # demonstrable end to end without a generation call.
        return {
            "answer": "(OPENAI_API_KEY not set. Showing retrieved context only.)",
            "sources": hits,
        }
    resp = _openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
    )
    return {"answer": resp.choices[0].message.content, "sources": hits}


def show_answer(query):
    result = answer(query)
    print("Q:", query)
    print("\nA:", result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  [{s['rank']}] {s['doc_id']}  (score {s['score']:.3f})")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Ask questions

# COMMAND ----------

show_answer("Wie viele Tage pro Woche darf ich im Homeoffice arbeiten?")

# COMMAND ----------

show_answer("Bis wann kann ich nicht genommenen Urlaub ins Folgejahr uebertragen?")

# COMMAND ----------

show_answer("Welche Anforderungen gelten fuer Passwoerter?")

# COMMAND ----------

show_answer("Wie hoch ist die Kilometerpauschale fuer Dienstfahrten mit dem eigenen Auto?")
