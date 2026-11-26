# Development index

Run from the repository root in PowerShell. Use the locked Python 3.12 environment and the existing development Gemini and Qdrant Cloud entries in the local `.env`.

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rag.indexing --dry-run
.\.venv\Scripts\python.exe -m rag.indexing --publish
.\.venv\Scripts\python.exe -m rag.indexing --publish
```

Dry run is also the default. It verifies the selected ingestion run and development smoke evidence locally, and prints the byte digest, index fingerprint, expected count and collection name. Use a managed development cluster endpoint with Qdrant Cloud inference enabled and a key with development collection and alias permissions. Live mode enforces `APP_ENV=dev` and keeps writes under `dev_docs` and its versioned collection names.

## Index contract

The exact Phase 2 `chunks.jsonl` bytes and the effective indexing contract determine the collection name. Each chunk maps to a UUIDv5 and retains its original ID, PDF provenance, headings and text in its payload. The indexer sends batches of at most 16 rendered chunks to Gemini. It pairs the ordered response with the original inputs after checking the count and L2-normalizes each valid 768-dimensional vector. It uses `RETRIEVAL_DOCUMENT` for indexing and `RETRIEVAL_QUERY` for the dense smoke query. [Gemini embedding documentation](https://ai.google.dev/gemini-api/docs/embeddings)

The default vector fields are `dense` (768-dimensional cosine) and `bm25` (sparse with IDF). Qdrant Cloud receives the chunk or query text as a `Document` with model `qdrant/bm25`. Confirm that the cluster supports collection metadata and insert-only upserts. [Qdrant Cloud inference](https://qdrant.tech/documentation/embeddings/qdrant-cloud-inference/) · [Qdrant point updates](https://qdrant.tech/documentation/concepts/points/#update-mode) · [Qdrant collection metadata](https://qdrant.tech/documentation/manage-data/collections/#collection-metadata)

The dense check paraphrases development case `cookr-010` about choosing subscription meals and delivery days. The independent BM25 check uses `Ambattur-01 Ambattur-02` from `cookr-006`. Each requires an evidence-bearing chunk in its own top five and records rank, physical page, and heading.

## Publication and recovery

Use one publisher for the development cluster across all workstations and jobs. The CLI locks its workspace and rechecks the alias before publication. Qdrant applies the switch atomically and its alias API provides no compare-and-swap against an expected previous target. Coordinate dashboard changes with the same publisher. If an interrupted process leaves `data/processed/cookr/indexing/publisher.lock`, confirm the recorded process has exited before removing the lock. [Qdrant alias operations](https://api.qdrant.tech/api-reference/aliases/update-aliases)

If a build is interrupted or Gemini throttles a batch, rerun after the quota window. The indexer verifies the staged schema, ownership, UUIDs, vectors and payloads, and inserts only missing points. It verifies the full candidate and executes both smoke searches before moving the alias. On an unchanged active run, it verifies the full live inventory and checks the stored smoke receipt. The report labels those ranks as prior verified results, and embedding and upsert counts should be zero.

If `dev_docs` is a physical collection, agree on a migration and cutover with its readers before reserving that name for an alias. The indexer preserves physical collections. Each invocation that can write a local report puts it in the ignored `data/processed/cookr/indexing/` directory. Read the initial and final alias targets, verified point count, embedding attempt counters and smoke status there. Provider errors identify the operation and, for document batches, the batch number.

For rollback, verify that the current alias still points to the release being rolled back and that the recorded previous target exists and is ready. With the publisher idle, send the following in the development Qdrant console, replacing `<verified-previous-collection>` with the previous target:

```http
POST /collections/aliases
{
  "actions": [
    {"delete_alias": {"alias_name": "dev_docs"}},
    {"create_alias": {"alias_name": "dev_docs", "collection_name": "<verified-previous-collection>"}}
  ]
}
```

Verify the result with `GET /aliases`. First publication from an absent alias has no previous target. Collection deletion is a separate operation.
