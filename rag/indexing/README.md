# Development index

Build and publish a versioned Qdrant Cloud index from the pinned Cookr corpus. The indexer validates the active ingestion run, stages the candidate collection, and switches the `dev_docs` alias only after the candidate passes verification.

## Prerequisites

Run the commands from the repository root in PowerShell with the locked Python 3.12 environment. Prepare the source chunks first by following the [offline PDF ingestion guide](../ingestion/README.md).

Live publication requires development Gemini and Qdrant Cloud credentials in a local `.env`, a cluster that supports BM25 cloud inference, collection metadata, and insert-only point updates, and a Qdrant key authorized to manage the development collections and alias. The CLI requires `APP_ENV=dev` for publication and limits writes to `dev_docs` and its versioned collections. [Qdrant Cloud inference](https://qdrant.tech/documentation/embeddings/qdrant-cloud-inference/) · [Point update modes](https://qdrant.tech/documentation/concepts/points/#update-mode) · [Collection metadata](https://qdrant.tech/documentation/manage-data/collections/#collection-metadata)

## Validate and publish

Install the locked dependencies, validate the corpus, and preview the index:

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m pytest -q tests/unit
.\.venv\Scripts\python.exe -m rag.indexing --dry-run
```

Dry run is the default and makes no provider calls. It verifies the selected ingestion run and the evidence used by the development smoke checks. It reports the chunk file digest, index fingerprint, expected point count, and target collection name.

To publish to the development cluster, run:

```powershell
.\.venv\Scripts\python.exe -m rag.indexing --publish
```

The indexer verifies the candidate collection and runs dense and BM25 smoke searches before switching the alias. Reports are written to the Git-ignored `data/processed/cookr/indexing/` directory. Check the initial and final alias targets, verified point count, embedding attempts, and smoke results.

## Index contract

| Component | Contract |
| --- | --- |
| Collection version | Derived from the exact `chunks.jsonl` bytes and the effective indexing settings. |
| Points and payloads | Each chunk maps to a UUIDv5. Its payload retains the original chunk ID, PDF provenance, headings, and text. |
| Dense field | `dense` uses cosine similarity over L2-normalized, 768-dimensional `gemini-embedding-001` vectors. |
| Embedding requests | Batches contain up to 16 rendered chunks. The indexer checks response count before pairing vectors with the inputs in order. It uses `RETRIEVAL_DOCUMENT` for indexing and `RETRIEVAL_QUERY` for the dense smoke check. |
| Sparse field | `bm25` uses sparse vectors with IDF. Qdrant Cloud receives chunk or query text as a `Document` with model `qdrant/bm25`. |

[Gemini embedding documentation](https://ai.google.dev/gemini-api/docs/embeddings)

The dense smoke check uses a paraphrased subscription question from `cookr-010`. The independent BM25 check searches for `Ambattur-01 Ambattur-02` from `cookr-006`. Each check requires a chunk containing the annotated evidence in its own top five and records the matching rank, physical page, and heading.

## Recover or rerun a publication

Use a single publisher for the development cluster across workstations and jobs. The CLI lock protects one workspace. Qdrant applies the alias switch atomically, and coordination across workspaces is still required because the alias operation has no compare-and-swap against an expected target. Coordinate dashboard changes with the same publisher. [Qdrant alias operations](https://api.qdrant.tech/api-reference/aliases/update-aliases)

- **Interrupted build or rate limit.** Rerun publication when the provider is available. The indexer verifies staged ownership, schema, point IDs, vectors, and payloads, then inserts missing points. Provider errors report the operation and document batch number where applicable.
- **Unchanged active index.** The indexer verifies the live inventory and checks the stored smoke receipt. The report labels the smoke ranks as prior verified results. New embedding and upsert counts should be zero.
- **Stale workspace lock.** If an interrupted process leaves `data/processed/cookr/indexing/publisher.lock`, confirm that the recorded process has exited before removing the lock.
- **Alias name already used by a physical collection.** Coordinate a migration with its readers before reserving `dev_docs` as an alias. The indexer preserves physical collections.

## Roll back the alias

Confirm the alias still points to the version being rolled back, the recorded previous collection exists and is ready, and the publisher is idle. Then send this request in the development Qdrant console, substituting the verified previous collection:

```http
POST /collections/aliases
{
  "actions": [
    {"delete_alias": {"alias_name": "dev_docs"}},
    {"create_alias": {"alias_name": "dev_docs", "collection_name": "<verified-previous-collection>"}}
  ]
}
```

Check the alias with `GET /aliases`. A first publication with no previous alias target has no target to restore through this procedure. Collection deletion is a separate operation.
