# Development retrieval and benchmarking

This guide shows how to search the published Cookr development index, compare retrieval methods, and interpret benchmark results. Live retrieval uses a read-only Qdrant interface.

## Prerequisites

Run the commands from the repository root in Windows PowerShell with the Python 3.12 virtual environment set up. For live searches, configure development Gemini and Qdrant Cloud credentials in a local `.env`. Voyage credentials are needed for methods that use Voyage reranking. Prepare the index using the [development indexing guide](../indexing/README.md).

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m pytest -q tests/unit
```

A live session resolves `dev_docs` once, matches it to the fingerprinted collection for the selected ingestion run, and checks the publication receipt, vector schema, point UUIDs, payloads, and vector inventory. All searches in that session use the resolved physical collection.

## Run a single search

```powershell
.\.venv\Scripts\python.exe -m rag.retrieval 'Does the Chennai directory distinguish Ambattur-01 from Ambattur-02?' --method bm25
```

| CLI method | How it ranks chunks |
| --- | --- |
| `dense` | Uses a normalized Gemini query embedding to search the dense vector field. |
| `bm25` | Uses Qdrant's server-side BM25 inference for sparse keyword search. |
| `rrf`, `dbsf` | Fuse up to 50 dense and 50 sparse candidates in Qdrant and keep up to 20 unique chunks. |
| `rrf_voyage`, `dbsf_voyage` | Apply Voyage `rerank-3-lite` to the fused candidates and keep up to five. |

Results include ranks, scores, source metadata, and both the original source text and rendered search text. Voyage results also carry the original fusion rank and score. A valid search with no hits returns an empty list. Provider and response failures surface as errors.

### Python interface

Load the index plan with `load_index_input` from `rag.indexing.inputs` and search settings with `load_search_settings` from `rag.retrieval.search`. Open `search_session(plan, settings)` from `rag.retrieval.session` to obtain a `Retriever` and index verification metadata.

Call `dense(question)`, `sparse(question)`, `hybrid(question, fusion)`, or `rerank(question, fused)` on the retriever. When comparing dense and hybrid methods for the same question, call `embedding(question)` once and pass the resulting vector through `vector=`, as the benchmark does.

[Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) · [Qdrant hybrid queries](https://qdrant.tech/documentation/hybrid-queries/) · [Voyage reranker API](https://docs.voyageai.com/reference/reranker-api-1)

## Benchmark retrieval

Choose the command for the run you need:

| Run | Command | Scope |
| --- | --- | --- |
| Local validation | `python -m evals.benchmark --dry-run` | Validates the corpus manifest, immutable chunks, and development cases locally. |
| Live smoke test | `python -m evals.benchmark --smoke` | Runs cases `cookr-006` and `cookr-010` against the published index. |
| Full development benchmark | `python -m evals.benchmark` | Runs development questions verbatim and identifies follow-ups in the report. |

For example, to run the smoke test with the project environment:

```powershell
.\.venv\Scripts\python.exe -m evals.benchmark --smoke
```

Live runs use the published retrieval budgets and apply gold evidence labels after ranking. When a passage spans multiple chunks, it receives credit at the first rank where the retrieved prefix covers the full span on its physical page. Any complete occurrence of the same excerpt can satisfy that label.

### Read and reproduce the results

The benchmark prints its report path under the Git-ignored `evals/results/phase4/` directory. The run directory contains `checkpoint.json`, `report.json`, and a rankings JSON and scored JSONL file for each method. Use the paired files to reproduce metrics from a run with partial failures.

```powershell
$benchDir = '<directory printed by the benchmark>'
.\.venv\Scripts\python.exe -m evals.metrics --dataset (Join-Path $benchDir 'rrf.scored.jsonl') --rankings (Join-Path $benchDir 'rrf.rankings.json') --k 5
```

- **Quality.** Recall and MRR use successful cases with annotated evidence. Clarification and insufficient-evidence cases appear separately. Compare methods within the same matched-coverage group. Use per-case ranks to distinguish retrieval misses, fusion cutoffs, reranking misses, and provider failures.
- **Latency.** Percentiles use successful samples and cover the stages the method would need when run on its own, including Gemini embedding for dense and hybrid search. They exclude checkpoint I/O, local scoring, explicit pacing, and one-time index verification.
- **Provider attempts.** Totals include recorded retries and failures. Index verification reads are reported separately.

## Resume after rate limits

Exit code `2` indicates an incomplete run. An HTTP 429 pauses requests to the affected provider for the rest of that invocation, and the benchmark checkpoints completed stages. RRF reranking runs before optional DBSF reranking.

Rerun the same benchmark configuration after the quota window to resume. You can adjust Voyage pacing without creating a new checkpoint:

```powershell
.\.venv\Scripts\python.exe -m evals.benchmark --voyage-interval 5
```

Keep `--smoke` or other run-selection flags from the original invocation when resuming. Use `--output-root` with a fresh directory to start a separate run. Use `--rrf-only` to run a separate benchmark that excludes DBSF.
