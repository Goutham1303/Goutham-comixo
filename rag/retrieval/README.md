# Development retrieval and benchmark

Run from the repository root in Windows PowerShell. Use the locked Python 3.12 environment and the existing development entries in the local .env.

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m evals.validate
$testTemp = Join-Path '.\evals\results' ('pytest-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp $testTemp
.\.venv\Scripts\python.exe -m evals.benchmark --dry-run
.\.venv\Scripts\python.exe -m evals.benchmark --smoke
.\.venv\Scripts\python.exe -m evals.benchmark
.\.venv\Scripts\python.exe -m rag.retrieval 'Does the Chennai directory distinguish Ambattur-01 from Ambattur-02?' --method bm25
```

The live commands resolve dev_docs once, require its exact fingerprinted collection from the selected immutable ingestion run, and verify the Phase 3 receipt, vector schema, point UUIDs, payloads and vector inventory. Every search uses the resolved physical collection. The retrieval session exposes Qdrant read operations only.

## Retrieval interface

Use search_session(plan, settings) from rag.retrieval.session to get a Retriever and pin-verification metadata. Load a plan with load_index_input from rag.indexing.inputs and settings with load_search_settings from rag.retrieval.search. On the Retriever, call dense(question), sparse(question), hybrid(question, fusion), or rerank(question, fused). Call embedding(question) once and pass vector= to share it across methods, as the benchmark does. The single-question CLI accepts dense, bm25, rrf, dbsf, rrf_voyage and dbsf_voyage. Results include chunk provenance, source text, rendered text, rank and score. Voyage results retain the original fusion rank and score in separate fields. Valid empty searches return an empty list. Provider and response failures surface as errors.

The dense query uses the Phase 3 Gemini task, dimensionality and L2 policy. Qdrant receives a server-side BM25 Document for the sparse query and for the sparse hybrid prefetch. Each hybrid query applies native RRF or DBSF after up to 50 candidates per leg and keeps up to 20 unique chunks. Voyage rerank-3-lite scores those same ordered chunks and keeps up to five. [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) · [Qdrant hybrid queries](https://qdrant.tech/documentation/hybrid-queries/) · [Voyage rerank response](https://docs.voyageai.com/reference/reranker-api-1)

## Benchmark artifacts and scoring

The dry run validates the local corpus manifest, immutable chunks and development cases. The smoke run selects cookr-006 and cookr-010. The full run uses development questions verbatim and identifies follow-ups in the report. Both use the published retrieval budgets. Gold labels are applied after ranking. A cross-chunk match receives credit at the first rank whose prefix covers the full span on its physical page. Multiple occurrences of the same excerpt can satisfy the same label.

The CLI prints the report path under the ignored evals/results/phase4 directory. That directory contains checkpoint.json, report.json, and a rankings JSON plus scored JSONL for each method. Use the paired scored dataset to reproduce metrics even if some cases failed.

```powershell
$benchDir = '<directory printed by the benchmark>'
.\.venv\Scripts\python.exe -m evals.metrics --dataset (Join-Path $benchDir 'rrf.scored.jsonl') --rankings (Join-Path $benchDir 'rrf.rankings.json') --k 5
```

Report denominators include only successful cases with evidence for Recall and MRR. Clarification and insufficient-evidence outcomes are listed separately. Compare methods in the same matched-coverage group. Per-case evidence ranks and stage outputs distinguish retrieval misses, fusion cutoffs, reranker misses and provider failures. Latency percentiles use successful samples and cover the stages a standalone method would need, including Gemini for dense and hybrid. They exclude checkpoint IO, local scoring, explicit pacing and the one-time index verification. Provider attempt totals include recorded failures and retries. Index verification reads are reported separately.

## Resume after throttling

Exit code 2 indicates an incomplete benchmark. A provider HTTP 429 pauses requests to that provider for the invocation and saves completed stages. RRF reranking is attempted before optional DBSF reranking. Rerun the same configuration after the quota window. To space Voyage requests, add --voyage-interval with the interval in seconds. Pacing can change on a resume with the same checkpoint. To start a separate run, use --output-root with a fresh directory. The --rrf-only option selects a separate benchmark without DBSF.

```powershell
.\.venv\Scripts\python.exe -m evals.benchmark --voyage-interval 5
```
