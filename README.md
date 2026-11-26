# Cookr agentic RAG execution plan

The input is a versioned Cookr knowledge-base PDF. Website scraping is an upstream project. The deliverable is an authenticated document-question API that returns a grounded answer with citations, asks for clarification when appropriate, or explains what evidence it could find. A provider failure has a separate service-error response.

## Open the starter in VS Code on Windows

Prerequisites are PowerShell, Python 3.12 with the Windows py launcher, VS Code with its code command available, and internet access to install dependencies. From the directory containing the downloaded ZIP, run these commands in order. Extract into a fresh directory on first setup.

```powershell
Expand-Archive .\Cookr_RAG_Starter.zip -DestinationPath .
Set-Location .\cookr-rag
code .
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install uv
.\.venv\Scripts\uv.exe lock
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
if (!(Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn rag.api.main:app --reload
```

Visit http://127.0.0.1:8000/health/live and expect {"status":"ok"}. Use Ctrl+C to stop. Select .venv/Scripts/python.exe in VS Code via “Python: Select Interpreter”. No shell activation is needed. Use uv sync --locked for subsequent builds.

## Run the development provider smoke tests

From the project root, fill in `.env` using `.env.example` and the development credentials. Run the smoke checks on demand with the Python 3.12 virtual environment from setup.

```powershell
.\.venv\Scripts\python.exe .\tests\integration\provider_smoke.py
```

The runner sends synthetic text for Gemini generation, grading, and 768-dimensional embeddings and for Voyage reranking. It lists Qdrant collections, runs `SELECT 1` through both Neon URLs, and authenticates to Langfuse with a read-only projects request. It prints a `PASS` or `FAIL` for each check without displaying credentials, connection strings, or provider response bodies. Exit code `0` means every check passed. The regular pytest suite runs offline.

## Cookr Studio combined-answer prototype

The cloud-backed Studio uses the existing assessment and generation workflow by default. To try the combined assessment and draft in a local Studio process, start it from the repository root.

```powershell
$env:COOKR_STUDIO_COMBINED_ANSWER = '1'
.\.venv\Scripts\python.exe -m uvicorn cookr_studio.cloud_demo:app --host 127.0.0.1 --port 8000
```

Restart with `COOKR_STUDIO_COMBINED_ANSWER=0` to return to the default workflow. The prototype uses the configured generation model for the combined call and the configured grading model for verification. Follow-ups still resolve conversation references. The prototype performs one retrieval per turn and retains the existing quote checks, semantic verification and bounded draft repair. Studio's **Show PDF excerpts** action remains local.

## Cookr Cloud Studio failover and smoke test

Start the verified baseline with an optional secondary Gemini text model. Enter a second model ID available to your existing Gemini project, or leave it blank for the primary-only configuration.

```powershell
$env:COOKR_STUDIO_COMBINED_ANSWER = '0'
$env:COOKR_STUDIO_SECONDARY_MODEL = Read-Host 'Secondary Gemini model ID (blank disables failover)'
.\.venv\Scripts\python.exe -m uvicorn cookr_studio.cloud_demo:app --host 127.0.0.1 --port 8000
```

A primary HTTP 503 or 504 can switch once per text stage per turn. The switch uses one slot from `PROVIDER_MAX_RETRIES` and sends one request to the secondary model if at least one second remains. A retry budget of zero disables failover. The same draft and evidence travel through the existing validation and verification gates. Langfuse model observations record the stage, model, and sanitized failover fields.

From a second PowerShell terminal at the repository root, explicitly run the live smoke against localhost. It selects the pinned PDF and checks the CEO answer, a contextual co-founder follow-up, the rider-insurance partial answer, and abstention on an unsupported question.

```powershell
.\.venv\Scripts\python.exe -m scripts.studio_smoke --live --port 8000
```

## Cookr Cloud Studio document uploads

At `http://127.0.0.1:8000`, select a text PDF or UTF-8 `.md` file up to 12 MB. Chat becomes available when the document shows **Ready**. The original Cookr PDF opens immediately on its pinned index. Other documents use `cookr_studio_uploads_v1`. The development Qdrant key needs permission to create that collection and its payload index and to read and write points. The cluster needs `qdrant/bm25` inference enabled. The configured Claude or Gemini text model still drafts and verifies answers.

The local Studio session keeps track of selected files. After a server restart, select the same file again. The same filename and bytes reuse the existing index, and **Retry indexing** resumes a failed upload with the same document ID. Upload indexing sends document chunks to Gemini for embeddings and stores them in Qdrant Cloud.

For one live upload-and-chat check, start Cloud Studio using the command above and run this in a second PowerShell terminal. It uploads a synthetic Markdown document and checks that the answer cites its heading without a page number.

```powershell
$base = 'http://127.0.0.1:8000'
$headers = @{ Origin = $base; 'X-Cookr-Studio' = '1' }
$doc = Invoke-RestMethod -Method Post -Uri "$base/api/documents?name=studio-upload-check.md" -Headers $headers -ContentType 'text/markdown' -Body "# Office hours`n`nThe office opens at 9:30 a.m. on weekdays."
$uri = "$base/api/documents/$($doc.id)"
for ($i = 0; $doc.status -eq 'Indexing' -and $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    $doc = Invoke-RestMethod -Uri $uri -Headers $headers
}
if ($doc.status -ne 'Ready') { throw "Upload status: $($doc.status)" }
$headers['Idempotency-Key'] = [guid]::NewGuid().ToString()
$answer = Invoke-RestMethod -Method Post -Uri "$uri/chat" -Headers $headers -ContentType 'application/json' -Body '{"question":"When does the office open on weekdays?"}'
$citation = $answer.citations | Where-Object { $_.source_filename -eq 'studio-upload-check.md' -and $_.heading_path -contains 'Office hours' -and $null -eq $_.page }
if ($answer.outcome -ne 'answer' -or $answer.text -notmatch '9:30' -or -not $citation) { throw 'Expected a verified office-hours answer with a Markdown citation.' }
$answer | ConvertTo-Json -Depth 8
```

## Offline evaluation

The [evaluation README](evals/README.md) documents the PDF-backed golden cases, dataset validation and retrieval metrics.

The [ingestion README](rag/ingestion/README.md) documents local PDF extraction, chunking, development evidence coverage and optional Tesseract setup.

The [development indexing README](rag/indexing/README.md) documents local validation, Qdrant Cloud publication, and the independent dense and sparse search checks.

The [development retrieval runbook](rag/retrieval/README.md) covers single-question search, the read-only benchmark, and resuming after rate limits.

The [development chat runbook](rag/agent/README.md) covers the Phase 5 answer graph, API authentication, Neon setup, tracing, and development evaluation.

## Repository map

| Path | Ownership and planned files |
|---|---|
| rag/api/ | Liveness and the authenticated development chat endpoint. |
| rag/settings.py | Typed settings loaded from .env locally and process environment on EKS. Validate service-specific settings at startup. |
| rag/ingestion/ | Offline page extraction, selective OCR, heading-aware chunking and development evidence coverage. |
| rag/indexing/ | Versioned development collection, inventory verification, dense and sparse smoke checks, and alias publication. |
| rag/retrieval/ | Verified development index sessions, dense and sparse retrieval, RRF and DBSF fusion, and Voyage reranking. |
| rag/agent/ | Bounded answer workflow, typed contracts, Gemini structured output and redacted Langfuse observations. |
| rag/storage/ | Thread ownership, idempotent request receipts and committed history checkpoints. |
| data/raw/ | Local input PDFs, ignored by Git. Mount or fetch the approved version in the indexing Job. |
| evals/ | Golden cases, corpus manifest, offline validator and retrieval metrics. Write run outputs to the ignored results/ directory. |
| tests/unit/, tests/integration/ | Deterministic branch and contract tests; provider smoke tests scoped to dev. |
| deploy/eks/ | API Deployment/Service, index Job, cleanup CronJob and environment configuration references. |
| Dockerfile.api, Dockerfile.index | Separate images. Keep PDF and OCR dependencies out of the API image. |
| .env.example, pyproject.toml, uv.lock | Configuration contract, dependency groups and resolved versions. Generate the lock during setup. |

## Implementation phases and exit criteria

| Phase | Work in dependency order | Evidence required to finish |
|---|---|---|
| 1. Foundation | Create or verify the Gemini, Qdrant Cloud, Voyage, Neon and Langfuse accounts. Use separate credentials, dev_docs/prod_docs collection names, rag-dev/rag-prod Neon projects, dev/prod traces. Confirm cloud inference, regional availability, free-tier quotas and paid Gemini access for deployment. Record the PDF checksum. Approve PyMuPDF licensing and the data policy for every processor, including OCR artifacts and traces. | In dev, embed one public passage to 768 dimensions, issue one generation and one grading call, request a BM25 vector and a Voyage rerank, run SELECT 1 on Neon, and see a redacted Langfuse test trace. Verify dev credentials cannot change production data. If collection-scoped access is unavailable, isolate the production cluster. |
| 2. Evaluation before tuning | Author 50–100 human-reviewed cases from the actual PDF. Include paraphrases, literal names/codes, multi-section answers, ambiguous follow-ups, partial answers and plausible questions the PDF cannot answer. Record document version, 1-based page, heading and evidence quotation first. Map these stable references to chunk IDs after indexing. Split development and held-out cases before experiments. | A reviewer can locate every supporting passage. The metric script passes a hand-scored ranking fixture. Unanswerable cases use an empty evidence set and are scored separately. |
| 3. Ingestion | Parse with PyMuPDF4LLM page by page. Detect missing or unusable text, selectively OCR with Tesseract, retain physical PDF page numbers and headings, clean repeated headers/footers and preserve tables with their column headers. Split within sections, prefix heading paths, subdivide long blocks. Count the prefix within the 400-token budget using a documented tokenizer. | A normal page, a scanned page, a long section and a table produce legible chunks with valid page citations. Flag unreadable pages and block publication pending review. Measure peak job memory on the largest representative PDF. |
| 4. Index construction and updates | Use gemini-embedding-001 at 768 dimensions for every document and query, with matching preprocessing policy and retrieval-document/query task types. Validate vector size and L2-normalize reduced embeddings. Configure named dense cosine and sparse BM25 fields with the IDF modifier. Use Qdrant cloud inference for qdrant/bm25 on writes and queries. Store doc_id, PDF checksum, page range, heading path, text, chunk_id and pipeline fingerprint. | Retrieve a paraphrase and an exact identifier. Repeat ingestion with identical PDF and fingerprint: zero new embeddings. Force a mid-run failure and verify the previous index still serves. |
| 5. Retrieval baseline | Fetch up to 50 dense and 50 sparse hits. Fuse with Qdrant RRF, take the top 20 unique chunks, rerank with Voyage rerank-3-lite and pass up to 5 to generation. Trace ranks at each stage. Keep baseline query text unchanged for comparison. | A diagnostic query shows retriever ranks, fused positions, reranked positions and evidence IDs. Record dense-only, BM25-only and hybrid metrics on identical cases. |
| 6. Agent and API | Serve authenticated FastAPI chat and authorize each thread server-side. LangGraph resolves follow-ups, retrieves with DBSF, assesses support and routes to answer, partial answer, clarification, one query rewrite or abstention. Generate with Gemini 3.8 Flash and grade with Flash-Lite. Verify citations and claims and persist committed conversations in Neon. | Verify bounded branches, cross-user thread access, bogus citations, PDF prompt injection, retryable provider failures and restart recovery. Confirm the cited-answer path against the development index. |
| 7. Tune and decide | Compare RRF with DBSF, then rerank depths 10/20/30 with other settings fixed. Calibrate the abstention threshold from labelled answerable and unsupported cases. Test threshold and evidence grader together. Evaluate Pinecone bge-reranker-v2-m3 independently before enabling fallback. | Select the configuration on the development split, freeze it and run the held-out split once for release assessment. Report retrieval quality, unsupported answers, citation support, p95 latency, token usage, retries and cost/query. Record model IDs, corpus version and lockfile revision. |
| 8. EKS release and operation | Deploy one API worker per pod initially, with a 512 MiB limit. Run the indexer as a separate 512 MiB Job processing one file at a time. Use prod_docs, rag-prod, production keys, approved provider plans, and prod traces. Add authenticated ingress, deadlines, backoff, readiness/liveness probes and alerts. Validate backups, restoration and scheduled deletion of expired threads/checkpoints. | Load-test about 10 concurrent questions and capture peak API memory using container/cgroup metrics and docker stats. Test the index Job separately on OCR-heavy input. Require peak below 500 MB for each workload, no OOMs and agreed latency/quality gates. Rehearse rollback of both code and index, run production smoke tests and review a redacted trace. |

## Decisions that affect correctness

**Publishing updated documents.** For the initial single-PDF corpus use dev_docs and prod_docs as stable Qdrant aliases. Serialize index publication per environment. Build a new versioned collection for a changed PDF or pipeline, verify counts and retrieval fixtures, then atomically switch the alias. Keep the previous collection through a rollback window and clean it up afterward. For an unchanged fingerprint skip the build. Check capacity for both versions before staging. If scaling to multiple PDFs, preserve the complete active corpus during publication and reuse unchanged vectors. A parser, chunking, embedding-model or dimension change creates a new index version.

**Evidence and refusal.** Use answer, partial_answer, clarification and insufficient_evidence as explicit response statuses. Return answer text, citations containing document ID, version, PDF page and heading, plus a request ID. Prior chat can resolve references but cannot supply factual evidence. For weak retrieval after one reformulation, say “I couldn’t find that detail in the Cookr document.” Avoid claiming the policy does not exist. A partial answer cites each supported part and identifies the missing detail. Allow no live web lookup or external action tools in v1.

**Evaluation math.** For answerable cases, Recall@k is the fraction of gold evidence units recovered in the first k results; MRR averages 1/rank of the first relevant result, with zero for a miss. Match by annotated evidence span, deduplicating equivalent chunks. Record Recall@20 after fusion and Recall@5/MRR@5 after reranking. Measure claim faithfulness and citation correctness separately. On unanswerable cases measure false-answer rate, and on answerable cases measure unnecessary abstention. Grade automatically on every change using the dev split and audit disagreements manually. Agree numeric launch targets with the lead before tuning. A small held-out set supports a release decision with counts and examples, not a precise population error estimate.

**Observability and state.** Log request ID, document version, stage timings, retrieval counts, retries, model IDs, tokens, outcome and citation IDs. Default traces to metadata only. Keep raw questions and chunks out of production logs unless approved. Keep authoritative conversation state in Neon with thread ownership checks on every read/write. Use direct database connections for migrations and the checkpointer, application pools for normal queries, and bounded pool sizes. A cleanup run deletes expired thread data together with its checkpoint records. Verify a restart can resume a surviving thread.

## Environment settings and deployment

Copy .env.example to .env locally. Values such as CHUNK_MAX_TOKENS are application settings that the planned settings.py must read explicitly. Default development documents are public or synthetic. In production, set APP_ENV=prod, QDRANT_COLLECTION=prod_docs and LANGFUSE_TRACING_ENVIRONMENT=prod; point both database URLs at rag-prod, use environment-specific provider credentials, and inject secrets at runtime. Set LANGFUSE_BASE_URL from your project's region. Prefer distinct Langfuse projects when credential isolation is required and the plan permits it. If sharing the project as specified in the review, test what its keys can read across environments; an environment label alone is insufficient for access control.

Require Gemini, Qdrant and Voyage credentials for their respective workloads. Use the paid Gemini project for production generation and embedding. Verify all processors' data terms before sending confidential text, including Voyage, Pinecone if enabled, Qdrant and Langfuse. Validate the pinned model IDs in both projects. The Pinecone credentials and threshold are optional while fallback is disabled. RERANK_MIN_SCORE intentionally starts empty for calibration; require a calibrated threshold to enable the public chat route. Treat top scores as model-specific. A passing score alone cannot prove an answer. Check retrieved evidence and citation support.

The proposed one rewrite, one transport retry, 30-second overall request deadline, recursion limit of 16 and 30-day retention are starting settings for evaluation or owner approval. Enforce the deadline across the entire graph, including SDK retries. Use bounded indexing batches and one OCR page at a time. If representative OCR pages exceed the budget, adjust rasterization/batching and recheck OCR quality before changing resource limits.

## Reference material

Primary project source: Agentic RAG Stack Review, pages 1–4 (stack, constraints, corrective actions and build order), with references on pages 4–5. The earlier Gemini 2.5 Flash discussion is superseded by the supplied review. Free-tier prices and quotas in the PDF are planning assumptions. Verify actual entitlements in the accounts before forecasting cost or enabling real traffic.

- Google Gemini API models and pricing: https://ai.google.dev/gemini-api/docs/models and https://ai.google.dev/gemini-api/docs/pricing
- Qdrant hybrid retrieval and sparse indexing: https://qdrant.tech/documentation/hybrid-queries/ and https://qdrant.tech/documentation/manage-data/indexing/
- Voyage model lifecycle: https://docs.voyageai.com/docs/choose-a-model
- Langfuse SDK configuration: https://langfuse.com/docs/observability/get-started
