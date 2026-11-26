# Phase 5 development chat

Run from the repository root in Windows PowerShell with Python 3.12. The chat service uses the existing development provider settings in the local .env. It resolves and verifies the development collection when the first authenticated request initializes the service. Restart the service to pick up a newly published index.

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
$testTemp = Join-Path '.\evals\results' ('pytest-phase5-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp $testTemp
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m rag.storage setup
```

## Start the API and continue a thread

The local token is an explicit development credential. Generate it in the PowerShell process that starts Uvicorn. The server maps a valid bearer token to a fixed local principal. Requests with another thread's ID get the same 404 as unknown threads. UUID idempotency keys let clients replay an identical request after a lost response. Reuse the same key and question for a retry, and send a new key for a new turn.

```powershell
$env:COOKR_DEV_AUTH_TOKEN = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$server = Start-Process -FilePath $python -ArgumentList '-m','uvicorn','rag.api.main:app','--host','127.0.0.1','--port','8000' -WindowStyle Hidden -PassThru
Invoke-RestMethod 'http://127.0.0.1:8000/health/live'

$uri = 'http://127.0.0.1:8000/v1/chat'
$headers = @{ Authorization = "Bearer $env:COOKR_DEV_AUTH_TOKEN"; 'Idempotency-Key' = [guid]::NewGuid().ToString() }
$first = Invoke-RestMethod $uri -Method Post -Headers $headers -ContentType 'application/json' -Body (@{
    question = 'Can a subscriber choose which meals to receive and adjust delivery days?'
} | ConvertTo-Json)
$first | ConvertTo-Json -Depth 8
$first.citations | Format-List doc_id, source_filename, pdf_sha256, page, heading_path, chunk_id

$headers['Idempotency-Key'] = [guid]::NewGuid().ToString()
$follow = Invoke-RestMethod $uri -Method Post -Headers $headers -ContentType 'application/json' -Body (@{
    question = 'Which meal times can I choose?'
    thread_id = $first.thread_id
} | ConvertTo-Json)
$follow | ConvertTo-Json -Depth 8
```

Wait for the liveness endpoint before making the first chat request. A request takes a nonempty question up to 2,000 characters and an optional thread UUID. Success includes request_id, thread_id, outcome, text and citations. Answer and partial_answer carry verified citations with one-based physical PDF pages. Clarification and insufficient_evidence are HTTP 200 domain outcomes. HTTP 401 indicates authentication failure, 404 a missing or unauthorized thread, 409 a busy thread or conflicting replay, and 422 an invalid request. Provider errors use 429 for throttling and 502, 503 or 504 for other failures, with an error code and retryable flag. An overall deadline has its own 504 code.

## Graph and grounding

The turn-local LangGraph runs resolve → retrieve → assess → generate → validate → finish. Resolution keeps verbatim questions, resolves references from the last four completed turns, or asks one focused clarification. DBSF retrieves up to five chunks. A weak result permits one meaningful rewrite and one further search. When the first attempt is partially supported, previously supported chunks are retained first, followed by rewritten-query hits and remaining first-pass hits, deduplicated at a five-chunk cap. If reassessment finds no support, keep the earlier partial assessment and its context.

The grader identifies supported and missing asks. Each generated claim cites a short turn-local ID with a contiguous quote. Code checks the ID and quote against current source_text and builds all public citation metadata from the original chunk. A separate grading call checks semantic support and coverage of the supported asks. Invalid or unsupported drafts get one repair. A second failed grounding check yields insufficient_evidence. Schema errors, exhausted retries and timeouts are service errors. The graph treats history and PDF text as data and exposes no action tools.

The API uses REQUEST_TIMEOUT_SECONDS as the default overall deadline, CHAT_PROVIDER_TIMEOUT_SECONDS as the per-attempt cap and GRAPH_RECURSION_LIMIT as the graph limit. Override the local deadline with CHAT_DEADLINE_SECONDS in the process when testing. PROVIDER_MAX_RETRIES controls transport retries independently of the single rewrite and single draft repair. The application checks the deadline before invoking providers and before committing the database transaction.

## Checkpoints and traces

Use DATABASE_DIRECT_URL for the explicit setup and the LangGraph saver. The API keeps a small client-side pool of direct Neon connections so ownership, thread locking, receipt writes and checkpoint updates share one transaction. DATABASE_URL remains the server-pooled endpoint for ordinary application queries. A competing writer gets 409. Commit only the bounded completed conversation history plus an idempotency receipt. If the client loses a response after commit, replay retrieves the receipt. A restarted process loads history after checking ownership.

Find cookr-chat observations in the dev Langfuse environment. Search for the request_id metadata or compute the trace ID with both response IDs.

```powershell
.\.venv\Scripts\python.exe -c "import sys; from rag.agent.service import trace_id_for; print(trace_id_for(sys.argv[1], sys.argv[2]))" $first.request_id $first.thread_id
```

Traces carry the outcome, node timings, model IDs, numeric token use and attempts, collection and cited chunk IDs. Model prompts, history, uploads and raw chunks stay out of observations. Trace export is best effort.

## Development verification

```powershell
.\.venv\Scripts\python.exe -m evals.answers --dry-run
.\.venv\Scripts\python.exe -m evals.answers --smoke
.\.venv\Scripts\python.exe -m evals.chat_live
.\.venv\Scripts\python.exe -m evals.answers
```

The five-case smoke covers supported, partial, ambiguous, unsupported and follow-up questions. The evaluation uses a test checkpointer and live model and retrieval providers. It selects development cases, supplies only questions and labelled prior conversation turns to the answer workflow, then scores the results. Outcome and citation provenance checks are deterministic. Factual correctness and citation support use a separate Gemini grading call. Historical reports are in evals/results/phase5. The current answer evaluator saves resumable checkpoints in evals/results/phase6. See the Phase 6 instructions in evals/README.md. Exit code 2 identifies a provider or live acceptance failure. The live API check runs two independent FastAPI processes against Neon and queries Langfuse for the follow-up trace. Set up Neon before running it.

Release readiness still requires production identity integration, a retention policy for checkpoints and receipts, acceptance of the live cited-answer path, independent scoring review, and reserved release evaluation. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output) · [Langfuse SDK v5](https://langfuse.com/docs/observability/sdk/upgrade-path/python-v4-to-v5)
