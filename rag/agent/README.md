# Development chat API

Run the local FastAPI endpoint for document-grounded chat, continue a conversation across requests, and inspect development traces. The endpoint uses a development bearer token mapped to a fixed local principal.

## Prerequisites

Run the commands from the repository root in Windows PowerShell with a Python 3.12 virtual environment. Use [`.env.example`](../../.env.example) to configure development services in a local `.env` or supply the same settings through the server process environment. Process settings take precedence. Prepare the pinned Cookr corpus using the [development indexing guide](../indexing/README.md).

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m pytest -q tests/unit
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m rag.storage setup
```

The first authenticated request initializes the service and verifies the development collection. Restart the API after publishing a new index to pick up the new collection.

## Start the API and send a question

Run Uvicorn as a child process so the server and the test request can share the token without displaying it.

```powershell
$env:COOKR_DEV_AUTH_TOKEN = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$server = Start-Process -FilePath $python -ArgumentList '-m','uvicorn','rag.api.main:app','--host','127.0.0.1','--port','8000' -PassThru
```

Once the API has started, run the following in the same PowerShell session.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/health/live'
$uri = 'http://127.0.0.1:8000/v1/chat'
$headers = @{
    Authorization = "Bearer $env:COOKR_DEV_AUTH_TOKEN"
    'Idempotency-Key' = [guid]::NewGuid().ToString()
}

$first = Invoke-RestMethod -Uri $uri -Method Post -Headers $headers -ContentType 'application/json' -Body (@{
    question = 'Can a subscriber choose which meals to receive and adjust delivery days?'
} | ConvertTo-Json)
$first | ConvertTo-Json -Depth 8
```

To continue the same thread, pass its returned UUID and use a new idempotency key for the new question:

```powershell
$headers['Idempotency-Key'] = [guid]::NewGuid().ToString()
$follow = Invoke-RestMethod -Uri $uri -Method Post -Headers $headers -ContentType 'application/json' -Body (@{
    question = 'Which meal times can I choose?'
    thread_id = $first.thread_id
} | ConvertTo-Json)
$follow | ConvertTo-Json -Depth 8
```

If a response is lost, replay the same request body with the same idempotency key. Once a turn has committed, the API can return the saved response. Keep the development token local and out of Git. Stop the demo server with `Stop-Process -Id $server.Id`.

## Request and response contract

`POST /v1/chat` accepts a nonempty `question` of up to 2,000 characters and an optional `thread_id` UUID. The response includes `request_id`, `thread_id`, `outcome`, `text`, and `citations`.

| Status | Meaning |
| --- | --- |
| `200` | `answer` and `partial_answer` include verified citations with one-based physical PDF pages. `clarification` and `insufficient_evidence` are also valid outcomes. |
| `401` | The bearer token is missing or invalid. |
| `404` | The thread is unknown or unavailable to the authenticated principal. |
| `409` | The thread is busy or the idempotency key conflicts with an earlier request. |
| `422` | The request is invalid. |
| `429` | A provider is throttling requests. |
| `502`, `503`, `504` | Provider or service failure. Errors include a code and a retryable flag. The overall deadline has a distinct `504` code. |

## How the graph grounds answers

1. **Resolve.** Keep the question as written, resolve references using up to four completed turns, or ask a focused clarification.
2. **Retrieve and assess.** Use DBSF to select up to five evidence chunks. A weak result can trigger one rewrite and one additional search. For a partial answer, the rewritten search keeps previously supported chunks first, then adds new hits and remaining first-pass hits, deduplicated at the same cap. If reassessment finds no support, the graph keeps the earlier partial assessment and its context.
3. **Generate and validate.** Draft claims with turn-local evidence IDs and contiguous quotes. Code checks each ID and quote against the retrieved source text and builds citations from the original chunk metadata. A separate grading call checks semantic support and coverage.
4. **Repair or finish.** A draft can be repaired once after a failed grounding check. If grounding still fails, the graph returns `insufficient_evidence`. Schema errors, exhausted transport retries, and timeouts produce service errors.

The graph treats retrieved text and conversation history as data. Conversation history helps resolve references, while document passages provide factual evidence.

| Setting | Purpose |
| --- | --- |
| `CHAT_DEADLINE_SECONDS` | Overall chat deadline. |
| `REQUEST_TIMEOUT_SECONDS` | Indexing and retrieval request timeout. Also used as the chat deadline when `CHAT_DEADLINE_SECONDS` is unset. |
| `CHAT_PROVIDER_TIMEOUT_SECONDS` | Maximum time per provider attempt. |
| `GRAPH_RECURSION_LIMIT` | Maximum graph execution depth. |
| `PROVIDER_MAX_RETRIES` | Transport retry budget, independent of query rewrite and draft repair. |

The application checks the deadline before provider calls and before committing the database transaction.

## Conversation state and traces

Use `DATABASE_DIRECT_URL` for schema setup and the LangGraph checkpointer. The API uses a small client-side pool of direct Neon connections so ownership checks, thread locking, checkpoints, and receipts can share a transaction. `DATABASE_URL` is the server-pooled endpoint for ordinary application queries. The service can restore the bounded committed history after a restart once it checks thread ownership.

In the development Langfuse environment, find the `cookr-chat` observation using `request_id` metadata or derive the trace ID from the response IDs:

```powershell
.\.venv\Scripts\python.exe -c "import sys; from rag.agent.service import trace_id_for; print(trace_id_for(sys.argv[1], sys.argv[2]))" $first.request_id $first.thread_id
```

Traces record outcomes, stage timings, model IDs, token counts, attempts, the collection, and cited chunk IDs. By default, observations omit raw prompts, conversation history, uploads, and chunks. Trace export is best effort.

## Evaluate and verify

Local validation:

```powershell
.\.venv\Scripts\python.exe -m evals.answers --dry-run
```

Live checks require the configured development services:

```powershell
.\.venv\Scripts\python.exe -m evals.answers --smoke
.\.venv\Scripts\python.exe -m evals.chat_live
```

The five-case answer smoke test covers supported, partial, ambiguous, unsupported, and follow-up questions. The live API check starts two FastAPI processes against Neon and checks Langfuse for the follow-up trace. Set up Neon first and stop the manual API instance before running the live check.

Run `evals.answers` without flags for the full development evaluation. It checks outcomes and citation provenance in code and uses a separate OpenRouter call to grade factual correctness and citation support. Exit code `2` indicates a provider or live acceptance failure. See the [evaluation guide](../../evals/README.md) for resumable runs and reports.

Production use requires application identity integration, an approved retention policy, and release evaluation.

### Model input and output in development traces

Set `TRACE_CONTENT=true` in the repository's local `.env` and restart the service. Ask a new question, then open the trace's **Preview** tab. The `retrieve` observation shows the search query and selected chunks with their evidence IDs and source locations. Model observations show stage instructions, inputs, and parsed outputs. OpenRouter observations also show the returned assistant text before validation. In `verify`, compare each claim and quote in the input with the corresponding entry in the output's `supported` list.

This option exports question text, relevant conversation history, retrieved passages, prompts, and answers to the configured development Langfuse project. Use it with documents and questions approved for that project. Omit the setting or set it to `false` to keep traces metadata-only. Keep `TRACE_CONTENT=false` on deployed instances.


### Use a different company document in Cloud Studio

Studio flags such as `COOKR_STUDIO_WARM_NEON` and `COOKR_STUDIO_SKIP_PARTIAL_REWRITE` use `1` to enable them. Set them in the process environment or local `.env`.

Add an entry to `COOKR_STUDIO_COMPANIES` in the repository's local `.env`. The setting is a JSON object mapping a document's lowercase SHA-256 digest to its company name. Use `Get-FileHash .\company.pdf -Algorithm SHA256` in PowerShell and convert the returned hash to lowercase.

```dotenv
COOKR_STUDIO_COMPANIES='{"<lowercase-sha256-of-company.pdf>":"Northwind Labs"}'
```

Restart Studio and upload the exact file. A registered upload uses its configured company name as the assistant label and applies the same scope policy as the pinned Cookr document. A regular upload with no registration uses the generic **Assistant** label and document-only chat. When you edit a registered file, update its digest in the configuration.
