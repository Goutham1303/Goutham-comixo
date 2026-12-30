# Comixo Agentic RAG

Comixo is a document question-answering project for multiple registered sites and their versioned PDF or Markdown knowledge bases. It retrieves passages from the selected document, drafts a grounded answer, and checks its claims and citations before returning it. The system can also answer only the supported parts of a question, ask for clarification, or report insufficient evidence.

Cloud Studio provides a local browser interface for the pinned Cookr corpus and for additional text PDF and UTF-8 Markdown uploads. PDF answers cite physical pages. Markdown answers cite the filename and section heading when available.

## Quick start on Windows

Prerequisites are Git and Python 3.12 with the Windows Python launcher. Cloud-backed features also require your own development service credentials.

Clone the development branch and install the locked dependencies in PowerShell:

```powershell
git clone --branch dev https://github.com/Goutham1303/Goutham-comixo.git
Set-Location .\Goutham-comixo
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install uv
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
```

Run the unit tests before configuring cloud services:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/unit
```

These commands use the virtual environment directly. PowerShell activation is optional.

## Configure development services

Create a local `.env` from the example if one is present. Keep real credentials out of Git.

```powershell
if ((Test-Path .env.example) -and !(Test-Path .env)) {
    Copy-Item .env.example .env
}
```

Use the configuration names in the project's sample environment file where available and the linked runbooks below.

| Service | Used for |
| --- | --- |
| Google Gemini | Document and query embeddings with `gemini-embedding-001` at 768 dimensions. Set `GEMINI_API_KEY` for embedding calls. |
| OpenRouter | Runs all chat stages. Set `OPENROUTER_API_KEY` and `OPENROUTER_CHAT_MODEL` to a supported Gemini Flash or Claude Haiku model. |
| Qdrant Cloud | Stores and retrieves indexed chunks. Studio uploads require BM25 cloud inference and permission to create and index the uploads collection and read and write its points. |
| Neon Postgres | Stores thread history and completed request receipts. Follow the chat runbook for database setup. |
| Langfuse | Records development traces and model observations. |
| Voyage AI | Supports separate reranking experiments and provider smoke checks. |

The original Cookr PDF and its Qdrant index are separate setup inputs. To use the pinned-corpus demo, obtain the exact PDF recorded in `evals/corpus.json`, place it in `data/raw/`, and prepare the development index using the indexing runbook. The Git checkout alone does not provision a database, a cloud index, or provider access.

## Embed the customer chat

Use the [widget guide](cookr_widget/README.md) to publish an approved PDF or Markdown guide and embed the floating chat on another website. A site key, such as `?site=cookr` or `?site=firstclub`, selects the active published version in Neon's `cookr_widget_sites` registry. The widget uses versioned chunks in Qdrant's `cookr_widget_corpora_v1` collection and scopes searches to the registered document ID. Widget sessions are bound to the site and corpus version. When available, citations include approved source URLs from the published chunks.

The public widget does not require the local pinned Cookr artifacts. The pinned corpus remains available for the internal Studio and evaluation workflows. Configure the widget origin, exact allowed frame origins, and signing secret using the settings in `.env.example` and the widget guide.

## Run Cloud Studio

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn cookr_studio.cloud_demo:app --host 127.0.0.1 --port 8000
```

Open [Cloud Studio](http://127.0.0.1:8000). Select a text PDF or UTF-8 Markdown file up to 12 MB. Wait for **Ready**, then ask a question about the selected document. The pinned Cookr PDF reuses its existing index. Other uploads are indexed in `cookr_studio_uploads_v1`. For a simple upload test, use a Markdown file containing `# Office hours` and a sentence stating when the office opens. Ask when it opens and check that the answer cites **Office hours** without a PDF page number.

Studio is intended for local development. The separate authenticated API has its own setup in the chat runbook.

## How it works

1. **Ingest.** Extract and chunk document text while retaining source metadata such as PDF pages and headings. Index dense Gemini embeddings and sparse BM25 representations in Qdrant.
2. **Retrieve.** Resolve conversational references when needed. Search the selected corpus using dense similarity and BM25, combine results with DBSF in Cloud Studio, and select up to five evidence passages.
3. **Answer and verify.** LangGraph uses local citation and quotation checks and separate semantic verification. In versions that support `CHAT_WORKFLOW_MODE`, `bounded` is the default: Resolve + Scope, Assess + Generate, and independent Verify, with at most three serving chat calls and no retries or repair loops. The `legacy` workflow assesses evidence, can rewrite the search query once, and drafts and verifies supported claims in separate stages. Legacy-only versions do not use the workflow-mode setting.
4. **Return and record.** The API returns citations with the outcome. Neon stores conversation state and request receipts, and Langfuse can record execution traces.

## Tests and evaluation

The provider smoke test makes live calls and requires credentials for its configured services:

```powershell
.\.venv\Scripts\python.exe -m tests.integration.provider_smoke
```

With Studio running and the pinned Cookr index configured, run the end-to-end check from a second terminal:

```powershell
.\.venv\Scripts\python.exe -m scripts.studio_smoke --live --port 8000
```

The live Studio smoke test exercises a cited answer, a contextual follow-up, a partial answer, and an unsupported question. The offline evaluation suite uses annotated PDF evidence to measure retrieval separately from answer behavior.

## Project documentation

- [Ingestion](rag/ingestion/README.md) covers PDF extraction, chunking, and optional OCR.
- [Indexing](rag/indexing/README.md) covers Qdrant publication and verification.
- [Retrieval](rag/retrieval/README.md) covers search diagnostics and benchmarking.
- [Chat API](rag/agent/README.md) covers the answer graph, authentication, Neon setup, and tracing.
- [Evaluation](evals/README.md) covers corpus validation, golden cases, and retrieval metrics.
