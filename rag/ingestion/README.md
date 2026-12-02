# Offline PDF ingestion

The ingestion pipeline converts the pinned Cookr knowledge-base PDF into page-aware chunks for indexing and offline evaluation. It runs locally without cloud services or provider credentials. Qdrant publication is a separate step.

## Run ingestion on Windows

Start in the repository root with the Python 3.12 virtual environment set up. Place the exact PDF specified in [the corpus manifest](../../evals/corpus.json) in `data/raw/`. The pipeline checks the filename, SHA-256 checksum, and physical page count against the manifest.

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m rag.ingestion
```

To validate the pinned corpus and its annotated evidence, run:

```powershell
.\.venv\Scripts\python.exe -m evals.validate
```

## Inspect an ingestion run

Outputs are written under the Git-ignored directory `data/processed/cookr/`. The pipeline updates `current.json` atomically after extraction, chunk validation, and coverage reporting complete. Identical artifacts reuse the same run, and a failed run leaves the previous active run available.

| Artifact | Contents |
| --- | --- |
| `chunks.jsonl` | Stable chunk IDs, source filename and checksum, pipeline fingerprint, physical page, page-local position, source offsets, heading path, original source slice, rendered text, and local token count. |
| `ingestion_report.json` | Source and pipeline settings, pages processed, OCR and table detections, token statistics, and page-specific warnings. |
| `development_coverage.json` | Development case and evidence IDs, physical pages, contributing chunk IDs, and the failure stage for any missing evidence. |

Use `current.json` to locate the active run:

```powershell
$root = '.\data\processed\cookr'
$active = Get-Content -Raw -Encoding UTF8 (Join-Path $root 'current.json') | ConvertFrom-Json
$run = Join-Path $root $active.run

Get-Content -Raw -Encoding UTF8 (Join-Path $run 'ingestion_report.json')
$coverage = Get-Content -Raw -Encoding UTF8 (Join-Path $run 'development_coverage.json') | ConvertFrom-Json
$coverage.counts
$coverage.spans | Where-Object category -eq 'missing'
Get-FileHash -Algorithm SHA256 (Join-Path $run 'chunks.jsonl')
```

## Extraction, chunking, and evidence

- **Extraction.** PyMuPDF provides page-local native text blocks. PyMuPDF4LLM supplies heading hierarchy. The pipeline removes known running headers and footers while retaining source references and substantive text. Reconciled tables preserve ordered rows and add column context to rendered text.
- **Source tracking.** Physical pages and page-local chunk positions are one-based. Source offsets are zero-based character ranges with an exclusive end, measured against the preprocessed page text. Concatenating the source slices in page order reconstructs that text. Rendered text adds heading or table context for retrieval.
- **Token budget.** A chunk defaults to a hard cap of 400 tokens, including its context prefix. Validation recounts rendered text using the `cl100k_base` vocabulary supplied by `bpe-openai`. Provider token counts may differ. [Tokenizer package](https://pypi.org/project/bpe-openai/)
- **Evidence coverage.** The coverage report checks whether each annotated development evidence span survives extraction, preprocessing, and chunking. It normalizes whitespace and can match a span across adjacent or overlapping chunks.
- **Reproducibility.** The fingerprint includes the pipeline version, dependency versions, and settings. Bump the pipeline version when extraction or chunking behavior changes.

## Optional OCR for scanned pages

The pinned Cookr PDF needed no OCR. For documents with empty or clearly damaged native text, the pipeline sends the affected pages to Tesseract at 300 DPI. A failed or unusable OCR result identifies the physical page and stops publication of that run.

Install Tesseract and the trained data for the languages you need. By default, the command uses `tesseract` from PATH and English (`eng`). On Windows, you can pass the executable explicitly:

```powershell
$tesseract = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
& $tesseract --version
& $tesseract --list-langs
.\.venv\Scripts\python.exe -m rag.ingestion --tesseract $tesseract --ocr-language eng
```

Use `--ocr-language eng+tam` for English and Tamil if both language packs are installed. Use `--tessdata-dir` when trained data is stored outside Tesseract's default location.

For the next step, see [development indexing](../indexing/README.md). For golden cases and evidence validation, see [offline evaluation](../../evals/README.md).
