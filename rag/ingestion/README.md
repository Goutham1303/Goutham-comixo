# Offline PDF ingestion

Run from the repository root in PowerShell. The ingestion command verifies the PDF filename, SHA-256 and physical page count against the Phase 1 manifest. It runs locally with no provider credentials.

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rag.ingestion

$root = '.\data\processed\cookr'
$run = Join-Path $root ((Get-Content -Raw (Join-Path $root 'current.json') | ConvertFrom-Json).run)
Get-Content -Raw -Encoding UTF8 (Join-Path $run 'ingestion_report.json')
$coverage = Get-Content -Raw -Encoding UTF8 (Join-Path $run 'development_coverage.json') | ConvertFrom-Json
$coverage.counts
$coverage.spans | Where-Object category -eq 'missing'
Get-FileHash -Algorithm SHA256 (Join-Path $run 'chunks.jsonl')
```

The ignored output directory holds an immutable run with three UTF-8 artifacts. Read `current.json` once to resolve the active run. It changes atomically after extraction, chunk validation and coverage reporting complete. Identical artifacts reuse the same run, and previous runs remain available if publication fails.

| File | Contents |
| --- | --- |
| `chunks.jsonl` | Stable chunk IDs, source filename and hash, pipeline fingerprint, physical page, page-local position, source offsets, heading path, native source slice, rendered text and exact local token count. |
| `ingestion_report.json` | Source and pipeline settings, physical pages read, OCR pages, table pages, token statistics and page-specific warnings. |
| `development_coverage.json` | Phase 1 development case IDs, evidence IDs, physical pages, contributing chunk IDs and any missing stage. |

## Text, chunks and evidence

PyMuPDF4LLM supplies heading hierarchy. PyMuPDF supplies page-local native text blocks in reading order. Known running furniture is removed at the page margins, while source references and repeated substantive text remain. Reconciled tables preserve ordered, tab-separated rows and carry column context in the rendered text. OCR pages retain recognized paragraphs. Physical pages and page positions are one-based. Source offsets are zero-based half-open character ranges into the preprocessed physical page stream. Concatenating the source slices in page-position order reconstructs that stream. The rendered text adds heading and table context, and the full heading path remains in metadata if the rendered prefix needs shortening. The pipeline version, dependency versions and settings are fingerprinted. Bump the pipeline version when extraction or chunking behavior changes.

The `index` extra includes `bpe-openai`, which bundles the `cl100k_base` byte-pair vocabulary. The default hard limit is 400 tokens of rendered text including its prefix, with each chunk recounted at validation. This is an exact local count. Gemini and other providers can tokenize the same text differently. [Bundled tokenizer documentation](https://pypi.org/project/bpe-openai/)

Coverage matches whitespace-normalized evidence against page-local source slices. Adjacent or overlapping ranges can cover a span together. A missing span is labelled extraction, preprocessing or chunking according to the last representation in which it can be located. The coverage report includes development cases only.

## Pinned PDF review

Physical page 5 has a wrapped directory heading above locality lists. The heading path preserves the full title. Pages 7 and 17 present prices in prose, and the chunks retain the starting-price and campaign qualifiers. Page 15 preserves separate payout and termination clauses. On page 25, the layout parser classified some source-register URLs as headings. The extraction keeps those labels and URLs in source order under the register title. The pinned PDF has no detected tables and needed no OCR. Ruled-table continuation and selective OCR routing are covered by fixtures.

## Tesseract

Install Tesseract and the trained language data for any scanned pages. The default executable is `tesseract` on PATH and the default language is `eng`. Use `--tesseract` for an explicit executable path, `--ocr-language eng+tam` for multiple languages, and `--tessdata-dir` if trained data is stored outside Tesseract's default location. Only pages with empty or clearly damaged native text are sent to Tesseract at 300 DPI. A required OCR pass that fails or yields unusable text reports the physical page and stops publication.

```powershell
$tesseract = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
& $tesseract --version
& $tesseract --list-langs
.\.venv\Scripts\python.exe -m rag.ingestion --tesseract $tesseract --ocr-language eng
```
