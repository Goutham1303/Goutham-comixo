# Cookr offline evaluation

`corpus.json` pins the sole factual source by filename, SHA-256 and physical page count. Keep `Cookr_Detailed_Website_Knowledge_Base.pdf` in `data/raw/`. The validator reads its bytes locally and uses PyMuPDF, the extraction engine also used by the indexing extra, for page text. It verifies excerpts after normalizing whitespace. Validation and scoring run without provider credentials.

## Golden case schema

Each line in `golden.jsonl` contains one case.

| Field | Contents |
| --- | --- |
| `id`, `intent_group` | Stable case ID and shared intent for related variants. Keep each intent group in one split. |
| `split`, `tags`, `question` | `dev` or `held_out`, coverage tags and the user question. |
| `expected_outcome` | `answer`, `partial_answer`, `clarification` or `insufficient_evidence`. |
| `expected_answer` | Concise reference response for answer, partial answer and abstention. |
| `supported_facts`, `missing_parts` | Required lists for partial answers. |
| `expected_clarification` | The question the assistant should ask for a clarification case. |
| `review_note` | Relevant sections and alternative terms checked for insufficient evidence. Partial answers may also record their review. |
| `prior_turns` | Earlier turns in order, each with `role` and `content`. Present only when tagged `follow_up`. |
| `evidence` | One entry per required supporting span, each with `doc_id`, 1-based physical `page`, `heading` (null if unavailable) and exact `excerpt`. Required for answer and partial answer. Empty for clarification and insufficient evidence. |

## Author and review

Read the PDF in physical page order and open the rendered page when extraction makes a passage unclear. Cite every span needed to support a multipart answer. Preserve which clause, listing or campaign makes each claim, particularly when sources differ. For unsupported parts, check the relevant sections, search alternative terms and record what you checked. Revalidate after editing. For a new PDF version, recheck all evidence and labels before updating the manifest.

The draft has 48 development and 12 held-out cases. Tune on `dev`. Select `held_out` explicitly after parameters are frozen. Before treating the draft as a benchmark, have a second reviewer check the labels against the pinned PDF, especially `cookr-025` (payout schedules), `cookr-030` (network counts), `cookr-040` (notice periods), `cookr-046` (campaign prices) and `cookr-049` (allergen ambiguity in the source coverage).

## Retrieval scoring contract

After ingestion, map each ranked chunk to the gold spans it covers for that case. Call `evals.metrics.evidence_id(span)` on each covered gold entry. The ID depends on the document ID, physical page and whitespace-normalized excerpt. Use the same corpus manifest for dataset and chunk mapping.

Supply a JSON object keyed by case ID. Each value is an array in retrieval order, with one array of evidence IDs per ranked result. An empty inner array represents a result with no mapped gold evidence and still occupies a rank. For example, `{"cookr-001": [[], ["<evidence ID>"]]}` represents a hit at rank 2.

Recall@k counts unique gold spans matched within the first k results and divides by the number of unique gold spans. Reciprocal rank uses the first matching result within k and is zero for a miss. The report averages both values across cases with gold evidence, lists cases without gold separately and flags absent rankings, which score as misses. Case-level metrics are included for inspection. Both the CLI and Python API default to `dev`.

## PowerShell

Run these from the repository root. If the evaluation dependencies are missing, install them into the Python 3.12 virtual environment first.

```powershell
.\.venv\Scripts\python.exe -m pip install PyMuPDF pytest
.\.venv\Scripts\python.exe -m evals.validate
.\.venv\Scripts\python.exe -m pytest -q .\tests\unit\test_eval_validation.py .\tests\unit\test_eval_metrics.py
```

Once a chunk-to-evidence mapping produces a rankings file, score it with the same environment.

```powershell
.\.venv\Scripts\python.exe -m evals.metrics --rankings .\evals\results\rankings.json --k 5
.\.venv\Scripts\python.exe -m evals.metrics --rankings .\evals\results\held_out_rankings.json --k 5 --split held_out
```

## Phase 6 answer evaluation

Run these commands from the repository root. The dry run reads the local model settings and index artifacts. It lists every selected ID, expected outcome counts and the redacted candidate configuration. The single-case evaluator uses in-memory threads. The focused FastAPI check for the same question uses Neon and writes the response and trace ID for manual PDF review.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m evals.answers --dry-run --no-judge
& $py -m evals.answers --dry-run --case-id cookr-027 --no-judge
& $py -m evals.chat_live --partial
& $py -m evals.answers --case-id cookr-027 --batch-size 1 --no-judge
$cp = 'evals/results/phase6/dev-candidate/checkpoint.json'
& $py -m evals.answers --checkpoint $cp --batch-size 5 --no-judge
# Resume the same selection and configuration after checking its pause reason.
& $py -m evals.answers --checkpoint $cp --batch-size 5 --no-judge
(Get-Content -Raw $cp | ConvertFrom-Json).summary | ConvertTo-Json -Depth 8
```

Batch size caps the number of unfinished cases processed per invocation. The default selection is the full development split. Batch size can change on resume. An explicit checkpoint detects model, source, dataset, candidate and selection mismatches. A fresh default path is derived from that identity. Results and locks live under the ignored `evals/results/` directory. A stale `benchmark.lock` from an interrupted process can be removed after confirming no evaluator is using that directory.

Each workflow response and subsequent judge result is written by atomic replacement. A judge failure leaves the response available for independent retry. A 429 pauses the batch, with an earliest resume time when supplied. A provider HTTP 400 blocks further requests in that checkpoint pending diagnosis. Other workflow failures can be retried after untouched cases. The graph always verifies factual answers. Omit `--no-judge` for separate post-hoc grading in a judge-enabled run.

The summary gives counts and denominators. Completion and selected accuracy include the entire selection. Completed accuracy, false answers, unnecessary abstentions and follow-up accuracy use the applicable completed cases. Citation validity compares metadata to the pinned chunk inventory. Citation support and factual correctness use only successful independent judgments. A null rate means no observations. Workflow latency excludes the post-hoc judge, startup and checkpoint IO. Attempt latency includes failed and repeated workflow attempts. Provider calls count transport attempts, including retries. Inspect the case response, expected outcome, evidence-span mapping, failed stage and physical page before attributing errors. Compare settings using identical case IDs and distinguish completion differences.

For release, first agree on the shipping model and acceptance criteria and freeze a Git revision. Prepare `release-contract.json` containing the exact `candidate` and `golden_sha256` from the frozen dry run, a boolean `judge_enabled`, and the agreed `acceptance_criteria`. The example requests judging and selects the complete held-out split explicitly. Repeat the same command for subsequent batches.

```powershell
.\.venv\Scripts\python.exe -m evals.answers --split held_out --release-contract .\release-contract.json --batch-size 5 --checkpoint evals/results/phase6/release/checkpoint.json
```

