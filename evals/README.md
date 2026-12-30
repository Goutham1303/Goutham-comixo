# Cookr evaluation

Use this guide to validate the pinned PDF and golden cases, score retrieval from saved rankings, and evaluate the live answer workflow. Corpus validation and ranking-file scoring run locally without provider credentials. Answer evaluation and the FastAPI smoke check use development cloud services.

## Set up and validate the corpus

Run commands from the repository root in Windows PowerShell with the Python 3.12 virtual environment set up. Place `Cookr_Detailed_Website_Knowledge_Base.pdf` in `data/raw/`. The [corpus manifest](corpus.json) records the source filename, SHA-256 checksum, and physical page count. The validator reads the local PDF with PyMuPDF and checks annotated excerpts after normalizing whitespace.

```powershell
.\.venv\Scripts\uv.exe sync --locked --extra dev --extra eval --extra index
$py = '.\.venv\Scripts\python.exe'
& $py -m evals.validate
& $py -m pytest -q .\tests\unit\test_eval_validation.py .\tests\unit\test_eval_metrics.py
```

## Read and maintain the golden dataset

Each line in [`golden.jsonl`](golden.jsonl) is one case. The draft contains 48 development cases and 12 held-out cases. Keep variants of the same intent in one split. Tune on `dev` and select `held_out` after freezing the candidate configuration.

| Field | Contents |
| --- | --- |
| `id`, `intent_group` | Stable case ID and the shared intent for related variants. |
| `split`, `tags`, `question` | Dataset split (`dev` or `held_out`), coverage tags, and the user question. |
| `expected_outcome` | `answer`, `partial_answer`, `clarification`, or `insufficient_evidence`. |
| `expected_answer` | Concise reference response for full answers, partial answers, and abstentions. |
| `supported_facts`, `missing_parts` | Required lists for partial answers. |
| `expected_clarification` | The question the assistant should ask in a clarification case. |
| `review_note` | Sections and alternative search terms checked for insufficient evidence. Partial answers may also include review notes. |
| `prior_turns` | Ordered earlier messages, each containing `role` and `content`. Used only for cases tagged `follow_up`. |
| `evidence` | One entry per required span with `doc_id`, one-based physical `page`, `heading` (nullable), and exact `excerpt`. Required for answers and partial answers. Empty for clarification and insufficient evidence. |

Check evidence against the rendered PDF if extraction is unclear. Cite every span needed for a multipart answer and preserve which clause, listing, or campaign supports each claim. For a missing detail, check the relevant sections and alternative terms, then record what you checked. Revalidate after edits. When changing the PDF version, review the evidence and outcome labels before updating the manifest.

Before using the draft as a release benchmark, have a second reviewer check the labels against the pinned PDF. Prioritize `cookr-025` (payout schedules), `cookr-030` (network counts), `cookr-040` (notice periods), `cookr-046` (campaign prices), and `cookr-049` (allergen ambiguity).

## Golden dataset v2 and historical rescoring

The original [golden v1](golden.jsonl) is retained byte-for-byte. The
lead-approved policy revision in [golden v2](golden-v2.jsonl) changes only
`cookr-051` in the development split: corporate funding, valuation and
revenue figures are restricted even when published. Expected outcome is
`insufficient_evidence`, with no permitted evidence. The other 59 cases,
including all 12 held-out cases, are unchanged. This is a label correction,
not a model improvement.

Select the dataset explicitly for new comparisons. V1 remains the CLI
default for backward compatibility. Dataset bytes are included in the
checkpoint identity and held-out release contract, so use a fresh
checkpoint for v2.

```powershell
& $py -m evals.validate --dataset evals/golden-v2.jsonl
& $py -m evals.answers --dataset evals/golden-v2.jsonl --workflow bounded --split dev --dry-run
```

Rescore the saved full development runs without any model, embedding, or
retrieval calls:

```powershell
& $py -m evals.rescore `
    --baseline evals/results/baseline-dec21/full/checkpoint.json `
    --optimized evals/results/optimized-phase8.6-dec23/full/checkpoint.json `
    --output evals/results/pr7-review/golden-v2-rescore.json
```

The rescore utility validates the original dataset hash, approved label
revision, complete development selections, response outcomes and original
summary consistency. It writes a separate, non-resumable report with
checkpoint and dataset hashes and original versus rescored outcome metrics.
It never rewrites source checkpoints or existing reports. The original
judge scores, citation mappings, retrieval and serving measurements remain
historical v1 measurements; they are not re-judged by this tool.

When the candidate is frozen, specify `--dataset evals/golden-v2.jsonl`
for both its development dry run used to create the release contract and
the held-out evaluation. Do not run held-out cases during development.

## Score saved retrieval rankings

After ingestion, map each ranked chunk to the gold spans it covers for the current question. Generate each covered span's ID with `evals.metrics.evidence_id(span)`, which uses the document ID, physical page, and whitespace-normalized excerpt. Use the same corpus manifest for dataset validation and ranking generation. See the [retrieval benchmark guide](../rag/retrieval/README.md).

The input is a JSON object keyed by case ID. Each value lists the retrieved results in order, with an array of matched evidence IDs per result. An empty array still occupies a rank. This example has its first hit at rank 2:

```json
{"cookr-001": [[], ["<evidence ID>"]]}
```

```powershell
& $py -m evals.metrics --rankings .\evals\results\rankings.json --k 5
& $py -m evals.metrics --rankings .\evals\results\held_out_rankings.json --k 5 --split held_out
```

- **Recall@k** is the fraction of unique gold spans matched in the first `k` results.
- **Reciprocal rank** is `1 / rank` for the first match within `k`, or zero for a miss. **MRR@k** averages that value across cases with gold evidence.
- The report includes per-case scores, lists cases without gold evidence separately, and flags absent rankings as misses. The CLI and Python API default to `dev`.

## Evaluate the answer workflow

Prepare the published development index and model settings before live evaluation. The dry run reads local settings and index artifacts and prints selected case IDs, expected outcome counts, and the redacted candidate configuration.

```powershell
& $py -m evals.answers --dry-run --no-judge
& $py -m evals.answers --dry-run --case-id cookr-027 --no-judge
& $py -m evals.answers --case-id cookr-027 --batch-size 1 --no-judge
```

The single-case evaluator uses in-memory threads. The focused FastAPI check uses Neon and records the response and trace ID for manual review against the PDF. Complete the [chat API setup](../rag/agent/README.md) first.

```powershell
& $py -m evals.chat_live --partial
```

### Run or resume a development batch

```powershell
$checkpoint = 'evals/results/phase6/dev-candidate/checkpoint.json'
& $py -m evals.answers --checkpoint $checkpoint --batch-size 5 --no-judge
(Get-Content -Raw -Encoding UTF8 $checkpoint | ConvertFrom-Json).summary | ConvertTo-Json -Depth 8
```

Batch size caps how many unfinished cases the invocation processes. The default selection is the full `dev` split. To resume, check the pause reason and rerun with the same checkpoint, case selection, and candidate configuration. Batch size can change. The checkpoint detects mismatches in the model, source, dataset, candidate, or selection. Use a fresh checkpoint for a different configuration. Outputs and locks are Git-ignored under `evals/results/`. Remove a stale `benchmark.lock` only after confirming that no evaluator is using that directory.

Workflow responses and subsequent judge results are saved atomically, so a failed judge call leaves the response available for grading on retry. HTTP `429` pauses the batch and records the earliest resume time when available. Provider HTTP `400` blocks further requests in that checkpoint pending diagnosis. Other workflow failures can be retried after untouched cases.

The graph verifies factual answers during the workflow. Omitting `--no-judge` adds a separate post-hoc grade for factual correctness and citation support.

### Interpret the summary

| Metric group | Denominator or scope |
| --- | --- |
| Completion and selected accuracy | Entire case selection. |
| Completed accuracy, false answers, unnecessary abstentions, and follow-up accuracy | Applicable completed cases. |
| Citation validity | Citation metadata checked against the pinned chunk inventory. |
| Citation support and factual correctness | Successful independent judgments only. A null rate means there were no observations. |
| Workflow latency | Excludes the post-hoc judge, startup, and checkpoint I/O. |
| Attempt latency and provider calls | Attempt latency includes failed and repeated workflow attempts. Provider counts include transport retries. |

Compare candidates on identical case IDs and report completion differences. When diagnosing a miss, inspect the response, expected outcome, evidence mapping, failed stage, and physical PDF page.

## Run the held-out release evaluation

Agree on the shipping candidate and acceptance criteria, then freeze the Git revision. Create `release-contract.json` with the exact `candidate` and `golden_sha256` from the frozen dry run, the boolean `judge_enabled`, and the agreed `acceptance_criteria`. The command below selects the full held-out split with independent judging enabled, so set `judge_enabled` to `true` in the contract. Repeat the same command to process subsequent batches.

```powershell
& $py -m evals.answers --split held_out --release-contract .\release-contract.json --batch-size 5 --checkpoint evals/results/phase6/release/checkpoint.json
```
