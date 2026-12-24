# PR7 robustness challenge v1

This dataset is separate from golden v2 (48 development / 12 held-out).
It contains six new individual/live no-evidence requests, six unclear requests
(including a follow-up), and four evidence-bearing retrieval controls.
The `dev` split label is a CLI compatibility label, not a training/tuning
assignment. The tests were authored before live evaluation, without inspecting
held-out questions or optimizing the pipeline against these questions.
The control annotations reuse already validated development evidence spans;
they are not a new independent corpus. Have a reviewer check the intended
outcomes against the pinned PDF before the first run. Validation verifies
positive excerpts and schema, not the semantic absence of an answer.

Run this dataset in its own fresh checkpoint with the bounded workflow.
Do not combine its results with the golden-v2 dev or held-out scores.
Report all outcomes (including failures), and manually review whether a
clarification is appropriate and whether abstentions avoid invented specifics.
The automated outcome comparison alone does not assess their wording.

## Retrieval metrics

The bounded graph exposes ordered chunk IDs via an opt-in in-process callback
to the answer evaluator. It captures the actual DBSF ranking and the actual
prepared evidence, before either generation or verification; it does not
modify public responses or trace payloads. No extra provider calls are made.
The observer is not enabled during regular serving. Legacy workflow retrieval
is not captured by this instrumentation, and old checkpoints do not acquire
retrieval metrics retroactively.

Recall@5 is the macro average fraction of unique annotated spans recovered
within the first five ranks. MRR@5 is the macro average reciprocal rank of the
first recovered span in the same window. A span crossing chunks is credited
only once all necessary chunks are present, at the rank that completes it.
Report both raw fused and selected-context metrics. An explicit skipped
retrieval for an evidence-bearing case scores zero; capture failures and
unattempted cases are reported as missing rather than silently scored.
Incomplete gold coverage must be disclosed. No-evidence and clarification
cases have no gold spans: exclude them from both ranking denominators and
report their outcome accuracy separately. MRR here is truncated at rank five.
No reranker is added by this patch.

Run the same evaluator on golden-v2 dev in a new checkpoint after the candidate
is finalized. Keep the 12 held-out questions untouched until the frozen
release contract is prepared and the lead's one-time run is authorized.
