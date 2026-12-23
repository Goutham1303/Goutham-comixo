# Bounded chat workflow candidate (Section 1.9)

The live chat service selects the bounded workflow by default. Set
`CHAT_WORKFLOW_MODE=bounded` explicitly in the server environment for validation.
A trusted operator may set `CHAT_WORKFLOW_MODE=legacy` and restart the service
for an internal comparison or rollback. Never expose this setting to clients;
legacy mode is not compliant with the three-call launch target. Invalid modes
fail configuration validation. A directly constructed ChatService retains its
legacy default for compatibility with internal tools and fixtures.

The bounded graph is acyclic. Request preparation and one hybrid retrieval are
not chat completions. Resolve+Scope (300 output tokens), Assess+Generate (600),
and Verify (300) are the only admitted chat calls, each with at most one HTTP
attempt. Legacy Studio graph flags do not change bounded routing. A scope
refusal, clarification or empty retrieval stops after one call; a rejected
draft may stop after two. Only independently verified factual answers can be
published. Failed verification does not trigger a repair or a legacy fallback.
Provider errors use the existing sanitized public error contract. The
OpenRouter provider routing restrictions remain mandatory. Embedding and
Qdrant attempts remain separately metered and retain their configured retry
policy. The input byte caps are not model token caps.

## Evaluation

Commit the candidate before starting to freeze the checkpoint fingerprint.
Run the existing development evaluator with `--workflow bounded --dry-run`,
then use `--workflow bounded --smoke --checkpoint <new-smoke-path>` and
`--workflow bounded --split dev --batch-size 48 --checkpoint <new-full-path>`.
Do not reuse an older checkpoint with a new candidate. The evaluation judge
is a separate call outside the serving execution budget. The new
`summary.serving_chat` reports completed-case call and HTTP-attempt
distributions, call histogram, stage counts and median measured input,
output and total tokens without the judge. Unknown usage and transport
retries are excluded from the token sample rather than counted as zero.
The old aggregate generation_api_usage field is unchanged.

Compare the same development questions, model, corpus, index and judge
settings with the original baseline. Report metric denominators and any
failures. Unit tests are necessary but not evidence of real answer quality,
latency or provider compatibility. The candidate is not release-approved
until the lead accepts the alternative grouping and the measured quality
and performance thresholds.

Voyage reranking, broader public pre-filtering and caching are separate
launch-plan work and are not enabled by this change.

## Phase 8.1: compact fact bank and diagnostics

Call 2 now returns a single list of answer-ready facts, each with exact
source quotations, plus zero-based answer-order indices. Internally the
service expands all facts into the assessment and the selected indices
into the draft. The verifier still receives all assessed facts and all
selected evidence; omitted facts are not erased from the coverage check.
There is no fourth call, repair, or retry. The 600 output-token limit
remains unchanged.

Private per-call telemetry records allowlisted finish reasons and safe
failure categories (output_limit, invalid_json, schema_validation,
invalid_envelope, incomplete_response, empty_content, contract_invariant).
These fields never include raw completions or unrecognized provider text.
The public error response contract is unchanged. An output_limit finding
identifies a length stop, whereas a schema_validation finding identifies
a provider response rejected by the local schema. The Dec 23 checkpoint
did not include enough metadata to establish the exact failure cause.
Validate with new checkpoint paths; old candidate fingerprints cannot be
resumed against changed source.

## Phase 8.2: ambiguity and original intent

Resolve+Scope now explicitly decides whether an entity or role is ambiguous
before rewriting. A specific request, explicit comparison, or unique
follow-up should continue to retrieval; an unspecified choice should ask
one focused question. Clear questions whose evidence is unavailable remain
retrieval candidates. Scope and local restriction checks stay authoritative.

A narrow Cookr-only local safeguard recognizes generic pricing follow-ups
after the latest user turn mentions both subscriptions and party/catering
orders, and bare questions about changing one's own availability without
a known user role. It returns fixed neutral clarification text only after
a permitted retrieve decision; it does not grant scope, use assistant
history as authority, or apply this vocabulary to other companies or
anonymous document uploads. Explicit choices, comparisons, and specific
questions are left to model classification. This is not a general
semantic ambiguity detector; new sites rely on the general prompt unless
separately configured and evaluated.

Unflagged standalone questions without retained history preserve the original
normalized question instead of the model's paraphrase; mixed requests still
use the classified permitted portion. Bounded private telemetry reports
resolution_reason for a local ambiguity override or standalone preservation.
No new chat completion, embedding, or Qdrant call is added. The original
provider controls and 300-token classifier limit are unchanged.
