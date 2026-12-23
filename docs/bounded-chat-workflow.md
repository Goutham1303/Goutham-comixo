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

## Phase 8.3: evidence sufficiency and direct reasoning

Assessment distinguishes evidence that answers a requested detail from
evidence that merely concerns the same topic. A partial answer must
actually answer at least one requested detail. The independent verifier
checks that same requirement rather than accepting background as coverage.

An explicit constraint in the source can support a direct conclusion using
a hypothetical value in the permitted question (e.g. an order of eight
does not meet a quoted minimum of ten). Exact source quotations, evidence
IDs and independent verification are still required. This is prompted
reasoning, not a deterministic arithmetic or entailment engine.

For a narrow, explicit single question about live stock or application
status, both the original input and allowed query must match the static
source capability rule. Only after scope checks pass, the workflow can
return a fixed insufficient-evidence message without retrieval. Compound,
historical and document-specific questions are not intercepted by that
rule. This assumes a static reference corpus, not a live inventory or
hiring connector; revisit the rule if live data sources are introduced.
Other current-status questions are assessed using the evidence prompts.

The private assessment_reason identifies a local source-capability stop.
No new LLM calls, retries, provider permissions, token limits or public
error fields are introduced. Existing health and financial restrictions
are unchanged. Validate with new checkpoints and the full evaluation.

## Phase 8.4: outcome-aware coverage and answer completeness

The Phase 8.3 live case cookr-036 produced a partial assessment with two
supported facts, two claims and one missing detail. Local validation passed;
the independent verifier reported zero unsupported or uncovered facts, valid
missing labels and policy compliance, but rejected question coverage.
This identifies the rejection dimension, not proof that the verdict was
wrong: the rejected draft text and verifier rationale are not in telemetry.

Coverage instructions now explicitly distinguish a complete answer from a
complete partial response. The verifier receives the existing outcome,
claim texts and missing_details; justified limitations count as coverage,
not as answered facts. Omissions, answerable-but-marked-missing requests,
unsupported claims and policy violations still fail. The independent
negative verdict is never overridden. No schema or execution changes.

Assessment instructions require explicit conclusions for feasibility and
yes/no questions, coverage of substantive subrequests, and concise
missing-detail labels rather than duplicating those labels as facts.
This is a prompt-level improvement; live evaluation must establish its
effect. Exact quotations and all previous controls remain unchanged.

## Phase 8.6: widget conversation stabilization

Manual widget tests exposed a role clarification whose short reply was
misinterpreted as a new onboarding question, and mixed company/programming
questions that sometimes lost the allowed company ask.

For Cookr only, an exact bare role selection immediately after a matching
generic availability request and role-choice clarification gets a prepared
standalone follow-up. The first classifier sees that context, and only an
unflagged, permitted retrieve decision may use the prepared query. Neither
an assistant message nor a role choice grants policy permission or supersedes
a refusal. Arbitrary, compound, stale and other-company queries are not
reconstructed by the rule.

The shared bounded classifier instructions explicitly preserve the pending
action after a clarification, handle repeated self-contained questions as
standalone even when history exists, and partition unrelated subtasks from
independent allowed asks. The unfiltered resolved query and filtered allowed
query remain distinct; existing local scope rejection checks are unchanged.
Mixed-request reliability remains model-dependent and must be tested live.
No additional calls, retries, schema fields in model outputs or public API
changes are introduced.
