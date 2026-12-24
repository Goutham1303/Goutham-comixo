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

## PR7 review: per-question call-budget proof

The bounded workflow admits one ordered prefix of resolve_scope,
assess_generate and verify. It cannot retry a chat HTTP attempt, and it
cannot admit a fourth logical call. This is a runtime budget check, not
just a prompt or an observed maximum in an evaluation.

The offline integration test
`tests/unit/test_bounded_conversation_budget.py::test_same_thread_followup_never_exceeds_three_provider_calls`
runs the real ChatService, LangGraph, MemoryThreads and OpenRouter adapter.
Only the retrieved passages and remote HTTP responses are fixtures. Each
scenario completes an initial question, submits a follow-up using the
server-issued thread ID, and submits a subsequent question in that same
conversation. No synthetic prior_turns are supplied.

| Follow-up scenario | Logical calls / actual HTTP dispatches |
| --- | --- |
| Supported, verified answer | 3 / 3 |
| Clarification or refusal before retrieval | 1 / 1 |
| Retrieval returns no evidence | 1 / 1 |
| Local quotation validation rejects | 2 / 2 |
| Negative independent verdict | 3 / 3 |
| Timeout during resolution or assessment | 1 / 1 or 2 / 2 |
| Verification timeout, HTTP 503 or HTTP 429 | 3 / 3 |
| Verification invalid JSON, invalid schema, wrong list length or truncated output | 3 / 3 |

The test independently counts HTTP dispatches using httpx.MockTransport,
checks exact schema order and 300/600/300 output budgets, and compares
dispatch counts with service telemetry. Provider retries are deliberately
configured to three; bounded mode must still make one attempt per stage.
For each three-call follow-up, a deliberate fourth Turn.ask is rejected
with llm_budget_exhausted before any further HTTP dispatch. Successful
committed requests (including safe abstentions and clarifications) replay
with zero new requests; reusing their key for another question fails with
idempotency_conflict. Technical failures publish no draft and create no
successful receipt; the next user's turn gets its own budget and retains
only committed history.

The guarantee covers one bounded service execution; separate user requests
receive separate budgets. Failed technical requests do not have committed
idempotency receipts, so a client deliberately retrying an unsuccessful
request starts a new execution. Evaluation judges, embedding and retrieval
API attempts are not chat completion calls. Legacy evaluation mode is
outside this guarantee. The offline test proves control flow and provider
dispatch limits, not the quality of real model decisions or live transport.

Run from the repository root:

```powershell
python -m pytest -q tests/unit/test_bounded_conversation_budget.py
python -m pytest -q tests/unit/test_chat_execution.py tests/unit/test_bounded_service.py tests/unit/test_bounded_verify.py tests/unit/test_openrouter_chat.py
```

The lower-level test
`tests/unit/test_chat_execution.py::TestExecutionBudget::test_bounded_path_has_three_calls_and_attempts`
also forces fourth and repeated calls/attempts to fail independently of the
graph. All production workflow, prompts, provider configuration, and public
API logic are unchanged by these review tests.

## PR7 review: request granularity and case 010

The saved optimized v1 development run for cookr-010 retrieved the gold
subscription evidence and returned supported facts about adjustable
delivery days and breakfast/lunch/dinner options, but marked an additional
specific-meal-selection detail missing. The earlier baseline returned a
full answer. The question admits a narrower reading about individual
dishes; the existing reference answer uses meal categories. The golden
label is unchanged. The goal is an explicitly qualified answer at the
documented level, not an assertion that individual dishes can be chosen.

The bounded assessment prompt now distinguishes a general capability or
category request from finer-grained details the user did not ask for.
The independent verifier checks this distinction against the permitted
question, flags invented missing details, and still rejects unsupported
specific capabilities or omitted actual requests. A requested exact value
or option that is unavailable remains a legitimate limitation.

The application does not automatically delete limitations, upgrade a
partial answer, or accept a rejected verdict. Schema, citation checks,
retrieval, provider privacy, per-stage output limits and the three-call
budget are unchanged. The added prompt instructions modestly increase
input text; measure actual token usage in the next development evaluation.

Offline integration tests use generic workshop fixtures and the real
service, graph and OpenRouter adapter. They verify prompt delivery at both
stages, a complete scoped answer, a genuine partial answer, rejection of
invented limitations, rejection of omitted requests, rejection of
unsupported specific options, and rejection of an already answerable
missing label. These are scripted provider results, not evidence that a
live model consistently follows the new prompts.

Run the targeted development cases against golden v2 using fresh
checkpoints before reporting a fix. Include cookr-010, the genuine partial
answer controls cookr-027 and cookr-036, unsupported cookr-024 and restricted
cookr-051. Do not run or tune against the held-out split during this review.
Report an actual improvement only if the live response is complete at
the requested granularity, factually supported, cited and verified.

### Phase 4.1: intent alignment after the independent robustness evaluation

The initial challenge-v1 evaluation completed 16 cases (13 matching outcomes).
Three misses exposed related-background answers to single individual-status
questions and unsupported selection of an ambiguous referent or marketplace
role. The original checkpoint and dataset must remain unchanged.

This stabilization strengthens only the bounded system instructions:

- Resolve + Scope: identify the object/action and role when material. Clarify
  unresolved referents and routes, but preserve clear or context-resolved asks.
- Assess + Generate: evidence of a general procedure does not establish the
  state of an individual transaction. Related background alone cannot justify
  partial_answer; a separately requested and supported procedure still can.
- Verify: independently reject off-target claims even when citations entail
  the literal statements. Use the existing question_covered flag; a negative
  verdict fails closed without repair, retries or additional model calls.

No schema, graph, retrieval, privacy, public-contract or call-budget changes.
The new fixture-domain tests in test_bounded_intent_alignment.py exercise actual
service orchestration with scripted model replies. They demonstrate routing
and fail-closed behavior but do not establish semantic model accuracy.
Re-evaluate challenge-v1 into a new checkpoint as a regression run, not an
independent challenge. Disclose the original result in PR7; do not overwrite
it or tune against held-out cases. Freeze the candidate only after assessing
the full development run, and then run the held-out split once.

### Phase 4.2: deterministic verification and routing reliability

The first Phase 4.1 regression completed 14/16 cases, with 12 correct outcomes
out of 16 selected. Preserve that checkpoint and the independent Phase 4 result.
The two routing failures received valid provider responses, but the old
telemetry did not identify the precise local invariant violation.

- The independent missing-details flag is applicable only if the locally
  validated assessment contains missing labels. Log raw flag and applicability
  separately; every other negative verification verdict still rejects the draft.
- Local routing contradictions remain technical failures. Record only fixed
  reason codes (e.g. clarification_has_query, missing_policy_decision,
  invalid_clarification_format) and contract_invariant metadata, not raw model
  outputs or exception text. Scope refusals and public error contracts are
  unchanged.
- A narrow static capability rule recognizes single, time-specific personal
  appointment/booking/delivery slot requests. An unflagged, otherwise valid
  clarification of such a standalone request can safely abstain instead of
  soliciting personal details. The rule does not authorize retrieval, and
  compound, policy-specific and context-dependent clarification cases retain
  their existing routing.
- Shorter scope instructions explicitly distinguish lack of evidence from
  ambiguity and enforce mutually exclusive routing fields.

Run the full unit suite and a new checkpoint for regression. Scripted provider
tests demonstrate the deterministic checks, not future model response quality.
Do not overwrite the original challenge or repeat tuning simply to improve its
score. Evaluate all 48 development cases before freezing; held-out stays unused.
