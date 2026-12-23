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
