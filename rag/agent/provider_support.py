"""Structured chat schemas and diagnostics shared at the provider boundary."""

from functools import cache

from rag.agent.contracts import AssessedDraft, Assessment, BoundedAssessedDraft, BoundedVerification, Verification
from rag.agent.errors import ChatError, invalid_model


def service_provider_error(failure):
    for reason, code, status in [("HTTP 429", "provider_throttled", 429), ("HTTP 400", "provider_invalid_request", 502)]:
        if failure.reason == reason:
            error = ChatError(code, status, str(failure), retryable=status == 429)
            error.retry_after = getattr(failure, "retry_after", None)
            return error
    if failure.reason == "request timed out" or failure.reason == "HTTP 504":
        return ChatError("provider_timeout", 504, str(failure), retryable=True)
    return ChatError("provider_failure", 503 if failure.retryable else 502, str(failure), retryable=failure.retryable)


@cache
def provider_schema(model):
    # Keep semantic shape and required fields. The local validator enforces
    # bounds without burdening the provider's structured-decoding grammar.
    local_constraints = {"title", "minLength", "maxLength", "minItems", "maxItems", "pattern"}

    def compact(value):
        if isinstance(value, dict):
            return {key: compact(item) for key, item in value.items() if key not in local_constraints}
        if isinstance(value, list):
            return [compact(item) for item in value]
        return value

    return compact(model.model_json_schema())


def assessment_length_limits(errors):
    for error in errors:
        if error["type"] != "string_too_long":
            continue
        match error["loc"]:
            case ("supported_facts", int(index), "statement"):
                path = f"supported_facts[{index}].statement"
            case ("requested_details", int(index), "detail"):
                path = f"requested_details[{index}].detail"
            case ("clarification",):
                path = "clarification"
            case _:
                continue
        yield path, error["ctx"]["max_length"]


def verifier_field_paths(errors):
    for error in errors:
        match error["loc"]:
            case ("supported" | "covered" | "missing_parts_are_requests",) as path:
                yield path[0]
            case ("supported" | "covered" as field, int(index)):
                yield f"{field}[{index}]"


def assessment_field_paths(errors):
    for error in errors:
        match error["loc"]:
            case ("outcome" | "clarification" | "supported_facts" | "requested_details",) as path:
                yield path[0]
            case ("supported_facts" | "requested_details" as field, int(index)):
                yield f"{field}[{index}]"
            case ("supported_facts", int(index), "statement" | "evidence_ids" as field):
                yield f"supported_facts[{index}].{field}"
            case ("supported_facts", int(index), "evidence_ids", int(evidence_index)):
                yield f"supported_facts[{index}].evidence_ids[{evidence_index}]"
            case ("requested_details", int(index), "detail" | "status" as field):
                yield f"requested_details[{index}].{field}"


def structured_output_error(exc, stage, schema, metadata):
    errors = exc.errors(include_input=False, include_url=False)
    codes = sorted({detail["type"] for detail in errors})
    error = invalid_model(stage, ", ".join(codes))
    if stage == "assess" and schema is Assessment:
        error.assessment_length_limits = tuple(assessment_length_limits(errors))
        metadata["validation_error_types"] = codes
        metadata["validation_field_paths"] = sorted(set(assessment_field_paths(errors)))
    if stage == "verify" and schema is BoundedVerification:
        metadata["validation_error_types"] = codes
        fields = {"supported", "covered", "missing_parts_are_requests", "question_covered", "policy_compliant"}
        metadata["validation_field_paths"] = sorted({
            detail["loc"][0] for detail in errors if detail["loc"] and detail["loc"][0] in fields
        })
    if stage == "verify" and schema is Verification:
        metadata["validation_error_types"] = codes
        metadata["validation_field_paths"] = sorted(set(verifier_field_paths(errors)))
    if stage == "assess_generate" and schema is BoundedAssessedDraft:
        metadata["validation_error_types"] = codes
        # Only known top-level field names; never export model-supplied extra keys.
        fields = {"outcome", "supported_facts", "missing_details", "claims", "clarification"}
        metadata["validation_field_paths"] = sorted({
            detail["loc"][0] for detail in errors if detail["loc"] and detail["loc"][0] in fields
        })
    if stage == "assess_generate" and schema is AssessedDraft:
        metadata["validation_error_types"] = codes
        assessment_errors = [
            {**detail, "loc": detail["loc"][1:]}
            for detail in errors if detail["loc"][:1] == ("assessment",)
        ]
        metadata["validation_field_paths"] = sorted({
            f"assessment.{path}" for path in assessment_field_paths(assessment_errors)
        } | {detail["loc"][0] for detail in errors if detail["loc"] in {("assessment",), ("draft",)}})
    return error
